"""Unified dataset loading with isolated bundles and an on-disk tensor cache."""

from __future__ import annotations

import os
import tempfile
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch_geometric.data import Data

from graphshift.data.catalog import DatasetSpec, get_spec
from graphshift.data.synthetic import generate_synthetic_graph
from graphshift.data.validation import ensure_valid_graph
from graphshift.graph_ops import normalize_edge_index
from graphshift.seeding import validate_seed

CACHE_VERSION = 2
_TENSOR_FIELDS = ("x", "edge_index", "y", "train_mask", "val_mask", "test_mask")


class DatasetLoadError(RuntimeError):
    """Raised when a dataset cannot be downloaded, decoded, or read from cache."""


@dataclass(frozen=True, slots=True)
class Provenance:
    """Reproducibility metadata attached to a loaded domain."""

    provider: str
    seed: int
    source: str
    cache_version: int = CACHE_VERSION


@dataclass(frozen=True, slots=True)
class DatasetBundle:
    """A validated PyG ``Data`` graph plus its dataset contract and provenance."""

    spec: DatasetSpec
    data: Data
    provenance: Provenance


@dataclass(frozen=True, slots=True)
class DomainPair:
    """Two independently owned domain objects for one analysis workspace."""

    source: DatasetBundle
    target: DatasetBundle


def _load_planetoid_raw(spec: DatasetSpec, raw_dir: Path) -> Data:
    """Download (if needed) and return the raw public-split Planetoid graph."""

    from torch_geometric.datasets import Planetoid

    if spec.planetoid_name is None:
        raise DatasetLoadError(f"{spec.key} is not a Planetoid dataset.")
    dataset = Planetoid(
        root=str(raw_dir / "planetoid"),
        name=spec.planetoid_name,
        split="public",
    )
    return dataset[0].cpu()


def _build_raw_data(spec: DatasetSpec, seed: int, raw_dir: Path) -> Data:
    if spec.provider == "synthetic":
        if spec.synthetic_config is None:
            raise DatasetLoadError(f"{spec.key} has no synthetic configuration.")
        return generate_synthetic_graph(spec.synthetic_config, seed)

    try:
        return _load_planetoid_raw(spec, raw_dir)
    except Exception as exc:  # noqa: BLE001 - third-party loaders raise varied errors
        raise DatasetLoadError(
            f"Could not obtain {spec.display_name} from PyTorch Geometric. The first real-data "
            "load normally requires network access; use a synthetic dataset offline."
        ) from exc


def _prepare_data(raw: Data, spec: DatasetSpec) -> Data:
    ensure_valid_graph(raw, expected_num_classes=spec.num_classes, require_masks=True)
    edge_index = normalize_edge_index(
        raw.edge_index,
        int(raw.x.shape[0]),
        directed=spec.directed,
        include_self_loops=spec.include_self_loops,
    )
    prepared = Data(
        x=raw.x.detach().to(device="cpu", dtype=torch.float32).contiguous(),
        edge_index=edge_index.contiguous(),
        y=raw.y.detach().to(device="cpu", dtype=torch.long).contiguous(),
        train_mask=raw.train_mask.detach().to(device="cpu", dtype=torch.bool).contiguous(),
        val_mask=raw.val_mask.detach().to(device="cpu", dtype=torch.bool).contiguous(),
        test_mask=raw.test_mask.detach().to(device="cpu", dtype=torch.bool).contiguous(),
    )
    ensure_valid_graph(prepared, expected_num_classes=spec.num_classes, require_masks=True)
    return prepared


def _payload_from_data(data: Data) -> dict[str, torch.Tensor]:
    return {
        field: getattr(data, field).detach().to(device="cpu").contiguous()
        for field in _TENSOR_FIELDS
    }


def _data_from_payload(payload: Any, source: Path) -> Data:
    if not isinstance(payload, dict) or set(payload) != set(_TENSOR_FIELDS):
        raise DatasetLoadError(f"Cache file is malformed: {source.name}.")
    if not all(isinstance(payload[field], torch.Tensor) for field in _TENSOR_FIELDS):
        raise DatasetLoadError(f"Cache file does not contain tensors only: {source.name}.")
    return Data(**{field: payload[field].clone() for field in _TENSOR_FIELDS})


def _write_cache(path: Path, data: Data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    os.close(file_descriptor)
    temporary_path = Path(temporary_name)
    try:
        torch.save(_payload_from_data(data), temporary_path)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _clone_bundle(bundle: DatasetBundle) -> DatasetBundle:
    return DatasetBundle(
        spec=bundle.spec,
        data=bundle.data.clone(),
        provenance=bundle.provenance,
    )


class DatasetRepository:
    """Load datasets once per process and persist normalized tensors to disk.

    Every :meth:`load` call returns a fresh ``Data`` clone, including when a
    memory or disk cache is hit. Mutating one returned source or target object
    therefore cannot alter the repository cache or the other domain.
    """

    def __init__(
        self,
        *,
        raw_dir: str | Path = "data/raw",
        cache_dir: str | Path = "data/cache",
        memory_cache_size: int = 8,
    ) -> None:
        if memory_cache_size < 0:
            raise ValueError("memory_cache_size must be non-negative.")
        self.raw_dir = Path(raw_dir)
        self.cache_dir = Path(cache_dir)
        self.memory_cache_size = memory_cache_size
        self._memory_cache: OrderedDict[tuple[str, int], DatasetBundle] = OrderedDict()

    def cache_path(self, key: str, seed: int) -> Path:
        """Return the versioned disk-cache path for a dataset key and seed."""

        spec = get_spec(key)
        seed = validate_seed(seed)
        return self.cache_dir / f"v{CACHE_VERSION}" / f"{spec.key}-seed{seed}.pt"

    def load(self, key: str, *, seed: int = 0) -> DatasetBundle:
        """Load one validated dataset bundle as an independently owned object."""

        spec = get_spec(key)
        seed = validate_seed(seed)
        memory_key = (spec.key, seed)
        cached = self._memory_cache.get(memory_key)
        if cached is not None:
            self._memory_cache.move_to_end(memory_key)
            return _clone_bundle(cached)

        bundle = self._load_with_disk_cache(spec, seed)
        if self.memory_cache_size:
            self._memory_cache[memory_key] = bundle
            self._memory_cache.move_to_end(memory_key)
            while len(self._memory_cache) > self.memory_cache_size:
                self._memory_cache.popitem(last=False)
        return _clone_bundle(bundle)

    def _load_with_disk_cache(self, spec: DatasetSpec, seed: int) -> DatasetBundle:
        path = self.cache_path(spec.key, seed)
        if path.exists():
            try:
                payload = torch.load(path, map_location="cpu", weights_only=True)
            except Exception as exc:  # noqa: BLE001 - torch raises several decode errors
                raise DatasetLoadError(
                    f"Could not read cached tensors from {path.name}. Remove the file and retry."
                ) from exc
            data = _data_from_payload(payload, path)
            ensure_valid_graph(data, expected_num_classes=spec.num_classes, require_masks=True)
        else:
            raw = _build_raw_data(spec, seed, self.raw_dir)
            data = _prepare_data(raw, spec)
            _write_cache(path, data)
            provenance = self._provenance(spec, seed)
            return DatasetBundle(spec=spec, data=data, provenance=provenance)

        return DatasetBundle(spec=spec, data=data, provenance=self._provenance(spec, seed))

    @staticmethod
    def _provenance(spec: DatasetSpec, seed: int) -> Provenance:
        if spec.provider == "synthetic":
            source = "graphshift.data.synthetic.generate_synthetic_graph"
        else:
            source = f"torch_geometric.datasets.Planetoid(name={spec.planetoid_name!r})"
        return Provenance(provider=spec.provider, seed=seed, source=source)


def load_dataset(
    key: str,
    *,
    seed: int = 0,
    cache_dir: str | Path = "data/cache",
    raw_dir: str | Path = "data/raw",
) -> DatasetBundle:
    """Convenience wrapper for loading one dataset with a temporary repository."""

    repository = DatasetRepository(raw_dir=raw_dir, cache_dir=cache_dir)
    return repository.load(key, seed=seed)


def load_domain_pair(
    source_key: str,
    target_key: str,
    *,
    seed: int = 0,
    repository: DatasetRepository | None = None,
    cache_dir: str | Path = "data/cache",
    raw_dir: str | Path = "data/raw",
) -> DomainPair:
    """Load source and target as separate objects ready for direct comparison."""

    repo = repository or DatasetRepository(raw_dir=raw_dir, cache_dir=cache_dir)
    source = repo.load(source_key, seed=seed)
    target = repo.load(target_key, seed=seed)
    return DomainPair(source=source, target=target)
