"""Dataset repository, disk caching, zero-shared-storage isolation, and loader contracts."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch_geometric.data import Data

import graphshift.data.repository as repository_module
from graphshift.analysis import summarize_bundle
from graphshift.data.catalog import get_spec
from graphshift.data.repository import (
    CACHE_VERSION,
    DatasetLoadError,
    DatasetRepository,
    load_dataset,
    load_domain_pair,
)

TENSOR_FIELDS = ("x", "edge_index", "y", "train_mask", "val_mask", "test_mask")


def _repository(tmp_path: Path) -> DatasetRepository:
    return DatasetRepository(raw_dir=tmp_path / "raw", cache_dir=tmp_path / "cache")


def test_synthetic_load_creates_versioned_disk_cache_and_reuses_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repository = _repository(tmp_path)
    first = repository.load("synthetic-source", seed=7)
    cache_file = repository.cache_path("synthetic-source", 7)

    assert cache_file.exists()
    assert cache_file.parent.name == f"v{CACHE_VERSION}"
    assert first.provenance.seed == 7
    assert first.provenance.provider == "synthetic"
    assert first.spec is get_spec("synthetic-source")

    def fail_if_generated(*args: object, **kwargs: object) -> Data:
        raise AssertionError("disk cache should have prevented regeneration")

    monkeypatch.setattr(repository_module, "generate_synthetic_graph", fail_if_generated)
    second = _repository(tmp_path).load("synthetic-source", seed=7)
    assert torch.equal(second.data.x, first.data.x)
    assert torch.equal(second.data.edge_index, first.data.edge_index)
    assert torch.equal(second.data.y, first.data.y)


def test_load_dataset_convenience_wrapper_uses_cache_directory(tmp_path: Path) -> None:
    bundle = load_dataset(
        "synthetic-target",
        seed=3,
        raw_dir=tmp_path / "raw",
        cache_dir=tmp_path / "cache",
    )

    assert bundle.spec.key == "synthetic-target"
    assert bundle.data.num_nodes == 180
    assert (tmp_path / "cache" / f"v{CACHE_VERSION}" / "synthetic-target-seed3.pt").exists()


def test_same_key_selected_for_both_domains_stays_physically_isolated(
    tmp_path: Path,
) -> None:
    repository = _repository(tmp_path)
    pair = load_domain_pair(
        "synthetic-source",
        "synthetic-source",
        seed=17,
        repository=repository,
    )
    source, target = pair.source.data, pair.target.data

    assert source is not target
    for field in TENSOR_FIELDS:
        source_tensor = getattr(source, field)
        target_tensor = getattr(target, field)
        assert source_tensor is not target_tensor
        assert (
            source_tensor.untyped_storage().data_ptr() != target_tensor.untyped_storage().data_ptr()
        )

    expected_target = {field: getattr(target, field).clone() for field in TENSOR_FIELDS}
    source.x.add_(10_000.0)
    source.edge_index.zero_()
    source.y.fill_(0)
    source.train_mask.fill_(True)

    for field in TENSOR_FIELDS:
        assert torch.equal(getattr(target, field), expected_target[field])
    fresh = repository.load("synthetic-source", seed=17).data
    for field in TENSOR_FIELDS:
        assert torch.equal(getattr(fresh, field), expected_target[field])
    assert not torch.equal(fresh.x, source.x)


def _raw_cora_like_data() -> Data:
    labels = torch.arange(7, dtype=torch.long)
    train_mask = torch.tensor([True, True, False, False, False, False, False])
    val_mask = torch.tensor([False, False, True, True, False, False, False])
    test_mask = torch.tensor([False, False, False, False, True, True, True])
    # Ordered arcs (0,1), (1,0), (3,2), (4,3), (5,4), (6,5), plus duplicate
    # arcs, another reciprocal pair, and a self-loop that must be normalized out.
    edge_index = torch.tensor(
        [
            [0, 1, 1, 0, 2, 3, 3, 4, 4, 5, 5, 6, 6],
            [1, 0, 0, 1, 3, 2, 4, 3, 5, 4, 6, 5, 6],
        ],
        dtype=torch.long,
    )
    return Data(
        x=torch.linspace(-1, 1, 7 * 1_433).reshape(7, 1_433),
        edge_index=edge_index,
        y=labels,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
    )


def test_planetoid_adapter_normalizes_edges_and_caches_without_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repository = _repository(tmp_path)

    def fake_loader(spec: object, raw_dir: Path) -> Data:
        assert raw_dir == tmp_path / "raw"
        return _raw_cora_like_data()

    monkeypatch.setattr(repository_module, "_load_planetoid_raw", fake_loader)
    bundle = repository.load("cora", seed=0)
    statistics = summarize_bundle(bundle)

    assert bundle.spec.key == "cora"
    assert bundle.spec.requires_download
    assert bundle.data.x.shape == (7, 1_433)
    assert bundle.data.y.tolist() == list(range(7))
    assert not bundle.data.has_self_loops()
    assert bundle.data.is_undirected()
    # Unique undirected, non-loop pairs: {0,1}, {2,3}, {3,4}, {4,5}, {5,6}.
    assert statistics.num_edges == 5
    assert bundle.data.edge_index.shape[1] == 10
    assert statistics.average_degree == pytest.approx(10 / 7)
    assert repository.cache_path("cora", 0).exists()
    assert "Planetoid" in bundle.provenance.source

    def unexpected_download(*args: object, **kwargs: object) -> Data:
        raise AssertionError("normalized disk cache should be reused")

    monkeypatch.setattr(repository_module, "_load_planetoid_raw", unexpected_download)
    cached = _repository(tmp_path).load("cora", seed=0)
    assert torch.equal(cached.data.edge_index, bundle.data.edge_index)
    assert torch.equal(cached.data.x, bundle.data.x)


def test_planetoid_network_failure_is_actionable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unavailable(*args: object, **kwargs: object) -> Data:
        raise OSError("offline in test")

    monkeypatch.setattr(repository_module, "_load_planetoid_raw", unavailable)

    with pytest.raises(DatasetLoadError, match="network access") as error:
        _repository(tmp_path).load("cora", seed=0)
    assert "synthetic" in str(error.value).lower()


def test_unknown_key_and_invalid_seed_are_rejected(tmp_path: Path) -> None:
    repository = _repository(tmp_path)
    with pytest.raises(ValueError, match="Unknown dataset"):
        repository.load("missing", seed=0)
    with pytest.raises(ValueError, match="seed"):
        repository.load("synthetic-source", seed=-2)
    with pytest.raises(ValueError, match="memory_cache_size"):
        DatasetRepository(cache_dir=tmp_path / "cache", memory_cache_size=-1)


def test_malformed_cache_is_reported_instead_of_silently_ignored(tmp_path: Path) -> None:
    repository = _repository(tmp_path)
    cache_file = repository.cache_path("synthetic-source", 0)
    cache_file.parent.mkdir(parents=True)
    cache_file.write_text("this is not a torch file", encoding="utf-8")

    with pytest.raises(DatasetLoadError, match="Could not read cached tensors"):
        repository.load("synthetic-source", seed=0)


def test_cache_path_reflects_key_and_seed(tmp_path: Path) -> None:
    repository = _repository(tmp_path)
    assert repository.cache_path("cora", 1) != repository.cache_path("cora", 2)
    assert repository.cache_path("cora", 1).name == "cora-seed1.pt"
