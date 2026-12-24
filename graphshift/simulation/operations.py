"""Seeded controlled-shift operators that never mutate the input domain."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import torch
from torch_geometric.data import Data

from graphshift.data import DatasetBundle
from graphshift.data.validation import ensure_valid_graph
from graphshift.graph_ops import canonical_edges, normalize_edge_index
from graphshift.seeding import MAX_SEED
from graphshift.simulation.recipes import (
    EdgeShiftConfig,
    FeatureShiftConfig,
    LabelNoiseConfig,
    ShiftRecipe,
)

_FEATURE_NOISE_SALT = 102
_EDGE_DROP_SALT = 201
_EDGE_ADD_SALT = 202
_LABEL_NOISE_SALT = 301
_ENUMERATION_PAIR_LIMIT = 1_000_000


@dataclass(frozen=True, slots=True)
class ShiftSummary:
    """Exact structural and label changes produced by one recipe."""

    base_key: str
    base_nodes: int
    base_edges: int
    shifted_edges: int
    dropped_edges: int
    added_edges: int
    changed_labels: int
    feature_transformed: bool


@dataclass(frozen=True, slots=True)
class ShiftedTarget:
    """A shifted target domain plus the recipe and observed-change summary."""

    bundle: DatasetBundle
    recipe: ShiftRecipe
    summary: ShiftSummary


def _derived_seed(seed: int, salt: int) -> int:
    return (seed * 1_000_003 + salt * 97_409) % (MAX_SEED + 1)


def _rounded_count(total: int, fraction: float) -> int:
    return min(total, int(math.floor(total * fraction + 0.5)))


def _torch_generator(seed: int, salt: int) -> torch.Generator:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(_derived_seed(seed, salt))
    return generator


def _apply_feature_shift(
    features: torch.Tensor,
    config: FeatureShiftConfig,
    *,
    seed: int,
) -> torch.Tensor:
    shifted = features * config.scale + config.offset
    if config.noise_std > 0.0:
        generator = _torch_generator(seed, _FEATURE_NOISE_SALT)
        noise = torch.randn(features.shape, generator=generator, dtype=features.dtype)
        shifted = shifted + noise * config.noise_std
    return shifted.contiguous()


def _canonical_code(source: int, target: int, num_nodes: int, *, directed: bool) -> int:
    if not directed and source > target:
        source, target = target, source
    return source * num_nodes + target


def _sample_addition_codes(
    num_nodes: int,
    forbidden: set[int],
    count: int,
    *,
    directed: bool,
    seed: int,
) -> list[int]:
    """Sample canonical non-loop non-edges that were absent from the base graph."""

    if count == 0:
        return []
    total_pairs = num_nodes * (num_nodes - 1) // (1 if directed else 2)
    available = total_pairs - len(forbidden)
    if count > available:
        raise ValueError(
            f"Edge shift requests {count} added edges, but only {available} original "
            "non-edges are available."
        )

    rng = random.Random(_derived_seed(seed, _EDGE_ADD_SALT))
    if total_pairs <= _ENUMERATION_PAIR_LIMIT:
        candidates: list[int] = []
        for source in range(num_nodes):
            start = 0 if directed else source + 1
            for target in range(start, num_nodes):
                if source == target:
                    continue
                code = source * num_nodes + target
                if code not in forbidden:
                    candidates.append(code)
        return rng.sample(candidates, count)

    chosen: set[int] = set()
    max_attempts = max(10_000, count * 2_000)
    for _ in range(max_attempts):
        source = rng.randrange(num_nodes)
        target = rng.randrange(num_nodes)
        if source == target:
            continue
        if not directed and source > target:
            source, target = target, source
        code = source * num_nodes + target
        if code in forbidden or code in chosen:
            continue
        chosen.add(code)
        if len(chosen) == count:
            return list(chosen)
    raise ValueError(
        f"Could not sample {count} new edges after {max_attempts} attempts; "
        "the graph is too dense for the requested addition fraction."
    )


def _apply_edge_shift(
    edges: torch.Tensor,
    num_nodes: int,
    config: EdgeShiftConfig,
    *,
    directed: bool,
    seed: int,
) -> tuple[torch.Tensor, int, int]:
    edge_count = int(edges.shape[1])
    dropped_count = _rounded_count(edge_count, config.drop_fraction)
    added_count = _rounded_count(edge_count, config.add_fraction)

    keep_mask = torch.ones(edge_count, dtype=torch.bool)
    if dropped_count:
        drop_generator = _torch_generator(seed, _EDGE_DROP_SALT)
        drop_indices = torch.randperm(edge_count, generator=drop_generator)[:dropped_count]
        keep_mask[drop_indices] = False
    kept = edges[:, keep_mask]

    original_nonloop_codes = {
        _canonical_code(int(source), int(target), num_nodes, directed=directed)
        for source, target in edges.t().tolist()
        if source != target
    }
    additions = _sample_addition_codes(
        num_nodes,
        original_nonloop_codes,
        added_count,
        directed=directed,
        seed=seed,
    )
    if additions:
        added_sources = [code // num_nodes for code in additions]
        added_targets = [code % num_nodes for code in additions]
        added_edges = torch.tensor([added_sources, added_targets], dtype=torch.long)
        combined = torch.cat((kept, added_edges), dim=1)
    else:
        combined = kept
    canonical = torch.unique(combined, dim=1, sorted=True)
    return canonical, dropped_count, added_count


def _apply_label_noise(
    labels: torch.Tensor,
    config: LabelNoiseConfig,
    *,
    num_classes: int,
    seed: int,
) -> tuple[torch.Tensor, int]:
    shifted = labels.clone()
    changed_count = _rounded_count(int(labels.numel()), config.flip_fraction)
    if changed_count == 0:
        return shifted, 0
    if num_classes < 2:
        raise ValueError("label_noise requires at least two classes.")
    generator = _torch_generator(seed, _LABEL_NOISE_SALT)
    selected = torch.randperm(labels.numel(), generator=generator)[:changed_count]
    offsets = torch.randint(1, num_classes, (changed_count,), generator=generator)
    shifted[selected] = (shifted[selected] + offsets) % num_classes
    return shifted, changed_count


def apply_shift(bundle: DatasetBundle, recipe: ShiftRecipe) -> ShiftedTarget:
    """Apply a validated recipe to a fresh copy of the target domain.

    Operator order is feature transformation, edge edit, then label noise.
    Each random sub-step uses a local generator derived from ``recipe.seed``;
    no global RNG state is consumed and the input bundle is not mutated.
    The returned bundle keeps the target's original ``DatasetSpec`` and base
    provenance; :class:`ShiftedTarget` carries the recipe and exact changes.
    """

    spec = bundle.spec
    source_data = bundle.data
    num_nodes = int(source_data.x.shape[0])
    base_edges = canonical_edges(
        source_data.edge_index,
        num_nodes,
        directed=spec.directed,
        include_self_loops=spec.include_self_loops,
    )
    base_edge_count = int(base_edges.shape[1])

    features = source_data.x.detach().to(device="cpu", dtype=torch.float32).clone()
    feature_transformed = recipe.feature is not None and not recipe.feature.is_identity
    if recipe.feature is not None and feature_transformed:
        features = _apply_feature_shift(features, recipe.feature, seed=recipe.seed)

    dropped_edges = 0
    added_edges = 0
    canonical_edges_after = base_edges
    if recipe.edge is not None and not recipe.edge.is_identity:
        canonical_edges_after, dropped_edges, added_edges = _apply_edge_shift(
            base_edges,
            num_nodes,
            recipe.edge,
            directed=spec.directed,
            seed=recipe.seed,
        )
    edge_index = normalize_edge_index(
        canonical_edges_after,
        num_nodes,
        directed=spec.directed,
        include_self_loops=spec.include_self_loops,
    )

    labels = source_data.y.detach().to(device="cpu", dtype=torch.long).clone()
    changed_labels = 0
    if recipe.label_noise is not None and not recipe.label_noise.is_identity:
        labels, changed_labels = _apply_label_noise(
            labels,
            recipe.label_noise,
            num_classes=spec.num_classes,
            seed=recipe.seed,
        )

    shifted_data = Data(
        x=features.contiguous(),
        edge_index=edge_index.contiguous(),
        y=labels.contiguous(),
        train_mask=source_data.train_mask.detach().to(device="cpu", dtype=torch.bool).clone(),
        val_mask=source_data.val_mask.detach().to(device="cpu", dtype=torch.bool).clone(),
        test_mask=source_data.test_mask.detach().to(device="cpu", dtype=torch.bool).clone(),
    )
    ensure_valid_graph(
        shifted_data,
        expected_num_classes=spec.num_classes,
        require_masks=True,
    )
    if not bool(torch.isfinite(shifted_data.x).all()):
        raise ValueError("The controlled feature shift produced non-finite features.")

    shifted_bundle = DatasetBundle(
        spec=spec,
        data=shifted_data,
        provenance=bundle.provenance,
    )
    summary = ShiftSummary(
        base_key=spec.key,
        base_nodes=num_nodes,
        base_edges=base_edge_count,
        shifted_edges=int(canonical_edges_after.shape[1]),
        dropped_edges=dropped_edges,
        added_edges=added_edges,
        changed_labels=changed_labels,
        feature_transformed=feature_transformed,
    )
    return ShiftedTarget(bundle=shifted_bundle, recipe=recipe, summary=summary)
