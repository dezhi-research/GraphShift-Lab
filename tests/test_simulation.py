"""Controlled shift recipes, seeded operators, and their provenance contracts."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from graphshift.data import DatasetBundle, Provenance
from graphshift.data.catalog import get_spec
from graphshift.graph_ops import canonical_edges, normalize_edge_index
from graphshift.simulation import (
    EdgeShiftConfig,
    FeatureShiftConfig,
    LabelNoiseConfig,
    ShiftConfigError,
    ShiftRecipe,
    apply_shift,
    load_shift_recipe,
    shift_recipe_from_dict,
)
from tests.helpers import make_data


def _bundle(
    num_nodes: int = 8,
    *,
    edges: list[tuple[int, int]] | None = None,
    labels: list[int] | None = None,
    directed: bool = False,
    include_self_loops: bool = False,
) -> DatasetBundle:
    default_edges = [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5)]
    edge_list = (
        edges
        if edges is not None
        else [
            (source, target) for source, target in default_edges if max(source, target) < num_nodes
        ]
    )
    label_list = labels if labels is not None else [index % 3 for index in range(num_nodes)]
    data = make_data(
        num_nodes,
        16,
        edges=edge_list,
        labels=label_list,
        with_masks=True,
    )
    spec = replace(
        get_spec("synthetic-source"),
        directed=directed,
        include_self_loops=include_self_loops,
    )
    data.edge_index = normalize_edge_index(
        data.edge_index,
        num_nodes,
        directed=directed,
        include_self_loops=include_self_loops,
    )
    return DatasetBundle(
        spec=spec,
        data=data,
        provenance=Provenance("synthetic", 42, "unit-test"),
    )


def _edge_codes(edges: torch.Tensor, num_nodes: int, *, directed: bool) -> set[tuple[int, int]]:
    return {(int(source), int(target)) for source, target in edges.t().tolist() if source != target}


def test_feature_recipe_config_round_trip_and_validation() -> None:
    config = FeatureShiftConfig(offset=0.25, scale=0.9, noise_std=0.1)
    assert config.to_dict() == {"offset": 0.25, "scale": 0.9, "noise_std": 0.1}
    assert not config.is_identity
    assert FeatureShiftConfig().is_identity

    for kwargs in (
        {"offset": float("nan")},
        {"offset": True},
        {"scale": 0.0},
        {"scale": -1.0},
        {"noise_std": -0.01},
        {"noise_std": float("inf")},
    ):
        with pytest.raises(ValueError):
            FeatureShiftConfig(**kwargs)


@pytest.mark.parametrize(
    ("factory", "field", "value"),
    [
        (EdgeShiftConfig, "drop_fraction", -0.1),
        (EdgeShiftConfig, "add_fraction", 1.01),
        (EdgeShiftConfig, "drop_fraction", float("nan")),
        (LabelNoiseConfig, "flip_fraction", -0.1),
        (LabelNoiseConfig, "flip_fraction", 1.1),
        (LabelNoiseConfig, "flip_fraction", True),
    ],
)
def test_edge_and_label_config_validation(factory: type, field: str, value: object) -> None:
    with pytest.raises(ValueError):
        factory(**{field: value})


def test_identity_recipe_is_rejected_but_explicit_nonidentity_is_accepted() -> None:
    with pytest.raises(ValueError, match="non-identity"):
        ShiftRecipe(name="noop", seed=1)
    with pytest.raises(ValueError, match="non-identity"):
        ShiftRecipe(
            name="still noop",
            seed=1,
            feature=FeatureShiftConfig(),
            edge=EdgeShiftConfig(),
            label_noise=LabelNoiseConfig(),
        )
    recipe = ShiftRecipe(
        name="offset-only",
        seed=1,
        feature=FeatureShiftConfig(offset=0.1),
    )
    assert not recipe.is_identity


def test_recipe_rejects_bad_name_seed_and_component_types() -> None:
    with pytest.raises(ValueError, match="name"):
        ShiftRecipe(name="  ", seed=1, feature=FeatureShiftConfig(offset=0.1))
    with pytest.raises(ValueError, match="seed"):
        ShiftRecipe(name="bad-seed", seed=-1, feature=FeatureShiftConfig(offset=0.1))
    with pytest.raises(ValueError, match="FeatureShiftConfig"):
        ShiftRecipe(name="bad-type", seed=1, feature={"offset": 0.1})  # type: ignore[arg-type]


def test_recipe_to_dict_and_from_dict_round_trip() -> None:
    recipe = ShiftRecipe(
        name="composed",
        seed=9,
        feature=FeatureShiftConfig(offset=0.2, scale=0.8, noise_std=0.05),
        edge=EdgeShiftConfig(drop_fraction=0.1, add_fraction=0.05),
        label_noise=LabelNoiseConfig(flip_fraction=0.03),
    )
    payload = recipe.to_dict()
    assert shift_recipe_from_dict(payload) == recipe
    assert json.loads(json.dumps(payload)) == payload


def test_recipe_parser_rejects_unknown_fields_bad_shapes_and_identity() -> None:
    with pytest.raises(ShiftConfigError, match="Unexpected shift recipe fields"):
        shift_recipe_from_dict({"name": "x", "seed": 1, "unknown": 1})
    with pytest.raises(ShiftConfigError, match="Unexpected shift.feature fields"):
        shift_recipe_from_dict({"name": "x", "seed": 1, "feature": {"offset": 0.1, "bogus": 1}})
    with pytest.raises(ShiftConfigError, match="shift.edge"):
        shift_recipe_from_dict({"name": "x", "seed": 1, "edge": []})
    with pytest.raises(ShiftConfigError, match="no-op|non-identity"):
        shift_recipe_from_dict({"name": "x", "seed": 1, "feature": None})
    with pytest.raises(ShiftConfigError, match="shift.label_noise"):
        shift_recipe_from_dict({"name": "x", "seed": 1, "label_noise": {"flip_fraction": "many"}})


def test_load_shift_recipe_from_disk_and_errors(tmp_path: Path) -> None:
    recipe = load_shift_recipe("configs/stage2_shift.json")
    assert recipe.name == "demo-covariate-topology-label-noise"
    assert recipe.seed == 43
    assert recipe.feature == FeatureShiftConfig(offset=0.3, scale=0.9, noise_std=0.12)
    assert recipe.edge == EdgeShiftConfig(drop_fraction=0.15, add_fraction=0.1)
    assert recipe.label_noise == LabelNoiseConfig(flip_fraction=0.05)

    invalid = tmp_path / "invalid.json"
    invalid.write_text("{broken", encoding="utf-8")
    with pytest.raises(ShiftConfigError, match="valid JSON"):
        load_shift_recipe(invalid)
    with pytest.raises(ShiftConfigError, match="Could not read"):
        load_shift_recipe(tmp_path / "missing.json")


def test_feature_offset_and_scale_are_applied_without_mutation_or_count_changes() -> None:
    bundle = _bundle(6, edges=[(0, 1), (1, 2), (2, 0)], labels=[0, 1, 2, 0, 1, 2])
    original_x = bundle.data.x.clone()
    original_edges = bundle.data.edge_index.clone()
    original_labels = bundle.data.y.clone()
    recipe = ShiftRecipe(
        name="affine-features",
        seed=5,
        feature=FeatureShiftConfig(offset=0.25, scale=0.5, noise_std=0.0),
    )

    result = apply_shift(bundle, recipe)

    assert torch.allclose(result.bundle.data.x, original_x * 0.5 + 0.25)
    assert torch.equal(result.bundle.data.edge_index, original_edges)
    assert torch.equal(result.bundle.data.y, original_labels)
    assert torch.equal(bundle.data.x, original_x)
    assert torch.equal(bundle.data.edge_index, original_edges)
    assert torch.equal(bundle.data.y, original_labels)
    assert result.bundle.data.x is not bundle.data.x
    assert result.bundle.data.edge_index is not bundle.data.edge_index
    assert result.summary.base_edges == result.summary.shifted_edges == 3
    assert result.summary.dropped_edges == result.summary.added_edges == 0
    assert result.summary.changed_labels == 0
    assert result.summary.feature_transformed
    assert result.bundle.spec is bundle.spec
    assert result.bundle.provenance == bundle.provenance
    for mask_name in ("train_mask", "val_mask", "test_mask"):
        assert torch.equal(getattr(result.bundle.data, mask_name), getattr(bundle.data, mask_name))


def test_feature_noise_is_seeded_reproducible_and_does_not_touch_global_rng() -> None:
    bundle = _bundle(5)
    recipe = ShiftRecipe(
        name="gaussian-feature-noise",
        seed=11,
        feature=FeatureShiftConfig(noise_std=0.3),
    )
    torch.manual_seed(12345)
    state_before = torch.get_rng_state().clone()

    first = apply_shift(bundle, recipe)
    state_after = torch.get_rng_state().clone()
    second = apply_shift(bundle, recipe)
    other = apply_shift(bundle, replace(recipe, seed=12))

    assert torch.equal(state_before, state_after)
    assert torch.equal(first.bundle.data.x, second.bundle.data.x)
    assert not torch.equal(first.bundle.data.x, other.bundle.data.x)
    assert not torch.equal(first.bundle.data.x, bundle.data.x)
    assert torch.equal(first.bundle.data.edge_index, bundle.data.edge_index)
    assert torch.equal(first.bundle.data.y, bundle.data.y)


def test_edge_shift_has_exact_counts_and_adds_only_original_non_edges() -> None:
    edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0), (5, 6), (6, 7), (7, 5)]
    bundle = _bundle(10, edges=edges)
    original_canonical = canonical_edges(
        bundle.data.edge_index, 10, directed=False, include_self_loops=False
    )
    original_edges = _edge_codes(original_canonical, 10, directed=False)
    original_x = bundle.data.x.clone()
    original_y = bundle.data.y.clone()
    recipe = ShiftRecipe(
        name="edge-edit",
        seed=21,
        edge=EdgeShiftConfig(drop_fraction=0.25, add_fraction=0.25),
    )

    result = apply_shift(bundle, recipe)
    shifted_canonical = canonical_edges(
        result.bundle.data.edge_index, 10, directed=False, include_self_loops=False
    )
    shifted_edges = _edge_codes(shifted_canonical, 10, directed=False)

    assert result.summary.base_edges == 8
    assert result.summary.dropped_edges == 2
    assert result.summary.added_edges == 2
    assert result.summary.shifted_edges == shifted_canonical.shape[1] == 8
    assert len(shifted_edges) == 8
    assert len(original_edges - shifted_edges) == 2
    assert len(shifted_edges - original_edges) == 2
    assert not result.bundle.data.has_self_loops()
    assert result.bundle.data.is_undirected()
    assert torch.equal(result.bundle.data.x, original_x)
    assert torch.equal(result.bundle.data.y, original_y)
    assert bundle.data.edge_index.shape == (2, 16)
    assert torch.equal(bundle.data.x, original_x)
    assert torch.equal(bundle.data.y, original_y)
    assert not result.summary.feature_transformed


def test_edge_shift_is_reproducible_and_seed_sensitive() -> None:
    edges = [(index, index + 1) for index in range(9)]
    bundle = _bundle(12, edges=edges)
    recipe = ShiftRecipe(
        name="seeded-edge-edit",
        seed=5,
        edge=EdgeShiftConfig(drop_fraction=0.2, add_fraction=0.2),
    )

    first = apply_shift(bundle, recipe)
    second = apply_shift(bundle, recipe)
    other = apply_shift(bundle, replace(recipe, seed=6))

    assert torch.equal(first.bundle.data.edge_index, second.bundle.data.edge_index)
    assert not torch.equal(first.bundle.data.edge_index, other.bundle.data.edge_index)
    assert first.bundle.data.edge_index.shape == other.bundle.data.edge_index.shape


def test_directed_edge_shift_keeps_ordered_arcs_and_exact_counts() -> None:
    edges = [(0, 1), (1, 0), (1, 2), (3, 4), (4, 3), (4, 5)]
    bundle = _bundle(7, edges=edges, directed=True)
    recipe = ShiftRecipe(
        name="directed-edit",
        seed=31,
        edge=EdgeShiftConfig(drop_fraction=0.25, add_fraction=0.25),
    )

    result = apply_shift(bundle, recipe)
    shifted = canonical_edges(
        result.bundle.data.edge_index, 7, directed=True, include_self_loops=False
    )

    assert result.summary.base_edges == 6
    assert result.summary.dropped_edges == 2
    assert result.summary.added_edges == 2
    assert shifted.shape[1] == 6
    assert not result.bundle.data.has_self_loops()
    assert not torch.equal(result.bundle.data.edge_index, bundle.data.edge_index)


def test_edge_addition_with_no_available_non_edges_is_rejected() -> None:
    complete = [(source, target) for source in range(5) for target in range(source + 1, 5)]
    bundle = _bundle(5, edges=complete)
    recipe = ShiftRecipe(
        name="impossible-add",
        seed=1,
        edge=EdgeShiftConfig(add_fraction=0.2),
    )

    with pytest.raises(ValueError, match="non-edges"):
        apply_shift(bundle, recipe)


def test_label_noise_changes_exact_count_to_different_classes_and_is_reproducible() -> None:
    bundle = _bundle(9, labels=[index % 3 for index in range(9)])
    recipe = ShiftRecipe(
        name="label-noise",
        seed=17,
        label_noise=LabelNoiseConfig(flip_fraction=1 / 3),
    )
    original_labels = bundle.data.y.clone()

    first = apply_shift(bundle, recipe)
    second = apply_shift(bundle, recipe)
    other = apply_shift(bundle, replace(recipe, seed=18))

    changed = first.bundle.data.y != original_labels
    assert int(changed.sum()) == first.summary.changed_labels == 3
    assert torch.equal(first.bundle.data.y[changed], second.bundle.data.y[changed])
    assert torch.equal(first.bundle.data.y, second.bundle.data.y)
    assert not torch.equal(first.bundle.data.y, other.bundle.data.y)
    assert torch.equal(bundle.data.y, original_labels)
    assert all(
        int(new_label) != int(old_label)
        for new_label, old_label in zip(
            first.bundle.data.y[changed].tolist(),
            original_labels[changed].tolist(),
            strict=True,
        )
    )
    assert first.bundle.data.y.min() >= 0
    assert first.bundle.data.y.max() < bundle.spec.num_classes
    assert torch.equal(first.bundle.data.x, bundle.data.x)
    assert torch.equal(first.bundle.data.edge_index, bundle.data.edge_index)


def test_label_noise_requires_multiple_classes_when_it_would_change_a_label() -> None:
    bundle = _bundle(5, labels=[0, 0, 0, 0, 0])
    single_class_spec = replace(
        bundle.spec,
        num_classes=1,
        label_names=("Only class",),
    )
    single_class_bundle = replace(bundle, spec=single_class_spec)
    recipe = ShiftRecipe(
        name="impossible-labels",
        seed=1,
        label_noise=LabelNoiseConfig(flip_fraction=0.5),
    )

    with pytest.raises(ValueError, match="at least two classes|outside|label_names"):
        apply_shift(single_class_bundle, recipe)


def test_composed_recipe_summary_matches_individual_change_counts_and_is_deterministic() -> None:
    bundle = _bundle(12, edges=[(index, index + 1) for index in range(11)])
    recipe = ShiftRecipe(
        name="composed",
        seed=23,
        feature=FeatureShiftConfig(offset=0.1, scale=0.95, noise_std=0.05),
        edge=EdgeShiftConfig(drop_fraction=0.2, add_fraction=0.1),
        label_noise=LabelNoiseConfig(flip_fraction=0.25),
    )

    first = apply_shift(bundle, recipe)
    second = apply_shift(bundle, recipe)
    summary = first.summary

    assert summary.base_nodes == 12
    assert summary.base_edges == 11
    assert summary.dropped_edges == 2
    assert summary.added_edges == 1
    assert summary.shifted_edges == summary.base_edges - 2 + 1 == 10
    assert summary.changed_labels == 3
    assert summary.feature_transformed
    assert torch.equal(first.bundle.data.x, second.bundle.data.x)
    assert torch.equal(first.bundle.data.edge_index, second.bundle.data.edge_index)
    assert torch.equal(first.bundle.data.y, second.bundle.data.y)
    assert not torch.equal(first.bundle.data.x, bundle.data.x)
    assert not torch.equal(first.bundle.data.edge_index, bundle.data.edge_index)
    assert not torch.equal(first.bundle.data.y, bundle.data.y)
