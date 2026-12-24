"""Synthetic graph generation, seeded reproducibility, and small-graph boundaries."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from graphshift.data.synthetic import (
    SYNTHETIC_PRESETS,
    SyntheticGraphConfig,
    generate_synthetic_graph,
)
from graphshift.graph_ops import canonical_edges


def _base_config(**overrides: object) -> SyntheticGraphConfig:
    values: dict[str, object] = {
        "num_nodes": 30,
        "num_features": 5,
        "num_classes": 3,
        "mean_degree": 4.0,
        "homophily": 0.7,
        "feature_noise": 0.5,
    }
    values.update(overrides)
    return SyntheticGraphConfig(**values)  # type: ignore[arg-type]


def test_presets_share_a_schema_but_use_distinct_shift_style_parameters() -> None:
    source = SYNTHETIC_PRESETS["synthetic-source"]
    target = SYNTHETIC_PRESETS["synthetic-target"]

    assert source.num_features == target.num_features == 16
    assert source.num_classes == target.num_classes == 3
    assert source.homophily > target.homophily
    assert source.feature_noise < target.feature_noise
    assert source.feature_shift != target.feature_shift
    assert source.num_nodes != target.num_nodes
    assert source.latent_seed == target.latent_seed == 7
    assert not source.directed and not target.directed


def test_generate_synthetic_graph_has_expected_shapes_and_valid_masks() -> None:
    data = generate_synthetic_graph(_base_config(), seed=7)

    assert data.x.shape == (30, 5)
    assert data.x.dtype == torch.float32
    assert data.x.device.type == "cpu"
    assert data.edge_index.dtype == torch.long
    assert data.edge_index.shape[0] == 2
    assert data.y.shape == (30,)
    assert data.y.dtype == torch.long
    assert data.is_undirected()
    assert not data.has_self_loops()
    assert torch.bincount(data.y, minlength=3).tolist() == [10, 10, 10]
    assert data.edge_index.shape[1] == 2 * 60

    masks = (data.train_mask, data.val_mask, data.test_mask)
    assert all(mask.dtype == torch.bool and mask.shape == (30,) for mask in masks)
    masks_sum = data.train_mask.int() + data.val_mask.int() + data.test_mask.int()
    assert torch.equal(masks_sum, torch.ones(30, dtype=torch.int))
    assert int(data.train_mask.sum()) == 18
    assert int(data.val_mask.sum()) == 6
    assert int(data.test_mask.sum()) == 6


def test_undirected_edge_count_average_degree_and_homophily_are_seed_controlled() -> None:
    config = _base_config()
    data = generate_synthetic_graph(config, seed=11)
    edges = canonical_edges(data.edge_index, 30, directed=False, include_self_loops=False)

    assert edges.shape[1] == 60
    same_class = data.y[edges[0]] == data.y[edges[1]]
    assert int(same_class.sum()) == round(60 * config.homophily)
    average_degree = 2 * edges.shape[1] / config.num_nodes
    assert average_degree == pytest.approx(config.mean_degree)


def test_same_seed_is_reproducible_and_does_not_touch_global_rng() -> None:
    config = _base_config()
    torch.manual_seed(1234)
    state_before = torch.get_rng_state().clone()

    first = generate_synthetic_graph(config, seed=99)
    state_after = torch.get_rng_state().clone()
    second = generate_synthetic_graph(config, seed=99)

    assert torch.equal(state_before, state_after)
    assert torch.equal(first.x, second.x)
    assert torch.equal(first.edge_index, second.edge_index)
    assert torch.equal(first.y, second.y)
    for mask_name in ("train_mask", "val_mask", "test_mask"):
        assert torch.equal(getattr(first, mask_name), getattr(second, mask_name))


def test_different_seeds_change_the_generated_domain() -> None:
    config = _base_config()
    first = generate_synthetic_graph(config, seed=1)
    second = generate_synthetic_graph(config, seed=2)

    assert not torch.equal(first.x, second.x)
    assert not (
        first.edge_index.shape == second.edge_index.shape
        and torch.equal(first.edge_index, second.edge_index)
    )


def test_shared_latent_seed_aligns_class_centers_across_independent_samples() -> None:
    config = _base_config(
        num_nodes=15,
        num_features=4,
        mean_degree=1.0,
        homophily=0.5,
        feature_noise=0.0,
        feature_shift=0.0,
        latent_seed=77,
    )
    first = generate_synthetic_graph(config, seed=1)
    second = generate_synthetic_graph(config, seed=2)

    for class_index in range(config.num_classes):
        first_center = first.x[first.y == class_index].mean(dim=0)
        second_center = second.x[second.y == class_index].mean(dim=0)
        assert torch.allclose(first_center, second_center)
    assert not (
        first.edge_index.shape == second.edge_index.shape
        and torch.equal(first.edge_index, second.edge_index)
    )

    unshared = replace(config, latent_seed=None)
    unshared_first = generate_synthetic_graph(unshared, seed=1)
    unshared_second = generate_synthetic_graph(unshared, seed=2)
    assert not all(
        torch.allclose(
            unshared_first.x[unshared_first.y == class_index].mean(dim=0),
            unshared_second.x[unshared_second.y == class_index].mean(dim=0),
        )
        for class_index in range(config.num_classes)
    )


def test_directed_configuration_keeps_ordered_arcs_without_symmetrizing() -> None:
    config = _base_config(
        num_nodes=18,
        num_features=4,
        mean_degree=3.0,
        homophily=0.5,
        directed=True,
    )
    data = generate_synthetic_graph(config, seed=5)
    arcs = canonical_edges(data.edge_index, 18, directed=True, include_self_loops=False)

    assert arcs.shape[1] == 27
    assert data.edge_index.shape[1] == 27
    adjacent = {(int(source), int(target)) for source, target in arcs.t().tolist()}
    assert not all((target, source) in adjacent for source, target in adjacent)
    assert not data.has_self_loops()


@pytest.mark.parametrize(
    "override",
    [
        {"num_nodes": 2},
        {"num_nodes": 2000},
        {"num_features": 0},
        {"num_classes": 0},
        {"num_classes": 31},
        {"mean_degree": 0.0},
        {"mean_degree": float("nan")},
        {"homophily": -0.01},
        {"homophily": 1.01},
        {"feature_noise": -0.1},
        {"feature_shift": float("inf")},
        {"latent_seed": -1},
        {"latent_seed": 2_147_483_648},
        {"latent_seed": True},
    ],
)
def test_invalid_synthetic_configuration_is_rejected(override: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        _base_config(**override)


@pytest.mark.parametrize("seed", [-1, 2_147_483_648, True, 1.2])
def test_generate_rejects_invalid_seeds(seed: object) -> None:
    with pytest.raises(ValueError):
        generate_synthetic_graph(_base_config(), seed=seed)  # type: ignore[arg-type]


def test_three_node_edge_cases_with_and_without_same_class_pairs() -> None:
    single_class = _base_config(
        num_nodes=3, num_classes=1, num_features=1, mean_degree=1.0, homophily=1.0
    )
    three_classes = _base_config(
        num_nodes=3, num_classes=3, num_features=1, mean_degree=1.0, homophily=1.0
    )

    one = generate_synthetic_graph(single_class, seed=3)
    three = generate_synthetic_graph(three_classes, seed=3)

    for data in (one, three):
        assert data.num_nodes == 3
        assert (
            canonical_edges(data.edge_index, 3, directed=False, include_self_loops=False).shape[1]
            == 2
        )
        assert int(data.train_mask.sum()) == int(data.val_mask.sum()) == 1
        assert int(data.test_mask.sum()) == 1
    assert len(one.y.unique()) == 1
    assert len(three.y.unique()) == 3


def test_requested_edge_count_is_capped_by_the_complete_graph() -> None:
    config = _base_config(
        num_nodes=4,
        num_classes=2,
        mean_degree=10.0,
        homophily=0.5,
    )
    data = generate_synthetic_graph(config, seed=8)
    edges = canonical_edges(data.edge_index, 4, directed=False, include_self_loops=False)

    assert edges.shape[1] == 6
    assert not data.has_self_loops()
    assert data.edge_index.shape[1] == 12


def test_configuration_is_immutable() -> None:
    config = _base_config()
    with pytest.raises(AttributeError):
        config.num_nodes = 50  # type: ignore[misc]
    with pytest.raises(TypeError):
        replace(config, unknown_field=1)  # type: ignore[call-arg]
