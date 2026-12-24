"""Graph-aware GCN baseline, CORAL alignment, seeded fitting, and input contracts."""

from __future__ import annotations

import math

import pytest
import torch
from torch_geometric.data import Data

from graphshift.data.synthetic import SyntheticGraphConfig, generate_synthetic_graph
from graphshift.models import (
    CORAL_GCN,
    SOURCE_ONLY_GCN,
    GCNTrainingConfig,
    coral_loss,
    fit_gcn,
)


def _source_and_target() -> tuple[Data, torch.Tensor, torch.Tensor]:
    config = SyntheticGraphConfig(
        num_nodes=48,
        num_features=8,
        num_classes=3,
        mean_degree=4.0,
        homophily=0.75,
        feature_noise=0.55,
        latent_seed=11,
    )
    source = generate_synthetic_graph(config, seed=1)
    target = generate_synthetic_graph(config, seed=2)
    return source, target.x, target.edge_index


def _config(**overrides: object) -> GCNTrainingConfig:
    values: dict[str, object] = {
        "hidden_channels": 8,
        "epochs": 20,
        "learning_rate": 0.02,
        "weight_decay": 1e-4,
        "dropout": 0.2,
        "coral_weight": 0.5,
    }
    values.update(overrides)
    return GCNTrainingConfig(**values)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "overrides",
    [
        {"hidden_channels": 0},
        {"hidden_channels": True},
        {"epochs": 0},
        {"epochs": 1.5},
        {"learning_rate": 0.0},
        {"learning_rate": -0.01},
        {"weight_decay": -0.1},
        {"dropout": -0.1},
        {"dropout": 1.0},
        {"coral_weight": -0.1},
        {"coral_weight": float("nan")},
    ],
)
def test_gcn_training_config_validation(overrides: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        _config(**overrides)


def test_gcn_training_config_round_trip_dict() -> None:
    config = _config(hidden_channels=16, epochs=7, dropout=0.25)
    payload = config.to_dict()
    assert payload["hidden_channels"] == 16
    assert payload["epochs"] == 7
    assert payload["dropout"] == 0.25
    assert GCNTrainingConfig(**payload) == config


def test_coral_loss_is_zero_for_identical_embeddings_and_positive_for_shifted_ones() -> None:
    first = torch.tensor([[0.0, 1.0], [2.0, -1.0], [1.0, 3.0]])
    same = coral_loss(first, first.clone())
    shifted = coral_loss(first, first * 3.0 + 4.0)
    assert same.item() == pytest.approx(0.0)
    assert shifted.item() > 0.0


def test_coral_loss_rejects_bad_embedding_shapes() -> None:
    with pytest.raises(ValueError, match="2-D"):
        coral_loss(torch.ones(3), torch.ones(3, 2))
    with pytest.raises(ValueError, match="dimensions"):
        coral_loss(torch.ones(3, 2), torch.ones(3, 3))


@pytest.mark.parametrize("algorithm", [SOURCE_ONLY_GCN, CORAL_GCN])
def test_fit_gcn_returns_finite_full_logits_and_finite_loss(algorithm: str) -> None:
    source, target_x, target_edges = _source_and_target()
    result = fit_gcn(
        source,
        target_x,
        target_edges,
        algorithm=algorithm,
        num_classes=3,
        config=_config(epochs=20),
        seed=7,
    )

    assert result.algorithm == algorithm
    assert result.seed == 7
    assert result.source_logits.shape == (48, 3)
    assert result.target_logits.shape == (48, 3)
    assert result.source_logits.dtype == torch.float32
    assert result.target_logits.dtype == torch.float32
    assert bool(torch.isfinite(result.source_logits).all())
    assert bool(torch.isfinite(result.target_logits).all())
    assert math.isfinite(result.final_train_loss)
    assert result.final_train_loss >= 0.0
    assert result.source_logits.untyped_storage().data_ptr() != 0
    assert result.target_logits.requires_grad is False


def test_fit_gcn_is_deterministic_for_same_seed_and_isolated_from_global_rng() -> None:
    source, target_x, target_edges = _source_and_target()
    config = _config(epochs=8)
    torch.manual_seed(9876)
    before = torch.get_rng_state().clone()

    first = fit_gcn(
        source, target_x, target_edges, algorithm=CORAL_GCN, num_classes=3, config=config, seed=5
    )
    after = torch.get_rng_state().clone()
    second = fit_gcn(
        source, target_x, target_edges, algorithm=CORAL_GCN, num_classes=3, config=config, seed=5
    )
    other = fit_gcn(
        source, target_x, target_edges, algorithm=CORAL_GCN, num_classes=3, config=config, seed=6
    )

    assert torch.equal(before, after)
    assert torch.equal(first.source_logits, second.source_logits)
    assert torch.equal(first.target_logits, second.target_logits)
    assert not torch.equal(first.source_logits, other.source_logits)
    assert not torch.equal(first.target_logits, other.target_logits)


def test_source_only_training_does_not_depend_on_target_features_but_coral_does() -> None:
    source, target_x, target_edges = _source_and_target()
    config = _config(epochs=8)
    base = fit_gcn(
        source,
        target_x,
        target_edges,
        algorithm=SOURCE_ONLY_GCN,
        num_classes=3,
        config=config,
        seed=3,
    )
    changed_target = target_x * 20.0 + 3.0
    changed = fit_gcn(
        source,
        changed_target,
        target_edges,
        algorithm=SOURCE_ONLY_GCN,
        num_classes=3,
        config=config,
        seed=3,
    )
    assert torch.equal(base.source_logits, changed.source_logits)
    assert not torch.equal(base.target_logits, changed.target_logits)

    base_coral = fit_gcn(
        source,
        target_x,
        target_edges,
        algorithm=CORAL_GCN,
        num_classes=3,
        config=config,
        seed=3,
    )
    changed_coral = fit_gcn(
        source,
        changed_target,
        target_edges,
        algorithm=CORAL_GCN,
        num_classes=3,
        config=config,
        seed=3,
    )
    assert not torch.equal(base_coral.source_logits, changed_coral.source_logits)


def test_fit_gcn_learns_on_a_small_synthetic_source_and_beats_chance() -> None:
    source, target_x, target_edges = _source_and_target()
    result = fit_gcn(
        source,
        target_x,
        target_edges,
        algorithm=SOURCE_ONLY_GCN,
        num_classes=3,
        config=_config(epochs=80, dropout=0.1),
        seed=1,
    )
    train_predictions = result.source_logits[source.train_mask].argmax(dim=1)
    train_accuracy = float((train_predictions == source.y[source.train_mask]).float().mean())
    assert train_accuracy > 0.8


def test_fit_gcn_rejects_bad_algorithm_num_classes_target_edges_and_features() -> None:
    source, target_x, target_edges = _source_and_target()
    config = _config(epochs=2)
    with pytest.raises(ValueError, match="Unknown adaptation algorithm"):
        fit_gcn(source, target_x, target_edges, algorithm="unknown", num_classes=3, config=config)
    with pytest.raises(ValueError, match="num_classes"):
        fit_gcn(
            source, target_x, target_edges, algorithm=SOURCE_ONLY_GCN, num_classes=1, config=config
        )
    with pytest.raises(ValueError, match="target_edge_index"):
        fit_gcn(
            source,
            target_x,
            torch.tensor([[0, 1], [1, 99]]),
            algorithm=SOURCE_ONLY_GCN,
            num_classes=3,
            config=config,
        )
    with pytest.raises(ValueError, match="feature dimension"):
        fit_gcn(
            source,
            torch.ones(48, 3),
            target_edges,
            algorithm=SOURCE_ONLY_GCN,
            num_classes=3,
            config=config,
        )
    with pytest.raises(ValueError, match="finite"):
        bad = target_x.clone()
        bad[0, 0] = float("nan")
        fit_gcn(source, bad, target_edges, algorithm=SOURCE_ONLY_GCN, num_classes=3, config=config)
    with pytest.raises(ValueError, match="config"):
        fit_gcn(
            source,
            target_x,
            target_edges,
            algorithm=SOURCE_ONLY_GCN,
            num_classes=3,
            config={"epochs": 2},  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="seed"):
        fit_gcn(
            source,
            target_x,
            target_edges,
            algorithm=SOURCE_ONLY_GCN,
            num_classes=3,
            config=config,
            seed=-1,
        )


def test_fit_gcn_rejects_bad_source_masks_and_labels() -> None:
    source, target_x, target_edges = _source_and_target()
    config = _config(epochs=2)
    missing = source.clone()
    del missing.train_mask
    with pytest.raises(ValueError, match="train_mask"):
        fit_gcn(
            missing, target_x, target_edges, algorithm=SOURCE_ONLY_GCN, num_classes=3, config=config
        )
    empty = source.clone()
    empty.train_mask.fill_(False)
    with pytest.raises(ValueError, match="at least one node"):
        fit_gcn(
            empty, target_x, target_edges, algorithm=SOURCE_ONLY_GCN, num_classes=3, config=config
        )
    bad = source.clone()
    bad.y[bad.train_mask] = 4
    with pytest.raises(ValueError, match="outside"):
        fit_gcn(
            bad, target_x, target_edges, algorithm=SOURCE_ONLY_GCN, num_classes=3, config=config
        )
