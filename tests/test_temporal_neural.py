"""Stage 5 neural temporal GCN contracts, causality, studies, and record tests."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from graphshift.temporal import (
    Stage5Config,
    Stage5ConfigError,
    TemporalGCNConfig,
    TemporalGCNLinkModel,
    TemporalGCNRun,
    TemporalGraph,
    build_stage5_record,
    build_temporal_examples,
    chronological_split,
    fit_temporal_gcn,
    generate_stage4_pair,
    history_edge_index,
    load_stage5_config,
    predict_temporal_gcn,
    run_stage5_study,
)


@pytest.fixture(scope="module")
def temporal_pair():
    source, source_seed, target, target_seed = generate_stage4_pair(42)
    return source, source_seed, target, target_seed


def _small_config(**overrides: object) -> Stage5Config:
    values: dict[str, object] = {
        "seed": 42,
        "train_end": 14,
        "val_end": 19,
        "warmup": 1,
        "negatives_per_positive": 1,
        "negative_seed": 7,
        "recency_decay": 3.0,
        "seeds": (7,),
        "hidden_channels": 4,
        "epochs": 2,
        "learning_rate": 0.01,
        "weight_decay": 5e-4,
        "dropout": 0.1,
    }
    values.update(overrides)
    return Stage5Config(**values)  # type: ignore[arg-type]


def _small_gcn_config(**overrides: object) -> TemporalGCNConfig:
    values: dict[str, object] = {
        "hidden_channels": 4,
        "epochs": 2,
        "dropout": 0.1,
        "pair_feature_dim": 7,
    }
    values.update(overrides)
    return TemporalGCNConfig(**values)  # type: ignore[arg-type]


def test_stage5_config_defaults_validation_and_load(tmp_path: Path) -> None:
    config = load_stage5_config("configs/stage5.json")
    assert config.seed == 42
    assert config.seeds == (7, 17, 27)
    assert config.hidden_channels == 16
    assert config.epochs == 80
    assert config.neural_config().pair_feature_dim == 7
    assert Stage5Config(**config.to_dict()) == config
    assert config.to_dict()["seeds"] == [7, 17, 27]
    for bad in (
        {"seed": -1},
        {"seeds": ()},
        {"seeds": (7, 7)},
        {"seeds": (7.5,)},
        {"warmup": 14},
        {"train_end": 5, "val_end": 5},
        {"negatives_per_positive": 0},
        {"recency_decay": 0.0},
        {"hidden_channels": 0},
        {"epochs": 0},
        {"learning_rate": 0.0},
        {"weight_decay": -0.1},
        {"dropout": 1.0},
        {"dropout": -0.1},
    ):
        with pytest.raises(ValueError):
            Stage5Config(**bad)  # type: ignore[arg-type]
    for bad_gcn in (
        {"hidden_channels": 0},
        {"epochs": 0},
        {"pair_feature_dim": -1},
        {"pair_feature_dim": 65},
        {"dropout": 1.0},
        {"dropout": -0.1},
        {"learning_rate": 0.0},
        {"learning_rate": float("nan")},
        {"weight_decay": -1.0},
    ):
        with pytest.raises(ValueError):
            TemporalGCNConfig(**bad_gcn)  # type: ignore[arg-type]
    invalid = tmp_path / "bad.json"
    invalid.write_text("{broken", encoding="utf-8")
    with pytest.raises(Stage5ConfigError, match="valid JSON"):
        load_stage5_config(invalid)
    with pytest.raises(Stage5ConfigError, match="Could not read"):
        load_stage5_config(tmp_path / "missing.json")
    for payload, message in (
        ({"unknown": 1}, "Unexpected Stage 5 config fields"),
        ({"epochs": 0}, "Invalid Stage 5 config value"),
        ({"seeds": (7, 7)}, "Invalid Stage 5 config value"),
    ):
        path = tmp_path / "bad_value.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(Stage5ConfigError, match=message):
            load_stage5_config(path)


def test_history_edge_index_is_causal_bidirectional_and_loop_free(temporal_pair) -> None:
    source, _, _, _ = temporal_pair
    history = history_edge_index(source, 10)
    assert history.shape[0] == 2
    assert history.shape[1] % 2 == 0
    assert not bool((history[0] == history[1]).any())
    directed = {(int(u), int(v)) for u, v in history.T.tolist()}
    canonical = {(min(u, v), max(u, v)) for u, v in directed}
    assert len(canonical) == history.shape[1] // 2
    assert all((v, u) in directed for u, v in canonical)
    allowed = {(int(u), int(v)) for u, v in source.edge_index[:, source.timestamps < 10].T.tolist()}
    assert canonical == allowed
    assert history_edge_index(source, 0).shape == (2, 0)
    full_history = history_edge_index(source, source.spec.num_timesteps)
    full_set = {(min(int(u), int(v)), max(int(u), int(v))) for u, v in full_history.T.tolist()}
    full_observed = {
        (min(int(u), int(v)), max(int(u), int(v))) for u, v in source.edge_index.T.tolist()
    }
    assert full_set == full_observed
    assert full_history.shape[1] <= 2 * 480
    for bad in (-1, 25, 1.5, True):
        with pytest.raises(ValueError):
            history_edge_index(source, bad)  # type: ignore[arg-type]

    future_edges = history_edge_index(source, 23).clone()
    changed = TemporalGraph(
        source.spec,
        source.features,
        source.edge_index.clone(),
        source.timestamps.clone(),
    )
    changed.edge_index[:, changed.timestamps == 23] = future_edges[:, 0:20]
    # Compare only a valid causal history; all changed edges are at t=23.
    assert torch.equal(history_edge_index(source, 10), history_edge_index(changed, 10))


def test_temporal_gcn_model_shapes_and_missing_pair_features() -> None:
    model = TemporalGCNLinkModel(8, hidden_channels=4, dropout=0.0, pair_feature_dim=0)
    features = torch.randn(12, 8)
    edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
    pairs = torch.tensor([[0, 1], [2, 3]])
    logits = model(features, edge_index, pairs)
    assert logits.shape == (2,)
    fusion_model = TemporalGCNLinkModel(8, hidden_channels=4, dropout=0.0, pair_feature_dim=7)
    assert fusion_model(features, edge_index, pairs, torch.randn(2, 7)).shape == (2,)
    with pytest.raises(ValueError, match="pair_features"):
        fusion_model(features, edge_index, pairs)
    with pytest.raises(ValueError, match="pair_features"):
        fusion_model(features, edge_index, pairs, torch.randn(2, 6))
    for bad_features in (0, True):
        with pytest.raises(ValueError):
            TemporalGCNLinkModel(bad_features)
    for kwargs in (
        {"hidden_channels": 0},
        {"dropout": 1.0},
        {"pair_feature_dim": -1},
    ):
        with pytest.raises(ValueError):
            TemporalGCNLinkModel(8, **kwargs)


def test_temporal_gcn_fit_is_seeded_restores_rng_and_predicts_probs(temporal_pair) -> None:
    source, _, _, _ = temporal_pair
    split = chronological_split(24, train_end=14, val_end=19, warmup=1)
    train = build_temporal_examples(source, split.train_steps, seed=7)
    val = build_temporal_examples(source, split.val_steps, seed=7)
    config = _small_gcn_config()
    torch.manual_seed(1234)
    expected_next = torch.rand(3)
    torch.manual_seed(1234)
    first = fit_temporal_gcn(source, train, config, seed=5)
    assert torch.equal(torch.rand(3), expected_next)
    second = fit_temporal_gcn(source, train, config, seed=5)
    assert isinstance(first, TemporalGCNRun)
    assert first.final_train_loss == pytest.approx(second.final_train_loss)
    assert first.train_rows == train.pairs.shape[0] == 520
    assert first.train_snapshots == len(split.train_steps) == 13
    probs_one = predict_temporal_gcn(first, source, val)
    probs_two = predict_temporal_gcn(second, source, val)
    assert probs_one.shape == (val.pairs.shape[0],)
    assert np.isfinite(probs_one).all()
    assert ((probs_one >= 0.0) & (probs_one <= 1.0)).all()
    assert np.allclose(probs_one, probs_two)
    other = fit_temporal_gcn(source, train, config, seed=6)
    assert not np.allclose(probs_one, predict_temporal_gcn(other, source, val))
    assert first.pair_feature_mean is not None and first.pair_feature_std is not None
    assert first.pair_feature_mean.shape == (7,)
    assert first.pair_feature_std.shape == (7,)


def test_temporal_gcn_input_validation(temporal_pair) -> None:
    source, _, _, _ = temporal_pair
    split = chronological_split(24, train_end=14, val_end=19, warmup=1)
    train = build_temporal_examples(source, split.train_steps, seed=7)
    val = build_temporal_examples(source, split.val_steps, seed=7)
    with pytest.raises(ValueError, match="config"):
        fit_temporal_gcn(source, train, {"epochs": 1}, seed=1)  # type: ignore[arg-type]
    bad_labels = replace(train, labels=torch.ones_like(train.labels))
    with pytest.raises(ValueError, match="both binary classes"):
        fit_temporal_gcn(source, bad_labels, _small_gcn_config(), seed=1)
    bad_features = replace(train, features=np.full_like(train.features, np.nan))
    with pytest.raises(ValueError, match="finite"):
        fit_temporal_gcn(source, bad_features, _small_gcn_config(), seed=1)
    mismatched = replace(train, features=train.features[:, :3])
    with pytest.raises(ValueError, match="examples.features"):
        fit_temporal_gcn(source, mismatched, _small_gcn_config(), seed=1)
    run = fit_temporal_gcn(source, train, _small_gcn_config(), seed=1)
    with pytest.raises(ValueError, match="examples.features"):
        predict_temporal_gcn(run, source, replace(val, features=val.features[:, :3]))
    with pytest.raises(ValueError, match="run"):
        predict_temporal_gcn(object(), source, val)  # type: ignore[arg-type]


def test_stage5_study_is_reproducible_aggregates_seeds_and_has_gap(temporal_pair) -> None:
    source, _, target, _ = temporal_pair
    config = _small_config()
    report = run_stage5_study(source, target, config)
    again = run_stage5_study(source, target, config)
    assert report.to_dict() == again.to_dict()
    assert report.protocol.version == "temporal_causal_neural_link_prediction_v1"
    assert report.split.train_steps == tuple(range(1, 14))
    assert [evaluation.predictor for evaluation in report.neural_evaluations] == [
        "temporal_gcn_source_transfer",
        "temporal_gcn_target_supervised_reference",
    ]
    source_eval, target_eval = report.neural_evaluations
    assert set(source_eval.aggregates) == {"source_test", "target_val", "target_test"}
    assert set(target_eval.aggregates) == {"target_test"}
    assert source_eval.seeds[0].seed == 7
    assert source_eval.seeds[0].train_rows == 520
    assert source_eval.seeds[0].train_snapshots == 13
    assert source_eval.seeds[0].final_train_loss >= 0.0
    for aggregates in (*source_eval.aggregates.values(), *target_eval.aggregates.values()):
        for metric in ("roc_auc", "average_precision", "accuracy", "f1"):
            aggregate = aggregates[metric]
            assert aggregate.count == 1
            assert aggregate.std == 0.0
            assert 0.0 <= aggregate.mean <= 1.0
    gap = report.transfer_gap
    assert gap.metric == "roc_auc" and gap.split == "target_test"
    assert gap.seed_count == 1
    assert gap.mean_gap == pytest.approx(gap.target_reference_mean - gap.source_transfer_mean)
    assert gap.std_gap == 0.0
    assert "not a significance test" in gap.note.lower()
    assert "not an adaptation method" in report.protocol.target_reference_rule


def test_stage5_multi_seed_aggregates_use_sample_std(temporal_pair) -> None:
    source, _, target, _ = temporal_pair
    report = run_stage5_study(source, target, _small_config(seeds=(7, 17)))
    for evaluation in report.neural_evaluations:
        for split, aggregates in evaluation.aggregates.items():
            for metric in ("roc_auc", "average_precision", "accuracy", "f1"):
                aggregate = aggregates[metric]
                values = np.asarray(
                    [getattr(seed.metrics[split], metric) for seed in evaluation.seeds],
                    dtype=np.float64,
                )
                assert aggregate.count == 2
                assert aggregate.mean == pytest.approx(float(values.mean()))
                assert aggregate.std == pytest.approx(float(values.std(ddof=1)))
    assert report.transfer_gap.seed_count == 2


def test_stage5_target_test_edges_do_not_affect_neural_fitting_or_selection(
    temporal_pair,
) -> None:
    source, _, target, _ = temporal_pair
    config = _small_config()
    original = run_stage5_study(source, target, config)
    val_end = config.val_end
    changed_edges = target.edge_index.clone()
    for timestep in range(val_end, target.spec.num_timesteps):
        pairs_at_t = target.edges_at(timestep).transpose(0, 1).clone()
        pairs_at_t[:, 0] = 0
        pairs_at_t[:, 1] = torch.arange(1, pairs_at_t.shape[0] + 1)
        changed_edges[:, target.timestamps == timestep] = pairs_at_t.transpose(0, 1)
    changed_target = TemporalGraph(
        spec=target.spec,
        features=target.features.clone(),
        edge_index=changed_edges,
        timestamps=target.timestamps.clone(),
    )
    changed = run_stage5_study(source, changed_target, config)
    for orig_eval, changed_eval in zip(
        original.neural_evaluations, changed.neural_evaluations, strict=True
    ):
        assert orig_eval.seeds[0].final_train_loss == changed_eval.seeds[0].final_train_loss
        for split in orig_eval.seeds[0].metrics:
            if split != "target_test":
                assert orig_eval.seeds[0].metrics[split] == changed_eval.seeds[0].metrics[split]
        assert (
            orig_eval.seeds[0].metrics["target_test"]
            != changed_eval.seeds[0].metrics["target_test"]
        )


def test_stage5_rejects_incompatible_domains_and_builds_json_record(temporal_pair) -> None:
    source, _, target, _ = temporal_pair
    with pytest.raises(ValueError, match="not compatible"):
        run_stage5_study(
            source,
            TemporalGraph(
                replace(target.spec, node_space_schema="different"),
                target.features,
                target.edge_index,
                target.timestamps,
            ),
            _small_config(),
        )
    record = build_stage5_record(_small_config())
    assert record["schema_version"] == 5
    assert record["scope"]["stage"] == 5
    assert record["scope"]["mode"] == "cross_domain_neural_temporal_link_prediction"
    assert "not an adaptation method" in record["scope"]["note"]
    assert record["config"]["seeds"] == [7]
    assert record["source"]["num_edges"] == record["target"]["num_edges"] == 480
    assert record["source"]["seed"] == 42 and record["target"]["seed"] == 43
    assert record["compatibility"]["compatible"] is True
    assert len(record["report"]["neural_evaluations"]) == 2
    assert record["report"]["transfer_gap"]["seed_count"] == 1
    assert record["runtime"]["graphshift_lab"]
    assert json.loads(json.dumps(record))["report"]["protocol"]["version"] == (
        "temporal_causal_neural_link_prediction_v1"
    )
