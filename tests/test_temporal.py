"""Stage 4 temporal contracts, causal features, splits, models, and record tests."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from graphshift.temporal import (
    PAIR_FEATURE_NAMES,
    SyntheticTemporalConfig,
    TemporalConfigError,
    TemporalGraph,
    TemporalPairLogisticModel,
    TemporalStudyConfig,
    build_stage4_record,
    build_temporal_examples,
    chronological_split,
    evaluate_link_predictions,
    extract_pair_features,
    feature_similarity_probability,
    generate_stage4_pair,
    generate_temporal_dataset,
    load_temporal_study_config,
    run_temporal_study,
    temporal_domain_compatibility,
    validate_temporal_graph,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def temporal_pair():
    source, source_seed, target, target_seed = generate_stage4_pair(42)
    return source, source_seed, target, target_seed


def _study_config(**overrides: object) -> TemporalStudyConfig:
    values: dict[str, object] = {
        "seed": 42,
        "train_end": 14,
        "val_end": 19,
        "warmup": 1,
        "negatives_per_positive": 1,
        "negative_seed": 7,
        "recency_decay": 3.0,
        "c_values": (0.01, 0.1, 1.0, 10.0),
        "max_iter": 2_000,
    }
    values.update(overrides)
    return TemporalStudyConfig(**values)  # type: ignore[arg-type]


def test_temporal_config_validation_dict_and_presets() -> None:
    config = SyntheticTemporalConfig()
    assert config.num_nodes == 48
    assert config.num_features == 8
    assert config.num_timesteps == 24
    payload = config.to_dict()
    assert SyntheticTemporalConfig(**payload) == config
    for bad in (
        {"num_nodes": 3},
        {"num_nodes": 301},
        {"num_nodes": 48.0},
        {"num_features": 0},
        {"num_timesteps": 4},
        {"edges_per_step": 0},
        {"edges_per_step": 2000},
        {"period": 0.0},
        {"activity_gain": -0.1},
        {"feature_noise": -0.1},
        {"phase": float("nan")},
        {"feature_shift": float("inf")},
        {"latent_seed": -1},
    ):
        with pytest.raises(ValueError):
            SyntheticTemporalConfig(**bad)


def test_synthetic_temporal_graph_is_deterministic_undirected_and_sorted() -> None:
    first = generate_temporal_dataset("temporal-source", seed=11)
    second = generate_temporal_dataset("temporal-source", seed=11)
    other = generate_temporal_dataset("temporal-source", seed=12)
    validate_temporal_graph(first)

    assert first.spec.key == "temporal-source"
    assert first.features.shape == (48, 8)
    assert first.features.dtype == torch.float32
    assert first.edge_index.shape == (2, 480)
    assert first.timestamps.shape == (480,)
    assert first.timestamps.tolist() == sorted(first.timestamps.tolist())
    assert torch.equal(first.features, second.features)
    assert torch.equal(first.edge_index, second.edge_index)
    assert torch.equal(first.timestamps, second.timestamps)
    assert not torch.equal(first.edge_index, other.edge_index)
    assert bool((first.edge_index[0] < first.edge_index[1]).all())
    assert not (first.timestamps < 0).any()
    assert int(first.timestamps.max()) == first.spec.num_timesteps - 1
    for timestep in range(first.spec.num_timesteps):
        assert first.edges_at(timestep).shape == (2, 20)
    assert first.edges_before(0).shape == (2, 0)
    assert first.edges_before(19).shape[1] == 19 * 20


def test_shared_latent_seed_generates_same_node_space_and_presets_are_compatible(
    temporal_pair,
) -> None:
    source, _, target, _ = temporal_pair
    report = temporal_domain_compatibility(source.spec, target.spec)
    assert report.compatible
    assert [check.key for check in report.checks] == [
        "task",
        "node_space",
        "feature_dimension",
        "feature_semantics",
        "time_horizon",
    ]
    assert source.spec.node_space_schema == target.spec.node_space_schema
    # Shared latent positions imply correlated feature geometry across domains.
    source_corr = torch.corrcoef(source.features)[0, 1]
    target_corr = torch.corrcoef(target.features)[0, 1]
    assert torch.isfinite(source_corr) and torch.isfinite(target_corr)
    assert not torch.equal(source.edge_index, target.edge_index) or not torch.equal(
        source.timestamps, target.timestamps
    )


def test_temporal_validation_rejects_bad_feature_edge_and_timestamp_contracts(
    temporal_pair,
) -> None:
    source, _, _, _ = temporal_pair
    bad_shape = TemporalGraph(
        source.spec, source.features[:, :3], source.edge_index, source.timestamps
    )
    with pytest.raises(ValueError, match="features"):
        validate_temporal_graph(bad_shape)
    nonfinite = source.features.clone()
    nonfinite[0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        validate_temporal_graph(
            TemporalGraph(source.spec, nonfinite, source.edge_index, source.timestamps)
        )
    reversed_edges = source.edge_index.flip(0)
    with pytest.raises(ValueError, match="canonical"):
        validate_temporal_graph(
            TemporalGraph(source.spec, source.features, reversed_edges, source.timestamps)
        )
    bad_times = source.timestamps.clone()
    bad_times[0] = 99
    with pytest.raises(ValueError, match="timestamps"):
        validate_temporal_graph(
            TemporalGraph(source.spec, source.features, source.edge_index, bad_times)
        )
    unsorted = source.timestamps.clone()
    unsorted[[0, 20]] = unsorted[[20, 0]]
    with pytest.raises(ValueError, match="sorted"):
        validate_temporal_graph(
            TemporalGraph(source.spec, source.features, source.edge_index, unsorted)
        )
    duplicate = TemporalGraph(
        source.spec,
        source.features,
        torch.cat((source.edge_index[:, :1], source.edge_index[:, :1]), dim=1),
        torch.cat((source.timestamps[:1], source.timestamps[:1])),
    )
    with pytest.raises(ValueError, match="duplicate"):
        validate_temporal_graph(duplicate)


def test_temporal_compatibility_rejects_other_node_spaces_or_horizons(temporal_pair) -> None:
    source, _, target, _ = temporal_pair
    other_nodes = replace(target.spec, node_space_schema="other-nodes")
    report = temporal_domain_compatibility(source.spec, other_nodes)
    assert not report.compatible
    assert [check.key for check in report.failed_checks] == ["node_space"]
    other_horizon = replace(target.spec, num_timesteps=source.spec.num_timesteps + 1)
    assert [
        c.key for c in temporal_domain_compatibility(source.spec, other_horizon).failed_checks
    ] == ["time_horizon"]
    other_task = replace(target.spec, task="node_classification")
    assert [
        c.key for c in temporal_domain_compatibility(source.spec, other_task).failed_checks
    ] == ["task"]


def test_chronological_split_is_strict_and_does_not_overlap() -> None:
    split = chronological_split(24, train_end=14, val_end=19, warmup=1)
    assert split.train_steps == tuple(range(1, 14))
    assert split.val_steps == tuple(range(14, 19))
    assert split.test_steps == tuple(range(19, 24))
    assert not (set(split.train_steps) & set(split.val_steps))
    assert not (set(split.train_steps) & set(split.test_steps))
    assert not (set(split.val_steps) & set(split.test_steps))
    assert split.step_role(0) == "warmup"
    assert split.step_role(1) == "train"
    assert split.step_role(14) == "val"
    assert split.step_role(23) == "test"
    with pytest.raises(ValueError, match="not part"):
        split.step_role(30)
    for kwargs in (
        {"train_end": 1, "val_end": 5},
        {"train_end": 5, "val_end": 5},
        {"train_end": 20, "val_end": 24},
        {"train_end": 14, "val_end": 19, "warmup": 14},
        {"train_end": 14.0, "val_end": 19},
    ):
        with pytest.raises(ValueError):
            chronological_split(24, **kwargs)  # type: ignore[arg-type]


def test_pair_features_are_finite_named_and_causal_to_future_edges(temporal_pair) -> None:
    source, _, _, _ = temporal_pair
    pairs = torch.tensor([[0, 1], [2, 10], [5, 30]])
    features = extract_pair_features(source, pairs, cutoff=10)
    assert features.shape == (3, len(PAIR_FEATURE_NAMES))
    assert features.dtype == np.float32
    assert np.isfinite(features).all()
    names = PAIR_FEATURE_NAMES
    assert names[0] == "feature_cosine"
    assert "common_neighbors" in names
    future_changed = TemporalGraph(
        source.spec,
        source.features,
        source.edge_index.clone(),
        source.timestamps.clone(),
    )
    future_mask = future_changed.timestamps >= 10
    # Only test causality for a valid alternative future edge set (canonical, sorted).
    future_edges = []
    for timestep in range(10, source.spec.num_timesteps):
        pairs_at_t = source.edges_at(timestep).transpose(0, 1).clone()
        pairs_at_t[:, 0] = 0
        pairs_at_t[:, 1] = torch.arange(1, pairs_at_t.shape[0] + 1)
        future_edges.append(pairs_at_t.transpose(0, 1))
    future_changed.edge_index[:, future_mask] = torch.cat(future_edges, dim=1)
    future_changed.timestamps[future_mask] = source.timestamps[future_mask]
    validate_temporal_graph(future_changed)
    changed_features = extract_pair_features(future_changed, pairs, cutoff=10)
    assert np.allclose(features, changed_features)
    with pytest.raises(ValueError, match="canonical"):
        extract_pair_features(source, torch.tensor([[3, 2]]), cutoff=5)


def test_negative_sampling_is_seeded_disjoint_from_history_and_balanced(temporal_pair) -> None:
    source, _, _, _ = temporal_pair
    steps = (1, 2, 3)
    first = build_temporal_examples(
        source, steps, seed=5, negatives_per_positive=2, recency_decay=3.0
    )
    second = build_temporal_examples(
        source, steps, seed=5, negatives_per_positive=2, recency_decay=3.0
    )
    other = build_temporal_examples(source, steps, seed=6, negatives_per_positive=2)
    assert torch.equal(first.pairs, second.pairs)
    assert torch.equal(first.labels, second.labels)
    assert not torch.equal(first.pairs, other.pairs)
    assert first.num_positives == len(steps) * 20
    assert first.num_negatives == len(steps) * 20 * 2
    assert first.features.shape == (first.pairs.shape[0], len(PAIR_FEATURE_NAMES))
    assert first.features.dtype == np.float32
    assert np.isfinite(first.features).all()
    assert first.time_steps == steps
    # Every negative is absent from all observed edges up to and including its time step.
    for timestep in steps:
        mask = torch.zeros(first.labels.shape[0], dtype=torch.bool)
        offset = steps.index(timestep) * 60
        mask[offset + 20 : offset + 60] = True
        negative_pairs = first.pairs[mask]
        observed = source.edge_index[:, source.timestamps <= timestep]
        observed_codes = set((observed[0] * 48 + observed[1]).tolist())
        assert all(int(u) * 48 + int(v) not in observed_codes for u, v in negative_pairs.tolist())
    assert first.labels[:20].tolist() == [1] * 20
    assert first.labels[20:60].tolist() == [0] * 40


def test_build_examples_rejects_bad_steps_ratio_and_empty_positive_time(temporal_pair) -> None:
    source, _, _, _ = temporal_pair
    with pytest.raises(ValueError, match="time_steps"):
        build_temporal_examples(source, (), seed=1)
    with pytest.raises(ValueError, match="outside"):
        build_temporal_examples(source, (24,), seed=1)
    with pytest.raises(ValueError, match="negatives_per_positive"):
        build_temporal_examples(source, (1,), seed=1, negatives_per_positive=0)


def test_link_prediction_metrics_and_bad_inputs() -> None:
    perfect = evaluate_link_predictions(
        np.array([1, 1, 0, 0]),
        np.array([0.9, 0.8, 0.1, 0.2]),
        split="target_test",
    )
    assert perfect.rows == perfect.positives + perfect.negatives == 4
    assert perfect.roc_auc == pytest.approx(1.0)
    assert perfect.average_precision == pytest.approx(1.0)
    assert perfect.accuracy == perfect.f1 == pytest.approx(1.0)
    partial = evaluate_link_predictions(
        np.array([1, 0, 1, 0]),
        np.array([0.6, 0.4, 0.3, 0.7]),
        split="target_val",
    )
    assert 0.0 <= partial.roc_auc <= 1.0
    for labels, probs in (
        ([1, 1], [0.5, 0.5]),
        ([1, 0], [0.5]),
        ([1, 0], [0.5, float("nan")]),
        ([1, 0], [0.5, 1.2]),
        ([], []),
    ):
        with pytest.raises(ValueError):
            evaluate_link_predictions(np.asarray(labels), np.asarray(probs), split="x")


def test_pair_logistic_selects_c_on_validation_and_predicts_probabilities() -> None:
    rng = np.random.default_rng(4)
    train_x = rng.normal(size=(80, 4))
    val_x = rng.normal(size=(40, 4))
    train_y = (train_x[:, 0] + 0.5 * train_x[:, 1] > 0).astype(int)
    val_y = (val_x[:, 0] + 0.5 * val_x[:, 1] > 0).astype(int)
    model = TemporalPairLogisticModel(c_values=(0.01, 0.1, 1.0), max_iter=1_000)
    with pytest.raises(RuntimeError, match="fitted"):
        model.predict_proba(train_x)
    selection = model.fit_select(train_x, train_y, val_x, val_y)
    assert selection["selected_hyperparameters"]["C"] == model.selected_c_
    assert selection["selection_metric"] == "roc_auc"
    assert selection["fit_rows"] == 80
    assert selection["validation_rows"] == 40
    assert selection["refit_rows"] == 120
    assert len(selection["candidates"]) == 3
    assert all("C" in c and "validation_roc_auc" in c for c in selection["candidates"])
    probs = model.predict_proba(val_x)
    assert probs.shape == (40,)
    assert np.isfinite(probs).all() and ((probs >= 0.0) & (probs <= 1.0)).all()
    assert feature_similarity_probability(np.array([[2.0], [-2.0]]))[0] > 0.8
    with pytest.raises(ValueError, match="features"):
        model.predict_proba(np.ones(3))


def test_pair_logistic_rejects_invalid_inputs_and_bad_configs() -> None:
    for kwargs in ({"c_values": ()}, {"c_values": (0.0,)}, {"c_values": (True,)}, {"max_iter": 0}):
        with pytest.raises(ValueError):
            TemporalPairLogisticModel(**kwargs)  # type: ignore[arg-type]
    x = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([0, 1, 1, 0])
    model = TemporalPairLogisticModel(c_values=(1.0,))
    with pytest.raises(ValueError, match="both binary classes"):
        model.fit_select(x, np.ones(4, dtype=int), x, y)
    with pytest.raises(ValueError, match="both binary classes"):
        model.fit_select(x, y, x, np.ones(4, dtype=int))
    with pytest.raises(ValueError, match="finite"):
        model.fit_select(np.full((4, 1), np.nan), y, x, y)


def test_stage4_config_load_validation_and_round_trip(tmp_path: Path) -> None:
    config = load_temporal_study_config("configs/stage4.json")
    assert config.seed == 42
    assert config.train_end == 14
    assert config.val_end == 19
    assert config.c_values == (0.01, 0.1, 1.0, 10.0)
    assert TemporalStudyConfig(**config.to_dict()) == config
    for bad in (
        {"seed": -1},
        {"train_end": 5, "val_end": 5},
        {"warmup": 14},
        {"negatives_per_positive": 0},
        {"recency_decay": 0.0},
        {"c_values": ()},
        {"max_iter": 0},
    ):
        with pytest.raises(ValueError):
            TemporalStudyConfig(**bad)  # type: ignore[arg-type]
    invalid = tmp_path / "invalid.json"
    invalid.write_text("{broken", encoding="utf-8")
    with pytest.raises(TemporalConfigError, match="valid JSON"):
        load_temporal_study_config(invalid)
    with pytest.raises(TemporalConfigError, match="Could not read"):
        load_temporal_study_config(tmp_path / "absent.json")
    for payload, message in (
        ({"unknown": 1}, "Unexpected Stage 4 config fields"),
        ({"c_values": "nope"}, "JSON array"),
        ({"train_end": 2, "val_end": 1}, "Invalid Stage 4 config value"),
    ):
        path = tmp_path / "bad.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(TemporalConfigError, match=message):
            load_temporal_study_config(path)


def test_temporal_study_is_causal_reproducible_and_has_expected_structure(
    temporal_pair,
) -> None:
    source, _, target, _ = temporal_pair
    config = _study_config()
    report = run_temporal_study(source, target, config)
    second = run_temporal_study(source, target, config)
    assert report.to_dict() == second.to_dict()
    assert report.protocol.version == "temporal_causal_link_prediction_v1"
    assert "timestamp < t" in report.protocol.history_rule
    assert report.split.train_steps == tuple(range(1, 14))
    assert [e.predictor for e in report.evaluations] == [
        "feature_similarity",
        "source_transfer_temporal_logistic",
        "target_supervised_reference",
    ]
    assert set(report.evaluations[0].metrics) == {"source_test", "target_val", "target_test"}
    assert set(report.evaluations[1].metrics) == {"source_test", "target_val", "target_test"}
    assert set(report.evaluations[2].metrics) == {"target_test"}
    for evaluation in report.evaluations:
        for metrics in evaluation.metrics.values():
            assert 0.0 <= metrics.roc_auc <= 1.0
            assert 0.0 <= metrics.average_precision <= 1.0
            assert 0.0 <= metrics.accuracy <= 1.0
            assert 0.0 <= metrics.f1 <= 1.0
            assert metrics.rows == metrics.positives + metrics.negatives
    gap = report.transfer_gap
    assert gap.gap == pytest.approx(gap.target_reference_score - gap.source_transfer_score)
    assert "not a significance test" in gap.note.lower()
    assert "not an adaptation method" in report.evaluations[2].selection["note"]
    assert len(report.pair_features) == 7


def test_target_test_edges_do_not_affect_fitting_or_selection(temporal_pair) -> None:
    source, _, target, _ = temporal_pair
    config = _study_config()
    original = run_temporal_study(source, target, config)
    val_end = config.val_end
    changed_edges = target.edge_index.clone()
    for timestep in range(val_end, target.spec.num_timesteps):
        pairs_at_t = target.edges_at(timestep).transpose(0, 1).clone()
        pairs_at_t[:, 0] = 0
        pairs_at_t[:, 1] = torch.arange(1, pairs_at_t.shape[0] + 1)
        changed_edges[:, target.timestamps == timestep] = pairs_at_t.transpose(0, 1)
    reduced = TemporalGraph(
        spec=target.spec,
        features=target.features.clone(),
        edge_index=changed_edges,
        timestamps=target.timestamps.clone(),
    )
    changed = run_temporal_study(source, reduced, config)

    for orig_eval, changed_eval in zip(
        original.evaluations[:2], changed.evaluations[:2], strict=True
    ):
        assert orig_eval.selection == changed_eval.selection
        assert orig_eval.metrics["source_test"] == changed_eval.metrics["source_test"]
        assert orig_eval.metrics["target_val"] == changed_eval.metrics["target_val"]
        # target_test metrics depend on the target test targets and features.
        assert orig_eval.metrics["target_test"] != changed_eval.metrics["target_test"]
    assert original.evaluations[2].selection == changed.evaluations[2].selection
    assert (
        original.evaluations[2].metrics["target_test"]
        != changed.evaluations[2].metrics["target_test"]
    )


def test_temporal_study_rejects_incompatible_or_invalid_graphs(temporal_pair) -> None:
    source, _, target, _ = temporal_pair
    with pytest.raises(ValueError, match="not compatible"):
        run_temporal_study(
            source,
            TemporalGraph(
                replace(target.spec, node_space_schema="different"),
                target.features,
                target.edge_index,
                target.timestamps,
            ),
            _study_config(),
        )
    with pytest.raises(ValueError, match="config"):
        run_temporal_study(source, target, {"seed": 1})  # type: ignore[arg-type]


def test_build_stage4_record_is_json_traceable_with_runtime_and_shift_free_scope() -> None:
    record = build_stage4_record(_study_config())
    assert record["schema_version"] == 4
    assert record["scope"]["stage"] == 4
    assert record["scope"]["mode"] == "cross_domain_dynamic_link_prediction"
    assert record["scope"]["model_training"] is True
    assert "not an adaptation method" in record["scope"]["note"]
    assert record["config"] == _study_config().to_dict()
    assert record["source"]["num_nodes"] == record["target"]["num_nodes"] == 48
    assert record["source"]["num_edges"] == record["target"]["num_edges"] == 480
    assert len(record["source"]["edges_per_timestep"]) == 24
    assert record["source"]["seed"] == 42
    assert record["target"]["seed"] == 43
    assert record["compatibility"]["compatible"] is True
    assert record["report"]["split"]["train_steps"] == tuple(range(1, 14))
    assert record["report"]["split"]["test_steps"] == tuple(range(19, 24))
    assert record["report"]["transfer_gap"]["metric"] == "roc_auc"
    assert record["runtime"]["graphshift_lab"]
    assert json.loads(json.dumps(record))["report"]["protocol"]["version"] == (
        "temporal_causal_link_prediction_v1"
    )
    assert math.isfinite(record["report"]["transfer_gap"]["gap"])
