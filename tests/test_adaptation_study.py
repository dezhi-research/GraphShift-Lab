"""Stage 3 multi-seed study, transfer diagnosis, leakage checks, config, and CLI."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from graphshift.config import LabConfig
from graphshift.data import DatasetRepository, load_domain_pair
from graphshift.evaluation import (
    AdaptationConfigError,
    EvaluationProtocolError,
    Stage3Config,
    build_stage3_record,
    classify_transfer,
    diagnose_transfer,
    load_stage3_config,
    parse_seed_list,
    run_adaptation_study,
)
from graphshift.models import CORAL_GCN, SOURCE_ONLY_GCN, GCNTrainingConfig
from graphshift.simulation import FeatureShiftConfig, ShiftRecipe

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def pair(tmp_path_factory: pytest.TempPathFactory):
    root = tmp_path_factory.mktemp("stage3-pair")
    repository = DatasetRepository(raw_dir=root / "raw", cache_dir=root / "cache")
    return load_domain_pair(
        "synthetic-source",
        "synthetic-target",
        seed=42,
        repository=repository,
    )


def _tiny_config(*, seeds: tuple[int, ...] = (1, 2), epochs: int = 4) -> Stage3Config:
    return Stage3Config(
        training=GCNTrainingConfig(
            hidden_channels=6,
            epochs=epochs,
            learning_rate=0.03,
            weight_decay=0.0001,
            dropout=0.2,
            coral_weight=0.3,
        ),
        seeds=seeds,
        transfer_margin=0.01,
        ece_bins=5,
    )


def _tiny_recipe() -> ShiftRecipe:
    return ShiftRecipe(
        name="tiny-feature-shift",
        seed=5,
        feature=FeatureShiftConfig(offset=0.1, scale=0.95, noise_std=0.02),
    )


def _temporary_stage1_config(tmp_path: Path) -> LabConfig:
    return replace(
        LabConfig(),
        seed=42,
        raw_dir=str(tmp_path / "raw"),
        cache_dir=str(tmp_path / "cache"),
    )


def test_classify_transfer_uses_fixed_symmetric_margin() -> None:
    assert classify_transfer(0.0100001, 0.01) == "positive_transfer"
    assert classify_transfer(0.01, 0.01) == "no_clear_change"
    assert classify_transfer(0.009, 0.01) == "no_clear_change"
    assert classify_transfer(-0.0100001, 0.01) == "negative_transfer"
    assert classify_transfer(-0.01, 0.01) == "no_clear_change"
    assert classify_transfer(0.0, 0.0) == "no_clear_change"
    with pytest.raises(ValueError):
        classify_transfer(float("nan"), 0.01)
    with pytest.raises(ValueError):
        classify_transfer(0.1, -0.1)


def test_diagnose_transfer_returns_paired_deltas_mean_std_and_label() -> None:
    diagnosis = diagnose_transfer(
        [0.60, 0.70, 0.65],
        [0.65, 0.72, 0.68],
        seeds=[1, 2, 3],
        margin=0.02,
    )
    deltas = [0.05, 0.02, 0.03]
    assert diagnosis.seed_deltas == pytest.approx(deltas)
    assert diagnosis.mean_delta == pytest.approx(sum(deltas) / 3)
    assert diagnosis.std_delta == pytest.approx(
        (sum((value - sum(deltas) / 3) ** 2 for value in deltas) / 2) ** 0.5
    )
    assert diagnosis.label == "positive_transfer"
    assert diagnosis.reference_algorithm == SOURCE_ONLY_GCN
    assert diagnosis.candidate_algorithm == CORAL_GCN
    assert diagnosis.split == "target_test"
    assert diagnosis.metric == "macro_f1"
    assert "not a significance test" in diagnosis.rule


def test_diagnose_transfer_rejects_bad_lengths_seeds_or_nonfinite_scores() -> None:
    with pytest.raises(ValueError, match="equal length"):
        diagnose_transfer([0.5], [0.5, 0.6], seeds=[1, 2], margin=0.01)
    with pytest.raises(ValueError, match="equal length"):
        diagnose_transfer([0.5], [0.5], seeds=[1, 2], margin=0.01)
    with pytest.raises(ValueError, match="unique"):
        diagnose_transfer([0.5, 0.5], [0.5, 0.6], seeds=[1, 1], margin=0.01)
    with pytest.raises(ValueError, match="finite"):
        diagnose_transfer([0.5], [float("nan")], seeds=[1], margin=0.01)


def test_stage3_config_defaults_validation_and_dict_round_trip() -> None:
    default = Stage3Config()
    assert default.seeds == (7, 17, 27)
    assert default.transfer_margin == 0.01
    assert default.ece_bins == 10
    payload = default.to_dict()
    assert payload["seeds"] == [7, 17, 27]
    assert (
        Stage3Config(
            training=GCNTrainingConfig(**payload["training"]),
            seeds=tuple(payload["seeds"]),
            transfer_margin=payload["transfer_margin"],
            ece_bins=payload["ece_bins"],
        )
        == default
    )

    for kwargs in (
        {"training": {"epochs": 3}},
        {"seeds": []},
        {"seeds": [1, 1]},
        {"seeds": list(range(9))},
        {"seeds": [-1]},
        {"seeds": [True]},
        {"transfer_margin": -0.1},
        {"transfer_margin": float("nan")},
        {"ece_bins": 0},
        {"ece_bins": True},
    ):
        with pytest.raises(ValueError):
            Stage3Config(**kwargs)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="seeds"):
        Stage3Config(seeds=[1, 2])  # type: ignore[arg-type]


def test_load_stage3_config_from_disk_and_error_cases(tmp_path: Path) -> None:
    config = load_stage3_config("configs/stage3.json")
    assert config.seeds == (7, 17, 27)
    assert config.training.hidden_channels == 32
    assert config.training.epochs == 120
    assert config.training.coral_weight == 0.5

    defaults = tmp_path / "defaults.json"
    defaults.write_text("{}", encoding="utf-8")
    assert load_stage3_config(defaults) == Stage3Config()

    invalid = tmp_path / "invalid.json"
    invalid.write_text("{not json", encoding="utf-8")
    with pytest.raises(AdaptationConfigError, match="valid JSON"):
        load_stage3_config(invalid)
    with pytest.raises(AdaptationConfigError, match="Could not read"):
        load_stage3_config(tmp_path / "missing.json")

    for payload, message in (
        ({"unknown": 1}, "Unexpected Stage 3 config fields"),
        ({"training": {"mystery": 1}}, "Unexpected training fields"),
        ({"training": []}, "training must be"),
        ({"seeds": "7,17"}, "JSON array"),
        ({"seeds": [1, 1]}, "Invalid Stage 3 config value"),
        ({"training": {"hidden_channels": 0}}, "Invalid Stage 3 config value"),
    ):
        path = tmp_path / "case.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(AdaptationConfigError, match=message):
            load_stage3_config(path)


def test_parse_seed_list_accepts_valid_and_rejects_bad_values() -> None:
    assert parse_seed_list("7, 17,27") == (7, 17, 27)
    assert parse_seed_list(" 5 ") == (5,)
    for value in ("", "  ", "a,1", "1,-2", "1,1", "1,2,3,4,5,6,7,8,9"):
        with pytest.raises(ValueError):
            parse_seed_list(value)


def test_unshifted_multiseed_study_returns_expected_structure_and_aggregates(pair) -> None:
    config = _tiny_config(seeds=(1, 2), epochs=4)
    report = run_adaptation_study(pair.source, pair.target, config)

    assert report.condition == "unshifted_target"
    assert report.shift_recipe is None
    assert report.shift_summary is None
    assert report.config == config
    assert report.protocol.version == "source_only_gcn_adaptation_v1"
    assert "no target labels" in report.protocol.unlabeled_data
    assert "no target-test-driven selection" in report.protocol.model_selection
    assert "never used" not in report.protocol.target_test_usage
    assert "post-hoc descriptive" in report.protocol.target_test_usage
    assert [(entry.algorithm, entry.seed) for entry in report.seed_evaluations] == [
        (SOURCE_ONLY_GCN, 1),
        (CORAL_GCN, 1),
        (SOURCE_ONLY_GCN, 2),
        (CORAL_GCN, 2),
    ]
    assert set(report.aggregates) == {SOURCE_ONLY_GCN, CORAL_GCN}

    for entry in report.seed_evaluations:
        assert set(entry.metrics) == {"source_test", "target_val", "target_test"}
        assert set(entry.calibration) == {"source_test", "target_val", "target_test"}
        assert math.isfinite(entry.final_train_loss)
        for metrics in entry.metrics.values():
            assert 0.0 <= metrics.accuracy <= 1.0
            assert 0.0 <= metrics.macro_f1 <= 1.0
        for calibration in entry.calibration.values():
            assert 0.0 <= calibration.ece <= 1.0
            assert 0.0 <= calibration.brier <= 2.0

    for algorithm in (SOURCE_ONLY_GCN, CORAL_GCN):
        runs = [entry for entry in report.seed_evaluations if entry.algorithm == algorithm]
        for split in ("source_test", "target_val", "target_test"):
            values = [entry.metrics[split].macro_f1 for entry in runs]
            assert report.aggregates[algorithm][split]["macro_f1"]["mean"] == pytest.approx(
                sum(values) / len(values)
            )
            std = report.aggregates[algorithm][split]["macro_f1"]["std"]
            expected_std = (
                sum((value - sum(values) / len(values)) ** 2 for value in values) / 1
            ) ** 0.5
            assert std == pytest.approx(expected_std)
            assert report.aggregates[algorithm][split]["ece"]["mean"] == pytest.approx(
                sum(entry.calibration[split].ece for entry in runs) / len(runs)
            )

    diagnosis = report.diagnosis
    assert diagnosis.mean_delta == pytest.approx(
        report.aggregates[CORAL_GCN]["target_test"]["macro_f1"]["mean"]
        - report.aggregates[SOURCE_ONLY_GCN]["target_test"]["macro_f1"]["mean"]
    )
    assert diagnosis.label == classify_transfer(diagnosis.mean_delta, config.transfer_margin)
    assert len(diagnosis.seed_deltas) == 2
    assert json.loads(json.dumps(report.to_dict()))["protocol"]["version"] == (
        "source_only_gcn_adaptation_v1"
    )


def test_shifted_study_records_recipe_and_exact_shift_summary(pair) -> None:
    recipe = _tiny_recipe()
    report = run_adaptation_study(
        pair.source,
        pair.target,
        _tiny_config(seeds=(1,), epochs=3),
        shift_recipe=recipe,
    )

    assert report.condition == "controlled_shift"
    assert report.shift_recipe == recipe
    assert report.shift_summary is not None
    assert report.shift_summary.base_key == "synthetic-target"
    assert report.shift_summary.base_edges == 360
    assert report.shift_summary.shifted_edges == 360
    assert report.shift_summary.dropped_edges == 0
    assert report.shift_summary.added_edges == 0
    assert report.shift_summary.changed_labels == 0
    assert report.shift_summary.feature_transformed is True


def test_target_test_labels_cannot_change_training_or_non_test_metrics(pair) -> None:
    source, target = pair.source, pair.target
    config = _tiny_config(seeds=(1,), epochs=3)
    baseline = run_adaptation_study(source, target, config)
    modified_data = target.data.clone()
    modified_data.y[modified_data.test_mask] = (
        modified_data.y[modified_data.test_mask] + 1
    ) % target.spec.num_classes
    modified = run_adaptation_study(source, replace(target, data=modified_data), config)

    for original, changed in zip(baseline.seed_evaluations, modified.seed_evaluations, strict=True):
        assert original.final_train_loss == changed.final_train_loss
        for split in ("source_test", "target_val"):
            assert original.metrics[split] == changed.metrics[split]
            assert original.calibration[split] == changed.calibration[split]
        assert set(original.metrics) == set(changed.metrics)
    for algorithm in (SOURCE_ONLY_GCN, CORAL_GCN):
        for split in ("source_test", "target_val"):
            assert baseline.aggregates[algorithm][split] == modified.aggregates[algorithm][split]


def test_same_seed_config_reproduces_identical_study(pair) -> None:
    config = _tiny_config(seeds=(1,), epochs=3)
    assert run_adaptation_study(pair.source, pair.target, config).to_dict() == (
        run_adaptation_study(pair.source, pair.target, config).to_dict()
    )


def test_incompatible_or_directed_pairs_are_rejected(pair) -> None:
    incompatible = replace(
        pair.target,
        spec=replace(pair.target.spec, label_schema="different-label-space"),
    )
    with pytest.raises(EvaluationProtocolError, match="Label semantics"):
        run_adaptation_study(pair.source, incompatible, _tiny_config(seeds=(1,), epochs=2))

    directed_source = replace(
        pair.source,
        spec=replace(pair.source.spec, directed=True),
    )
    with pytest.raises(ValueError, match="undirected"):
        run_adaptation_study(directed_source, pair.target, _tiny_config(seeds=(1,), epochs=2))

    loop_target = replace(
        pair.target,
        spec=replace(pair.target.spec, include_self_loops=True),
    )
    with pytest.raises(ValueError, match="self-loops"):
        run_adaptation_study(pair.source, loop_target, _tiny_config(seeds=(1,), epochs=2))


def test_build_stage3_record_contains_scope_config_shift_and_report(
    tmp_path: Path,
) -> None:
    config = _temporary_stage1_config(tmp_path)
    recipe = _tiny_recipe()
    record = build_stage3_record(
        config,
        _tiny_config(seeds=(1,), epochs=3),
        shift_recipe=recipe,
    )

    assert record["schema_version"] == 3
    assert record["scope"]["stage"] == 3
    assert record["scope"]["mode"] == "controlled_shift_adaptation_diagnostic"
    assert record["scope"]["model_training"] is True
    assert record["scope"]["performance_metrics"] is True
    assert "not significance tests" in record["scope"]["note"]
    assert record["config"] == config.to_dict()
    assert record["stage3_config"]["seeds"] == [1]
    assert record["condition"] == "controlled_shift"
    assert record["shift_recipe"] == recipe.to_dict()
    assert record["shift_summary"]["base_edges"] == 360
    assert record["report"]["protocol"]["version"] == "source_only_gcn_adaptation_v1"
    assert set(record["report"]["aggregates"]) == {SOURCE_ONLY_GCN, CORAL_GCN}
    assert record["compatibility"]["compatible"] is True
    assert record["runtime"]["graphshift_lab"]
    assert record["source"]["spec"]["key"] == "synthetic-source"
    assert record["base_target"]["spec"]["key"] == "synthetic-target"
    assert json.loads(json.dumps(record))["report"]["diagnosis"]["margin"] == 0.01


def test_stage3_cli_runs_tiny_unshifted_experiment_end_to_end(tmp_path: Path) -> None:
    stage1_file = tmp_path / "stage1.json"
    stage1_file.write_text(
        json.dumps(_temporary_stage1_config(tmp_path).to_dict()),
        encoding="utf-8",
    )
    stage3_file = tmp_path / "stage3.json"
    stage3_file.write_text(
        json.dumps(_tiny_config(seeds=(1,), epochs=3).to_dict()),
        encoding="utf-8",
    )
    output = tmp_path / "stage3.json.out"
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "experiments" / "run_stage3_adaptation.py"),
            "--config",
            str(stage1_file),
            "--stage3-config",
            str(stage3_file),
            "--unshifted",
            "--output",
            str(output),
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
        timeout=180,
    )
    record = json.loads(output.read_text(encoding="utf-8"))

    assert completed.returncode == 0
    assert record["schema_version"] == 3
    assert record["condition"] == "unshifted_target"
    assert record["shift_recipe"] is None
    assert record["report"]["aggregates"][SOURCE_ONLY_GCN]["target_test"]["macro_f1"]["mean"]
    assert "Stage 3 adaptation diagnostic saved" in completed.stdout
    assert "transfer diagnosis (macro_f1 on target_test):" in completed.stdout
    assert "not a significance test or evidence of general adaptation success" in completed.stdout
