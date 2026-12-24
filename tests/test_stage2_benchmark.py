"""Traceability and CLI behavior of the Stage 2 controlled-shift benchmark."""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

from graphshift.audit import write_audit
from graphshift.config import LabConfig
from graphshift.data import DatasetRepository, load_domain_pair
from graphshift.evaluation.benchmark import build_stage2_record
from graphshift.simulation import (
    FeatureShiftConfig,
    LabelNoiseConfig,
    ShiftRecipe,
    apply_shift,
)

ROOT = Path(__file__).resolve().parents[1]


def _temporary_config(tmp_path: Path) -> LabConfig:
    return replace(
        LabConfig(),
        seed=42,
        raw_dir=str(tmp_path / "raw"),
        cache_dir=str(tmp_path / "cache"),
    )


def _small_recipe() -> ShiftRecipe:
    return ShiftRecipe(
        name="test-feature-label-shift",
        seed=3,
        feature=FeatureShiftConfig(offset=0.1, scale=0.95, noise_std=0.02),
        label_noise=LabelNoiseConfig(flip_fraction=0.05),
    )


def test_stage2_record_has_scope_conditions_shift_provenance_and_real_metrics(
    tmp_path: Path,
) -> None:
    config = _temporary_config(tmp_path)
    recipe = _small_recipe()
    record = build_stage2_record(config, recipe, fit_seed=5)

    assert record["schema_version"] == 2
    assert record["timestamp_utc"].endswith("+00:00")
    assert record["scope"]["stage"] == 2
    assert record["scope"]["mode"] == "controlled_shift_baseline_benchmark"
    assert record["scope"]["model_training"] is True
    assert record["scope"]["performance_metrics"] is True
    assert record["scope"]["model_family"] == "non-neural source-only baselines"
    assert "not evidence of domain-adaptation effectiveness" in record["scope"]["note"]
    assert record["config"] == config.to_dict()
    assert record["shift_recipe"] == recipe.to_dict()
    assert record["condition_order"] == ["unshifted_target", "shifted_target"]
    assert set(record["conditions"]) == {"unshifted_target", "shifted_target"}
    assert record["runtime"]["python"].startswith("3.11")
    assert record["runtime"]["graphshift_lab"]
    assert record["source"]["spec"]["key"] == "synthetic-source"
    assert record["base_target"]["spec"]["key"] == "synthetic-target"
    assert record["compatibility"]["compatible"] is True

    summary = record["shift_summary"]
    assert summary["base_nodes"] == 180
    assert summary["base_edges"] == summary["shifted_edges"] == 360
    assert summary["dropped_edges"] == summary["added_edges"] == 0
    assert summary["changed_labels"] == 9
    assert summary["feature_transformed"] is True

    for condition, evaluation in record["conditions"].items():
        assert condition in ("unshifted_target", "shifted_target")
        assert evaluation["fit_seed"] == 5
        assert evaluation["protocol"]["version"] == "source_only_v1"
        assert evaluation["protocol"]["fit_split"] == "source_train"
        assert evaluation["protocol"]["model_selection_split"] == "source_val"
        assert "never used" in evaluation["protocol"]["target_test_usage"]
        assert [baseline["baseline"] for baseline in evaluation["baselines"]] == [
            "majority_class",
            "logistic_regression",
        ]
        for baseline in evaluation["baselines"]:
            assert set(baseline["metrics"]) == {"source_test", "target_val", "target_test"}
            assert baseline["selection"]["fit_rows"] == 86
            assert baseline["selection"]["validation_rows"] == 28
            assert baseline["selection"]["refit_rows"] == 114
            for metrics in baseline["metrics"].values():
                assert 0.0 <= metrics["accuracy"] <= 1.0
                assert 0.0 <= metrics["balanced_accuracy"] <= 1.0
                assert 0.0 <= metrics["macro_f1"] <= 1.0
                assert len(metrics["confusion_matrix"]) == 3

    round_tripped = json.loads(json.dumps(record))
    assert round_tripped["source"]["spec"]["label_names"] == [
        "Community A",
        "Community B",
        "Community C",
    ]
    assert round_tripped["shift_recipe"]["name"] == recipe.name
    assert round_tripped["conditions"]["shifted_target"]["protocol"]["version"] == (
        "source_only_v1"
    )


def test_stage2_record_can_skip_unshifted_and_uses_fit_seed_override(
    tmp_path: Path,
) -> None:
    record = build_stage2_record(
        _temporary_config(tmp_path),
        _small_recipe(),
        fit_seed=13,
        include_unshifted=False,
    )
    assert record["condition_order"] == ["shifted_target"]
    assert set(record["conditions"]) == {"shifted_target"}
    assert record["conditions"]["shifted_target"]["fit_seed"] == 13


def test_stage2_record_can_reuse_a_precomputed_shifted_target_and_checks_recipe_identity(
    tmp_path: Path,
) -> None:
    config = _temporary_config(tmp_path)
    recipe = _small_recipe()
    repository = DatasetRepository(raw_dir=config.raw_dir, cache_dir=config.cache_dir)
    pair = load_domain_pair(config.source, config.target, seed=config.seed, repository=repository)
    shifted = apply_shift(pair.target, recipe)

    record = build_stage2_record(_temporary_config(tmp_path), recipe, shifted_target=shifted)
    assert record["shift_summary"]["base_edges"] == 360

    other_recipe = replace(recipe, seed=recipe.seed + 1)
    try:
        build_stage2_record(config, other_recipe, shifted_target=shifted)
    except ValueError as exc:
        assert "different ShiftRecipe" in str(exc)
    else:
        raise AssertionError("A mismatched recipe must not be silently accepted.")


def test_stage2_json_record_is_written_utf8(tmp_path: Path) -> None:
    record = build_stage2_record(_temporary_config(tmp_path), _small_recipe())
    destination = write_audit(record, tmp_path / "nested" / "stage2.json")
    loaded = json.loads(destination.read_text(encoding="utf-8"))
    assert loaded["schema_version"] == 2
    assert destination.read_text(encoding="utf-8").endswith("\n")


def test_stage2_cli_runs_end_to_end_and_prints_only_measured_scores(tmp_path: Path) -> None:
    config_payload = _temporary_config(tmp_path).to_dict()
    config_file = tmp_path / "config.json"
    config_file.write_text(json.dumps(config_payload), encoding="utf-8")
    recipe_file = tmp_path / "shift.json"
    recipe_file.write_text(json.dumps(_small_recipe().to_dict()), encoding="utf-8")
    output = tmp_path / "benchmark.json"

    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "experiments" / "run_stage2_benchmark.py"),
            "--config",
            str(config_file),
            "--shift-config",
            str(recipe_file),
            "--fit-seed",
            "5",
            "--output",
            str(output),
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    )
    record = json.loads(output.read_text(encoding="utf-8"))

    assert completed.returncode == 0
    assert record["scope"]["stage"] == 2
    assert record["shift_recipe"]["name"] == "test-feature-label-shift"
    assert record["conditions"]["shifted_target"]["fit_seed"] == 5
    assert "Stage 2 controlled-shift benchmark saved" in completed.stdout
    assert "[unshifted_target]" in completed.stdout
    assert "[shifted_target]" in completed.stdout
    assert "logistic_regression: target_test accuracy=" in completed.stdout
    assert "not evidence of domain-adaptation effectiveness" in completed.stdout


def test_stage2_cli_reports_bad_config_cleanly(tmp_path: Path) -> None:
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "experiments" / "run_stage2_benchmark.py"),
            "--config",
            str(tmp_path / "missing.json"),
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode != 0
    assert "Stage 2 benchmark failed: Could not read configuration file" in completed.stderr
    assert "Traceback" not in completed.stderr
