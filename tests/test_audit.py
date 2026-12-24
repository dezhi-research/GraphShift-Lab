"""Traceability of the descriptive Stage 1 audit and its CLI entry point."""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

from graphshift import __version__
from graphshift.audit import build_audit_record, write_audit
from graphshift.config import LabConfig

ROOT = Path(__file__).resolve().parents[1]


def _temporary_config(tmp_path: Path) -> LabConfig:
    return replace(
        LabConfig(),
        seed=13,
        raw_dir=str(tmp_path / "raw"),
        cache_dir=str(tmp_path / "cache"),
    )


def test_audit_record_is_descriptive_traceable_and_has_no_performance_result(
    tmp_path: Path,
) -> None:
    config = _temporary_config(tmp_path)
    record = build_audit_record(config)

    assert record["schema_version"] == 1
    assert record["config"] == config.to_dict()
    assert record["scope"]["stage"] == 1
    assert record["scope"]["mode"] == "descriptive_audit"
    assert record["scope"]["model_training"] is False
    assert record["scope"]["performance_metrics"] is False
    assert "No model training" in record["scope"]["note"]
    assert record["runtime"]["python"].startswith("3.11")
    assert record["runtime"]["graphshift_lab"] == __version__
    assert record["runtime"]["torch"]
    assert record["timestamp_utc"].endswith("+00:00")
    assert record["compatibility"]["compatible"] is True
    assert len(record["compatibility"]["checks"]) == 5

    source = record["source"]
    target = record["target"]
    assert source["spec"]["key"] == "synthetic-source"
    assert target["spec"]["key"] == "synthetic-target"
    assert source["integrity"] == target["integrity"] == "passed"
    assert source["provenance"]["seed"] == target["provenance"]["seed"] == 13
    assert source["provenance"]["provider"] == "synthetic"
    assert source["statistics"]["num_nodes"] == 144
    assert target["statistics"]["num_nodes"] == 180
    assert source["statistics"]["num_features"] == 16
    assert sum(point["count"] for point in source["degree_distribution"]) == 144
    assert sum(point["share"] for point in source["class_distribution"]) == 1.0
    assert [point["label"] for point in source["class_distribution"]] == [
        "Community A",
        "Community B",
        "Community C",
    ]
    assert "accuracy" not in record["scope"]
    assert "f1" not in record["scope"]


def test_audit_json_is_written_as_utf8_and_loads_back(tmp_path: Path) -> None:
    record = build_audit_record(_temporary_config(tmp_path))
    output = write_audit(record, tmp_path / "nested" / "audit.json")
    loaded = json.loads(output.read_text(encoding="utf-8"))

    assert loaded["source"]["spec"]["display_name"] == "Synthetic Source"
    assert output.read_text(encoding="utf-8").endswith("\n")


def test_experiment_script_runs_end_to_end_with_overrides(tmp_path: Path) -> None:
    config_payload = replace(
        LabConfig(),
        raw_dir=str(tmp_path / "raw"),
        cache_dir=str(tmp_path / "cache"),
    ).to_dict()
    config_file = tmp_path / "stage1.json"
    config_file.write_text(json.dumps(config_payload), encoding="utf-8")
    output = tmp_path / "audit.json"

    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "experiments" / "run_stage1_audit.py"),
            "--config",
            str(config_file),
            "--seed",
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
    assert record["config"]["seed"] == 5
    assert record["source"]["provenance"]["seed"] == 5
    assert record["compatibility"]["compatible"] is True
    assert "Stage 1 descriptive audit saved" in completed.stdout
    assert "no model training" in completed.stdout.lower()
    assert "accuracy" not in completed.stdout.lower()
