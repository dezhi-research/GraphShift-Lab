"""Descriptive, traceable Stage 1 audit record (no model or performance metrics)."""

from __future__ import annotations

import json
import platform
from dataclasses import asdict
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import torch

from graphshift import __version__
from graphshift.analysis.statistics import (
    class_distribution,
    compute_statistics,
    degree_distribution,
)
from graphshift.config import LabConfig
from graphshift.data import (
    DatasetBundle,
    DatasetRepository,
    check_domain_compatibility,
    load_domain_pair,
)

SCOPE_NOTE = (
    "Descriptive Stage 1 audit only. No model training, hyperparameter selection, "
    "or performance metric is performed."
)


def _package_version(distribution: str) -> str:
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return "not-installed"


def runtime_versions() -> dict[str, str]:
    """Return runtime versions for reproducible audit records."""

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "graphshift_lab": __version__,
        "torch": torch.__version__,
        "torch_geometric": _package_version("torch-geometric"),
        "numpy": _package_version("numpy"),
        "pandas": _package_version("pandas"),
        "streamlit": _package_version("streamlit"),
        "plotly": _package_version("plotly"),
        "networkx": _package_version("networkx"),
    }


def _domain_record(bundle: DatasetBundle) -> dict[str, Any]:
    spec = bundle.spec
    statistics = compute_statistics(
        bundle.data,
        directed=spec.directed,
        include_self_loops=spec.include_self_loops,
        num_classes=spec.num_classes,
    )
    degrees = degree_distribution(
        bundle.data.edge_index,
        statistics.num_nodes,
        directed=spec.directed,
        include_self_loops=spec.include_self_loops,
    )
    classes = class_distribution(
        bundle.data.y,
        spec.num_classes,
        label_names=spec.label_names,
    )
    return {
        "spec": asdict(spec),
        "provenance": asdict(bundle.provenance),
        "integrity": "passed",
        "statistics": asdict(statistics),
        "degree_distribution": degrees.to_dict(orient="records"),
        "class_distribution": classes.to_dict(orient="records"),
    }


def build_audit_record(config: LabConfig) -> dict[str, Any]:
    """Load the selected domains and assemble a JSON-serializable audit record."""

    repository = DatasetRepository(raw_dir=config.raw_dir, cache_dir=config.cache_dir)
    pair = load_domain_pair(
        config.source,
        config.target,
        seed=config.seed,
        repository=repository,
    )
    compatibility = check_domain_compatibility(pair.source, pair.target)
    return {
        "schema_version": 1,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "scope": {
            "stage": 1,
            "mode": "descriptive_audit",
            "model_training": False,
            "performance_metrics": False,
            "note": SCOPE_NOTE,
        },
        "config": config.to_dict(),
        "runtime": runtime_versions(),
        "source": _domain_record(pair.source),
        "target": _domain_record(pair.target),
        "compatibility": {
            "compatible": compatibility.compatible,
            "checks": [asdict(check) for check in compatibility.checks],
        },
    }


def write_audit(record: dict[str, Any], output_path: str | Path) -> Path:
    """Write an audit record as deterministic, human-readable UTF-8 JSON."""

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(record, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return destination
