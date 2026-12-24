"""Cross-domain temporal link-prediction study, metrics, and JSON record."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score

from graphshift.audit import runtime_versions
from graphshift.seeding import MAX_SEED, validate_seed
from graphshift.temporal.examples import (
    PAIR_FEATURE_NAMES,
    TemporalExamples,
    build_temporal_examples,
)
from graphshift.temporal.graphs import (
    TemporalGraph,
    temporal_domain_compatibility,
    validate_temporal_graph,
)
from graphshift.temporal.models import (
    TemporalPairLogisticModel,
    feature_similarity_probability,
)
from graphshift.temporal.splits import TemporalSplit, chronological_split
from graphshift.temporal.synthetic import (
    TEMPORAL_PRESETS,
    generate_temporal_dataset,
)

FEATURE_SIMILARITY = "feature_similarity"
SOURCE_TRANSFER = "source_transfer_temporal_logistic"
TARGET_REFERENCE = "target_supervised_reference"


class TemporalConfigError(ValueError):
    """Raised when a Stage 4 study config is malformed."""


@dataclass(frozen=True, slots=True)
class TemporalStudyConfig:
    """Split, sampling, and pair-feature-model settings for Stage 4."""

    seed: int = 42
    train_end: int = 14
    val_end: int = 19
    warmup: int = 1
    negatives_per_positive: int = 1
    negative_seed: int = 7
    recency_decay: float = 3.0
    c_values: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0)
    max_iter: int = 2_000

    def __post_init__(self) -> None:
        validate_seed(self.seed)
        validate_seed(self.negative_seed)
        for name in ("train_end", "val_end", "warmup", "negatives_per_positive", "max_iter"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an integer.")
        if self.negatives_per_positive < 1:
            raise ValueError("negatives_per_positive must be a positive integer.")
        if self.warmup < 0 or not self.warmup < self.train_end < self.val_end:
            raise ValueError("warmup < train_end < val_end is required.")
        if self.max_iter < 1:
            raise ValueError("max_iter must be positive.")
        if (
            isinstance(self.recency_decay, bool)
            or not isinstance(self.recency_decay, (int, float))
            or not math.isfinite(float(self.recency_decay))
            or float(self.recency_decay) <= 0.0
        ):
            raise ValueError("recency_decay must be a positive finite number.")
        object.__setattr__(self, "recency_decay", float(self.recency_decay))
        if not isinstance(self.c_values, (tuple, list)) or not self.c_values:
            raise ValueError("c_values must be a non-empty tuple or list.")
        for value in self.c_values:
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or float(value) <= 0.0
            ):
                raise ValueError("c_values must contain finite positive numbers.")
        object.__setattr__(self, "c_values", tuple(float(value) for value in self.c_values))

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable config snapshot."""

        return {
            "seed": self.seed,
            "train_end": self.train_end,
            "val_end": self.val_end,
            "warmup": self.warmup,
            "negatives_per_positive": self.negatives_per_positive,
            "negative_seed": self.negative_seed,
            "recency_decay": self.recency_decay,
            "c_values": list(self.c_values),
            "max_iter": self.max_iter,
        }


def load_temporal_study_config(path: str | Path) -> TemporalStudyConfig:
    """Load a Stage 4 JSON study config and reject unknown keys."""

    config_path = Path(path)
    try:
        text = config_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise TemporalConfigError(f"Could not read Stage 4 config: {config_path}.") from exc
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise TemporalConfigError(f"Stage 4 config is not valid JSON: {config_path}.") from exc
    if not isinstance(payload, dict):
        raise TemporalConfigError("Stage 4 config root must be a JSON object.")
    defaults = TemporalStudyConfig()
    allowed = {
        "seed",
        "train_end",
        "val_end",
        "warmup",
        "negatives_per_positive",
        "negative_seed",
        "recency_decay",
        "c_values",
        "max_iter",
    }
    unknown = sorted(str(key) for key in payload if key not in allowed)
    if unknown:
        raise TemporalConfigError("Unexpected Stage 4 config fields: " + ", ".join(unknown) + ".")
    c_values = payload.get("c_values", list(defaults.c_values))
    if not isinstance(c_values, list):
        raise TemporalConfigError("c_values must be a JSON array of positive numbers.")
    try:
        return TemporalStudyConfig(
            seed=payload.get("seed", defaults.seed),
            train_end=payload.get("train_end", defaults.train_end),
            val_end=payload.get("val_end", defaults.val_end),
            warmup=payload.get("warmup", defaults.warmup),
            negatives_per_positive=payload.get(
                "negatives_per_positive", defaults.negatives_per_positive
            ),
            negative_seed=payload.get("negative_seed", defaults.negative_seed),
            recency_decay=payload.get("recency_decay", defaults.recency_decay),
            c_values=tuple(c_values),
            max_iter=payload.get("max_iter", defaults.max_iter),
        )
    except (TypeError, ValueError) as exc:
        raise TemporalConfigError(f"Invalid Stage 4 config value: {exc}") from exc


@dataclass(frozen=True, slots=True)
class TemporalStudyProtocol:
    """Causal, leakage-resistant rules for cross-domain temporal link prediction."""

    version: str = "temporal_causal_link_prediction_v1"
    history_rule: str = "for prediction time t, only edges with timestamp < t are visible"
    split_rule: str = "strict chronological train < val < test; no across-time shuffling"
    negative_rule: str = (
        "negative pairs are non-edges relative to history plus edges at t, sampled without "
        "replacement with a per-time local seed"
    )
    source_transfer_rule: str = (
        "source model fits on source train, selects on source val, refits on source train+val"
    )
    target_reference_rule: str = (
        "target-supervised reference fits/selects on target train/val links; it is a reference "
        "bound, not an unsupervised adaptation method"
    )
    target_test_usage: str = "final metrics and descriptive transfer gap only"


@dataclass(frozen=True, slots=True)
class LinkPredictionMetrics:
    """Binary link-prediction metrics at a fixed 0.5 probability threshold."""

    split: str
    rows: int
    positives: int
    negatives: int
    roc_auc: float
    average_precision: float
    accuracy: float
    f1: float


@dataclass(frozen=True, slots=True)
class TemporalEvaluation:
    """Selection details and metrics for one predictor."""

    predictor: str
    selection: dict[str, Any]
    metrics: dict[str, LinkPredictionMetrics]


@dataclass(frozen=True, slots=True)
class TransferGap:
    """Descriptive target-test gap between transfer and supervised reference."""

    metric: str
    split: str
    source_transfer_score: float
    target_reference_score: float
    gap: float
    note: str


@dataclass(frozen=True, slots=True)
class TemporalStudyReport:
    """Typed Stage 4 cross-domain dynamic link-prediction study result."""

    protocol: TemporalStudyProtocol
    split: TemporalSplit
    config: TemporalStudyConfig
    pair_features: tuple[str, ...]
    evaluations: tuple[TemporalEvaluation, ...]
    transfer_gap: TransferGap

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable report."""

        return asdict(self)


def evaluate_link_predictions(
    labels: np.ndarray,
    probabilities: np.ndarray,
    *,
    split: str,
    threshold: float = 0.5,
) -> LinkPredictionMetrics:
    """Evaluate binary future-link predictions with ranking and threshold metrics."""

    true = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(probabilities, dtype=np.float64)
    if true.ndim != 1 or scores.ndim != 1 or true.shape != scores.shape or true.size == 0:
        raise ValueError("labels and probabilities must be non-empty 1-D arrays of equal length.")
    if set(np.unique(true).tolist()) != {0, 1}:
        raise ValueError("labels must contain both classes 0 and 1.")
    if not np.isfinite(scores).all() or (scores < 0.0).any() or (scores > 1.0).any():
        raise ValueError("probabilities must be finite values within [0, 1].")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be within [0, 1].")
    predicted = (scores >= threshold).astype(np.int64)
    return LinkPredictionMetrics(
        split=split,
        rows=int(true.size),
        positives=int(true.sum()),
        negatives=int(true.size - true.sum()),
        roc_auc=float(roc_auc_score(true, scores)),
        average_precision=float(average_precision_score(true, scores)),
        accuracy=float(accuracy_score(true, predicted)),
        f1=float(f1_score(true, predicted, zero_division=0)),
    )


def _evaluate_examples(
    examples: TemporalExamples,
    probabilities: np.ndarray,
    *,
    split: str,
) -> LinkPredictionMetrics:
    return evaluate_link_predictions(examples.labels.numpy(), probabilities, split=split)


def _feature_similarity_selection() -> dict[str, Any]:
    return {
        "selected_hyperparameters": {},
        "selection_metric": "none (zero-shot feature cosine similarity)",
        "fit_rows": 0,
        "validation_rows": 0,
    }


def run_temporal_study(
    source: TemporalGraph,
    target: TemporalGraph,
    config: TemporalStudyConfig,
) -> TemporalStudyReport:
    """Run chronological source-transfer and target-reference link prediction.

    Source transfer fits/selects on source train/val only. The supervised target
    reference fits/selects on target train/val as an explicitly named reference
    bound. Target-test examples are built and scored only after all fitting and
    model selection are complete; target-test labels are never used for fitting
    or selection.
    """

    if not isinstance(config, TemporalStudyConfig):
        raise ValueError("config must be a TemporalStudyConfig.")
    validate_temporal_graph(source)
    validate_temporal_graph(target)
    compatibility = temporal_domain_compatibility(source.spec, target.spec)
    if not compatibility.compatible:
        failed = ", ".join(check.label for check in compatibility.failed_checks)
        raise ValueError(f"Temporal domains are not compatible; failed checks: {failed}.")
    split = chronological_split(
        source.spec.num_timesteps,
        train_end=config.train_end,
        val_end=config.val_end,
        warmup=config.warmup,
    )
    example_kwargs = {
        "seed": config.negative_seed,
        "negatives_per_positive": config.negatives_per_positive,
        "recency_decay": config.recency_decay,
    }
    source_train = build_temporal_examples(source, split.train_steps, **example_kwargs)
    source_val = build_temporal_examples(source, split.val_steps, **example_kwargs)
    target_train = build_temporal_examples(target, split.train_steps, **example_kwargs)
    target_val = build_temporal_examples(target, split.val_steps, **example_kwargs)

    source_model = TemporalPairLogisticModel(
        c_values=config.c_values,
        max_iter=config.max_iter,
    )
    source_selection = source_model.fit_select(
        source_train.features,
        source_train.labels.numpy(),
        source_val.features,
        source_val.labels.numpy(),
    )
    target_model = TemporalPairLogisticModel(
        c_values=config.c_values,
        max_iter=config.max_iter,
    )
    target_selection = target_model.fit_select(
        target_train.features,
        target_train.labels.numpy(),
        target_val.features,
        target_val.labels.numpy(),
    )

    # Target-test labels enter only after both models have been selected and refitted.
    source_test = build_temporal_examples(source, split.test_steps, **example_kwargs)
    target_test = build_temporal_examples(target, split.test_steps, **example_kwargs)

    feature_metrics = {
        "source_test": _evaluate_examples(
            source_test,
            feature_similarity_probability(source_test.features),
            split="source_test",
        ),
        "target_val": _evaluate_examples(
            target_val,
            feature_similarity_probability(target_val.features),
            split="target_val",
        ),
        "target_test": _evaluate_examples(
            target_test,
            feature_similarity_probability(target_test.features),
            split="target_test",
        ),
    }
    source_metrics = {
        "source_test": _evaluate_examples(
            source_test,
            source_model.predict_proba(source_test.features),
            split="source_test",
        ),
        "target_val": _evaluate_examples(
            target_val,
            source_model.predict_proba(target_val.features),
            split="target_val",
        ),
        "target_test": _evaluate_examples(
            target_test,
            source_model.predict_proba(target_test.features),
            split="target_test",
        ),
    }
    target_reference_metrics = {
        "target_test": _evaluate_examples(
            target_test,
            target_model.predict_proba(target_test.features),
            split="target_test",
        ),
    }
    evaluations = (
        TemporalEvaluation(
            predictor=FEATURE_SIMILARITY,
            selection=_feature_similarity_selection(),
            metrics=feature_metrics,
        ),
        TemporalEvaluation(
            predictor=SOURCE_TRANSFER,
            selection=source_selection,
            metrics=source_metrics,
        ),
        TemporalEvaluation(
            predictor=TARGET_REFERENCE,
            selection={
                **target_selection,
                "note": "target-supervised reference; uses target train/val links, not an adaptation method",
            },
            metrics=target_reference_metrics,
        ),
    )
    transfer_score = source_metrics["target_test"].roc_auc
    reference_score = target_reference_metrics["target_test"].roc_auc
    return TemporalStudyReport(
        protocol=TemporalStudyProtocol(),
        split=split,
        config=config,
        pair_features=PAIR_FEATURE_NAMES,
        evaluations=evaluations,
        transfer_gap=TransferGap(
            metric="roc_auc",
            split="target_test",
            source_transfer_score=transfer_score,
            target_reference_score=reference_score,
            gap=float(reference_score - transfer_score),
            note=(
                "Descriptive target-test gap: target-supervised reference minus source-transfer "
                "ROC-AUC. Not a significance test or a general transferability claim."
            ),
        ),
    )


def _graph_summary(graph: TemporalGraph, *, seed: int) -> dict[str, Any]:
    counts = np.bincount(
        graph.timestamps.detach().numpy(), minlength=graph.spec.num_timesteps
    ).tolist()
    return {
        "spec": asdict(graph.spec),
        "seed": seed,
        "num_nodes": graph.spec.num_nodes,
        "num_features": graph.spec.num_features,
        "num_edges": int(graph.edge_index.shape[1]),
        "num_timesteps": graph.spec.num_timesteps,
        "edges_per_timestep": counts,
        "generator": TEMPORAL_PRESETS.get(graph.spec.key, None).to_dict()
        if graph.spec.key in TEMPORAL_PRESETS
        else None,
    }


def generate_stage4_pair(seed: int) -> tuple[TemporalGraph, int, TemporalGraph, int]:
    """Generate deterministic aligned source/target temporal domains for a seed."""

    validate_seed(seed)
    source_seed = seed
    target_seed = (seed + 1) % (MAX_SEED + 1)
    source = generate_temporal_dataset("temporal-source", seed=source_seed)
    target = generate_temporal_dataset("temporal-target", seed=target_seed)
    return source, source_seed, target, target_seed


def build_stage4_record(config: TemporalStudyConfig) -> dict[str, Any]:
    """Generate the synthetic temporal pair, run the study, and assemble a JSON record."""

    source, source_seed, target, target_seed = generate_stage4_pair(config.seed)
    report = run_temporal_study(source, target, config)
    compatibility = temporal_domain_compatibility(source.spec, target.spec)
    return {
        "schema_version": 4,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "scope": {
            "stage": 4,
            "mode": "cross_domain_dynamic_link_prediction",
            "model_training": True,
            "performance_metrics": True,
            "model_family": "feature similarity, temporal pair logistic transfer, target-supervised reference",
            "note": (
                "Descriptive cross-domain dynamic link-prediction analysis on synthetic "
                "shared-node temporal domains with strict chronological causal splits. "
                "The target-supervised reference is not an adaptation method."
            ),
        },
        "config": config.to_dict(),
        "runtime": runtime_versions(),
        "source": _graph_summary(source, seed=source_seed),
        "target": _graph_summary(target, seed=target_seed),
        "compatibility": {
            "compatible": compatibility.compatible,
            "checks": [asdict(check) for check in compatibility.checks],
        },
        "report": report.to_dict(),
    }
