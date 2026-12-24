"""Stage 5 neural temporal link-prediction study, aggregates, and JSON record."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from graphshift.audit import runtime_versions
from graphshift.seeding import validate_seed
from graphshift.temporal.examples import TemporalExamples, build_temporal_examples
from graphshift.temporal.graphs import (
    TemporalGraph,
    temporal_domain_compatibility,
    validate_temporal_graph,
)
from graphshift.temporal.neural import (
    TemporalGCNConfig,
    TemporalGCNRun,
    fit_temporal_gcn,
    predict_temporal_gcn,
)
from graphshift.temporal.splits import TemporalSplit, chronological_split
from graphshift.temporal.study import (
    LinkPredictionMetrics,
    evaluate_link_predictions,
    generate_stage4_pair,
)
from graphshift.temporal.synthetic import TEMPORAL_PRESETS

NEURAL_SOURCE_TRANSFER = "temporal_gcn_source_transfer"
NEURAL_TARGET_REFERENCE = "temporal_gcn_target_supervised_reference"
LINK_METRIC_NAMES: tuple[str, ...] = ("roc_auc", "average_precision", "accuracy", "f1")


class Stage5ConfigError(ValueError):
    """Raised when a Stage 5 config is malformed."""


@dataclass(frozen=True, slots=True)
class Stage5Config:
    """Generator, split, sampling, seeds, and neural training budget for Stage 5."""

    seed: int = 42
    train_end: int = 14
    val_end: int = 19
    warmup: int = 1
    negatives_per_positive: int = 1
    negative_seed: int = 7
    recency_decay: float = 3.0
    seeds: tuple[int, ...] = (7, 17, 27)
    hidden_channels: int = 16
    epochs: int = 80
    learning_rate: float = 0.01
    weight_decay: float = 5e-4
    dropout: float = 0.2

    def __post_init__(self) -> None:
        validate_seed(self.seed)
        validate_seed(self.negative_seed)
        for name in ("train_end", "val_end", "warmup", "negatives_per_positive"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an integer.")
        if self.negatives_per_positive < 1:
            raise ValueError("negatives_per_positive must be a positive integer.")
        if self.warmup < 0 or not self.warmup < self.train_end < self.val_end:
            raise ValueError("warmup < train_end < val_end is required.")
        if (
            isinstance(self.recency_decay, bool)
            or not isinstance(self.recency_decay, (int, float))
            or not math.isfinite(float(self.recency_decay))
            or float(self.recency_decay) <= 0.0
        ):
            raise ValueError("recency_decay must be a positive finite number.")
        object.__setattr__(self, "recency_decay", float(self.recency_decay))
        if not isinstance(self.seeds, (tuple, list)) or not self.seeds:
            raise ValueError("seeds must be a non-empty tuple or list.")
        if len(self.seeds) > 16:
            raise ValueError("seeds must contain at most 16 values.")
        normalized_seeds = tuple(validate_seed(seed) for seed in self.seeds)
        if len(set(normalized_seeds)) != len(normalized_seeds):
            raise ValueError("seeds must be unique.")
        object.__setattr__(self, "seeds", normalized_seeds)
        TemporalGCNConfig(
            hidden_channels=self.hidden_channels,
            epochs=self.epochs,
            learning_rate=self.learning_rate,
            weight_decay=self.weight_decay,
            dropout=self.dropout,
        )

    def neural_config(self) -> TemporalGCNConfig:
        """Return the validated neural training budget."""

        return TemporalGCNConfig(
            hidden_channels=self.hidden_channels,
            epochs=self.epochs,
            learning_rate=self.learning_rate,
            weight_decay=self.weight_decay,
            dropout=self.dropout,
        )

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
            "seeds": list(self.seeds),
            "hidden_channels": self.hidden_channels,
            "epochs": self.epochs,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "dropout": self.dropout,
        }


_STAGE5_FIELDS = set(Stage5Config.__dataclass_fields__)


def load_stage5_config(path: str | Path) -> Stage5Config:
    """Load a Stage 5 JSON config and reject unknown fields."""

    config_path = Path(path)
    try:
        text = config_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise Stage5ConfigError(f"Could not read Stage 5 config: {config_path}.") from exc
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise Stage5ConfigError(f"Stage 5 config is not valid JSON: {config_path}.") from exc
    if not isinstance(payload, dict):
        raise Stage5ConfigError("Stage 5 config root must be a JSON object.")
    unknown = sorted(str(key) for key in payload if key not in _STAGE5_FIELDS)
    if unknown:
        raise Stage5ConfigError("Unexpected Stage 5 config fields: " + ", ".join(unknown) + ".")
    try:
        return Stage5Config(**payload)
    except (TypeError, ValueError) as exc:
        raise Stage5ConfigError(f"Invalid Stage 5 config value: {exc}") from exc


@dataclass(frozen=True, slots=True)
class Stage5Protocol:
    """Leakage-resistant protocol for the neural snapshot temporal study."""

    version: str = "temporal_causal_neural_link_prediction_v1"
    history_rule: str = "for prediction time t, only edges with timestamp < t are visible"
    snapshot_rule: str = (
        "each prediction time builds its own undirected history adjacency; node features are static "
        "and shared across snapshots"
    )
    split_rule: str = "strict chronological train < val < test; no across-time shuffling"
    training_rule: str = (
        "source-transfer Temporal GCN fits on source train examples only; "
        "target-supervised reference fits on target train examples only"
    )
    selection_rule: str = (
        "fixed epoch budget; the final epoch is used for every seed; no validation-based early "
        "stopping, checkpoint selection, or hyperparameter search"
    )
    target_test_usage: str = "final metrics and descriptive gap only"
    target_reference_rule: str = "target-supervised reference is trained on target train links and is not an adaptation method"


@dataclass(frozen=True, slots=True)
class MetricAggregate:
    """Mean and sample standard deviation over neural seeds."""

    mean: float
    std: float
    count: int


@dataclass(frozen=True, slots=True)
class NeuralSeedEvaluation:
    """One seed's fixed-budget neural run and its split metrics."""

    seed: int
    final_train_loss: float
    train_rows: int
    train_snapshots: int
    metrics: dict[str, LinkPredictionMetrics]


@dataclass(frozen=True, slots=True)
class NeuralEvaluation:
    """Predictor name, per-seed records, and mean/std aggregates."""

    predictor: str
    seeds: tuple[NeuralSeedEvaluation, ...]
    aggregates: dict[str, dict[str, MetricAggregate]]


@dataclass(frozen=True, slots=True)
class NeuralTransferGap:
    """Paired seed-level target-test ROC-AUC gap for the neural study."""

    metric: str
    split: str
    source_transfer_mean: float
    target_reference_mean: float
    mean_gap: float
    std_gap: float
    seed_count: int
    note: str


@dataclass(frozen=True, slots=True)
class Stage5StudyReport:
    """Typed Stage 5 report."""

    protocol: Stage5Protocol
    split: TemporalSplit
    config: Stage5Config
    neural_evaluations: tuple[NeuralEvaluation, ...]
    transfer_gap: NeuralTransferGap

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable report."""

        return asdict(self)


def _aggregate_neural(
    seed_results: tuple[NeuralSeedEvaluation, ...],
    *,
    splits: tuple[str, ...],
) -> dict[str, dict[str, MetricAggregate]]:
    aggregates: dict[str, dict[str, MetricAggregate]] = {}
    for split in splits:
        metric_aggregates: dict[str, MetricAggregate] = {}
        for metric_name in LINK_METRIC_NAMES:
            values = np.asarray(
                [getattr(seed_result.metrics[split], metric_name) for seed_result in seed_results],
                dtype=np.float64,
            )
            metric_aggregates[metric_name] = MetricAggregate(
                mean=float(values.mean()),
                std=float(values.std(ddof=1)) if values.size > 1 else 0.0,
                count=int(values.size),
            )
        aggregates[split] = metric_aggregates
    return aggregates


def _evaluate_examples(
    examples: TemporalExamples,
    probabilities: np.ndarray,
    *,
    split: str,
) -> LinkPredictionMetrics:
    return evaluate_link_predictions(
        examples.labels.detach().to(device="cpu").numpy(),
        probabilities,
        split=split,
    )


def run_stage5_study(
    source: TemporalGraph,
    target: TemporalGraph,
    config: Stage5Config,
) -> Stage5StudyReport:
    """Train/select neural snapshot GCN models with strict causal target-test isolation."""

    if not isinstance(config, Stage5Config):
        raise ValueError("config must be a Stage5Config.")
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
    target_train = build_temporal_examples(target, split.train_steps, **example_kwargs)
    target_val = build_temporal_examples(target, split.val_steps, **example_kwargs)

    neural_config = config.neural_config()
    source_runs: list[TemporalGCNRun] = []
    target_runs: list[TemporalGCNRun] = []
    for seed in config.seeds:
        source_runs.append(fit_temporal_gcn(source, source_train, neural_config, seed=seed))
        target_runs.append(fit_temporal_gcn(target, target_train, neural_config, seed=seed))

    # Build the test examples only after every neural model has been fitted.
    source_test = build_temporal_examples(source, split.test_steps, **example_kwargs)
    target_test = build_temporal_examples(target, split.test_steps, **example_kwargs)

    source_seed_results: list[NeuralSeedEvaluation] = []
    target_seed_results: list[NeuralSeedEvaluation] = []
    for source_run, target_run, seed in zip(source_runs, target_runs, config.seeds, strict=True):
        source_metrics = {
            "source_test": _evaluate_examples(
                source_test,
                predict_temporal_gcn(source_run, source, source_test),
                split="source_test",
            ),
            "target_val": _evaluate_examples(
                target_val,
                predict_temporal_gcn(source_run, target, target_val),
                split="target_val",
            ),
            "target_test": _evaluate_examples(
                target_test,
                predict_temporal_gcn(source_run, target, target_test),
                split="target_test",
            ),
        }
        source_seed_results.append(
            NeuralSeedEvaluation(
                seed=seed,
                final_train_loss=source_run.final_train_loss,
                train_rows=source_run.train_rows,
                train_snapshots=source_run.train_snapshots,
                metrics=source_metrics,
            )
        )
        target_metrics = {
            "target_test": _evaluate_examples(
                target_test,
                predict_temporal_gcn(target_run, target, target_test),
                split="target_test",
            )
        }
        target_seed_results.append(
            NeuralSeedEvaluation(
                seed=seed,
                final_train_loss=target_run.final_train_loss,
                train_rows=target_run.train_rows,
                train_snapshots=target_run.train_snapshots,
                metrics=target_metrics,
            )
        )

    source_results = tuple(source_seed_results)
    target_results = tuple(target_seed_results)
    source_splits = ("source_test", "target_val", "target_test")
    target_splits = ("target_test",)
    source_eval = NeuralEvaluation(
        predictor=NEURAL_SOURCE_TRANSFER,
        seeds=source_results,
        aggregates=_aggregate_neural(source_results, splits=source_splits),
    )
    target_eval = NeuralEvaluation(
        predictor=NEURAL_TARGET_REFERENCE,
        seeds=target_results,
        aggregates=_aggregate_neural(target_results, splits=target_splits),
    )
    transfer_scores = np.asarray(
        [seed_result.metrics["target_test"].roc_auc for seed_result in source_results],
        dtype=np.float64,
    )
    reference_scores = np.asarray(
        [seed_result.metrics["target_test"].roc_auc for seed_result in target_results],
        dtype=np.float64,
    )
    paired_gap = reference_scores - transfer_scores
    gap = NeuralTransferGap(
        metric="roc_auc",
        split="target_test",
        source_transfer_mean=float(transfer_scores.mean()),
        target_reference_mean=float(reference_scores.mean()),
        mean_gap=float(paired_gap.mean()),
        std_gap=float(paired_gap.std(ddof=1)) if paired_gap.size > 1 else 0.0,
        seed_count=int(paired_gap.size),
        note=(
            "Descriptive paired target-test ROC-AUC gap across seeds: target-supervised "
            "reference minus source-transfer Temporal GCN. Not a significance test or a "
            "general adaptation/forecasting claim."
        ),
    )
    return Stage5StudyReport(
        protocol=Stage5Protocol(),
        split=split,
        config=config,
        neural_evaluations=(source_eval, target_eval),
        transfer_gap=gap,
    )


def _graph_summary(graph: TemporalGraph, *, seed: int) -> dict[str, Any]:
    counts = np.bincount(
        graph.timestamps.detach().to(device="cpu").numpy(),
        minlength=graph.spec.num_timesteps,
    ).tolist()
    generator = (
        TEMPORAL_PRESETS[graph.spec.key].to_dict() if graph.spec.key in TEMPORAL_PRESETS else None
    )
    return {
        "spec": asdict(graph.spec),
        "seed": seed,
        "num_nodes": graph.spec.num_nodes,
        "num_features": graph.spec.num_features,
        "num_edges": int(graph.edge_index.shape[1]),
        "num_timesteps": graph.spec.num_timesteps,
        "edges_per_timestep": counts,
        "generator": generator,
    }


def build_stage5_record(config: Stage5Config) -> dict[str, Any]:
    """Generate the temporal pair, run the neural study, and assemble a JSON record."""

    source, source_seed, target, target_seed = generate_stage4_pair(config.seed)
    report = run_stage5_study(source, target, config)
    compatibility = temporal_domain_compatibility(source.spec, target.spec)
    return {
        "schema_version": 5,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "scope": {
            "stage": 5,
            "mode": "cross_domain_neural_temporal_link_prediction",
            "model_training": True,
            "performance_metrics": True,
            "model_family": "two-layer snapshot Temporal GCN with dot-product link decoder",
            "note": (
                "Synthetic shared-node temporal domains with strict chronological causal "
                "splits. The target-supervised reference is not an adaptation method and "
                "the neural gap is descriptive only."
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
