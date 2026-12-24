"""Multi-seed Stage 3 graph-adaptation study and descriptive transfer diagnosis."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from graphshift.analysis.statistics import compute_statistics
from graphshift.audit import runtime_versions
from graphshift.config import LabConfig
from graphshift.data import (
    DatasetBundle,
    DatasetRepository,
    check_domain_compatibility,
    load_domain_pair,
)
from graphshift.evaluation.calibration import CalibrationMetrics, calibration_from_logits
from graphshift.evaluation.protocol import EvaluationProtocolError, SplitMetrics, evaluate_split
from graphshift.models.adaptation import (
    ADAPTATION_ALGORITHMS,
    CORAL_GCN,
    SOURCE_ONLY_GCN,
    GCNTrainingConfig,
    SeedRun,
    fit_gcn,
)
from graphshift.seeding import validate_seed
from graphshift.simulation import ShiftRecipe, ShiftSummary, apply_shift

UNSHIFTED_CONDITION = "unshifted_target"
SHIFTED_CONDITION = "controlled_shift"
_AGGREGATED_METRICS = ("accuracy", "balanced_accuracy", "macro_f1", "ece", "brier")
_TRAINING_FIELDS = (
    "hidden_channels",
    "epochs",
    "learning_rate",
    "weight_decay",
    "dropout",
    "coral_weight",
)


class AdaptationConfigError(ValueError):
    """Raised when a Stage 3 config is malformed."""


@dataclass(frozen=True, slots=True)
class Stage3Config:
    """Fixed training budget, seeds, calibration bins, and diagnosis margin."""

    training: GCNTrainingConfig = field(default_factory=GCNTrainingConfig)
    seeds: tuple[int, ...] = (7, 17, 27)
    transfer_margin: float = 0.01
    ece_bins: int = 10

    def __post_init__(self) -> None:
        if not isinstance(self.training, GCNTrainingConfig):
            raise ValueError("training must be a GCNTrainingConfig.")
        if not isinstance(self.seeds, tuple) or not self.seeds:
            raise ValueError("seeds must be a non-empty tuple of integers.")
        if len(self.seeds) > 8:
            raise ValueError("seeds may contain at most eight entries on CPU.")
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError("seeds must not contain duplicates.")
        for seed in self.seeds:
            validate_seed(seed)
        if (
            isinstance(self.transfer_margin, bool)
            or not isinstance(self.transfer_margin, (int, float))
            or not math.isfinite(float(self.transfer_margin))
            or float(self.transfer_margin) < 0.0
        ):
            raise ValueError("transfer_margin must be a non-negative finite number.")
        object.__setattr__(self, "transfer_margin", float(self.transfer_margin))
        if (
            isinstance(self.ece_bins, bool)
            or not isinstance(self.ece_bins, int)
            or self.ece_bins < 1
        ):
            raise ValueError("ece_bins must be a positive integer.")

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable configuration snapshot."""

        return {
            "training": self.training.to_dict(),
            "seeds": list(self.seeds),
            "transfer_margin": self.transfer_margin,
            "ece_bins": self.ece_bins,
        }


def _config_mapping(value: object, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise AdaptationConfigError(f"{label} must be a JSON object.")
    return value


def load_stage3_config(path: str | Path) -> Stage3Config:
    """Load and validate a Stage 3 JSON configuration."""

    config_path = Path(path)
    try:
        text = config_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise AdaptationConfigError(f"Could not read Stage 3 config: {config_path}.") from exc
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise AdaptationConfigError(f"Stage 3 config is not valid JSON: {config_path}.") from exc
    root = _config_mapping(payload, "Stage 3 config root")
    allowed = {"training", "seeds", "transfer_margin", "ece_bins"}
    unknown = sorted(str(key) for key in root if key not in allowed)
    if unknown:
        raise AdaptationConfigError("Unexpected Stage 3 config fields: " + ", ".join(unknown) + ".")
    training_payload = _config_mapping(root.get("training", {}), "training")
    training_unknown = sorted(str(key) for key in training_payload if key not in _TRAINING_FIELDS)
    if training_unknown:
        raise AdaptationConfigError(
            "Unexpected training fields: " + ", ".join(training_unknown) + "."
        )
    seeds_payload = root.get("seeds", [7, 17, 27])
    if not isinstance(seeds_payload, list):
        raise AdaptationConfigError("seeds must be a JSON array of integers.")
    try:
        training = GCNTrainingConfig(
            **{
                field_name: training_payload.get(
                    field_name, getattr(GCNTrainingConfig(), field_name)
                )
                for field_name in _TRAINING_FIELDS
            }
        )
        return Stage3Config(
            training=training,
            seeds=tuple(seeds_payload),
            transfer_margin=root.get("transfer_margin", 0.01),
            ece_bins=root.get("ece_bins", 10),
        )
    except (TypeError, ValueError) as exc:
        raise AdaptationConfigError(f"Invalid Stage 3 config value: {exc}") from exc


@dataclass(frozen=True, slots=True)
class Stage3Protocol:
    """Split and leakage rules of the multi-seed graph-adaptation study."""

    version: str = "source_only_gcn_adaptation_v1"
    fit_labels: str = "source_train only"
    unlabeled_data: str = "target features and edges for all nodes; no target labels"
    model_selection: str = (
        "none; fixed config and final epoch for every seed; no target-test-driven selection"
    )
    source_val_usage: str = "diagnostic only"
    target_val_usage: str = "diagnostic only; not used for fitting or selection"
    target_test_usage: str = (
        "final metric reporting and post-hoc descriptive transfer diagnosis only"
    )


@dataclass(frozen=True, slots=True)
class SeedEvaluation:
    """Metrics, calibration, and training loss for one algorithm/seed pair."""

    algorithm: str
    seed: int
    metrics: dict[str, SplitMetrics]
    calibration: dict[str, CalibrationMetrics]
    final_train_loss: float


@dataclass(frozen=True, slots=True)
class TransferDiagnosis:
    """Paired target-test delta between an adaptation method and a reference."""

    reference_algorithm: str
    candidate_algorithm: str
    split: str
    metric: str
    margin: float
    seed_deltas: tuple[float, ...]
    mean_delta: float
    std_delta: float
    label: str
    rule: str


@dataclass(frozen=True, slots=True)
class Stage3Report:
    """Full typed result of one multi-seed adaptation study condition."""

    protocol: Stage3Protocol
    condition: str
    shift_recipe: ShiftRecipe | None
    shift_summary: ShiftSummary | None
    config: Stage3Config
    seed_evaluations: tuple[SeedEvaluation, ...]
    aggregates: dict[str, dict[str, dict[str, dict[str, float]]]]
    diagnosis: TransferDiagnosis

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable report."""

        return asdict(self)


def _mean_and_std(values: Sequence[float]) -> tuple[float, float]:
    array = np.asarray(values, dtype=np.float64)
    mean = float(array.mean())
    std = float(array.std(ddof=1)) if array.size > 1 else 0.0
    return mean, std


def classify_transfer(mean_delta: float, margin: float = 0.01) -> str:
    """Classify a descriptive paired mean delta using a fixed symmetric margin."""

    if not math.isfinite(mean_delta) or not math.isfinite(margin) or margin < 0.0:
        raise ValueError("mean_delta and margin must be finite; margin must be non-negative.")
    if mean_delta > margin:
        return "positive_transfer"
    if mean_delta < -margin:
        return "negative_transfer"
    return "no_clear_change"


def diagnose_transfer(
    reference_scores: Sequence[float],
    candidate_scores: Sequence[float],
    *,
    seeds: Sequence[int],
    margin: float,
    reference_algorithm: str = SOURCE_ONLY_GCN,
    candidate_algorithm: str = CORAL_GCN,
    split: str = "target_test",
    metric: str = "macro_f1",
) -> TransferDiagnosis:
    """Compute paired candidate-minus-reference deltas and a descriptive label."""

    if len(reference_scores) != len(candidate_scores) or len(reference_scores) != len(seeds):
        raise ValueError("reference scores, candidate scores, and seeds must have equal length.")
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be non-empty and unique.")
    deltas = np.asarray(candidate_scores, dtype=np.float64) - np.asarray(
        reference_scores, dtype=np.float64
    )
    if not np.isfinite(deltas).all():
        raise ValueError("transfer scores must be finite.")
    mean_delta, std_delta = _mean_and_std(deltas.tolist())
    label = classify_transfer(mean_delta, margin)
    rule = (
        f"{candidate_algorithm} minus {reference_algorithm} paired {split} {metric} mean "
        f"delta; positive if > {margin:.4f}, negative if < -{margin:.4f}, otherwise "
        "no_clear_change. Descriptive only; not a significance test."
    )
    return TransferDiagnosis(
        reference_algorithm=reference_algorithm,
        candidate_algorithm=candidate_algorithm,
        split=split,
        metric=metric,
        margin=float(margin),
        seed_deltas=tuple(float(value) for value in deltas.tolist()),
        mean_delta=mean_delta,
        std_delta=std_delta,
        label=label,
        rule=rule,
    )


def _mask_indices(bundle: DatasetBundle, mask_name: str, split_name: str) -> torch.Tensor:
    mask = getattr(bundle.data, mask_name, None)
    if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool:
        raise EvaluationProtocolError(f"{split_name} requires a Boolean {mask_name}.")
    if mask.shape != bundle.data.y.shape:
        raise EvaluationProtocolError(f"{split_name}.{mask_name} must match the y shape.")
    if not bool(mask.any()):
        raise EvaluationProtocolError(f"{split_name}.{mask_name} must contain at least one node.")
    return mask.detach().to(device="cpu")


def _evaluate_seed_run(
    run: SeedRun,
    source: DatasetBundle,
    target: DatasetBundle,
    *,
    num_classes: int,
    ece_bins: int,
) -> SeedEvaluation:
    splits = (
        ("source_test", source, "test_mask", run.source_logits),
        ("target_val", target, "val_mask", run.target_logits),
        ("target_test", target, "test_mask", run.target_logits),
    )
    metrics: dict[str, SplitMetrics] = {}
    calibration: dict[str, CalibrationMetrics] = {}
    for split_name, bundle, mask_name, logits in splits:
        mask = _mask_indices(bundle, mask_name, split_name)
        true_labels = bundle.data.y[mask].detach().to(device="cpu", dtype=torch.long)
        split_logits = logits[mask]
        predictions = split_logits.argmax(dim=1).numpy()
        metrics[split_name] = evaluate_split(
            true_labels.numpy(),
            predictions,
            num_classes=num_classes,
            split=split_name,
        )
        calibration[split_name] = calibration_from_logits(
            split_logits,
            true_labels,
            n_bins=ece_bins,
        )
    return SeedEvaluation(
        algorithm=run.algorithm,
        seed=run.seed,
        metrics=metrics,
        calibration=calibration,
        final_train_loss=float(run.final_train_loss),
    )


def _aggregate_seed_evaluations(
    seed_evaluations: Sequence[SeedEvaluation],
) -> dict[str, dict[str, dict[str, dict[str, float]]]]:
    aggregates: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    for algorithm in ADAPTATION_ALGORITHMS:
        runs = [entry for entry in seed_evaluations if entry.algorithm == algorithm]
        if not runs:
            continue
        per_split: dict[str, dict[str, dict[str, float]]] = {}
        for split_name in ("source_test", "target_val", "target_test"):
            per_split[split_name] = {}
            for metric_name in _AGGREGATED_METRICS:
                if metric_name == "ece":
                    values = [run.calibration[split_name].ece for run in runs]
                elif metric_name == "brier":
                    values = [run.calibration[split_name].brier for run in runs]
                else:
                    values = [getattr(run.metrics[split_name], metric_name) for run in runs]
                mean, std = _mean_and_std(values)
                per_split[split_name][metric_name] = {"mean": mean, "std": std}
        aggregates[algorithm] = per_split
    return aggregates


def run_adaptation_study(
    source: DatasetBundle,
    target: DatasetBundle,
    config: Stage3Config,
    *,
    shift_recipe: ShiftRecipe | None = None,
) -> Stage3Report:
    """Train GCN/CORAL-GCN over seeds and diagnose paired target-test transfer.

    Target labels are absent from every training call: ``fit_gcn`` receives the
    target features and edge indices only. After all seed/algorithm runs are
    fitted, target labels are read from the original or shifted target solely
    for final metrics, calibration, and descriptive diagnosis.
    """

    if not isinstance(config, Stage3Config):
        raise ValueError("config must be a Stage3Config.")
    if source.spec.directed or target.spec.directed:
        raise ValueError(
            "Stage 3 GCN/CORAL-GCN supports undirected graph contracts only; "
            "the selected domain declares directed edges."
        )
    if source.spec.include_self_loops or target.spec.include_self_loops:
        raise ValueError(
            "Stage 3 GCN/CORAL-GCN requires graph contracts without stored self-loops "
            "(GCNConv adds its own normalized self-loops)."
        )
    compatibility = check_domain_compatibility(source, target)
    if not compatibility.compatible:
        failed = ", ".join(check.label for check in compatibility.failed_checks)
        raise EvaluationProtocolError(
            f"Adaptation study requires a compatible task schema; failed checks: {failed}."
        )
    if source.spec.num_classes != target.spec.num_classes:
        raise EvaluationProtocolError("Source and target class counts must match.")

    shifted_summary: ShiftSummary | None = None
    if shift_recipe is not None:
        shifted = apply_shift(target, shift_recipe)
        evaluation_target = shifted.bundle
        shifted_summary = shifted.summary
        condition = SHIFTED_CONDITION
    else:
        evaluation_target = target
        condition = UNSHIFTED_CONDITION

    runs: list[SeedRun] = []
    for seed in config.seeds:
        for algorithm in ADAPTATION_ALGORITHMS:
            runs.append(
                fit_gcn(
                    source.data,
                    evaluation_target.data.x,
                    evaluation_target.data.edge_index,
                    algorithm=algorithm,
                    num_classes=source.spec.num_classes,
                    config=config.training,
                    seed=seed,
                )
            )

    seed_evaluations = tuple(
        _evaluate_seed_run(
            run,
            source,
            evaluation_target,
            num_classes=source.spec.num_classes,
            ece_bins=config.ece_bins,
        )
        for run in runs
    )
    aggregates = _aggregate_seed_evaluations(seed_evaluations)

    reference = {
        entry.seed: entry.metrics["target_test"].macro_f1
        for entry in seed_evaluations
        if entry.algorithm == SOURCE_ONLY_GCN
    }
    candidate = {
        entry.seed: entry.metrics["target_test"].macro_f1
        for entry in seed_evaluations
        if entry.algorithm == CORAL_GCN
    }
    diagnosis = diagnose_transfer(
        [reference[seed] for seed in config.seeds],
        [candidate[seed] for seed in config.seeds],
        seeds=config.seeds,
        margin=config.transfer_margin,
        reference_algorithm=SOURCE_ONLY_GCN,
        candidate_algorithm=CORAL_GCN,
        split="target_test",
        metric="macro_f1",
    )
    return Stage3Report(
        protocol=Stage3Protocol(),
        condition=condition,
        shift_recipe=shift_recipe,
        shift_summary=shifted_summary,
        config=config,
        seed_evaluations=seed_evaluations,
        aggregates=aggregates,
        diagnosis=diagnosis,
    )


def _bundle_summary(bundle: DatasetBundle) -> dict[str, Any]:
    statistics = compute_statistics(
        bundle.data,
        directed=bundle.spec.directed,
        include_self_loops=bundle.spec.include_self_loops,
        num_classes=bundle.spec.num_classes,
    )
    return {
        "spec": asdict(bundle.spec),
        "provenance": asdict(bundle.provenance),
        "integrity": "passed",
        "statistics": asdict(statistics),
    }


def build_stage3_record(
    config: LabConfig,
    stage3_config: Stage3Config,
    *,
    shift_recipe: ShiftRecipe | None = None,
) -> dict[str, Any]:
    """Run one Stage 3 study condition and assemble a traceable JSON record."""

    repository = DatasetRepository(raw_dir=config.raw_dir, cache_dir=config.cache_dir)
    pair = load_domain_pair(
        config.source,
        config.target,
        seed=config.seed,
        repository=repository,
    )
    report = run_adaptation_study(
        pair.source,
        pair.target,
        stage3_config,
        shift_recipe=shift_recipe,
    )
    compatibility = check_domain_compatibility(pair.source, pair.target)
    return {
        "schema_version": 3,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "scope": {
            "stage": 3,
            "mode": "controlled_shift_adaptation_diagnostic",
            "model_training": True,
            "performance_metrics": True,
            "model_family": "source-only GCN and CORAL-GCN",
            "note": (
                "Descriptive multi-seed diagnostic for the selected controlled condition. "
                "Transfer labels follow a fixed paired mean-delta margin and are not "
                "significance tests or evidence of general adaptation success."
            ),
        },
        "config": config.to_dict(),
        "stage3_config": stage3_config.to_dict(),
        "condition": report.condition,
        "shift_recipe": shift_recipe.to_dict() if shift_recipe is not None else None,
        "shift_summary": (
            asdict(report.shift_summary) if report.shift_summary is not None else None
        ),
        "compatibility": {
            "compatible": compatibility.compatible,
            "checks": [asdict(check) for check in compatibility.checks],
        },
        "runtime": runtime_versions(),
        "source": _bundle_summary(pair.source),
        "base_target": _bundle_summary(pair.target),
        "report": report.to_dict(),
    }


def parse_seed_list(value: str) -> tuple[int, ...]:
    """Parse a comma-separated seed list for CLIs and interactive forms."""

    parts = [part.strip() for part in value.split(",") if part.strip()]
    if not parts:
        raise ValueError("At least one seed is required.")
    seeds: list[int] = []
    for part in parts:
        try:
            seed = int(part)
        except ValueError as exc:
            raise ValueError(f"Seed {part!r} is not an integer.") from exc
        seeds.append(validate_seed(seed))
    seeds_tuple = tuple(seeds)
    Stage3Config(seeds=seeds_tuple)
    return seeds_tuple
