"""Source-only baseline evaluation with a strict held-out target test split."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch_geometric.data import Data

from graphshift.data import DatasetBundle, check_domain_compatibility
from graphshift.models import LogisticRegressionBaseline, MajorityBaseline, SourceOnlyBaseline
from graphshift.seeding import validate_seed


class EvaluationProtocolError(ValueError):
    """Raised when a pair or split violates the Stage 2 evaluation contract."""


@dataclass(frozen=True, slots=True)
class SplitMetrics:
    """Classification metrics for one evaluated split under the fixed label schema."""

    split: str
    rows: int
    accuracy: float
    balanced_accuracy: float
    macro_f1: float
    per_class_f1: tuple[float, ...]
    class_support: tuple[int, ...]
    confusion_matrix: tuple[tuple[int, ...], ...]


@dataclass(frozen=True, slots=True)
class EvaluationProtocol:
    """Named, auditable roles of masks in the source-only protocol."""

    version: str = "source_only_v1"
    fit_split: str = "source_train"
    model_selection_split: str = "source_val"
    refit_splits: tuple[str, ...] = ("source_train", "source_val")
    reported_splits: tuple[str, ...] = ("source_test", "target_val", "target_test")
    target_test_usage: str = "final reporting only; never used for fit or model selection"
    target_val_usage: str = "descriptive diagnostic; not used for fit or model selection"


@dataclass(frozen=True, slots=True)
class BaselineEvaluation:
    """Selection details and per-split metrics for one fitted baseline."""

    baseline: str
    selection: dict[str, Any]
    metrics: dict[str, SplitMetrics]


@dataclass(frozen=True, slots=True)
class EvaluationReport:
    """Protocol description plus results for every requested baseline."""

    protocol: EvaluationProtocol
    fit_seed: int
    baselines: tuple[BaselineEvaluation, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable report."""

        return asdict(self)


_SPLIT_ACCESS: tuple[tuple[str, str, str], ...] = (
    ("source_test", "source", "test_mask"),
    ("target_val", "target", "val_mask"),
    ("target_test", "target", "test_mask"),
)


def default_baselines() -> tuple[SourceOnlyBaseline, ...]:
    """Return fresh instances of the Stage 2 non-neural sanity baselines."""

    return (MajorityBaseline(), LogisticRegressionBaseline())


def evaluate_split(
    y_true: np.ndarray | Sequence[int],
    y_pred: np.ndarray | Sequence[int],
    *,
    num_classes: int,
    split: str,
) -> SplitMetrics:
    """Compute accuracy, balanced accuracy, macro-F1, and a confusion matrix."""

    if isinstance(num_classes, bool) or not isinstance(num_classes, int) or num_classes < 1:
        raise EvaluationProtocolError("num_classes must be a positive integer.")
    true = np.asarray(y_true, dtype=np.int64)
    predicted = np.asarray(y_pred, dtype=np.int64)
    if true.ndim != 1 or predicted.ndim != 1 or true.shape != predicted.shape:
        raise EvaluationProtocolError("y_true and y_pred must be 1-D arrays of equal length.")
    if true.size == 0:
        raise EvaluationProtocolError(f"Split '{split}' contains no nodes.")
    labels = np.arange(num_classes, dtype=np.int64)
    if true.min() < 0 or true.max() >= num_classes:
        raise EvaluationProtocolError(f"Split '{split}' contains a true label outside the schema.")
    if predicted.min() < 0 or predicted.max() >= num_classes:
        raise EvaluationProtocolError(
            f"Split '{split}' contains a predicted label outside the schema."
        )

    matrix = confusion_matrix(true, predicted, labels=labels)
    support = matrix.sum(axis=1)
    recalls = np.divide(
        np.diag(matrix),
        support,
        out=np.zeros(num_classes, dtype=np.float64),
        where=support > 0,
    )
    present = support > 0
    balanced_accuracy = float(recalls[present].mean()) if bool(present.any()) else 0.0
    return SplitMetrics(
        split=split,
        rows=int(true.size),
        accuracy=float(accuracy_score(true, predicted)),
        balanced_accuracy=balanced_accuracy,
        macro_f1=float(f1_score(true, predicted, labels=labels, average="macro", zero_division=0)),
        per_class_f1=tuple(
            float(value)
            for value in f1_score(
                true,
                predicted,
                labels=labels,
                average=None,
                zero_division=0,
            )
        ),
        class_support=tuple(int(value) for value in support),
        confusion_matrix=tuple(tuple(int(value) for value in row) for row in matrix.tolist()),
    )


def _masked_split(data: Data, mask_name: str, split_name: str) -> tuple[torch.Tensor, torch.Tensor]:
    mask = getattr(data, mask_name, None)
    if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool:
        raise EvaluationProtocolError(f"{split_name} requires a Boolean {mask_name}.")
    if mask.shape != data.y.shape:
        raise EvaluationProtocolError(f"{split_name}.{mask_name} must match the y shape.")
    if not bool(mask.any()):
        raise EvaluationProtocolError(f"{split_name}.{mask_name} must contain at least one node.")
    return mask.detach().to(device="cpu"), data.y[mask].detach().to(device="cpu")


def evaluate_baselines(
    source: DatasetBundle,
    target: DatasetBundle,
    *,
    baselines: Sequence[SourceOnlyBaseline] | None = None,
    fit_seed: int = 0,
) -> EvaluationReport:
    """Fit source-only baselines and score them on source/target held-out splits.

    ``baseline.fit`` receives only the source ``Data`` object and the source
    label count. Target labels are read only after every baseline has been fit
    and its model-selection record has been fixed. ``target_val`` is reported as
    a diagnostic and is not used for selection; ``target_test`` is read for the
    final metric calculation only. Incompatible schema pairs are rejected before
    any baseline is fitted.
    """

    fit_seed = validate_seed(fit_seed)
    compatibility = check_domain_compatibility(source, target)
    if not compatibility.compatible:
        failed = ", ".join(check.label for check in compatibility.failed_checks)
        raise EvaluationProtocolError(
            f"Source-only evaluation requires a compatible task schema; failed checks: {failed}."
        )
    if source.spec.num_classes != target.spec.num_classes:
        raise EvaluationProtocolError("Source and target class counts must match.")

    fitted_baselines = list(baselines) if baselines is not None else list(default_baselines())
    if not fitted_baselines:
        raise EvaluationProtocolError("At least one baseline is required.")

    # Phase 1: source-only fitting and model selection. Target data is not passed.
    for baseline in fitted_baselines:
        baseline.fit(
            source.data,
            num_classes=source.spec.num_classes,
            seed=fit_seed,
        )

    # Phase 2: target labels are now used for final metric calculation only.
    results: list[BaselineEvaluation] = []
    for baseline in fitted_baselines:
        metrics: dict[str, SplitMetrics] = {}
        for split_name, role, mask_name in _SPLIT_ACCESS:
            bundle = source if role == "source" else target
            mask, true_labels = _masked_split(bundle.data, mask_name, split_name)
            features = bundle.data.x[mask]
            predictions = np.asarray(baseline.predict(features), dtype=np.int64)
            metrics[split_name] = evaluate_split(
                true_labels.numpy(),
                predictions,
                num_classes=source.spec.num_classes,
                split=split_name,
            )
        results.append(
            BaselineEvaluation(
                baseline=baseline.name,
                selection=baseline.selection_record(),
                metrics=metrics,
            )
        )

    return EvaluationReport(
        protocol=EvaluationProtocol(),
        fit_seed=fit_seed,
        baselines=tuple(results),
    )
