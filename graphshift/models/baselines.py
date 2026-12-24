"""Source-only, non-neural baselines for leakage-safe Stage 2 sanity checks."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from torch_geometric.data import Data

from graphshift.seeding import validate_seed


class SourceOnlyBaseline(Protocol):
    """Structural interface for a baseline fitted only on a source domain."""

    name: str

    def fit(self, source: Data, *, num_classes: int, seed: int = 0) -> None:
        """Fit and select on source masks only."""

    def predict(self, x: torch.Tensor) -> np.ndarray:
        """Predict integer class indices from node features alone."""

    def selection_record(self) -> dict[str, Any]:
        """Return JSON-serializable fitting and model-selection details."""


def _require_source_masks(source: Data) -> tuple[torch.Tensor, torch.Tensor]:
    for name in ("train_mask", "val_mask"):
        mask = getattr(source, name, None)
        if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool:
            raise ValueError(f"source.{name} must be a torch.bool tensor.")
        if mask.shape != source.y.shape:
            raise ValueError(f"source.{name} must have the same shape as source.y.")
        if not bool(mask.any()):
            raise ValueError(f"source.{name} must contain at least one node.")
    train_mask = source.train_mask.detach().cpu()
    val_mask = source.val_mask.detach().cpu()
    if bool((train_mask & val_mask).any()):
        raise ValueError("source.train_mask and source.val_mask must be disjoint.")
    return train_mask, val_mask


def _labels(source: Data) -> np.ndarray:
    labels = source.y.detach().to(device="cpu", dtype=torch.long).numpy()
    if labels.ndim != 1:
        raise ValueError("source.y must be one-dimensional.")
    return labels


def _num_classes(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError("num_classes must be a positive integer.")
    return value


@dataclass(slots=True)
class MajorityBaseline:
    """Predict one majority class; select it from source train, refit on train+val."""

    name: str = "majority_class"
    selected_class_: int | None = field(default=None, init=False)
    train_majority_class_: int | None = field(default=None, init=False)
    selection_macro_f1_: float = field(default=0.0, init=False)
    fit_rows_: int = field(default=0, init=False)
    validation_rows_: int = field(default=0, init=False)
    refit_rows_: int = field(default=0, init=False)

    def fit(self, source: Data, *, num_classes: int, seed: int = 0) -> MajorityBaseline:
        """Fit the class constant, using only source ``train_mask`` and ``val_mask``."""

        validate_seed(seed)
        num_classes = _num_classes(num_classes)
        train_mask, val_mask = _require_source_masks(source)
        labels = _labels(source)
        if labels.min() < 0 or labels.max() >= num_classes:
            raise ValueError("source.y contains a class outside [0, num_classes).")

        train_labels = labels[train_mask.numpy()]
        val_labels = labels[val_mask.numpy()]
        train_counts = np.bincount(train_labels, minlength=num_classes)
        initial_class = int(np.argmax(train_counts))
        validation_predictions = np.full(val_labels.shape, initial_class, dtype=np.int64)
        self.train_majority_class_ = initial_class
        self.selection_macro_f1_ = float(
            f1_score(
                val_labels,
                validation_predictions,
                labels=np.arange(num_classes),
                average="macro",
                zero_division=0,
            )
        )

        refit_mask = train_mask | val_mask
        refit_labels = labels[refit_mask.numpy()]
        refit_counts = np.bincount(refit_labels, minlength=num_classes)
        self.selected_class_ = int(np.argmax(refit_counts))
        self.fit_rows_ = int(train_mask.sum())
        self.validation_rows_ = int(val_mask.sum())
        self.refit_rows_ = int(refit_mask.sum())
        return self

    def predict(self, x: torch.Tensor) -> np.ndarray:
        """Return the selected class constant for every row of ``x``."""

        if self.selected_class_ is None:
            raise RuntimeError("MajorityBaseline must be fitted before predict().")
        if not isinstance(x, torch.Tensor) or x.ndim != 2:
            raise ValueError("x must be a 2-D tensor with shape [num_rows, num_features].")
        return np.full(int(x.shape[0]), self.selected_class_, dtype=np.int64)

    def selection_record(self) -> dict[str, Any]:
        """Return source-only selection details and row counts."""

        if self.selected_class_ is None or self.train_majority_class_ is None:
            raise RuntimeError("MajorityBaseline must be fitted before selection_record().")
        return {
            "name": self.name,
            "selected_hyperparameters": {"majority_class": self.selected_class_},
            "train_majority_class": self.train_majority_class_,
            "source_val_macro_f1": self.selection_macro_f1_,
            "fit_rows": self.fit_rows_,
            "validation_rows": self.validation_rows_,
            "refit_rows": self.refit_rows_,
        }


@dataclass(slots=True)
class LogisticRegressionBaseline:
    """Standardized multinomial logistic regression fitted on source nodes only.

    For each ``C`` in ``c_values`` the baseline fits a model on source train
    nodes, scores macro-F1 on source validation nodes, and keeps the best
    ``C`` (ties keep the earlier ``c_values`` entry; with the default ascending
    grid this is the more regularized value). It then refits a scaler and
    classifier on source train + validation and uses that model for every
    reported split. No target labels or target features enter ``fit``.
    """

    name: str = "logistic_regression"
    c_values: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0)
    max_iter: int = 2_000
    selected_c_: float | None = field(default=None, init=False)
    selection_macro_f1_: float = field(default=0.0, init=False)
    selection_candidates_: tuple[dict[str, float], ...] = field(default=(), init=False)
    fit_rows_: int = field(default=0, init=False)
    validation_rows_: int = field(default=0, init=False)
    refit_rows_: int = field(default=0, init=False)
    _scaler: StandardScaler | None = field(default=None, init=False, repr=False)
    _model: LogisticRegression | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if not self.c_values:
            raise ValueError("c_values must contain at least one positive number.")
        normalized: list[float] = []
        for value in self.c_values:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("c_values must be finite positive numbers.")
            number = float(value)
            if not math.isfinite(number) or number <= 0.0:
                raise ValueError("c_values must be finite positive numbers.")
            normalized.append(number)
        object.__setattr__(self, "c_values", tuple(normalized))
        if (
            isinstance(self.max_iter, bool)
            or not isinstance(self.max_iter, int)
            or self.max_iter < 1
        ):
            raise ValueError("max_iter must be a positive integer.")

    def _new_classifier(self, c_value: float, seed: int) -> LogisticRegression:
        return LogisticRegression(
            C=c_value,
            max_iter=self.max_iter,
            solver="lbfgs",
            random_state=seed,
        )

    def fit(self, source: Data, *, num_classes: int, seed: int = 0) -> LogisticRegressionBaseline:
        """Select ``C`` on source validation, then refit on source train + validation."""

        seed = validate_seed(seed)
        num_classes = _num_classes(num_classes)
        train_mask, val_mask = _require_source_masks(source)
        labels = _labels(source)
        if labels.min() < 0 or labels.max() >= num_classes:
            raise ValueError("source.y contains a class outside [0, num_classes).")
        features = source.x.detach().to(device="cpu", dtype=torch.float64).numpy()
        if features.ndim != 2 or features.shape[0] != labels.shape[0]:
            raise ValueError("source.x must have shape [num_nodes, num_features].")
        if not np.isfinite(features).all():
            raise ValueError("source.x must contain only finite values.")

        train_mask_np = train_mask.numpy()
        val_mask_np = val_mask.numpy()
        scaler = StandardScaler().fit(features[train_mask_np])
        scaled_train = scaler.transform(features[train_mask_np])
        scaled_val = scaler.transform(features[val_mask_np])
        labels_for_f1 = np.arange(num_classes)
        candidates: list[dict[str, float]] = []
        best_c = self.c_values[0]
        best_score = -1.0
        for c_value in self.c_values:
            candidate = self._new_classifier(c_value, seed)
            candidate.fit(scaled_train, labels[train_mask_np])
            val_predictions = candidate.predict(scaled_val)
            score = float(
                f1_score(
                    labels[val_mask_np],
                    val_predictions,
                    labels=labels_for_f1,
                    average="macro",
                    zero_division=0,
                )
            )
            candidates.append({"C": c_value, "source_val_macro_f1": score})
            if score > best_score:
                best_score = score
                best_c = c_value

        refit_mask_np = train_mask_np | val_mask_np
        final_scaler = StandardScaler().fit(features[refit_mask_np])
        final_model = self._new_classifier(best_c, seed)
        final_model.fit(final_scaler.transform(features[refit_mask_np]), labels[refit_mask_np])

        self.selected_c_ = float(best_c)
        self.selection_macro_f1_ = best_score
        self.selection_candidates_ = tuple(candidates)
        self.fit_rows_ = int(train_mask.sum())
        self.validation_rows_ = int(val_mask.sum())
        self.refit_rows_ = int(refit_mask_np.sum())
        self._scaler = final_scaler
        self._model = final_model
        return self

    def predict(self, x: torch.Tensor) -> np.ndarray:
        """Predict labels from node features with the refitted final model."""

        if self._scaler is None or self._model is None:
            raise RuntimeError("LogisticRegressionBaseline must be fitted before predict().")
        if not isinstance(x, torch.Tensor) or x.ndim != 2:
            raise ValueError("x must be a 2-D tensor with shape [num_rows, num_features].")
        features = x.detach().to(device="cpu", dtype=torch.float64).numpy()
        if not np.isfinite(features).all():
            raise ValueError("x must contain only finite values.")
        predictions = self._model.predict(self._scaler.transform(features))
        return np.asarray(predictions, dtype=np.int64)

    def selection_record(self) -> dict[str, Any]:
        """Return candidate validation scores, chosen ``C``, and row counts."""

        if self.selected_c_ is None or self._model is None:
            raise RuntimeError(
                "LogisticRegressionBaseline must be fitted before selection_record()."
            )
        return {
            "name": self.name,
            "selected_hyperparameters": {"C": self.selected_c_},
            "source_val_macro_f1": self.selection_macro_f1_,
            "candidates": [dict(candidate) for candidate in self.selection_candidates_],
            "fit_rows": self.fit_rows_,
            "validation_rows": self.validation_rows_,
            "refit_rows": self.refit_rows_,
        }
