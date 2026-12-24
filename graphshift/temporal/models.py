"""Link-prediction predictors for the Stage 4 temporal protocol."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler


@dataclass(slots=True)
class TemporalPairLogisticModel:
    """Standardized logistic model on causal temporal pair features."""

    c_values: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0)
    max_iter: int = 2_000
    selected_c_: float | None = field(default=None, init=False)
    selection_auc_: float = field(default=0.0, init=False)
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
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or float(value) <= 0.0
            ):
                raise ValueError("c_values must contain finite positive numbers.")
            normalized.append(float(value))
        object.__setattr__(self, "c_values", tuple(normalized))
        if (
            isinstance(self.max_iter, bool)
            or not isinstance(self.max_iter, int)
            or self.max_iter < 1
        ):
            raise ValueError("max_iter must be a positive integer.")

    @staticmethod
    def _validate_examples(
        features: np.ndarray,
        labels: np.ndarray,
        *,
        name: str,
    ) -> tuple[np.ndarray, np.ndarray]:
        x = np.asarray(features, dtype=np.float64)
        y = np.asarray(labels, dtype=np.int64)
        if x.ndim != 2 or x.shape[0] == 0:
            raise ValueError(f"{name} features must have shape [num_examples, num_features].")
        if y.ndim != 1 or y.shape[0] != x.shape[0]:
            raise ValueError(f"{name} labels must have one entry per feature row.")
        if not np.isfinite(x).all():
            raise ValueError(f"{name} features must be finite.")
        unique = set(np.unique(y).tolist())
        if unique != {0, 1}:
            raise ValueError(f"{name} labels must contain both binary classes 0 and 1.")
        return x, y

    def fit_select(
        self,
        train_features: np.ndarray,
        train_labels: np.ndarray,
        val_features: np.ndarray,
        val_labels: np.ndarray,
    ) -> dict[str, Any]:
        """Select ``C`` by validation ROC-AUC, then refit on train + validation."""

        train_x, train_y = self._validate_examples(train_features, train_labels, name="train")
        val_x, val_y = self._validate_examples(val_features, val_labels, name="validation")
        if train_x.shape[1] != val_x.shape[1]:
            raise ValueError("train and validation feature dimensions must match.")

        train_scaler = StandardScaler().fit(train_x)
        scaled_train = train_scaler.transform(train_x)
        scaled_val = train_scaler.transform(val_x)
        candidates: list[dict[str, float]] = []
        best_c = self.c_values[0]
        best_auc = -1.0
        for c_value in self.c_values:
            classifier = LogisticRegression(
                C=c_value,
                max_iter=self.max_iter,
                solver="lbfgs",
            )
            classifier.fit(scaled_train, train_y)
            probabilities = classifier.predict_proba(scaled_val)[:, 1]
            auc = float(roc_auc_score(val_y, probabilities))
            candidates.append({"C": c_value, "validation_roc_auc": auc})
            if auc > best_auc:
                best_auc = auc
                best_c = c_value

        refit_x = np.concatenate((train_x, val_x), axis=0)
        refit_y = np.concatenate((train_y, val_y), axis=0)
        final_scaler = StandardScaler().fit(refit_x)
        final_model = LogisticRegression(
            C=best_c,
            max_iter=self.max_iter,
            solver="lbfgs",
        )
        final_model.fit(final_scaler.transform(refit_x), refit_y)

        self.selected_c_ = float(best_c)
        self.selection_auc_ = best_auc
        self.selection_candidates_ = tuple(candidates)
        self.fit_rows_ = int(train_y.shape[0])
        self.validation_rows_ = int(val_y.shape[0])
        self.refit_rows_ = int(refit_y.shape[0])
        self._scaler = final_scaler
        self._model = final_model
        return {
            "selected_hyperparameters": {"C": self.selected_c_},
            "selection_metric": "roc_auc",
            "selection_roc_auc": self.selection_auc_,
            "candidates": [dict(candidate) for candidate in self.selection_candidates_],
            "fit_rows": self.fit_rows_,
            "validation_rows": self.validation_rows_,
            "refit_rows": self.refit_rows_,
        }

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        """Predict positive-link probability for each pair-feature row."""

        if self._scaler is None or self._model is None or self.selected_c_ is None:
            raise RuntimeError("TemporalPairLogisticModel must be fitted before predict_proba().")
        x = np.asarray(features, dtype=np.float64)
        if x.ndim != 2 or x.shape[0] == 0:
            raise ValueError("features must have shape [num_examples, num_features].")
        if not np.isfinite(x).all():
            raise ValueError("features must be finite.")
        return np.asarray(
            self._model.predict_proba(self._scaler.transform(x))[:, 1],
            dtype=np.float64,
        )


def feature_similarity_probability(pair_features: np.ndarray) -> np.ndarray:
    """Zero-shot probability mapping from the feature-cosine column."""

    features = np.asarray(pair_features, dtype=np.float64)
    if features.ndim != 2 or features.shape[0] == 0 or features.shape[1] < 1:
        raise ValueError("pair_features must have shape [num_examples, num_features].")
    if not np.isfinite(features).all():
        raise ValueError("pair_features must be finite.")
    cosine = np.clip(features[:, 0], -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-cosine))
