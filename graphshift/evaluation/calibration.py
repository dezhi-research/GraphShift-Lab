"""Calibration checks for classifier probabilities used by Stage 3 diagnostics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True, slots=True)
class CalibrationMetrics:
    """Expected calibration error and multiclass Brier score for one split."""

    ece: float
    brier: float


def _validate(
    probabilities: np.ndarray,
    labels: np.ndarray,
    *,
    n_bins: int,
) -> tuple[np.ndarray, np.ndarray]:
    probs = np.asarray(probabilities, dtype=np.float64)
    true = np.asarray(labels, dtype=np.int64)
    if probs.ndim != 2 or probs.shape[0] == 0:
        raise ValueError("probabilities must have shape [num_rows, num_classes].")
    if true.ndim != 1 or true.shape[0] != probs.shape[0]:
        raise ValueError("labels must be 1-D with one entry per probability row.")
    if isinstance(n_bins, bool) or not isinstance(n_bins, int) or n_bins < 1:
        raise ValueError("n_bins must be a positive integer.")
    if not np.isfinite(probs).all() or (probs < 0.0).any():
        raise ValueError("probabilities must be finite and non-negative.")
    if not np.allclose(probs.sum(axis=1), 1.0, atol=1e-6):
        raise ValueError("probability rows must sum to one.")
    num_classes = probs.shape[1]
    if num_classes < 1 or true.min() < 0 or true.max() >= num_classes:
        raise ValueError("labels contain a class index outside the probability columns.")
    return probs, true


def expected_calibration_error(
    probabilities: np.ndarray,
    labels: np.ndarray,
    *,
    n_bins: int = 10,
) -> float:
    """Compute ECE with equal-width confidence bins over ``[0, 1]``."""

    probs, true = _validate(probabilities, labels, n_bins=n_bins)
    confidence = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    correct = (predictions == true).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_indices = np.clip(np.digitize(confidence, edges[1:-1], right=False), 0, n_bins - 1)
    error = 0.0
    for bin_index in range(n_bins):
        mask = bin_indices == bin_index
        count = int(mask.sum())
        if count:
            error += (count / len(true)) * abs(
                float(correct[mask].mean()) - float(confidence[mask].mean())
            )
    return float(error)


def brier_score(probabilities: np.ndarray, labels: np.ndarray) -> float:
    """Compute the mean multiclass Brier score (sum of squared class errors)."""

    probs, true = _validate(probabilities, labels, n_bins=1)
    one_hot = np.zeros_like(probs)
    one_hot[np.arange(len(true)), true] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def probabilities_from_logits(logits: torch.Tensor) -> np.ndarray:
    """Convert a 2-D logits tensor to row-wise softmax probabilities on CPU."""

    if not isinstance(logits, torch.Tensor) or logits.ndim != 2:
        raise ValueError("logits must be a 2-D tensor with shape [num_rows, num_classes].")
    values = logits.detach().to(device="cpu", dtype=torch.float64).numpy()
    if not np.isfinite(values).all():
        raise ValueError("logits must be finite.")
    shifted = values - values.max(axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(axis=1, keepdims=True)


def calibration_from_logits(
    logits: torch.Tensor,
    labels: torch.Tensor | np.ndarray,
    *,
    n_bins: int = 10,
) -> CalibrationMetrics:
    """Compute ECE and Brier score directly from logits and integer labels."""

    probabilities = probabilities_from_logits(logits)
    true = np.asarray(labels, dtype=np.int64)
    return CalibrationMetrics(
        ece=expected_calibration_error(probabilities, true, n_bins=n_bins),
        brier=brier_score(probabilities, true),
    )
