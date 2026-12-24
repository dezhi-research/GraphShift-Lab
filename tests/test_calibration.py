"""Calibration metric definitions for Stage 3 classifiers."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from graphshift.evaluation import (
    CalibrationMetrics,
    brier_score,
    calibration_from_logits,
    expected_calibration_error,
    probabilities_from_logits,
)


def test_perfect_confident_probabilities_have_zero_ece_and_brier() -> None:
    probabilities = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    labels = np.array([0, 1, 2])

    assert expected_calibration_error(probabilities, labels, n_bins=10) == pytest.approx(0.0)
    assert brier_score(probabilities, labels) == pytest.approx(0.0)


def test_overconfident_wrong_predictions_have_known_ece_and_brier() -> None:
    probabilities = np.array([[0.9, 0.1], [0.1, 0.9]])
    labels = np.array([1, 0])

    assert expected_calibration_error(probabilities, labels, n_bins=10) == pytest.approx(0.9)
    assert brier_score(probabilities, labels) == pytest.approx(1.62)


def test_ece_uses_equal_width_bins_and_brier_handles_multiclass() -> None:
    probabilities = np.array(
        [
            [0.9, 0.1, 0.0],  # confidence .9, correct
            [0.8, 0.1, 0.1],  # confidence .8, wrong; bin 7 if 10 bins boundary
            [0.3, 0.4, 0.3],  # confidence .4, correct
        ]
    )
    labels = np.array([0, 2, 1])
    ece = expected_calibration_error(probabilities, labels, n_bins=10)
    expected = (1 / 3) * abs(1.0 - 0.9) + (1 / 3) * abs(0.0 - 0.8) + (1 / 3) * abs(1.0 - 0.4)
    assert ece == pytest.approx(expected)
    # Brier rows: .02, 1.46, .54 for this one-hot setup.
    assert brier_score(probabilities, labels) == pytest.approx((0.02 + 1.46 + 0.54) / 3)


def test_calibration_from_logits_uses_stable_softmax() -> None:
    logits = torch.tensor([[1000.0, 0.0], [0.0, 0.0]], dtype=torch.float32)
    probabilities = probabilities_from_logits(logits)
    assert probabilities[0].tolist() == [1.0, 0.0]
    assert probabilities[1].tolist() == pytest.approx([0.5, 0.5])

    metrics = calibration_from_logits(
        torch.tensor([[1000.0, 0.0], [0.0, 0.0]]),
        [0, 1],
        n_bins=5,
    )
    assert isinstance(metrics, CalibrationMetrics)
    assert metrics.ece == pytest.approx(0.25)
    assert metrics.brier == pytest.approx(0.25)


@pytest.mark.parametrize(
    "probabilities",
    [
        np.array([[0.5, 0.5, 0.5]]),
        np.array([[0.6, 0.6]]),
        np.array([[1.2, -0.2]]),
        np.array([np.nan, 1.0]),
        np.zeros((0, 2)),
    ],
)
def test_probability_validation_rejects_bad_arrays(probabilities: np.ndarray) -> None:
    with pytest.raises(ValueError):
        expected_calibration_error(probabilities, np.zeros(probabilities.shape[0], dtype=int))


def test_calibration_validation_rejects_bad_labels_bins_and_logits() -> None:
    probabilities = np.array([[0.6, 0.4], [0.2, 0.8]])
    with pytest.raises(ValueError, match="labels"):
        expected_calibration_error(probabilities, np.array([0, 2]))
    with pytest.raises(ValueError, match="labels"):
        brier_score(probabilities, np.array([0]))
    with pytest.raises(ValueError, match="n_bins"):
        expected_calibration_error(probabilities, np.array([0, 1]), n_bins=0)
    with pytest.raises(ValueError, match="n_bins"):
        expected_calibration_error(probabilities, np.array([0, 1]), n_bins=True)
    with pytest.raises(ValueError, match="2-D"):
        probabilities_from_logits(torch.ones(2))
    with pytest.raises(ValueError, match="finite"):
        probabilities_from_logits(torch.tensor([[float("nan"), 1.0]]))
