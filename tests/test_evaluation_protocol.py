"""Metrics, split roles, schema gates, and target-test isolation of the protocol."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from graphshift.data import DatasetRepository, load_domain_pair
from graphshift.evaluation import (
    EvaluationProtocolError,
    default_baselines,
    evaluate_baselines,
    evaluate_split,
)
from graphshift.models import LogisticRegressionBaseline, MajorityBaseline


@pytest.fixture(scope="module")
def pair(tmp_path_factory: pytest.TempPathFactory):
    root = tmp_path_factory.mktemp("stage2-pair")
    repository = DatasetRepository(raw_dir=root / "raw", cache_dir=root / "cache")
    return load_domain_pair(
        "synthetic-source",
        "synthetic-target",
        seed=42,
        repository=repository,
    )


class _ExplodingBaseline:
    name = "exploding"
    fitted = False

    def fit(self, source: object, *, num_classes: int, seed: int = 0) -> None:
        self.fitted = True
        raise AssertionError("fit should not be called for an incompatible pair")

    def predict(self, x: torch.Tensor) -> np.ndarray:
        raise AssertionError("predict should not be called")

    def selection_record(self) -> dict[str, object]:
        raise AssertionError("selection_record should not be called")


class _FitSpyBaseline:
    name = "fit_spy"

    def __init__(self) -> None:
        self.fit_argument: object | None = None
        self.num_classes: int | None = None
        self.seed: int | None = None

    def fit(self, source: torch.Tensor, *, num_classes: int, seed: int = 0) -> None:
        self.fit_argument = source
        self.num_classes = num_classes
        self.seed = seed

    def predict(self, x: torch.Tensor) -> np.ndarray:
        return np.zeros(int(x.shape[0]), dtype=np.int64)

    def selection_record(self) -> dict[str, object]:
        return {"name": self.name, "selected_hyperparameters": {}}


def test_evaluate_split_matches_hand_computed_multiclass_metrics() -> None:
    y_true = np.array([0, 0, 1, 1, 2])
    y_pred = np.array([0, 1, 1, 2, 2])
    metrics = evaluate_split(y_true, y_pred, num_classes=3, split="target_test")

    assert metrics.split == "target_test"
    assert metrics.rows == 5
    assert metrics.accuracy == pytest.approx(0.6)
    assert metrics.balanced_accuracy == pytest.approx((0.5 + 0.5 + 1.0) / 3)
    assert metrics.macro_f1 == pytest.approx(((2 / 3) + 0.5 + (2 / 3)) / 3)
    assert metrics.per_class_f1 == pytest.approx((2 / 3, 0.5, 2 / 3))
    assert metrics.class_support == (2, 2, 1)
    assert metrics.confusion_matrix == ((1, 1, 0), (0, 1, 1), (0, 0, 1))


def test_evaluate_split_includes_absent_schema_classes_in_macro_f1() -> None:
    metrics = evaluate_split([0, 0], [0, 1], num_classes=3, split="diagnostic")
    # Class 2 has no support and contributes zero to macro-F1 over the full schema.
    assert metrics.class_support == (2, 0, 0)
    assert metrics.per_class_f1 == pytest.approx((2 / 3, 0.0, 0.0))
    assert metrics.macro_f1 == pytest.approx(2 / 9)
    assert metrics.accuracy == 0.5


@pytest.mark.parametrize(
    ("y_true", "y_pred", "num_classes", "message"),
    [
        ([], [], 3, "no nodes"),
        ([0, 1], [0], 3, "equal length"),
        ([[0, 1]], [0, 1], 3, "1-D"),
        ([0, 3], [0, 1], 3, "true label"),
        ([0, 1], [0, -1], 3, "predicted label"),
        ([0, 1], [0, 1], 0, "num_classes"),
    ],
)
def test_evaluate_split_rejects_invalid_metric_inputs(
    y_true: object, y_pred: object, num_classes: int, message: str
) -> None:
    with pytest.raises(EvaluationProtocolError, match=message):
        evaluate_split(y_true, y_pred, num_classes=num_classes, split="x")


def test_default_baselines_are_fresh_non_neural_instances() -> None:
    first = default_baselines()
    second = default_baselines()
    assert [baseline.name for baseline in first] == ["majority_class", "logistic_regression"]
    assert all(a is not b for a, b in zip(first, second, strict=True))
    assert not hasattr(first[0], "parameters")
    assert not hasattr(first[1], "parameters")


def test_protocol_reports_three_splits_two_baselines_and_source_only_selection(pair) -> None:
    report = evaluate_baselines(
        pair.source,
        pair.target,
        baselines=(MajorityBaseline(), LogisticRegressionBaseline(max_iter=1_000)),
        fit_seed=7,
    )

    assert report.protocol.version == "source_only_v1"
    assert report.protocol.fit_split == "source_train"
    assert report.protocol.model_selection_split == "source_val"
    assert report.protocol.refit_splits == ("source_train", "source_val")
    assert report.protocol.reported_splits == ("source_test", "target_val", "target_test")
    assert "never used for fit or model selection" in report.protocol.target_test_usage
    assert report.fit_seed == 7
    assert [baseline.baseline for baseline in report.baselines] == [
        "majority_class",
        "logistic_regression",
    ]

    expected_rows = {
        "source_test": int(pair.source.data.test_mask.sum()),
        "target_val": int(pair.target.data.val_mask.sum()),
        "target_test": int(pair.target.data.test_mask.sum()),
    }
    for baseline in report.baselines:
        assert set(baseline.metrics) == set(expected_rows)
        assert baseline.selection["fit_rows"] == int(pair.source.data.train_mask.sum())
        assert baseline.selection["validation_rows"] == int(pair.source.data.val_mask.sum())
        assert baseline.selection["refit_rows"] == int(
            (pair.source.data.train_mask | pair.source.data.val_mask).sum()
        )
        for split_name, rows in expected_rows.items():
            metrics = baseline.metrics[split_name]
            assert metrics.rows == rows
            assert 0.0 <= metrics.accuracy <= 1.0
            assert 0.0 <= metrics.balanced_accuracy <= 1.0
            assert 0.0 <= metrics.macro_f1 <= 1.0
            assert len(metrics.per_class_f1) == len(metrics.class_support) == 3
            assert sum(metrics.class_support) == rows
            assert sum(sum(row) for row in metrics.confusion_matrix) == rows

    payload = json.loads(json.dumps(report.to_dict()))
    assert payload["protocol"]["version"] == "source_only_v1"
    assert payload["baselines"][1]["selection"]["selected_hyperparameters"]["C"] in (
        0.01,
        0.1,
        1.0,
        10.0,
    )


def test_protocol_passes_only_source_data_to_fit(pair) -> None:
    spy = _FitSpyBaseline()
    report = evaluate_baselines(pair.source, pair.target, baselines=(spy,), fit_seed=3)

    assert spy.fit_argument is pair.source.data
    assert spy.fit_argument is not pair.target.data
    assert spy.num_classes == pair.source.spec.num_classes
    assert spy.seed == 3
    assert report.fit_seed == 3


def test_target_test_features_and_labels_cannot_change_fit_or_model_selection(pair) -> None:
    source, target = pair.source, pair.target
    target_test = target.data.test_mask
    modified_data = target.data.clone()
    modified_data.x[target_test] = modified_data.x[target_test] * 1000.0 + 7.0
    modified_data.y[target_test] = (modified_data.y[target_test] + 1) % target.spec.num_classes
    modified_target = replace(target, data=modified_data)

    original_report = evaluate_baselines(
        source,
        target,
        baselines=(MajorityBaseline(), LogisticRegressionBaseline(max_iter=1_000)),
        fit_seed=5,
    )
    modified_report = evaluate_baselines(
        source,
        modified_target,
        baselines=(MajorityBaseline(), LogisticRegressionBaseline(max_iter=1_000)),
        fit_seed=5,
    )

    for original, modified in zip(
        original_report.baselines, modified_report.baselines, strict=True
    ):
        assert original.baseline == modified.baseline
        assert original.selection == modified.selection
        assert original.metrics["source_test"] == modified.metrics["source_test"]
        assert original.metrics["target_val"] == modified.metrics["target_val"]
        assert original.metrics["target_test"].rows == modified.metrics["target_test"].rows
    assert original_report.fit_seed == modified_report.fit_seed
    # Only the final target-test metric may differ.
    assert (
        original_report.baselines[0].metrics["target_test"]
        != modified_report.baselines[0].metrics["target_test"]
    )


def test_target_validation_is_reported_but_not_used_for_logistic_selection(pair) -> None:
    source, target = pair.source, pair.target
    original = evaluate_baselines(
        source,
        target,
        baselines=(LogisticRegressionBaseline(max_iter=1_000),),
        fit_seed=2,
    )
    modified_data = target.data.clone()
    modified_data.y[modified_data.val_mask] = (
        modified_data.y[modified_data.val_mask] + 1
    ) % target.spec.num_classes
    modified = evaluate_baselines(
        source,
        replace(target, data=modified_data),
        baselines=(LogisticRegressionBaseline(max_iter=1_000),),
        fit_seed=2,
    )

    assert original.baselines[0].selection == modified.baselines[0].selection
    assert (
        original.baselines[0].metrics["target_test"] == modified.baselines[0].metrics["target_test"]
    )
    assert (
        original.baselines[0].metrics["target_val"] != modified.baselines[0].metrics["target_val"]
    )


def test_incompatible_pair_is_rejected_before_any_baseline_is_fitted(pair) -> None:
    incompatible_target = replace(
        pair.target,
        spec=replace(pair.target.spec, label_schema="different-label-space"),
    )
    spy = _ExplodingBaseline()

    with pytest.raises(EvaluationProtocolError, match="Label semantics"):
        evaluate_baselines(pair.source, incompatible_target, baselines=(spy,))
    assert spy.fitted is False


def test_protocol_requires_at_least_one_baseline_and_valid_seed(pair) -> None:
    with pytest.raises(EvaluationProtocolError, match="At least one baseline"):
        evaluate_baselines(pair.source, pair.target, baselines=())
    with pytest.raises(ValueError, match="seed"):
        evaluate_baselines(pair.source, pair.target, baselines=(MajorityBaseline(),), fit_seed=-1)


def test_protocol_rejects_empty_or_non_boolean_evaluation_mask(pair) -> None:
    broken_data = pair.target.data.clone()
    broken_data.test_mask.fill_(False)
    with pytest.raises(EvaluationProtocolError, match="at least one node"):
        evaluate_baselines(
            pair.source,
            replace(pair.target, data=broken_data),
            baselines=(MajorityBaseline(),),
        )
    broken_data = pair.target.data.clone()
    broken_data.test_mask = broken_data.test_mask.to(torch.int64)
    with pytest.raises(EvaluationProtocolError, match="Boolean test_mask"):
        evaluate_baselines(
            pair.source,
            replace(pair.target, data=broken_data),
            baselines=(MajorityBaseline(),),
        )


def test_protocol_is_reproducible_with_same_seed_and_baselines(pair) -> None:
    def run():
        return evaluate_baselines(
            pair.source,
            pair.target,
            baselines=(MajorityBaseline(), LogisticRegressionBaseline(max_iter=1_000)),
            fit_seed=11,
        )

    assert run().to_dict() == run().to_dict()
    assert (
        run().to_dict()
        != evaluate_baselines(
            pair.source,
            pair.target,
            baselines=(MajorityBaseline(), LogisticRegressionBaseline(max_iter=1_000)),
            fit_seed=12,
        ).to_dict()
    )
