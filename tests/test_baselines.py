"""Non-neural source-only baselines and their model-selection records."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch
from torch_geometric.data import Data

from graphshift.models import LogisticRegressionBaseline, MajorityBaseline
from tests.helpers import make_data


def _with_masks(data: Data, train: list[int], val: list[int], test: list[int]) -> Data:
    def mask(indices: list[int]) -> torch.Tensor:
        result = torch.zeros(data.num_nodes, dtype=torch.bool)
        result[indices] = True
        return result

    data.train_mask = mask(train)
    data.val_mask = mask(val)
    data.test_mask = mask(test)
    return data


def _learnable_source() -> Data:
    labels = [index % 3 for index in range(30)]
    data = make_data(30, 3, labels=labels)
    x = torch.zeros((30, 3), dtype=torch.float32)
    x[torch.arange(30), torch.tensor(labels)] = 2.0
    data.x = x + torch.linspace(0.0, 0.02, 90).reshape(30, 3)
    return _with_masks(
        data,
        train=list(range(18)),
        val=list(range(18, 24)),
        test=list(range(24, 30)),
    )


def test_majority_baseline_selects_on_train_then_refits_on_train_plus_val() -> None:
    labels = [0, 0, 1, 1, 1, 2]
    data = _with_masks(
        make_data(6, 2, labels=labels),
        train=[0, 1, 2, 3],
        val=[4],
        test=[5],
    )
    baseline = MajorityBaseline().fit(data, num_classes=3, seed=0)

    assert baseline.selected_class_ == 1
    assert baseline.train_majority_class_ == 0
    assert baseline.fit_rows_ == 4
    assert baseline.validation_rows_ == 1
    assert baseline.refit_rows_ == 5
    assert baseline.selection_macro_f1_ == pytest.approx(0.0)
    assert baseline.predict(make_data(3, 2).x).tolist() == [1, 1, 1]

    record = baseline.selection_record()
    assert record["selected_hyperparameters"] == {"majority_class": 1}
    assert record["train_majority_class"] == 0
    assert record["source_val_macro_f1"] == 0.0
    assert json.loads(json.dumps(record)) == record


def test_majority_baseline_predict_and_record_require_fit() -> None:
    baseline = MajorityBaseline()
    with pytest.raises(RuntimeError, match="fitted"):
        baseline.predict(make_data(2, 2).x)
    with pytest.raises(RuntimeError, match="fitted"):
        baseline.selection_record()
    with pytest.raises(ValueError, match="2-D"):
        MajorityBaseline().fit(
            _with_masks(make_data(4, 2, labels=[0, 1, 0, 1]), [0, 1], [2], [3]),
            num_classes=2,
        ).predict(torch.ones(2))


def test_logistic_baseline_selects_c_on_source_val_and_refits_on_source_train_val() -> None:
    data = _learnable_source()
    baseline = LogisticRegressionBaseline(c_values=(0.01, 1.0, 10.0), max_iter=1_000)
    fitted = baseline.fit(data, num_classes=3, seed=7)

    assert fitted is baseline
    assert baseline.selected_c_ in (0.01, 1.0, 10.0)
    assert baseline.fit_rows_ == 18
    assert baseline.validation_rows_ == 6
    assert baseline.refit_rows_ == 24
    assert baseline.selection_macro_f1_ == pytest.approx(1.0)
    assert baseline.selection_macro_f1_ == pytest.approx(
        max(candidate["source_val_macro_f1"] for candidate in baseline.selection_candidates_)
    )
    assert [candidate["C"] for candidate in baseline.selection_candidates_] == [0.01, 1.0, 10.0]

    predictions = baseline.predict(data.x[data.test_mask])
    assert predictions.shape == (6,)
    assert predictions.dtype == np.int64
    assert predictions.tolist() == data.y[data.test_mask].tolist()

    record = baseline.selection_record()
    assert record["selected_hyperparameters"] == {"C": baseline.selected_c_}
    assert record["fit_rows"] == 18
    assert record["validation_rows"] == 6
    assert record["refit_rows"] == 24
    assert len(record["candidates"]) == 3
    assert json.loads(json.dumps(record)) == record


def test_logistic_baseline_ties_keep_the_earlier_more_regularized_c() -> None:
    data = _learnable_source()
    baseline = LogisticRegressionBaseline(c_values=(0.1, 1.0, 10.0), max_iter=1_000).fit(
        data, num_classes=3, seed=0
    )
    candidates = baseline.selection_candidates_

    best_score = max(candidate["source_val_macro_f1"] for candidate in candidates)
    expected = next(c["C"] for c in candidates if c["source_val_macro_f1"] == best_score)
    assert baseline.selected_c_ == expected


def test_logistic_baseline_predict_and_record_require_fit() -> None:
    baseline = LogisticRegressionBaseline()
    with pytest.raises(RuntimeError, match="fitted"):
        baseline.predict(make_data(2, 2).x)
    with pytest.raises(RuntimeError, match="fitted"):
        baseline.selection_record()


@pytest.mark.parametrize(
    "overrides",
    [
        {"c_values": ()},
        {"c_values": (0.0, 1.0)},
        {"c_values": (-1.0,)},
        {"c_values": (float("nan"),)},
        {"c_values": (True,)},
        {"max_iter": 0},
        {"max_iter": True},
    ],
)
def test_logistic_baseline_configuration_validation(overrides: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        LogisticRegressionBaseline(**overrides)  # type: ignore[arg-type]


def test_logistic_baseline_reads_only_source_train_and_val_labels_during_fit() -> None:
    data = _learnable_source()
    original = data.clone()
    changed = data.clone()
    changed.y[changed.test_mask] = (changed.y[changed.test_mask] + 1) % 3
    changed.x[changed.test_mask] = changed.x[changed.test_mask] * 100.0

    first = LogisticRegressionBaseline(max_iter=1_000).fit(original, num_classes=3, seed=3)
    second = LogisticRegressionBaseline(max_iter=1_000).fit(changed, num_classes=3, seed=3)

    assert first.selection_record() == second.selection_record()
    assert torch.equal(
        torch.tensor(first.predict(original.x)),
        torch.tensor(second.predict(original.x)),
    )


def test_baselines_reject_bad_masks_labels_and_num_classes() -> None:
    data = _learnable_source()
    for name in ("train_mask", "val_mask"):
        broken = data.clone()
        setattr(broken, name, getattr(broken, name).to(torch.int64))
        with pytest.raises(ValueError, match="torch.bool"):
            MajorityBaseline().fit(broken, num_classes=3)
        with pytest.raises(ValueError, match="torch.bool"):
            LogisticRegressionBaseline(max_iter=100).fit(broken, num_classes=3)

    overlap = data.clone()
    overlap.val_mask[0] = True
    with pytest.raises(ValueError, match="disjoint"):
        MajorityBaseline().fit(overlap, num_classes=3)
    with pytest.raises(ValueError, match="disjoint"):
        LogisticRegressionBaseline(max_iter=100).fit(overlap, num_classes=3)

    bad_labels = data.clone()
    bad_labels.y[bad_labels.train_mask] = 9
    with pytest.raises(ValueError, match="outside"):
        MajorityBaseline().fit(bad_labels, num_classes=3)
    with pytest.raises(ValueError, match="outside"):
        LogisticRegressionBaseline(max_iter=100).fit(bad_labels, num_classes=3)

    with pytest.raises(ValueError, match="num_classes"):
        MajorityBaseline().fit(data, num_classes=0)
    with pytest.raises(ValueError, match="num_classes"):
        LogisticRegressionBaseline(max_iter=100).fit(data, num_classes=0)

    for baseline in (MajorityBaseline(), LogisticRegressionBaseline(max_iter=100)):
        with pytest.raises(ValueError, match="seed"):
            baseline.fit(data, num_classes=3, seed=-1)


def test_baseline_rejects_empty_mask() -> None:
    data = _learnable_source()
    data.val_mask.fill_(False)
    with pytest.raises(ValueError, match="at least one node"):
        MajorityBaseline().fit(data, num_classes=3)
    with pytest.raises(ValueError, match="at least one node"):
        LogisticRegressionBaseline(max_iter=100).fit(data, num_classes=3)


def test_logistic_baseline_rejects_nonfinite_features() -> None:
    data = _learnable_source()
    data.x[0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        LogisticRegressionBaseline(max_iter=100).fit(data, num_classes=3)
    fitted_data = _learnable_source()
    baseline = LogisticRegressionBaseline(max_iter=1_000).fit(fitted_data, num_classes=3)
    bad_features = fitted_data.x.clone()
    bad_features[0, 0] = float("inf")
    with pytest.raises(ValueError, match="finite"):
        baseline.predict(bad_features)
