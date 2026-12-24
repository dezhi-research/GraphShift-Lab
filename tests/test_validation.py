"""Graph integrity checks and schema-level source/target compatibility."""

from __future__ import annotations

from dataclasses import replace
from itertools import combinations
from pathlib import Path

import pytest
import torch
from torch_geometric.data import Data

from graphshift.data import (
    DatasetBundle,
    DatasetRepository,
    GraphValidationError,
    Provenance,
    check_domain_compatibility,
    load_domain_pair,
    validate_graph_data,
)
from graphshift.data.catalog import get_spec
from graphshift.data.validation import ensure_valid_graph
from tests.helpers import make_data


def test_valid_graph_with_masks_has_no_errors() -> None:
    data = make_data(5, 2, edges=[(0, 1), (1, 2), (1, 2)], with_masks=True)
    assert validate_graph_data(data, expected_num_classes=2, require_masks=True) == []


def test_duplicate_edges_and_unordered_duplicates_are_valid_raw_input() -> None:
    data = make_data(4, 2, edges=[(0, 1), (0, 1), (1, 0), (3, 3)])
    assert validate_graph_data(data) == []


def test_missing_optional_masks_only_fail_when_required() -> None:
    data = make_data(4, 2, edges=[(0, 1)])
    assert validate_graph_data(data) == []
    errors = validate_graph_data(data, require_masks=True)
    assert len(errors) == 3
    assert all("required" in error for error in errors)


def test_empty_graph_is_rejected_by_dataset_validation() -> None:
    data = make_data(0, 3)
    errors = validate_graph_data(data)
    assert errors == ["A dataset graph must contain at least one node."]


@pytest.mark.parametrize("field,value", [("x", [1, 2, 3]), ("y", None), ("edge_index", None)])
def test_missing_or_wrongly_typed_required_fields_are_reported(field: str, value: object) -> None:
    data = make_data(4, 2, edges=[(0, 1)])
    setattr(data, field, value)
    assert validate_graph_data(data)


def test_feature_shape_and_dtype_errors_are_reported() -> None:
    one_dimensional = make_data(4, 2)
    one_dimensional.x = one_dimensional.x[:, 0]
    assert "2-D tensor" in validate_graph_data(one_dimensional)[0]

    integer_features = make_data(4, 2)
    integer_features.x = torch.ones((4, 2), dtype=torch.long)
    assert any("floating-point" in error for error in validate_graph_data(integer_features))


def test_label_length_type_and_range_errors_are_reported() -> None:
    wrong_length = make_data(4, 2)
    wrong_length.y = torch.tensor([0, 1, 0])
    assert any("length num_nodes" in error for error in validate_graph_data(wrong_length))

    float_labels = make_data(4, 2)
    float_labels.y = torch.tensor([0.0, 1.0, 0.0, 1.0])
    assert any("integer class indices" in error for error in validate_graph_data(float_labels))

    negative_labels = make_data(4, 2, labels=[0, -1, 0, 1])
    assert any("negative" in error for error in validate_graph_data(negative_labels))

    too_many_classes = make_data(4, 2, labels=[0, 1, 2, 3])
    assert not any(
        "outside" in error
        for error in validate_graph_data(too_many_classes, expected_num_classes=4)
    )
    assert any(
        "outside [0, 2]" in error
        for error in validate_graph_data(too_many_classes, expected_num_classes=3)
    )


def test_invalid_edge_shape_dtype_and_node_range_are_reported() -> None:
    wrong_shape = make_data(4, 2)
    wrong_shape.edge_index = torch.tensor([[0], [1], [2]], dtype=torch.long)
    assert any("shape [2, num_edges]" in error for error in validate_graph_data(wrong_shape))

    float_edges = make_data(4, 2)
    float_edges.edge_index = torch.tensor([[0.0], [1.0]])
    assert any("integer node indices" in error for error in validate_graph_data(float_edges))

    out_of_range = make_data(4, 2, edges=[(0, 4)])
    assert any("outside [0, num_nodes)" in error for error in validate_graph_data(out_of_range))

    negative = make_data(4, 2, edges=[(-1, 0)])
    assert any("outside [0, num_nodes)" in error for error in validate_graph_data(negative))


def test_mask_shape_dtype_empty_and_overlap_errors_are_reported() -> None:
    data = make_data(4, 2, with_masks=True)
    data.train_mask = data.train_mask.to(torch.int64)
    errors = validate_graph_data(data)
    assert any("dtype torch.bool" in error for error in errors)

    data = make_data(4, 2, with_masks=True)
    data.test_mask = torch.zeros(4, dtype=torch.bool)
    assert any("at least one node" in error for error in validate_graph_data(data))

    data = make_data(4, 2, with_masks=True)
    data.val_mask[0] = True
    assert any("train_mask and val_mask overlap" in error for error in validate_graph_data(data))

    data = make_data(4, 2, with_masks=True)
    data.val_mask = torch.tensor([True, False])
    assert any("shape [num_nodes]" in error for error in validate_graph_data(data))


def test_ensure_valid_graph_raises_the_same_reasons() -> None:
    data = make_data(4, 2, edges=[(0, 9)])
    with pytest.raises(GraphValidationError, match="outside"):
        ensure_valid_graph(data)


def _bundle_with_spec(bundle: DatasetBundle, spec: object) -> DatasetBundle:
    return DatasetBundle(spec=spec, data=bundle.data, provenance=bundle.provenance)  # type: ignore[arg-type]


def test_default_synthetic_pair_passes_every_compatibility_check(tmp_path: Path) -> None:
    repository = DatasetRepository(raw_dir=tmp_path / "raw", cache_dir=tmp_path / "cache")
    pair = load_domain_pair("synthetic-source", "synthetic-target", repository=repository)
    report = check_domain_compatibility(pair.source, pair.target)

    assert report.compatible
    assert report.failed_checks == ()
    assert [check.key for check in report.checks] == [
        "task",
        "feature_dimension",
        "feature_semantics",
        "label_count",
        "label_semantics",
    ]
    assert all(check.passed for check in report.checks)


def test_equal_shapes_and_class_counts_do_not_override_label_semantics(tmp_path: Path) -> None:
    repository = DatasetRepository(raw_dir=tmp_path / "raw", cache_dir=tmp_path / "cache")
    pair = load_domain_pair("synthetic-source", "synthetic-target", repository=repository)
    mismatched_spec = replace(pair.target.spec, label_schema="different-label-space")
    report = check_domain_compatibility(
        pair.source,
        _bundle_with_spec(pair.target, mismatched_spec),
    )

    assert not report.compatible
    assert [check.key for check in report.failed_checks] == ["label_semantics"]
    assert all(check.passed for check in report.checks if check.key != "label_semantics")
    assert "Equal class counts alone" in report.failed_checks[0].detail


def test_different_feature_semantics_fails_despite_matching_dimensions(tmp_path: Path) -> None:
    repository = DatasetRepository(raw_dir=tmp_path / "raw", cache_dir=tmp_path / "cache")
    pair = load_domain_pair("synthetic-source", "synthetic-target", repository=repository)
    mismatched_spec = replace(pair.target.spec, feature_schema="different-feature-space")
    report = check_domain_compatibility(
        pair.source,
        _bundle_with_spec(pair.target, mismatched_spec),
    )

    assert not report.compatible
    assert [check.key for check in report.failed_checks] == ["feature_semantics"]


def test_different_task_fails(tmp_path: Path) -> None:
    repository = DatasetRepository(raw_dir=tmp_path / "raw", cache_dir=tmp_path / "cache")
    pair = load_domain_pair("synthetic-source", "synthetic-target", repository=repository)
    mismatched_spec = replace(pair.target.spec, task="link_prediction")
    report = check_domain_compatibility(
        pair.source,
        _bundle_with_spec(pair.target, mismatched_spec),
    )

    assert not report.compatible
    assert [check.key for check in report.failed_checks] == ["task"]


def test_unsupported_matching_task_fails_the_stage1_task_check() -> None:
    source_spec = replace(get_spec("synthetic-source"), task="graph_regression")
    target_spec = replace(get_spec("synthetic-target"), task="graph_regression")
    source = DatasetBundle(spec=source_spec, data=Data(), provenance=Provenance("test", 0, "test"))
    target = DatasetBundle(spec=target_spec, data=Data(), provenance=Provenance("test", 0, "test"))

    report = check_domain_compatibility(source, target)

    assert not report.compatible
    assert [check.key for check in report.failed_checks] == ["task"]
    assert "does not treat as a supported transfer task" in report.failed_checks[0].detail


@pytest.mark.parametrize(
    "source_key,target_key", list(combinations(["cora", "citeseer", "pubmed"], 2))
)
def test_any_pair_of_real_planetoid_datasets_fails_contract_checks(
    source_key: str, target_key: str
) -> None:
    source_spec = get_spec(source_key)
    target_spec = get_spec(target_key)
    source = DatasetBundle(
        spec=source_spec, data=Data(), provenance=Provenance("planetoid", 0, "test")
    )
    target = DatasetBundle(
        spec=target_spec, data=Data(), provenance=Provenance("planetoid", 0, "test")
    )

    report = check_domain_compatibility(source, target)
    failed = {check.key for check in report.failed_checks}

    assert not report.compatible
    assert "task" not in failed
    assert {"feature_dimension", "feature_semantics", "label_count", "label_semantics"} <= failed
    assert "No feature adapter is implemented" in next(
        check.detail for check in report.checks if check.key == "feature_dimension"
    )


@pytest.mark.parametrize("synthetic_key", ["synthetic-source", "synthetic-target"])
def test_synthetic_and_real_domains_are_not_automatically_compatible(synthetic_key: str) -> None:
    source = DatasetBundle(
        spec=get_spec(synthetic_key), data=Data(), provenance=Provenance("synthetic", 0, "test")
    )
    target = DatasetBundle(
        spec=get_spec("cora"), data=Data(), provenance=Provenance("planetoid", 0, "test")
    )
    report = check_domain_compatibility(source, target)
    assert not report.compatible
    assert {"feature_dimension", "feature_semantics", "label_semantics"} <= {
        check.key for check in report.failed_checks
    }
