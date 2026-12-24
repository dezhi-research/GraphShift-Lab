"""Graph integrity checks and task-level source/target compatibility."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from torch_geometric.data import Data

    from graphshift.data.repository import DatasetBundle


class GraphValidationError(ValueError):
    """Raised when a graph violates the Stage 1 dataset contract."""


def validate_graph_data(
    data: Data,
    *,
    expected_num_classes: int | None = None,
    require_masks: bool = False,
) -> list[str]:
    """Return human-readable contract violations for a PyG ``Data`` graph.

    Required fields are ``x``, ``edge_index``, and ``y``. When present,
    ``train_mask``, ``val_mask``, and ``test_mask`` must be non-empty Boolean
    vectors of length ``num_nodes``; together they must be pairwise disjoint.
    Edge duplication and self-loops are accepted here because normalization
    happens after raw Planetoid data is validated.
    """

    errors: list[str] = []
    x = getattr(data, "x", None)
    if not isinstance(x, torch.Tensor):
        return ["x must be a torch.Tensor with shape [num_nodes, num_features]."]
    if x.ndim != 2:
        return ["x must be a 2-D tensor with shape [num_nodes, num_features]."]
    if not x.is_floating_point():
        errors.append("x must contain floating-point node features.")

    num_nodes = int(x.shape[0])
    if num_nodes == 0:
        return [*errors, "A dataset graph must contain at least one node."]

    y = getattr(data, "y", None)
    if not isinstance(y, torch.Tensor) or y.ndim != 1 or y.numel() != num_nodes:
        errors.append("y must be a 1-D integer tensor of length num_nodes.")
    elif y.is_floating_point() or y.is_complex() or y.dtype == torch.bool:
        errors.append("y must contain integer class indices.")
    else:
        if y.numel() and int(y.min()) < 0:
            errors.append("y contains a negative class index.")
        if expected_num_classes is not None and int(y.max()) >= expected_num_classes:
            errors.append(f"y contains a class index outside [0, {expected_num_classes - 1}].")

    edge_index = getattr(data, "edge_index", None)
    if not isinstance(edge_index, torch.Tensor):
        errors.append("edge_index must be a tensor with shape [2, num_edges].")
    elif edge_index.ndim != 2 or edge_index.shape[0] != 2:
        errors.append("edge_index must have shape [2, num_edges].")
    elif (
        edge_index.is_floating_point() or edge_index.is_complex() or edge_index.dtype == torch.bool
    ):
        errors.append("edge_index must contain integer node indices.")
    elif edge_index.numel() and (int(edge_index.min()) < 0 or int(edge_index.max()) >= num_nodes):
        errors.append("edge_index contains a node ID outside [0, num_nodes).")

    valid_masks: dict[str, torch.Tensor] = {}
    for mask_name in ("train_mask", "val_mask", "test_mask"):
        mask = getattr(data, mask_name, None)
        if mask is None:
            if require_masks:
                errors.append(f"{mask_name} is required.")
            continue
        if not isinstance(mask, torch.Tensor):
            errors.append(f"{mask_name} must be a Boolean tensor.")
        elif mask.dtype != torch.bool:
            errors.append(f"{mask_name} must have dtype torch.bool.")
        elif mask.ndim != 1 or mask.numel() != num_nodes:
            errors.append(f"{mask_name} must have shape [num_nodes].")
        elif not bool(mask.any()):
            errors.append(f"{mask_name} must contain at least one node.")
        else:
            valid_masks[mask_name] = mask.detach().to(device="cpu")

    for first, second in (
        ("train_mask", "val_mask"),
        ("train_mask", "test_mask"),
        ("val_mask", "test_mask"),
    ):
        if (
            first in valid_masks
            and second in valid_masks
            and bool((valid_masks[first] & valid_masks[second]).any())
        ):
            errors.append(f"{first} and {second} overlap.")

    return errors


def ensure_valid_graph(
    data: Data,
    *,
    expected_num_classes: int | None = None,
    require_masks: bool = False,
) -> None:
    """Raise :class:`GraphValidationError` when ``data`` is not a valid graph."""

    errors = validate_graph_data(
        data,
        expected_num_classes=expected_num_classes,
        require_masks=require_masks,
    )
    if errors:
        raise GraphValidationError("Invalid graph data: " + " ".join(errors))


@dataclass(frozen=True, slots=True)
class CompatibilityCheck:
    """One required schema-level condition for direct source-to-target transfer."""

    key: str
    label: str
    passed: bool
    detail: str


@dataclass(frozen=True, slots=True)
class CompatibilityReport:
    """Result of checking whether two domains define the same learning task.

    A passing report means the feature space, label semantics, label count, and
    task name align. It is a necessary schema-level condition, not evidence that
    a model will transfer or that performance will improve.
    """

    source_key: str
    target_key: str
    checks: tuple[CompatibilityCheck, ...]

    @property
    def compatible(self) -> bool:
        """Whether every compatibility check passed."""

        return all(check.passed for check in self.checks)

    @property
    def failed_checks(self) -> tuple[CompatibilityCheck, ...]:
        """Checks that prevent treating the pair as a direct transfer task."""

        return tuple(check for check in self.checks if not check.passed)


def check_domain_compatibility(source: DatasetBundle, target: DatasetBundle) -> CompatibilityReport:
    """Compare source and target contracts before any transfer is attempted.

    Equal tensor shapes are never sufficient. In particular, label semantics
    and feature semantics are checked independently from counts and dimensions,
    so an arbitrary pair of real citation datasets is not silently accepted.
    """

    source_spec = source.spec
    target_spec = target.spec

    task_ok = source_spec.task == target_spec.task == "node_classification"
    if task_ok:
        task_detail = "Both domains declare the supported node-classification task."
    elif source_spec.task != target_spec.task:
        task_detail = (
            f"Tasks differ: source is '{source_spec.task}', target is '{target_spec.task}'."
        )
    else:
        task_detail = (
            f"Both domains declare '{source_spec.task}', which Stage 1 does not treat as a "
            "supported transfer task."
        )

    feature_dimension_ok = source_spec.num_features == target_spec.num_features
    if feature_dimension_ok:
        feature_dimension_detail = (
            f"Both domains declare {source_spec.num_features:,} input features."
        )
    else:
        feature_dimension_detail = (
            f"Feature dimensions differ: {source_spec.num_features:,} in source versus "
            f"{target_spec.num_features:,} in target. No feature adapter is implemented."
        )

    feature_semantics_ok = source_spec.feature_schema == target_spec.feature_schema
    if feature_semantics_ok:
        feature_semantics_detail = (
            f"Both domains declare feature space '{source_spec.feature_schema}'."
        )
    else:
        feature_semantics_detail = (
            f"Feature spaces differ: '{source_spec.feature_schema}' versus "
            f"'{target_spec.feature_schema}'. Matching dimensions alone would not make "
            "their features semantically comparable."
        )

    label_count_ok = source_spec.num_classes == target_spec.num_classes
    if label_count_ok:
        label_count_detail = f"Both domains declare {source_spec.num_classes} classes."
    else:
        label_count_detail = (
            f"Class counts differ: {source_spec.num_classes} in source versus "
            f"{target_spec.num_classes} in target."
        )

    label_semantics_ok = (
        source_spec.label_schema == target_spec.label_schema
        and source_spec.label_names == target_spec.label_names
    )
    if label_semantics_ok:
        label_semantics_detail = (
            f"Both domains declare label space '{source_spec.label_schema}' with identical "
            "class names."
        )
    else:
        label_semantics_detail = (
            f"Label spaces differ: '{source_spec.label_schema}' versus "
            f"'{target_spec.label_schema}'. Equal class counts alone do not establish "
            "shared label meaning."
        )

    checks = (
        CompatibilityCheck("task", "Task", task_ok, task_detail),
        CompatibilityCheck(
            "feature_dimension",
            "Feature dimension",
            feature_dimension_ok,
            feature_dimension_detail,
        ),
        CompatibilityCheck(
            "feature_semantics",
            "Feature semantics",
            feature_semantics_ok,
            feature_semantics_detail,
        ),
        CompatibilityCheck("label_count", "Class count", label_count_ok, label_count_detail),
        CompatibilityCheck(
            "label_semantics",
            "Label semantics",
            label_semantics_ok,
            label_semantics_detail,
        ),
    )
    return CompatibilityReport(
        source_key=source_spec.key,
        target_key=target_spec.key,
        checks=checks,
    )
