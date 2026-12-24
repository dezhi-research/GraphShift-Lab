"""Structural and label statistics under explicit simple-graph semantics."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import pandas as pd
import torch
from torch_geometric.data import Data

from graphshift.graph_ops import canonical_edges, degree_vector

if TYPE_CHECKING:
    from graphshift.data.repository import DatasetBundle


@dataclass(frozen=True, slots=True)
class GraphStatistics:
    """Full-graph statistics; no visualization sampling is applied here.

    ``average_degree`` is the mean *total* degree. For undirected graphs a
    non-loop edge contributes one to each endpoint; for directed graphs total
    degree is in-degree plus out-degree. A retained self-loop contributes two
    in either view. Therefore ``average_degree == 2 * num_edges / num_nodes``
    whenever the graph has at least one node.
    """

    num_nodes: int
    num_edges: int
    num_features: int
    num_classes: int
    average_degree: float
    density: float
    max_degree: int
    mean_in_degree: float | None
    mean_out_degree: float | None


def compute_statistics(
    data: Data,
    *,
    directed: bool = False,
    include_self_loops: bool = False,
    num_classes: int | None = None,
) -> GraphStatistics:
    """Compute full-graph statistics for a PyG ``Data`` object on CPU.

    Duplicate edges never inflate counts because every calculation starts from
    :func:`graphshift.graph_ops.canonical_edges`. For an undirected view,
    reciprocal arcs represent one edge. Density denominators are ``n(n-1)/2``
    for simple undirected graphs, ``n(n-1)`` for loop-free directed graphs, and
    include the ``n`` diagonal entries when ``include_self_loops=True``.
    Empty graphs return zero nodes/edges and zero-valued ratios.
    """

    x = getattr(data, "x", None)
    y = getattr(data, "y", None)
    edge_index = getattr(data, "edge_index", None)
    if not isinstance(x, torch.Tensor) or x.ndim != 2:
        raise ValueError("x must be a 2-D tensor with shape [num_nodes, num_features].")
    if not isinstance(y, torch.Tensor) or y.ndim != 1 or y.numel() != x.shape[0]:
        raise ValueError("y must be a 1-D tensor whose length equals num_nodes.")
    if not isinstance(edge_index, torch.Tensor):
        raise ValueError("edge_index must be a tensor with shape [2, num_edges].")
    if isinstance(num_classes, bool) or (num_classes is not None and num_classes < 0):
        raise ValueError("num_classes must be a non-negative integer or None.")

    labels = y.detach().to(device="cpu")
    if labels.numel():
        if labels.is_floating_point() or labels.is_complex() or labels.dtype == torch.bool:
            raise ValueError("y must contain integer class indices.")
        if int(labels.min()) < 0:
            raise ValueError("y contains a negative class index.")
        observed_classes = int(labels.max().item()) + 1
    else:
        observed_classes = 0
    if num_classes is not None and labels.numel() and int(labels.max()) >= num_classes:
        raise ValueError("y contains a class index outside [0, num_classes).")
    class_count = num_classes if num_classes is not None else observed_classes

    num_nodes = int(x.shape[0])
    edges = canonical_edges(
        edge_index,
        num_nodes,
        directed=directed,
        include_self_loops=include_self_loops,
    )
    num_edges = int(edges.shape[1])
    degrees = degree_vector(
        edge_index,
        num_nodes,
        directed=directed,
        include_self_loops=include_self_loops,
    )

    if num_nodes:
        average_degree = float(degrees.to(torch.float64).mean().item())
        max_degree = int(degrees.max().item())
    else:
        average_degree = 0.0
        max_degree = 0

    if directed:
        in_degree = torch.zeros(num_nodes, dtype=torch.long)
        out_degree = torch.zeros(num_nodes, dtype=torch.long)
        if num_edges:
            ones = torch.ones(num_edges, dtype=torch.long)
            out_degree.index_add_(0, edges[0], ones)
            in_degree.index_add_(0, edges[1], ones)
        mean_in_degree = float(in_degree.to(torch.float64).mean().item()) if num_nodes else 0.0
        mean_out_degree = float(out_degree.to(torch.float64).mean().item()) if num_nodes else 0.0
    else:
        mean_in_degree = None
        mean_out_degree = None

    if num_nodes == 0:
        density = 0.0
    elif directed:
        possible_edges = (
            num_nodes * num_nodes if include_self_loops else num_nodes * (num_nodes - 1)
        )
        density = num_edges / possible_edges if possible_edges else 0.0
    else:
        possible_edges = (
            num_nodes * (num_nodes + 1) // 2
            if include_self_loops
            else num_nodes * (num_nodes - 1) // 2
        )
        density = num_edges / possible_edges if possible_edges else 0.0

    return GraphStatistics(
        num_nodes=num_nodes,
        num_edges=num_edges,
        num_features=int(x.shape[1]),
        num_classes=int(class_count),
        average_degree=average_degree,
        density=float(density),
        max_degree=max_degree,
        mean_in_degree=mean_in_degree,
        mean_out_degree=mean_out_degree,
    )


def summarize_bundle(bundle: DatasetBundle) -> GraphStatistics:
    """Compute full-graph statistics using the dataset's declared graph model."""

    return compute_statistics(
        bundle.data,
        directed=bundle.spec.directed,
        include_self_loops=bundle.spec.include_self_loops,
        num_classes=bundle.spec.num_classes,
    )


def degree_distribution(
    edge_index: torch.Tensor,
    num_nodes: int,
    *,
    directed: bool = False,
    include_self_loops: bool = False,
) -> pd.DataFrame:
    """Return counts and shares for every total degree from zero to the maximum."""

    if isinstance(num_nodes, bool) or not isinstance(num_nodes, int) or num_nodes < 0:
        raise ValueError("num_nodes must be a non-negative integer.")
    if num_nodes == 0:
        return pd.DataFrame(
            {
                "degree": pd.Series(dtype="int64"),
                "count": pd.Series(dtype="int64"),
                "share": pd.Series(dtype="float64"),
            }
        )

    degrees = degree_vector(
        edge_index,
        num_nodes,
        directed=directed,
        include_self_loops=include_self_loops,
    )
    counts = torch.bincount(degrees, minlength=int(degrees.max().item()) + 1)
    return pd.DataFrame(
        {
            "degree": list(range(counts.numel())),
            "count": counts.tolist(),
            "share": (counts.to(torch.float64) / num_nodes).tolist(),
        }
    )


def class_distribution(
    y: torch.Tensor | Sequence[int],
    num_classes: int,
    *,
    label_names: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Return full-graph class counts and shares with optional semantic names."""

    if isinstance(num_classes, bool) or not isinstance(num_classes, int) or num_classes < 0:
        raise ValueError("num_classes must be a non-negative integer.")
    labels = torch.as_tensor(y).detach().to(device="cpu")
    if labels.ndim != 1:
        raise ValueError("y must be 1-D.")
    if labels.is_floating_point() or labels.is_complex() or labels.dtype == torch.bool:
        raise ValueError("y must contain integer class indices.")
    labels = labels.to(torch.long)
    if labels.numel() and (int(labels.min()) < 0 or int(labels.max()) >= num_classes):
        raise ValueError("y contains a class index outside [0, num_classes).")
    if label_names is not None and len(label_names) != num_classes:
        raise ValueError("label_names must contain num_classes entries.")
    names = (
        list(label_names) if label_names is not None else [f"Class {i}" for i in range(num_classes)]
    )

    if labels.numel():
        counts = torch.bincount(labels, minlength=num_classes).tolist()
    else:
        counts = [0] * num_classes
    total = int(labels.numel())
    return pd.DataFrame(
        {
            "class_index": list(range(num_classes)),
            "label": names,
            "count": counts,
            "share": [count / total if total else 0.0 for count in counts],
        }
    )


def comparison_table(source: GraphStatistics, target: GraphStatistics) -> pd.DataFrame:
    """Build a display-ready full-statistics comparison with signed differences."""

    rows: list[tuple[str, str, str, str]] = [
        (
            "Nodes",
            f"{source.num_nodes:,}",
            f"{target.num_nodes:,}",
            f"{target.num_nodes - source.num_nodes:+,}",
        ),
        (
            "Edges (structural view)",
            f"{source.num_edges:,}",
            f"{target.num_edges:,}",
            f"{target.num_edges - source.num_edges:+,}",
        ),
        (
            "Features",
            f"{source.num_features:,}",
            f"{target.num_features:,}",
            f"{target.num_features - source.num_features:+,}",
        ),
        (
            "Classes",
            f"{source.num_classes:,}",
            f"{target.num_classes:,}",
            f"{target.num_classes - source.num_classes:+,}",
        ),
        (
            "Average degree",
            f"{source.average_degree:.3f}",
            f"{target.average_degree:.3f}",
            f"{target.average_degree - source.average_degree:+.3f}",
        ),
        (
            "Density",
            f"{source.density:.6f}",
            f"{target.density:.6f}",
            f"{target.density - source.density:+.6f}",
        ),
    ]
    return pd.DataFrame(rows, columns=["Metric", "Source", "Target", "Delta (target - source)"])
