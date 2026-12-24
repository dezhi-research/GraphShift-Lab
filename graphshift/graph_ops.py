"""Explicit edge semantics shared by data loading, statistics, and plotting.

All structural operations in Stage 1 use a *simple graph* interpretation:
parallel edges are collapsed and every remaining edge is unique. Whether
reciprocal arcs are one undirected edge or two directed arcs, and whether
self-loops contribute, is always controlled by explicit arguments.
"""

from __future__ import annotations

import torch


def _as_edge_index(edge_index: torch.Tensor) -> torch.Tensor:
    if not isinstance(edge_index, torch.Tensor):
        raise ValueError("edge_index must be a torch.Tensor with shape [2, num_edges].")
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError("edge_index must have shape [2, num_edges].")
    if edge_index.is_floating_point() or edge_index.is_complex() or edge_index.dtype == torch.bool:
        raise ValueError("edge_index must contain integer node indices.")
    return edge_index.detach().to(device="cpu", dtype=torch.long).contiguous()


def canonical_edges(
    edge_index: torch.Tensor,
    num_nodes: int,
    *,
    directed: bool,
    include_self_loops: bool,
) -> torch.Tensor:
    """Return the unique canonical edge list for the requested structural view.

    Args:
        edge_index: Tensor of shape ``[2, num_edges]`` with ``src`` and ``dst``.
        num_nodes: Number of nodes in the graph; valid node IDs are ``0..n-1``.
        directed: If ``True``, ``(u, v)`` and ``(v, u)`` are distinct arcs. If
            ``False``, each unordered pair is represented once with ``u <= v``.
        include_self_loops: If ``False``, edges with ``u == v`` are removed.

    Returns:
        A sorted, duplicate-free tensor of shape ``[2, canonical_edges]`` on CPU.

    Raises:
        ValueError: If the tensor shape/dtype is invalid, ``num_nodes`` is
            negative, or an endpoint lies outside ``[0, num_nodes)``.
    """

    if isinstance(num_nodes, bool) or not isinstance(num_nodes, int) or num_nodes < 0:
        raise ValueError("num_nodes must be a non-negative integer.")

    edges = _as_edge_index(edge_index)
    if edges.numel() == 0:
        return edges

    if int(edges.min()) < 0 or int(edges.max()) >= num_nodes:
        raise ValueError("edge_index contains a node ID outside [0, num_nodes).")

    if not include_self_loops:
        edges = edges[:, edges[0] != edges[1]]
    if not directed:
        edges = torch.stack((torch.minimum(edges[0], edges[1]), torch.maximum(edges[0], edges[1])))
    return torch.unique(edges, dim=1, sorted=True)


def normalize_edge_index(
    edge_index: torch.Tensor,
    num_nodes: int,
    *,
    directed: bool,
    include_self_loops: bool,
) -> torch.Tensor:
    """Normalize edges for storage while preserving the declared graph model.

    Undirected graphs store both arcs, following PyTorch Geometric's adjacency
    convention, so ``Data.is_undirected()`` is ``True``. Directed graphs keep
    one canonical arc per ordered pair. Duplicate edges and excluded
    self-loops are removed in both cases.
    """

    canonical = canonical_edges(
        edge_index,
        num_nodes,
        directed=directed,
        include_self_loops=include_self_loops,
    )
    if directed or canonical.numel() == 0:
        return canonical
    reciprocal = torch.cat((canonical, canonical.flip(0)), dim=1)
    return torch.unique(reciprocal, dim=1, sorted=True)


def degree_vector(
    edge_index: torch.Tensor,
    num_nodes: int,
    *,
    directed: bool,
    include_self_loops: bool,
) -> torch.Tensor:
    """Return total degree per node under a simple-graph interpretation.

    For an undirected graph each non-loop edge contributes one to both
    endpoints. For a directed graph total degree is ``in-degree + out-degree``.
    A retained self-loop contributes two in either view. Parallel edges never
    inflate the result.
    """

    edges = canonical_edges(
        edge_index,
        num_nodes,
        directed=directed,
        include_self_loops=include_self_loops,
    )
    degrees = torch.zeros(num_nodes, dtype=torch.long)
    if edges.numel() == 0:
        return degrees
    ones = torch.ones(edges.shape[1], dtype=torch.long)
    degrees.index_add_(0, edges[0], ones)
    degrees.index_add_(0, edges[1], ones)
    return degrees
