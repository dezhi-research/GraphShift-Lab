"""Convert a PyG domain into deterministic, sampled graph-visualization data."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass

import networkx as nx
import pandas as pd
import torch
from torch_geometric.data import Data

from graphshift.graph_ops import canonical_edges, degree_vector
from graphshift.seeding import validate_seed

NODE_COLUMNS = ("original_id", "class_index", "class_name", "degree", "x", "y")


@dataclass(frozen=True, slots=True)
class GraphPlotData:
    """Layout-ready node and edge data plus explicit full/sample cardinalities."""

    nodes: pd.DataFrame
    edge_x: tuple[float | None, ...]
    edge_y: tuple[float | None, ...]
    total_nodes: int
    shown_nodes: int
    total_edges: int
    shown_edges: int
    sampled: bool
    directed: bool

    @property
    def degree_scope(self) -> str:
        """Whether node degrees describe the sampled induced graph or the full graph."""

        return "sampled induced subgraph" if self.sampled else "full graph"


def _empty_plot_data(total_nodes: int, total_edges: int, *, directed: bool) -> GraphPlotData:
    return GraphPlotData(
        nodes=pd.DataFrame(
            {
                "original_id": pd.Series(dtype="int64"),
                "class_index": pd.Series(dtype="int64"),
                "class_name": pd.Series(dtype="object"),
                "degree": pd.Series(dtype="int64"),
                "x": pd.Series(dtype="float64"),
                "y": pd.Series(dtype="float64"),
            }
        ),
        edge_x=(),
        edge_y=(),
        total_nodes=total_nodes,
        shown_nodes=0,
        total_edges=total_edges,
        shown_edges=0,
        sampled=False,
        directed=directed,
    )


def _layout_nodes(
    graph: nx.Graph,
    original_ids: list[int],
    *,
    seed: int,
) -> dict[int, tuple[float, float]]:
    """Lay out the edge-bearing core, then place isolated nodes in a compact tray.

    NetworkX spring layout packs disconnected components into a grid. When a
    graph has one large component plus a few isolates, that packing leaves the
    main component small in one cell. Separating isolates keeps the core
    legible while still showing every node.
    """

    isolated = [node for node in original_ids if graph.degree(node) == 0]
    connected = [node for node in original_ids if graph.degree(node) > 0]
    if not connected:
        return {
            int(node): (float(position[0]), float(position[1]))
            for node, position in nx.circular_layout(graph).items()
        }

    if len(connected) == 1:
        positions: dict[int, tuple[float, float]] = {connected[0]: (0.0, 0.0)}
    else:
        core = graph.subgraph(connected)
        raw_positions = nx.spring_layout(core, seed=seed, weight=None, iterations=50)
        positions = {
            int(node): (float(position[0]), float(position[1]))
            for node, position in raw_positions.items()
        }

    if isolated:
        columns = min(8, max(1, math.ceil(math.sqrt(len(isolated)))))
        spacing = 0.22
        bottom = min(position_y for _, position_y in positions.values()) - 0.30
        start_x = -(columns - 1) * spacing / 2
        for index, node in enumerate(isolated):
            row, column = divmod(index, columns)
            positions[int(node)] = (
                float(start_x + column * spacing),
                float(bottom - row * spacing),
            )
    return positions


def _select_bfs_nodes(
    num_nodes: int,
    edges: torch.Tensor,
    *,
    max_nodes: int,
    seed: int,
) -> torch.Tensor:
    """Select a seeded breadth-first snowball, continuing across components if needed.

    Traversal ignores arc direction so that directed domains can still produce
    a visually connected induced sample. The returned edges remain directed;
    only the traversal order is weakly connected.
    """

    neighbors: list[set[int]] = [set() for _ in range(num_nodes)]
    for source, target in edges.t().tolist():
        if source != target:
            neighbors[source].add(target)
            neighbors[target].add(source)
    adjacency = [sorted(node_neighbors) for node_neighbors in neighbors]

    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    seen = bytearray(num_nodes)
    selected: list[int] = []
    for start in torch.randperm(num_nodes, generator=generator).tolist():
        if seen[start]:
            continue
        seen[start] = 1
        queue: deque[int] = deque([start])
        while queue and len(selected) < max_nodes:
            node = queue.popleft()
            selected.append(node)
            node_neighbors = adjacency[node]
            if not node_neighbors:
                continue
            if len(node_neighbors) > 1:
                order = torch.randperm(len(node_neighbors), generator=generator).tolist()
            else:
                order = [0]
            for neighbor_index in order:
                neighbor = node_neighbors[neighbor_index]
                if not seen[neighbor]:
                    seen[neighbor] = 1
                    queue.append(neighbor)
        if len(selected) >= max_nodes:
            break
    return torch.tensor(sorted(selected), dtype=torch.long)


def prepare_graph_plot_data(
    data: Data,
    *,
    max_nodes: int = 500,
    seed: int = 42,
    directed: bool = False,
    include_self_loops: bool = False,
    label_names: Sequence[str] | None = None,
) -> GraphPlotData:
    """Build a seed-reproducible node-link layout for the dashboard.

    If ``num_nodes > max_nodes``, a seeded breadth-first snowball selects nodes,
    continuing from another unvisited node if a component is exhausted. Edges
    are the induced edges whose two endpoints were both selected. Sampled node
    degrees are computed *within that induced subgraph*, never copied from the
    full graph. The snowball is an exploratory visualization convenience, not a
    representative sample for estimation. When no sampling is needed, node
    degrees match full-graph total degree. Isolated nodes are retained and
    placed in a compact deterministic tray below the edge-bearing core. Edge
    segments are separated by ``None`` so one Plotly scatter trace can draw the
    whole graph.
    """

    if isinstance(max_nodes, bool) or not isinstance(max_nodes, int) or max_nodes < 1:
        raise ValueError("max_nodes must be a positive integer.")
    seed = validate_seed(seed)
    x = getattr(data, "x", None)
    y = getattr(data, "y", None)
    edge_index = getattr(data, "edge_index", None)
    if not isinstance(x, torch.Tensor) or x.ndim != 2:
        raise ValueError("x must be a 2-D tensor with shape [num_nodes, num_features].")
    if not isinstance(y, torch.Tensor) or y.ndim != 1 or y.numel() != x.shape[0]:
        raise ValueError("y must be a 1-D tensor whose length equals num_nodes.")
    if not isinstance(edge_index, torch.Tensor):
        raise ValueError("edge_index must be a tensor with shape [2, num_edges].")
    if y.numel() and (int(y.min()) < 0 or (y.is_floating_point() or y.dtype == torch.bool)):
        raise ValueError("y must contain non-negative integer class indices.")

    num_nodes = int(x.shape[0])
    total_edges_tensor = canonical_edges(
        edge_index,
        num_nodes,
        directed=directed,
        include_self_loops=include_self_loops,
    )
    total_edges = int(total_edges_tensor.shape[1])
    if num_nodes == 0:
        return _empty_plot_data(0, 0, directed=directed)

    labels = y.detach().to(device="cpu", dtype=torch.long)
    if label_names is not None and int(labels.max()) >= len(label_names):
        raise ValueError("label_names does not cover every class index in y.")

    if num_nodes > max_nodes:
        selected = _select_bfs_nodes(
            num_nodes,
            total_edges_tensor,
            max_nodes=max_nodes,
            seed=seed,
        )
        sampled = True
    else:
        selected = torch.arange(num_nodes, dtype=torch.long)
        sampled = False
    shown_nodes = int(selected.numel())

    flags = torch.zeros(num_nodes, dtype=torch.bool)
    flags[selected] = True
    shown_edges = total_edges_tensor[:, flags[total_edges_tensor[0]] & flags[total_edges_tensor[1]]]
    shown_edge_count = int(shown_edges.shape[1])

    graph: nx.Graph = nx.DiGraph() if directed else nx.Graph()
    original_ids = [int(node) for node in selected.tolist()]
    graph.add_nodes_from(original_ids)
    graph.add_edges_from((int(src), int(dst)) for src, dst in shown_edges.t().tolist())

    if shown_nodes == 1:
        positions = {original_ids[0]: (0.0, 0.0)}
    elif shown_edge_count == 0:
        positions = {
            int(node): (float(position[0]), float(position[1]))
            for node, position in nx.circular_layout(graph).items()
        }
    else:
        positions = _layout_nodes(graph, original_ids, seed=seed)

    remap = torch.full((num_nodes,), -1, dtype=torch.long)
    remap[selected] = torch.arange(shown_nodes, dtype=torch.long)
    local_edges = remap[shown_edges]
    shown_degrees = degree_vector(
        local_edges,
        shown_nodes,
        directed=directed,
        include_self_loops=include_self_loops,
    ).tolist()

    records: list[dict[str, object]] = []
    for local_index, original_id in enumerate(original_ids):
        class_index = int(labels[original_id].item())
        class_name = (
            str(label_names[class_index]) if label_names is not None else f"Class {class_index}"
        )
        position_x, position_y = positions[original_id]
        records.append(
            {
                "original_id": original_id,
                "class_index": class_index,
                "class_name": class_name,
                "degree": int(shown_degrees[local_index]),
                "x": float(position_x),
                "y": float(position_y),
            }
        )
    node_frame = pd.DataFrame.from_records(records, columns=list(NODE_COLUMNS))
    if not node_frame.empty:
        node_frame["original_id"] = node_frame["original_id"].astype("int64")
        node_frame["class_index"] = node_frame["class_index"].astype("int64")
        node_frame["degree"] = node_frame["degree"].astype("int64")
        node_frame["x"] = node_frame["x"].astype("float64")
        node_frame["y"] = node_frame["y"].astype("float64")

    edge_x: list[float | None] = []
    edge_y: list[float | None] = []
    for src, dst in shown_edges.t().tolist():
        source_x, source_y = positions[int(src)]
        target_x, target_y = positions[int(dst)]
        edge_x.extend((float(source_x), float(target_x), None))
        edge_y.extend((float(source_y), float(target_y), None))

    return GraphPlotData(
        nodes=node_frame,
        edge_x=tuple(edge_x),
        edge_y=tuple(edge_y),
        total_nodes=num_nodes,
        shown_nodes=shown_nodes,
        total_edges=total_edges,
        shown_edges=shown_edge_count,
        sampled=sampled,
        directed=directed,
    )
