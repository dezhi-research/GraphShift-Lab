"""Visualization transforms, seeded sampling/layout, and Plotly figure contracts."""

from __future__ import annotations

import math

import networkx as nx
import pandas as pd
import pytest
import torch
from torch_geometric.data import Data

from graphshift.analysis import class_distribution, degree_distribution
from graphshift.graph_ops import degree_vector
from graphshift.visualization import (
    CLASS_COLORS,
    GRAPH_CONFIG,
    SOURCE_COLOR,
    TARGET_COLOR,
    build_class_distribution_figure,
    build_degree_distribution_figure,
    build_graph_figure,
    prepare_graph_plot_data,
)
from tests.helpers import make_data


def _full_data() -> Data:
    return make_data(
        5,
        3,
        edges=[(0, 1), (1, 0), (1, 0), (1, 2), (2, 2), (3, 4)],
        labels=[0, 1, 0, 1, 0],
    )


def _complete_undirected_edges(nodes: int) -> list[tuple[int, int]]:
    return [(source, target) for source in range(nodes) for target in range(source + 1, nodes)]


def test_full_view_reports_full_cardinalities_and_full_node_degrees() -> None:
    plot_data = prepare_graph_plot_data(
        _full_data(),
        max_nodes=10,
        seed=4,
        label_names=["Alpha", "Beta"],
    )

    assert not plot_data.sampled
    assert plot_data.total_nodes == plot_data.shown_nodes == 5
    assert plot_data.total_edges == plot_data.shown_edges == 3
    assert plot_data.degree_scope == "full graph"
    assert plot_data.nodes["original_id"].tolist() == [0, 1, 2, 3, 4]
    assert plot_data.nodes["class_name"].tolist() == ["Alpha", "Beta", "Alpha", "Beta", "Alpha"]
    assert plot_data.nodes["degree"].tolist() == [1, 2, 1, 1, 1]
    assert list(plot_data.nodes.columns) == [
        "original_id",
        "class_index",
        "class_name",
        "degree",
        "x",
        "y",
    ]
    assert len(plot_data.edge_x) == len(plot_data.edge_y) == 3 * plot_data.shown_edges
    assert plot_data.edge_x.count(None) == plot_data.shown_edges
    assert plot_data.edge_y.count(None) == plot_data.shown_edges
    assert all(math.isfinite(value) for value in plot_data.nodes["x"].tolist())
    assert all(math.isfinite(value) for value in plot_data.nodes["y"].tolist())


def test_full_view_honours_retained_self_loop_flag_in_degrees() -> None:
    plot_data = prepare_graph_plot_data(
        _full_data(),
        max_nodes=10,
        seed=4,
        include_self_loops=True,
        label_names=["Alpha", "Beta"],
    )

    assert plot_data.total_edges == plot_data.shown_edges == 4
    assert plot_data.nodes["degree"].tolist() == [1, 2, 3, 1, 1]


def test_sampled_view_uses_induced_edges_and_induced_degrees_not_full_degrees() -> None:
    nodes = 20
    data = make_data(
        nodes,
        3,
        edges=_complete_undirected_edges(nodes),
        labels=[index % 3 for index in range(nodes)],
    )
    plot_data = prepare_graph_plot_data(
        data,
        max_nodes=6,
        seed=12,
        label_names=["A", "B", "C"],
    )

    assert plot_data.sampled
    assert plot_data.total_nodes == 20
    assert plot_data.shown_nodes == 6
    assert plot_data.total_edges == 190
    assert plot_data.shown_edges == 15
    assert plot_data.degree_scope == "sampled induced subgraph"
    assert len(plot_data.nodes) == 6
    assert plot_data.nodes["original_id"].is_monotonic_increasing
    assert plot_data.nodes["original_id"].between(0, 19).all()
    assert plot_data.nodes["original_id"].nunique() == 6
    # A full-graph degree would be 19; only degrees inside the K6 sample are valid here.
    assert plot_data.nodes["degree"].tolist() == [5, 5, 5, 5, 5, 5]
    assert len(plot_data.edge_x) == len(plot_data.edge_y) == 3 * 15
    assert plot_data.edge_x.count(None) == 15


def test_large_graph_sampling_is_a_connected_bfs_snowball_on_a_chain() -> None:
    # A chain has no shortcuts, so a connected five-node induced subgraph must
    # be five consecutive original nodes.
    edges = [(node, node + 1) for node in range(11)]
    data = make_data(12, 2, edges=edges, labels=[node % 2 for node in range(12)])
    plot_data = prepare_graph_plot_data(data, max_nodes=5, seed=7)

    selected = plot_data.nodes["original_id"].tolist()
    assert len(selected) == 5
    assert max(selected) - min(selected) == 4
    sampled_graph = nx.Graph()
    selected_set = set(selected)
    sampled_graph.add_nodes_from(selected)
    sampled_graph.add_edges_from(
        (source, target)
        for source, target in edges
        if source in selected_set and target in selected_set
    )
    assert len(list(nx.connected_components(sampled_graph))) == 1
    assert plot_data.shown_edges == 4


def test_sampled_degrees_match_general_induced_graph_recalculation() -> None:
    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (4, 5), (5, 6), (6, 7), (7, 8), (8, 9)]
    data = make_data(10, 2, edges=edges, labels=[index % 2 for index in range(10)])
    plot_data = prepare_graph_plot_data(data, max_nodes=5, seed=3)
    selected = plot_data.nodes["original_id"].tolist()
    selected_set = set(selected)
    expected_edges = [
        (source, target)
        for source, target in edges
        if source in selected_set and target in selected_set
    ]
    expected_edges = {
        (min(source, target), max(source, target)) for source, target in expected_edges
    }
    expected_degrees = {node: 0 for node in selected}
    for source, target in expected_edges:
        expected_degrees[source] += 1
        expected_degrees[target] += 1

    assert plot_data.shown_edges == len(expected_edges)
    assert plot_data.nodes["degree"].tolist() == [expected_degrees[node] for node in selected]
    if selected:
        remap = {node: index for index, node in enumerate(selected)}
        local_edges = torch.tensor(
            [(remap[source], remap[target]) for source, target in expected_edges],
            dtype=torch.long,
        ).t()
        expected_vector = degree_vector(
            local_edges, len(selected), directed=False, include_self_loops=False
        )
        assert plot_data.nodes["degree"].tolist() == expected_vector.tolist()


def test_same_seed_reproduces_nodes_edges_and_layout() -> None:
    data = make_data(30, 3, edges=_complete_undirected_edges(30))
    first = prepare_graph_plot_data(data, max_nodes=9, seed=21)
    second = prepare_graph_plot_data(data, max_nodes=9, seed=21)

    pd.testing.assert_frame_equal(first.nodes, second.nodes)
    assert first.edge_x == second.edge_x
    assert first.edge_y == second.edge_y
    assert first.shown_edges == second.shown_edges == 36


def test_different_seed_changes_sampled_nodes_and_layout() -> None:
    data = make_data(30, 3, edges=_complete_undirected_edges(30))
    first = prepare_graph_plot_data(data, max_nodes=9, seed=21)
    second = prepare_graph_plot_data(data, max_nodes=9, seed=22)

    assert first.nodes["original_id"].tolist() != second.nodes["original_id"].tolist()
    assert not (
        first.nodes["x"].tolist() == second.nodes["x"].tolist()
        and first.nodes["y"].tolist() == second.nodes["y"].tolist()
    )


def test_label_names_are_optional_and_too_short_names_are_rejected() -> None:
    plot_data = prepare_graph_plot_data(_full_data(), seed=1)
    assert set(plot_data.nodes["class_name"]) == {"Class 0", "Class 1"}
    with pytest.raises(ValueError, match="label_names"):
        prepare_graph_plot_data(_full_data(), label_names=["Only one class"])


def test_no_edge_multi_node_graph_uses_circular_layout_and_zero_degrees() -> None:
    data = make_data(4, 2)
    plot_data = prepare_graph_plot_data(data, max_nodes=10, seed=2)

    assert plot_data.shown_edges == 0
    assert plot_data.edge_x == ()
    assert plot_data.edge_y == ()
    assert plot_data.nodes["degree"].tolist() == [0, 0, 0, 0]
    positions = set(zip(plot_data.nodes["x"], plot_data.nodes["y"], strict=True))
    assert len(positions) == 4
    assert all(math.isfinite(value) for pair in positions for value in pair)


def test_isolated_nodes_are_kept_in_a_deterministic_tray_below_the_core() -> None:
    data = make_data(
        8,
        2,
        edges=[(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)],
        labels=[0, 0, 0, 1, 1, 1, 0, 1],
    )
    first = prepare_graph_plot_data(data, max_nodes=20, seed=15)
    second = prepare_graph_plot_data(data, max_nodes=20, seed=15)

    core = first.nodes[first.nodes["degree"] > 0]
    isolated = first.nodes[first.nodes["degree"] == 0]
    assert len(core) == 6
    assert len(isolated) == 2
    assert isolated["original_id"].tolist() == [6, 7]
    assert isolated["y"].max() < core["y"].min()
    assert isolated["x"].nunique() == 2
    assert isolated[["x", "y"]].duplicated().sum() == 0
    pd.testing.assert_frame_equal(first.nodes, second.nodes)


def test_single_node_has_origin_position_and_zero_degree() -> None:
    plot_data = prepare_graph_plot_data(make_data(1, 2), seed=5)

    assert plot_data.shown_nodes == 1
    assert plot_data.shown_edges == 0
    assert plot_data.nodes[["x", "y"]].iloc[0].tolist() == [0.0, 0.0]
    assert plot_data.nodes["degree"].tolist() == [0]
    assert plot_data.edge_x == ()


def test_empty_graph_transform_is_well_defined() -> None:
    data = make_data(0, 3)
    plot_data = prepare_graph_plot_data(data, max_nodes=10, seed=1)

    assert plot_data.total_nodes == plot_data.shown_nodes == 0
    assert plot_data.total_edges == plot_data.shown_edges == 0
    assert not plot_data.sampled
    assert plot_data.nodes.empty
    assert list(plot_data.nodes.columns) == [
        "original_id",
        "class_index",
        "class_name",
        "degree",
        "x",
        "y",
    ]
    assert plot_data.edge_x == ()
    assert plot_data.edge_y == ()


@pytest.mark.parametrize("max_nodes", [0, -3, True, 1.5])
def test_invalid_max_nodes_is_rejected(max_nodes: object) -> None:
    with pytest.raises(ValueError, match="max_nodes"):
        prepare_graph_plot_data(_full_data(), max_nodes=max_nodes)  # type: ignore[arg-type]


def test_invalid_seed_and_edges_are_rejected() -> None:
    with pytest.raises(ValueError, match="seed"):
        prepare_graph_plot_data(_full_data(), seed=-1)
    invalid = make_data(4, 2, edges=[(0, 9)])
    with pytest.raises(ValueError, match="outside"):
        prepare_graph_plot_data(invalid)
    with pytest.raises(ValueError, match="x must be"):
        prepare_graph_plot_data(
            Data(
                x=torch.ones(3),
                edge_index=torch.empty((2, 0), dtype=torch.long),
                y=torch.zeros(3, dtype=torch.long),
            )
        )


def test_graph_figure_has_edges_and_one_hover_trace_per_class() -> None:
    plot_data = prepare_graph_plot_data(
        _full_data(), max_nodes=10, seed=4, label_names=["Alpha", "Beta"]
    )
    figure = build_graph_figure(plot_data)

    assert figure.data[0].type == "scatter"
    assert figure.data[0].mode == "lines"
    assert len(figure.data) == 1 + 2
    assert [trace.name for trace in figure.data[1:]] == ["Alpha", "Beta"]
    assert all(trace.mode == "markers" for trace in figure.data[1:])
    assert "Degree in full graph" in figure.data[1].hovertemplate
    assert figure.layout.dragmode == "pan"
    assert figure.layout.xaxis.visible is False
    assert figure.layout.yaxis.visible is False
    assert figure.layout.height == 438
    assert figure.data[0].showlegend is False
    assert GRAPH_CONFIG["scrollZoom"] is True
    assert GRAPH_CONFIG["displaylogo"] is False
    assert SOURCE_COLOR != TARGET_COLOR


def test_sampled_graph_figure_hover_says_degree_is_from_shown_subgraph() -> None:
    nodes = 15
    data = make_data(nodes, 2, edges=_complete_undirected_edges(nodes))
    plot_data = prepare_graph_plot_data(data, max_nodes=5, seed=9)
    figure = build_graph_figure(plot_data)

    assert plot_data.sampled
    assert len(figure.data) == 3
    assert "Degree in shown subgraph" in figure.data[1].hovertemplate
    assert "Degree in full graph" not in figure.data[1].hovertemplate
    assert sum(len(trace.customdata) for trace in figure.data[1:]) == 5


def test_empty_graph_figure_has_annotation_not_fake_traces() -> None:
    plot_data = prepare_graph_plot_data(make_data(0, 2), seed=1)
    figure = build_graph_figure(plot_data)

    assert len(figure.data) == 0
    assert figure.layout.annotations[0].text == "No nodes to display."
    assert figure.layout.xaxis.visible is False


def test_edge_free_graph_figure_contains_only_class_traces() -> None:
    plot_data = prepare_graph_plot_data(make_data(4, 2, labels=[0, 0, 1, 1]), seed=1)
    figure = build_graph_figure(plot_data)

    assert len(figure.data) == 2
    assert all(trace.mode == "markers" for trace in figure.data)
    assert [trace.name for trace in figure.data] == ["Class 0", "Class 1"]


def test_degree_distribution_figure_uses_full_degree_frame() -> None:
    data = _full_data()
    frame = degree_distribution(data.edge_index, 5, directed=False, include_self_loops=False)
    figure = build_degree_distribution_figure(frame, color="#123456", height=200)
    trace = figure.data[0]

    assert trace.type == "bar"
    assert list(trace.x) == [0, 1, 2]
    assert list(trace.y) == [0, 4, 1]
    assert list(trace.customdata) == pytest.approx([0.0, 0.8, 0.2])
    assert trace.marker.color == "#123456"
    assert figure.layout.height == 200
    assert figure.layout.xaxis.title.text == "Total degree"
    assert figure.layout.yaxis.title.text == "Nodes"
    assert figure.layout.showlegend is False


def test_class_distribution_figure_is_horizontal_and_class_colored() -> None:
    frame = class_distribution(
        torch.tensor([0, 0, 1, 1, 1, 2]),
        3,
        label_names=["Alpha", "Beta", "Gamma"],
    )
    figure = build_class_distribution_figure(frame, height=230)
    trace = figure.data[0]

    assert trace.type == "bar"
    assert trace.orientation == "h"
    assert list(trace.x) == [2, 3, 1]
    assert list(trace.y) == ["Alpha", "Beta", "Gamma"]
    assert list(trace.marker.color) == list(CLASS_COLORS[:3])
    assert list(trace.customdata) == pytest.approx([2 / 6, 3 / 6, 1 / 6])
    assert figure.layout.height == 230
    assert figure.layout.xaxis.title.text == "Nodes"
    assert figure.layout.showlegend is False


def test_class_color_palette_is_deterministic_and_cycles() -> None:
    from graphshift.visualization.plotting import class_color

    assert class_color(0) == CLASS_COLORS[0]
    assert class_color(len(CLASS_COLORS)) == CLASS_COLORS[0]
    assert class_color(2) == CLASS_COLORS[2]
