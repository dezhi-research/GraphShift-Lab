"""Full-graph statistics under explicit directed, loop, and duplicate-edge rules."""

from __future__ import annotations

import pandas as pd
import pytest
import torch

from graphshift.analysis import (
    class_distribution,
    comparison_table,
    compute_statistics,
    degree_distribution,
)
from tests.helpers import make_data


def test_undirected_statistics_collapse_duplicates_reciprocals_and_exclude_loops() -> None:
    data = make_data(
        4,
        2,
        edges=[(0, 1), (1, 0), (1, 0), (0, 2), (2, 2), (2, 2), (0, 3), (3, 0)],
        labels=[0, 1, 0, 1],
    )
    statistics = compute_statistics(data, directed=False, include_self_loops=False)

    assert statistics.num_nodes == 4
    assert statistics.num_edges == 3
    assert statistics.average_degree == pytest.approx(1.5)
    assert statistics.max_degree == 3
    assert statistics.density == pytest.approx(3 / 6)
    assert statistics.num_features == 2
    assert statistics.num_classes == 2
    assert statistics.mean_in_degree is None
    assert statistics.mean_out_degree is None


def test_undirected_self_loops_are_retained_only_with_explicit_flag() -> None:
    data = make_data(4, 2, edges=[(0, 1), (1, 0), (1, 0), (0, 2), (2, 2), (2, 2), (0, 3), (3, 0)])
    statistics = compute_statistics(data, directed=False, include_self_loops=True)

    assert statistics.num_edges == 4
    assert statistics.average_degree == pytest.approx(2.0)
    assert statistics.max_degree == 3
    assert statistics.density == pytest.approx(4 / 10)


def test_directed_statistics_keep_ordered_arcs_distinct_and_report_in_out_means() -> None:
    data = make_data(4, 2, edges=[(0, 1), (1, 0), (1, 0), (0, 2), (2, 2), (2, 2), (0, 3), (3, 0)])
    without_loops = compute_statistics(data, directed=True, include_self_loops=False)

    assert without_loops.num_edges == 5
    assert without_loops.average_degree == pytest.approx(2.5)
    assert without_loops.max_degree == 5
    assert without_loops.mean_in_degree == pytest.approx(1.25)
    assert without_loops.mean_out_degree == pytest.approx(1.25)
    assert without_loops.density == pytest.approx(5 / 12)

    with_loops = compute_statistics(data, directed=True, include_self_loops=True)
    assert with_loops.num_edges == 6
    assert with_loops.average_degree == pytest.approx(3.0)
    assert with_loops.mean_in_degree == pytest.approx(1.5)
    assert with_loops.mean_out_degree == pytest.approx(1.5)
    assert with_loops.density == pytest.approx(6 / 16)


def test_degree_distribution_contains_zero_counts_and_shares() -> None:
    data = make_data(
        4,
        1,
        edges=[(0, 1), (1, 0), (1, 0), (0, 2), (2, 2), (2, 2), (0, 3), (3, 0)],
    )
    distribution = degree_distribution(data.edge_index, 4, directed=False, include_self_loops=False)

    assert list(distribution.columns) == ["degree", "count", "share"]
    assert distribution["degree"].tolist() == [0, 1, 2, 3]
    assert distribution["count"].tolist() == [0, 3, 0, 1]
    assert distribution["share"].tolist() == pytest.approx([0.0, 0.75, 0.0, 0.25])
    assert distribution["count"].sum() == 4
    assert distribution["share"].sum() == pytest.approx(1.0)


def test_degree_distribution_for_directed_total_degree() -> None:
    data = make_data(4, 1, edges=[(0, 1), (1, 0), (0, 2), (0, 3), (3, 0)])
    distribution = degree_distribution(data.edge_index, 4, directed=True, include_self_loops=False)

    # Total degrees: node 0=5, node 1=2, node 2=1, node 3=2.
    assert distribution["degree"].tolist() == [0, 1, 2, 3, 4, 5]
    assert distribution["count"].tolist() == [0, 1, 2, 0, 0, 1]
    assert distribution["share"].tolist() == pytest.approx([0.0, 0.25, 0.5, 0.0, 0.0, 0.25])


def test_class_distribution_uses_semantic_names_and_shares() -> None:
    frame = class_distribution(
        torch.tensor([0, 1, 0, 2]),
        3,
        label_names=["Alpha", "Beta", "Gamma"],
    )

    assert list(frame.columns) == ["class_index", "label", "count", "share"]
    assert frame["label"].tolist() == ["Alpha", "Beta", "Gamma"]
    assert frame["count"].tolist() == [2, 1, 1]
    assert frame["share"].tolist() == pytest.approx([0.5, 0.25, 0.25])


def test_class_distribution_without_names_uses_default_labels() -> None:
    frame = class_distribution(torch.tensor([1, 1, 0]), 2)
    assert frame["label"].tolist() == ["Class 0", "Class 1"]
    assert frame["count"].tolist() == [1, 2]


def test_class_distribution_empty_graph_keeps_all_schema_classes() -> None:
    frame = class_distribution(torch.empty(0, dtype=torch.long), 3, label_names=["A", "B", "C"])
    assert frame["count"].tolist() == [0, 0, 0]
    assert frame["share"].tolist() == [0.0, 0.0, 0.0]


def test_class_distribution_rejects_bad_labels_and_bad_names() -> None:
    with pytest.raises(ValueError, match="outside"):
        class_distribution(torch.tensor([0, 3]), 3)
    with pytest.raises(ValueError, match="outside"):
        class_distribution(torch.tensor([0, -1]), 3)
    with pytest.raises(ValueError, match="label_names"):
        class_distribution(torch.tensor([0, 1]), 2, label_names=["only one"])
    with pytest.raises(ValueError, match="integer"):
        class_distribution(torch.tensor([0.0, 1.0]), 2)
    with pytest.raises(ValueError, match="1-D"):
        class_distribution(torch.tensor([[0, 1]]), 2)


def test_empty_graph_returns_zero_statistics_and_empty_distribution() -> None:
    data = make_data(0, 4)
    statistics = compute_statistics(data)
    degree = degree_distribution(data.edge_index, 0)

    assert statistics.num_nodes == 0
    assert statistics.num_edges == 0
    assert statistics.num_features == 4
    assert statistics.num_classes == 0
    assert statistics.average_degree == 0.0
    assert statistics.density == 0.0
    assert statistics.max_degree == 0
    assert degree.empty
    assert list(degree.columns) == ["degree", "count", "share"]

    directed = compute_statistics(data, directed=True)
    assert directed.mean_in_degree == 0.0
    assert directed.mean_out_degree == 0.0


def test_single_node_without_edges_is_well_defined() -> None:
    data = make_data(1, 3, labels=[0])
    statistics = compute_statistics(data)
    degree = degree_distribution(data.edge_index, 1)
    classes = class_distribution(data.y, 1)

    assert statistics.num_nodes == 1
    assert statistics.num_edges == 0
    assert statistics.average_degree == 0.0
    assert statistics.density == 0.0
    assert statistics.max_degree == 0
    assert degree["degree"].tolist() == [0]
    assert degree["count"].tolist() == [1]
    assert degree["share"].tolist() == [1.0]
    assert classes["count"].tolist() == [1]


def test_single_node_with_retained_self_loop_has_full_density_and_double_degree() -> None:
    data = make_data(1, 1, edges=[(0, 0)], labels=[0])

    undirected = compute_statistics(data, directed=False, include_self_loops=True)
    directed = compute_statistics(data, directed=True, include_self_loops=True)

    assert undirected.num_edges == 1
    assert undirected.average_degree == 2.0
    assert undirected.density == 1.0
    assert directed.num_edges == 1
    assert directed.average_degree == 2.0
    assert directed.density == 1.0
    assert directed.mean_in_degree == 1.0
    assert directed.mean_out_degree == 1.0


def test_empty_and_single_node_views_work_with_self_loops_switched_on() -> None:
    empty = make_data(0, 2)
    no_edges = make_data(3, 2)
    assert compute_statistics(empty, include_self_loops=True).density == 0.0
    assert compute_statistics(no_edges, include_self_loops=True).density == 0.0


@pytest.mark.parametrize(
    ("data", "kwargs"),
    [
        (make_data(4, 2, edges=[(0, 4)]), {}),
        (make_data(4, 2, edges=[(-1, 0)]), {}),
        (make_data(4, 2), {"num_classes": 1}),
        (make_data(4, 2, labels=[0, -1, 0, 1]), {}),
    ],
)
def test_invalid_statistics_inputs_raise_value_error(
    data: object, kwargs: dict[str, object]
) -> None:
    with pytest.raises(ValueError):
        compute_statistics(data, **kwargs)  # type: ignore[arg-type]


def test_invalid_feature_and_label_shapes_raise() -> None:
    wrong_x = make_data(4, 2)
    wrong_x.x = torch.ones(4)
    with pytest.raises(ValueError, match="2-D tensor"):
        compute_statistics(wrong_x)

    wrong_y = make_data(4, 2)
    wrong_y.y = torch.tensor([0, 1])
    with pytest.raises(ValueError, match="length equals num_nodes"):
        compute_statistics(wrong_y)


def test_degree_distribution_rejects_invalid_node_count_and_edges() -> None:
    with pytest.raises(ValueError, match="num_nodes"):
        degree_distribution(torch.empty((2, 0), dtype=torch.long), -1)
    with pytest.raises(ValueError, match="outside"):
        degree_distribution(torch.tensor([[0], [2]], dtype=torch.long), 2)
    with pytest.raises(ValueError, match="shape"):
        degree_distribution(torch.tensor([0, 1], dtype=torch.long), 2)


def test_comparison_table_contains_full_stats_and_signed_deltas() -> None:
    source = compute_statistics(make_data(4, 2, edges=[(0, 1), (1, 2)]))
    target_data = make_data(6, 3, edges=[(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)])
    target = compute_statistics(target_data)
    table = comparison_table(source, target)

    assert list(table.columns) == ["Metric", "Source", "Target", "Delta (target - source)"]
    assert table["Metric"].tolist() == [
        "Nodes",
        "Edges (structural view)",
        "Features",
        "Classes",
        "Average degree",
        "Density",
    ]
    node_row = table.loc[table["Metric"] == "Nodes"].iloc[0]
    assert node_row["Source"] == "4"
    assert node_row["Target"] == "6"
    assert node_row["Delta (target - source)"] == "+2"
    edge_row = table.loc[table["Metric"] == "Edges (structural view)"].iloc[0]
    assert edge_row["Source"] == "2"
    assert edge_row["Target"] == "5"
    assert edge_row["Delta (target - source)"] == "+3"
    assert isinstance(table, pd.DataFrame)
