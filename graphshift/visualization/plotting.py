"""Plotly builders that consume analysis/transform outputs and never load data."""

from __future__ import annotations

import math

import pandas as pd
import plotly.graph_objects as go

from graphshift.i18n import localize
from graphshift.visualization.transforms import GraphPlotData

CLASS_COLORS: tuple[str, ...] = (
    "#0072B2",
    "#E69F00",
    "#009E73",
    "#CC79A7",
    "#56B4E9",
    "#D55E00",
    "#7A5195",
    "#4D4D4D",
)
SOURCE_COLOR = "#2563EB"
TARGET_COLOR = "#D97706"
EDGE_COLOR = "#A8B3C5"
TEXT_COLOR = "#314158"
GRID_COLOR = "#E7ECF3"
FONT_FAMILY = "Inter, Segoe UI, Arial, sans-serif"
GRAPH_CONFIG: dict[str, object] = {
    "scrollZoom": True,
    "displaylogo": False,
    "responsive": True,
    "modeBarButtonsToRemove": ["lasso2d", "select2d"],
}


def class_color(class_index: int) -> str:
    """Return a stable, color-blind-aware color for a class index."""

    return CLASS_COLORS[class_index % len(CLASS_COLORS)]


def _style(
    figure: go.Figure,
    *,
    height: int,
    top: int,
    bottom: int = 8,
    left: int = 8,
    right: int = 8,
) -> None:
    figure.update_layout(
        height=height,
        margin={"l": left, "r": right, "t": top, "b": bottom},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": FONT_FAMILY, "color": TEXT_COLOR, "size": 12},
        hoverlabel={"bgcolor": "#FFFFFF", "font": {"family": FONT_FAMILY, "size": 12}},
        showlegend=False,
    )


def build_graph_figure(plot_data: GraphPlotData, *, height: int = 438) -> go.Figure:
    """Build an interactive node-link figure with class colors and degree hovers."""

    figure = go.Figure()
    if plot_data.nodes.empty:
        _style(figure, height=height, top=12, left=12, right=12, bottom=12)
        figure.add_annotation(
            text=localize("No nodes to display.", "没有可显示的节点。"),
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            showarrow=False,
            font={"size": 14, "color": TEXT_COLOR},
        )
        figure.update_xaxes(visible=False)
        figure.update_yaxes(visible=False)
        return figure

    if plot_data.shown_edges:
        figure.add_trace(
            go.Scatter(
                x=list(plot_data.edge_x),
                y=list(plot_data.edge_y),
                mode="lines",
                line={
                    "width": 0.65 if plot_data.shown_nodes > 300 else 0.9,
                    "color": EDGE_COLOR,
                },
                hoverinfo="skip",
                showlegend=False,
                connectgaps=False,
            )
        )

    max_degree = max(1, int(plot_data.nodes["degree"].max()))
    marker_sizes = [
        round(6.2 + 9.0 * math.sqrt(degree / max_degree), 2)
        for degree in plot_data.nodes["degree"].tolist()
    ]
    degree_label = (
        localize("Degree in shown subgraph", "所示子图中的度")
        if plot_data.sampled
        else localize("Degree in full graph", "完整图中的度")
    )
    hover_template = localize(
        "<b>Node %{customdata[0]}</b><br>%{customdata[2]}<br>"
        + degree_label
        + ": %{customdata[1]}<extra></extra>",
        "<b>节点 %{customdata[0]}</b><br>%{customdata[2]}<br>"
        + degree_label
        + "：%{customdata[1]}<extra></extra>",
    )

    for class_index, group in plot_data.nodes.groupby("class_index", sort=True):
        class_index_int = int(class_index)
        color = class_color(class_index_int)
        custom_data = group[["original_id", "degree", "class_name"]].to_numpy()
        figure.add_trace(
            go.Scatter(
                x=group["x"].tolist(),
                y=group["y"].tolist(),
                mode="markers",
                name=str(group["class_name"].iloc[0]),
                legendgroup=f"class-{class_index_int}",
                customdata=custom_data,
                hovertemplate=hover_template,
                marker={
                    "size": [marker_sizes[index] for index in group.index],
                    "color": color,
                    "opacity": 0.94,
                    "line": {"color": "#FFFFFF", "width": 1.0},
                },
            )
        )

    _style(figure, height=height, top=38)
    figure.update_layout(
        dragmode="pan",
        hovermode="closest",
        clickmode="event",
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.01,
            "xanchor": "left",
            "x": 0.0,
            "font": {"size": 11, "color": TEXT_COLOR},
            "bgcolor": "rgba(0,0,0,0)",
            "itemsizing": "constant",
            "tracegroupgap": 6,
        },
        uirevision="graphshift-stage1-graph",
    )
    figure.update_xaxes(visible=False, fixedrange=False)
    figure.update_yaxes(visible=False, fixedrange=False, scaleanchor="x", scaleratio=1)
    return figure


def build_degree_distribution_figure(
    distribution: pd.DataFrame,
    *,
    color: str,
    height: int = 224,
) -> go.Figure:
    """Build a full-graph degree histogram from :func:`degree_distribution`."""

    figure = go.Figure(
        go.Bar(
            x=distribution["degree"].tolist(),
            y=distribution["count"].tolist(),
            customdata=distribution["share"].tolist(),
            marker={"color": color, "opacity": 0.9},
            hovertemplate=localize(
                "Degree %{x}<br>Nodes: %{y:,}<br>Share: %{customdata:.1%}<extra></extra>",
                "度 %{x}<br>节点数：%{y:,}<br>占比：%{customdata:.1%}<extra></extra>",
            ),
        )
    )
    _style(figure, height=height, top=12, bottom=32, left=42, right=10)
    figure.update_layout(
        bargap=0.24,
        hovermode="closest",
        xaxis={
            "title": {
                "text": localize("Total degree", "总度"),
                "font": {"size": 11},
            },
            "showgrid": False,
            "zeroline": False,
            "dtick": 1,
            "tickfont": {"size": 10},
            "fixedrange": True,
        },
        yaxis={
            "title": {
                "text": localize("Nodes", "节点数"),
                "font": {"size": 11},
            },
            "gridcolor": GRID_COLOR,
            "zeroline": False,
            "rangemode": "tozero",
            "tickfont": {"size": 10},
            "fixedrange": True,
        },
    )
    return figure


def build_class_distribution_figure(
    distribution: pd.DataFrame,
    *,
    height: int = 224,
) -> go.Figure:
    """Build a full-graph horizontal class-count chart."""

    colors = [class_color(int(index)) for index in distribution["class_index"].tolist()]
    figure = go.Figure(
        go.Bar(
            x=distribution["count"].tolist(),
            y=distribution["label"].tolist(),
            orientation="h",
            customdata=distribution["share"].tolist(),
            marker={"color": colors, "opacity": 0.9},
            hovertemplate=localize(
                "%{y}<br>Nodes: %{x:,}<br>Share: %{customdata:.1%}<extra></extra>",
                "%{y}<br>节点数：%{x:,}<br>占比：%{customdata:.1%}<extra></extra>",
            ),
        )
    )
    _style(figure, height=height, top=8, bottom=24, left=8, right=16)
    figure.update_layout(
        bargap=0.28,
        hovermode="closest",
        xaxis={
            "title": {
                "text": localize("Nodes", "节点数"),
                "font": {"size": 11},
            },
            "showgrid": True,
            "gridcolor": GRID_COLOR,
            "zeroline": False,
            "rangemode": "tozero",
            "tickfont": {"size": 10},
            "fixedrange": True,
        },
        yaxis={
            "autorange": "reversed",
            "automargin": True,
            "showgrid": False,
            "zeroline": False,
            "tickfont": {"size": 10},
            "fixedrange": True,
        },
    )
    return figure
