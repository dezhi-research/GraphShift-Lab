"""Interactive Stage 4 cross-domain dynamic link-prediction laboratory."""

from __future__ import annotations

from dataclasses import asdict, replace

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch

from graphshift.config import load_config
from graphshift.temporal import (
    TemporalGraph,
    TemporalStudyConfig,
    TemporalStudyReport,
    generate_stage4_pair,
    load_temporal_study_config,
    run_temporal_study,
    temporal_domain_compatibility,
)
from graphshift.ui import (
    ROOT,
    get_workspace_selection,
    render_back_link,
    render_footer,
    render_page_header,
    render_section_header,
)
from graphshift.visualization.plotting import FONT_FAMILY, GRAPH_CONFIG, GRID_COLOR, TEXT_COLOR

_PREDICTOR_LABELS = {
    "feature_similarity": "Feature similarity (zero-shot)",
    "source_transfer_temporal_logistic": "Source-trained temporal logistic",
    "target_supervised_reference": "Target-supervised reference",
}


@st.cache_resource(show_spinner=False, max_entries=8)
def _run_temporal_lab(
    seed: int,
) -> tuple[TemporalStudyConfig, TemporalGraph, TemporalGraph, TemporalStudyReport]:
    config = replace(
        load_temporal_study_config(ROOT / "configs" / "stage4.json"),
        seed=seed,
    )
    source, _, target, _ = generate_stage4_pair(config.seed)
    return config, source, target, run_temporal_study(source, target, config)


def _activity_figure(
    graph: TemporalGraph,
    *,
    train_end: int,
    val_end: int,
    warmup: int,
) -> go.Figure:
    counts = torch.bincount(
        graph.timestamps,
        minlength=graph.spec.num_timesteps,
    ).tolist()
    colors = []
    for timestep in range(graph.spec.num_timesteps):
        if timestep < warmup:
            colors.append("#94A3B8")
        elif timestep < train_end:
            colors.append("#2563EB")
        elif timestep < val_end:
            colors.append("#D97706")
        else:
            colors.append("#0F766E")
    figure = go.Figure(
        go.Bar(
            x=list(range(graph.spec.num_timesteps)),
            y=counts,
            marker={"color": colors},
            hovertemplate="Time %{x}<br>Edge events: %{y}<extra></extra>",
        )
    )
    figure.update_layout(
        height=245,
        margin={"l": 40, "r": 12, "t": 12, "b": 34},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": FONT_FAMILY, "color": TEXT_COLOR, "size": 12},
        showlegend=False,
        bargap=0.2,
        xaxis={
            "title": {"text": "Time step", "font": {"size": 11}},
            "showgrid": False,
            "zeroline": False,
            "dtick": 1,
            "fixedrange": True,
        },
        yaxis={
            "title": {"text": "Edge events", "font": {"size": 11}},
            "gridcolor": GRID_COLOR,
            "zeroline": False,
            "rangemode": "tozero",
            "fixedrange": True,
        },
    )
    return figure


def _split_table(source: TemporalGraph, config: TemporalStudyConfig) -> pd.DataFrame:
    counts = torch.bincount(source.timestamps, minlength=source.spec.num_timesteps).tolist()
    segments = (
        ("Warmup", 0, config.warmup, "history only"),
        ("Train", config.warmup, config.train_end, "source fit and source validation fit"),
        ("Validation", config.train_end, config.val_end, "model selection / diagnostic"),
        ("Test", config.val_end, source.spec.num_timesteps, "final metrics only"),
    )
    return pd.DataFrame(
        [
            {
                "Segment": label,
                "Time steps": f"{start}–{end - 1}" if end > start else "—",
                "Step count": end - start,
                "Edge events": sum(counts[start:end]),
                "Role": role,
            }
            for label, start, end, role in segments
        ]
    )


def _metrics_table(report: TemporalStudyReport) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for evaluation in report.evaluations:
        for split in ("source_test", "target_val", "target_test"):
            metrics = evaluation.metrics.get(split)
            if metrics is None:
                continue
            rows.append(
                {
                    "Predictor": _PREDICTOR_LABELS[evaluation.predictor],
                    "Split": split,
                    "Rows": metrics.rows,
                    "Positives": metrics.positives,
                    "Negatives": metrics.negatives,
                    "ROC-AUC": metrics.roc_auc,
                    "Average precision": metrics.average_precision,
                    "Accuracy @0.5": metrics.accuracy,
                    "F1 @0.5": metrics.f1,
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    """Render Stage 4 temporal domains, causal split, predictors, and protocol."""

    base_config = load_config(ROOT / "configs" / "stage1.json")
    selection = get_workspace_selection(base_config)
    render_back_link()
    render_page_header(
        "STAGE 4 / DYNAMIC LINK PREDICTION",
        "Temporal lab",
        "Predict future edges in time from causal history alone, then compare "
        "source-trained temporal transfer with a target-supervised reference on a "
        "shared-node temporal domain pair.",
    )
    st.markdown(
        """
        <div class="gs-callout neutral">
          <div class="gs-callout-icon" aria-hidden="true">i</div>
          <div>
            <div class="gs-callout-title">Dedicated temporal domain pair</div>
            <div class="gs-callout-body">
              Stage 4 uses its own synthetic shared 48-node temporal domains
              (Temporal Source / Temporal Target) rather than the sidebar static graph
              selectors. The sidebar Random seed is reused for this temporal study.
              Target-supervised reference is an upper-bound reference model, not an
              unsupervised adaptation method.
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    config, source, target, report = _run_temporal_lab(selection.seed)
    compatibility = temporal_domain_compatibility(source.spec, target.spec)

    render_section_header(
        "01 / TEMPORAL DOMAINS",
        "Shared node space, shifted temporal dynamics",
        "The source and target domains share node identities and feature schema, while "
        "activity phase, feature noise, and feature offset differ.",
    )
    columns = st.columns(4, gap="small")
    cards = (
        ("Nodes", f"{source.spec.num_nodes:,}"),
        ("Time horizon", f"{source.spec.num_timesteps} steps"),
        ("Source edges", f"{source.edge_index.shape[1]:,}"),
        ("Target edges", f"{target.edge_index.shape[1]:,}"),
    )
    for column, (label, value) in zip(columns, cards, strict=True):
        column.metric(label, value)
    st.caption(
        f"Feature schema: {source.spec.feature_schema}. Node space: "
        f"{source.spec.node_space_schema}. Compatibility checks passed: "
        f"{sum(check.passed for check in compatibility.checks)}/{len(compatibility.checks)}."
    )
    left, right = st.columns([1.05, 1.45], gap="large")
    with left:
        st.markdown(
            '<div class="gs-chart-title">Edge events over time (source)</div>',
            unsafe_allow_html=True,
        )
        st.plotly_chart(
            _activity_figure(
                source,
                train_end=config.train_end,
                val_end=config.val_end,
                warmup=config.warmup,
            ),
            width="stretch",
            theme=None,
            config=GRAPH_CONFIG,
        )
        st.caption("Blue = train, amber = validation, teal = test, grey = warmup.")
    with right:
        st.markdown(
            '<div class="gs-chart-title">Causal chronological split</div>',
            unsafe_allow_html=True,
        )
        st.dataframe(_split_table(source, config), hide_index=True, width="stretch")
        st.caption(
            "For prediction time t, only edges with timestamp < t may enter pair features. "
            "No future edge is used to construct an earlier feature row."
        )

    render_section_header(
        "02 / CROSS-DOMAIN LINK PREDICTION",
        "Source transfer vs target-supervised reference",
        "Ranking metrics are threshold-free; accuracy and F1 use a fixed 0.5 probability "
        "threshold. Values are measured on the shown synthetic temporal split.",
    )
    eval_by_name = {evaluation.predictor: evaluation for evaluation in report.evaluations}
    source_target = eval_by_name["source_transfer_temporal_logistic"].metrics["target_test"]
    reference_target = eval_by_name["target_supervised_reference"].metrics["target_test"]
    feature_target = eval_by_name["feature_similarity"].metrics["target_test"]
    result_columns = st.columns(4, gap="small")
    result_cards = (
        ("Feature similarity · ROC-AUC", f"{feature_target.roc_auc:.4f}"),
        ("Source transfer · ROC-AUC", f"{source_target.roc_auc:.4f}"),
        ("Target-supervised reference · ROC-AUC", f"{reference_target.roc_auc:.4f}"),
        ("Reference − source transfer", f"{report.transfer_gap.gap:+.4f}"),
    )
    for column, (label, value) in zip(result_columns, result_cards, strict=True):
        column.metric(label, value)
    st.dataframe(
        _metrics_table(report),
        hide_index=True,
        width="stretch",
        column_config={
            "ROC-AUC": st.column_config.NumberColumn(format="%.4f"),
            "Average precision": st.column_config.NumberColumn(format="%.4f"),
            "Accuracy @0.5": st.column_config.NumberColumn(format="%.4f"),
            "F1 @0.5": st.column_config.NumberColumn(format="%.4f"),
        },
    )
    st.markdown(
        f"""
        <div class="gs-callout neutral">
          <div class="gs-callout-icon" aria-hidden="true">i</div>
          <div>
            <div class="gs-callout-title">Cross-domain gap is descriptive only</div>
            <div class="gs-callout-body">
              The target-test ROC-AUC gap is {report.transfer_gap.gap:+.4f}
              (target-supervised reference minus source-transfer). A negative value means
              source transfer had the higher ROC-AUC on this particular synthetic split;
              it does not show that adaptation is unnecessary or that either method will
              generalize. The reference model uses target train/val links by design and
              is not an unsupervised adaptation method.
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    with st.expander("Inspect temporal protocol and pair features"):
        st.json(
            {
                "protocol": asdict(report.protocol),
                "pair_features": list(report.pair_features),
                "split": report.split.to_dict(),
                "transfer_gap": asdict(report.transfer_gap),
            }
        )
    with st.expander("Inspect model selection records"):
        st.json(
            {
                _PREDICTOR_LABELS[evaluation.predictor]: evaluation.selection
                for evaluation in report.evaluations
            }
        )
    with st.expander("Inspect Stage 4 configuration"):
        st.json(config.to_dict())

    render_section_header(
        "03 / INTERPRETATION BOUNDARY",
        "What this temporal diagnostic does and does not prove",
        "A causal split test on synthetic shared-node events is a sanity check, not a "
        "forecast or adaptation claim.",
    )
    st.markdown(
        """
        <div class="gs-callout warn">
          <div class="gs-callout-icon" aria-hidden="true">!</div>
          <div>
            <div class="gs-callout-title">Synthetic event stream, not a production forecast</div>
            <div class="gs-callout-body">
              These domains are generated from shared latent node identities with periodic
              activity shifts. Only the source-trained temporal logistic model is a transfer
              predictor; the target-supervised reference is a labeled reference bound.
              The study uses hand-crafted causal pair features and a linear classifier, not
              a neural temporal graph network. No target-test label enters fitting or model
              selection. The transfer gap is not a significance test, causal effect, or
              evidence of general temporal domain adaptation.
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    render_footer()


if __name__ == "__main__":
    main()
