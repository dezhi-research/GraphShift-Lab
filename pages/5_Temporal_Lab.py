"""Interactive Stage 4 cross-domain dynamic link-prediction laboratory."""

from __future__ import annotations

from dataclasses import asdict, replace

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch

from graphshift.config import load_config
from graphshift.i18n import localize
from graphshift.temporal import (
    TemporalGraph,
    TemporalStudyConfig,
    TemporalStudyReport,
    generate_stage4_pair,
    load_temporal_study_config,
    run_temporal_study,
    temporal_domain_compatibility,
)
from graphshift.temporal.benchmark_ui import render_stage9, use_stage9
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
_PREDICTOR_ZH = {
    "feature_similarity": "特征相似度（零样本）",
    "source_transfer_temporal_logistic": "源域训练的时序 logistic",
    "target_supervised_reference": "目标域监督参考",
}


def _predictor_label(name: str) -> str:
    return localize(_PREDICTOR_LABELS[name], _PREDICTOR_ZH[name])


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
            hovertemplate=localize(
                "Time %{x}<br>Edge events: %{y}<extra></extra>",
                "时间 %{x}<br>边事件数：%{y}<extra></extra>",
            ),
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
            "title": {
                "text": localize("Time step", "时间步"),
                "font": {"size": 11},
            },
            "showgrid": False,
            "zeroline": False,
            "dtick": 1,
            "fixedrange": True,
        },
        yaxis={
            "title": {
                "text": localize("Edge events", "边事件数"),
                "font": {"size": 11},
            },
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
        (
            localize("Warmup", "预热"),
            0,
            config.warmup,
            localize("history only", "仅历史"),
        ),
        (
            localize("Train", "训练"),
            config.warmup,
            config.train_end,
            localize(
                "source fit and source validation fit",
                "源域拟合与验证拟合",
            ),
        ),
        (
            localize("Validation", "验证"),
            config.train_end,
            config.val_end,
            localize("model selection / diagnostic", "模型选择 / 诊断"),
        ),
        (
            localize("Test", "测试"),
            config.val_end,
            source.spec.num_timesteps,
            localize("final metrics only", "仅最终指标"),
        ),
    )
    return pd.DataFrame(
        [
            {
                localize("Segment", "阶段"): label,
                localize("Time steps", "时间步"): f"{start}–{end - 1}" if end > start else "—",
                localize("Step count", "步数"): end - start,
                localize("Edge events", "边事件数"): sum(counts[start:end]),
                localize("Role", "作用"): role,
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
                    localize("Predictor", "预测器"): _predictor_label(evaluation.predictor),
                    localize("Split", "切分"): split,
                    localize("Rows", "样本数"): metrics.rows,
                    localize("Positives", "正例"): metrics.positives,
                    localize("Negatives", "负例"): metrics.negatives,
                    "ROC-AUC": metrics.roc_auc,
                    localize("Average precision", "平均精确率"): metrics.average_precision,
                    localize("Accuracy @0.5", "准确率 @0.5"): metrics.accuracy,
                    localize("F1 @0.5", "F1 @0.5"): metrics.f1,
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    """Render Stage 4 temporal domains, causal split, predictors, and protocol."""

    base_config = load_config(ROOT / "configs" / "stage1.json")
    selection = get_workspace_selection(base_config)
    render_back_link()
    if use_stage9("temporal", 4):
        render_stage9(selection.seed, "temporal")
        render_footer()
        return
    render_page_header(
        localize("STAGE 4 / DYNAMIC LINK PREDICTION", "STAGE 4 / 动态链接预测"),
        localize("Temporal lab", "时序实验室"),
        localize(
            "Predict future edges in time from causal history alone, then compare "
            "source-trained temporal transfer with a target-supervised reference on a "
            "shared-node temporal domain pair.",
            "只利用历史因果信息预测未来边，并在共享节点时序域对上比较源域训练的时序迁移"
            "与目标域监督参考。",
        ),
    )
    st.markdown(
        localize(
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
            """
        <div class="gs-callout neutral">
          <div class="gs-callout-icon" aria-hidden="true">i</div>
          <div>
            <div class="gs-callout-title">专用时序域对</div>
            <div class="gs-callout-body">
              Stage 4 使用独立的 48 节点共享合成时序域（Temporal Source / Temporal Target），
              不使用侧栏中的静态图选择器；本时序研究会复用侧栏的随机种子。
              目标域监督参考是上界参考模型，不是无监督适应方法。
            </div>
          </div>
        </div>
        """,
        ),
        unsafe_allow_html=True,
    )
    config, source, target, report = _run_temporal_lab(selection.seed)
    compatibility = temporal_domain_compatibility(source.spec, target.spec)

    render_section_header(
        localize("01 / TEMPORAL DOMAINS", "01 / 时序域"),
        localize("Shared node space, shifted temporal dynamics", "共享节点空间，偏移的时序动态"),
        localize(
            "The source and target domains share node identities and feature schema, while "
            "activity phase, feature noise, and feature offset differ.",
            "源域与目标域共享节点身份与特征模式，但活跃相位、特征噪声与特征偏移不同。",
        ),
    )
    columns = st.columns(4, gap="small")
    cards = (
        (localize("Nodes", "节点数"), f"{source.spec.num_nodes:,}"),
        (
            localize("Time horizon", "时间跨度"),
            localize(
                f"{source.spec.num_timesteps} steps",
                f"{source.spec.num_timesteps} 步",
            ),
        ),
        (localize("Source edges", "源域边数"), f"{source.edge_index.shape[1]:,}"),
        (localize("Target edges", "目标域边数"), f"{target.edge_index.shape[1]:,}"),
    )
    for column, (label, value) in zip(columns, cards, strict=True):
        column.metric(label, value)
    st.caption(
        localize(
            f"Feature schema: {source.spec.feature_schema}. Node space: "
            f"{source.spec.node_space_schema}. Compatibility checks passed: "
            f"{sum(check.passed for check in compatibility.checks)}/{len(compatibility.checks)}.",
            f"特征模式：{source.spec.feature_schema}。节点空间："
            f"{source.spec.node_space_schema}。兼容性检查通过："
            f"{sum(check.passed for check in compatibility.checks)}/{len(compatibility.checks)}。",
        )
    )
    left, right = st.columns([1.05, 1.45], gap="large")
    with left:
        st.markdown(
            f'<div class="gs-chart-title">'
            f"{localize('Edge events over time (source)', '边事件随时间变化（源域）')}"
            f"</div>",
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
        st.caption(
            localize(
                "Blue = train, amber = validation, teal = test, grey = warmup.",
                "蓝色 = 训练，琥珀 = 验证，青色 = 测试，灰色 = 预热。",
            )
        )
    with right:
        st.markdown(
            f'<div class="gs-chart-title">'
            f"{localize('Causal chronological split', '因果时间切分')}"
            f"</div>",
            unsafe_allow_html=True,
        )
        st.dataframe(_split_table(source, config), hide_index=True, width="stretch")
        st.caption(
            localize(
                "For prediction time t, only edges with timestamp < t may enter pair features. "
                "No future edge is used to construct an earlier feature row.",
                "预测时间 t 时，只有时间戳 < t 的边可以进入 pair features；"
                "不会使用任何未来边构造更早的特征行。",
            )
        )

    render_section_header(
        localize("02 / CROSS-DOMAIN LINK PREDICTION", "02 / 跨域链接预测"),
        localize(
            "Source transfer vs target-supervised reference",
            "源域迁移与目标域监督参考对比",
        ),
        localize(
            "Ranking metrics are threshold-free; accuracy and F1 use a fixed 0.5 probability "
            "threshold. Values are measured on the shown synthetic temporal split.",
            "排序指标不依赖阈值；准确率与 F1 使用固定的 0.5 概率阈值。数值基于所示合成时序切分。",
        ),
    )
    eval_by_name = {evaluation.predictor: evaluation for evaluation in report.evaluations}
    source_target = eval_by_name["source_transfer_temporal_logistic"].metrics["target_test"]
    reference_target = eval_by_name["target_supervised_reference"].metrics["target_test"]
    feature_target = eval_by_name["feature_similarity"].metrics["target_test"]
    result_columns = st.columns(4, gap="small")
    result_cards = (
        (
            localize("Feature similarity · ROC-AUC", "特征相似度 · ROC-AUC"),
            f"{feature_target.roc_auc:.4f}",
        ),
        (
            localize("Source transfer · ROC-AUC", "源域迁移 · ROC-AUC"),
            f"{source_target.roc_auc:.4f}",
        ),
        (
            localize(
                "Target-supervised reference · ROC-AUC",
                "目标域监督参考 · ROC-AUC",
            ),
            f"{reference_target.roc_auc:.4f}",
        ),
        (
            localize("Reference − source transfer", "参考模型 − 源域迁移"),
            f"{report.transfer_gap.gap:+.4f}",
        ),
    )
    for column, (label, value) in zip(result_columns, result_cards, strict=True):
        column.metric(label, value)
    avg_precision_col = localize("Average precision", "平均精确率")
    accuracy_col = localize("Accuracy @0.5", "准确率 @0.5")
    f1_col = localize("F1 @0.5", "F1 @0.5")
    st.dataframe(
        _metrics_table(report),
        hide_index=True,
        width="stretch",
        column_config={
            "ROC-AUC": st.column_config.NumberColumn(format="%.4f"),
            avg_precision_col: st.column_config.NumberColumn(format="%.4f"),
            accuracy_col: st.column_config.NumberColumn(format="%.4f"),
            f1_col: st.column_config.NumberColumn(format="%.4f"),
        },
    )
    gap = report.transfer_gap.gap
    st.markdown(
        localize(
            f"""
        <div class="gs-callout neutral">
          <div class="gs-callout-icon" aria-hidden="true">i</div>
          <div>
            <div class="gs-callout-title">Cross-domain gap is descriptive only</div>
            <div class="gs-callout-body">
              The target-test ROC-AUC gap is {gap:+.4f}
              (target-supervised reference minus source-transfer). A negative value means
              source transfer had the higher ROC-AUC on this particular synthetic split;
              it does not show that adaptation is unnecessary or that either method will
              generalize. The reference model uses target train/val links by design and
              is not an unsupervised adaptation method.
            </div>
          </div>
        </div>
        """,
            f"""
        <div class="gs-callout neutral">
          <div class="gs-callout-icon" aria-hidden="true">i</div>
          <div>
            <div class="gs-callout-title">跨域差距只用于描述</div>
            <div class="gs-callout-body">
              目标域测试 ROC-AUC 差值为 {gap:+.4f}（目标域监督参考减源域迁移）。
              负值只说明在这一个合成切分上源域迁移的 ROC-AUC 更高；不说明不需要适应，
              也不说明任一方法可以泛化。参考模型按设计使用目标域 train/val 链接，
              不是无监督适应方法。
            </div>
          </div>
        </div>
        """,
        ),
        unsafe_allow_html=True,
    )
    with st.expander(
        localize("Inspect temporal protocol and pair features", "查看时序协议与 pair features")
    ):
        st.json(
            {
                "protocol": asdict(report.protocol),
                "pair_features": list(report.pair_features),
                "split": report.split.to_dict(),
                "transfer_gap": asdict(report.transfer_gap),
            }
        )
    with st.expander(localize("Inspect model selection records", "查看模型选择记录")):
        st.json(
            {
                _predictor_label(evaluation.predictor): evaluation.selection
                for evaluation in report.evaluations
            }
        )
    with st.expander(localize("Inspect Stage 4 configuration", "查看 Stage 4 配置")):
        st.json(config.to_dict())

    render_section_header(
        localize("03 / INTERPRETATION BOUNDARY", "03 / 解释边界"),
        localize(
            "What this temporal diagnostic does and does not prove",
            "这个时序诊断能证明什么、不能证明什么",
        ),
        localize(
            "A causal split test on synthetic shared-node events is a sanity check, not a "
            "forecast or adaptation claim.",
            "合成共享节点事件上的因果切分实验只是合理性检查，不是预测或适应结论。",
        ),
    )
    st.markdown(
        localize(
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
            """
        <div class="gs-callout warn">
          <div class="gs-callout-icon" aria-hidden="true">!</div>
          <div>
            <div class="gs-callout-title">合成事件流，不是生产预测</div>
            <div class="gs-callout-body">
              这些域由共享的潜在节点身份和周期性活动偏移生成。只有源域训练的时序 logistic
              模型是迁移预测器；目标域监督参考是有标签参考上界。该研究使用手工构造的因果
              pair features 与线性分类器，不是神经时序图网络。目标域测试标签不进入拟合或模型选择。
              迁移差距不是显著性检验、因果效应，也不是一般时序域适应的证据。
            </div>
          </div>
        </div>
        """,
        ),
        unsafe_allow_html=True,
    )
    render_footer()


if __name__ == "__main__":
    main()
