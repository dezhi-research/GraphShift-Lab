"""Bilingual Stage 9 dashboard shared by the two temporal labs."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from graphshift.i18n import localize
from graphshift.seeding import MAX_SEED
from graphshift.temporal.benchmark import (
    EDGEBANK,
    FUSION,
    GCN,
    HISTORY,
    LOGISTIC,
    METRICS,
    MLP,
    PROTOCOL_VERSION,
    SOURCE,
    TARGET,
    BenchmarkConfig,
    build_stage9_record,
    stage9_json,
)
from graphshift.temporal.examples import NegativeStrategy
from graphshift.ui import render_page_header, render_section_header
from graphshift.visualization.plotting import FONT_FAMILY, GRAPH_CONFIG, GRID_COLOR, TEXT_COLOR

_MODEL_LABELS = {
    LOGISTIC: ("Temporal Logistic", "时序逻辑回归"),
    EDGEBANK: ("EdgeBank", "EdgeBank"),
    MLP: ("Pair-feature MLP", "配对特征 MLP"),
    GCN: ("Temporal GCN Only", "仅时序 GCN"),
    FUSION: ("Temporal GCN + Pair Features", "时序 GCN + 配对特征"),
}
_STRATEGY_LABELS = {
    NegativeStrategy.LEGACY: ("Legacy", "旧版（Legacy）"),
    NegativeStrategy.RANDOM: ("Random", "随机（Random）"),
    NegativeStrategy.HISTORICAL: ("Historical", "历史（Historical）"),
}
_SLICE_LABELS = {
    "all": ("Overall", "总体"),
    "new": ("New pairs", "新边"),
    "repeat": ("Repeated pairs", "重复边"),
}
_REASON_LABELS = {
    "empty": ("Empty", "无样本"),
    "single_class": ("Single class", "单一类别"),
    "training_requires_both_classes": ("Training requires both classes", "训练需要两个类别"),
}
_COLORS = ("#2563EB", "#D97706", "#0F766E", "#7C3AED", "#64748B")


def _metric_label(metric: str) -> str:
    return {
        "roc_auc": "ROC-AUC",
        "average_precision": localize("Average precision", "平均精确率"),
        "f1": "F1 @0.5",
    }[metric]


def use_stage9(key: str, legacy_stage: int) -> bool:
    labels = {
        legacy_stage: localize(
            f"Stage {legacy_stage} original protocol", f"Stage {legacy_stage} 原版协议"
        ),
        9: localize("Stage 9 shared-sample benchmark", "Stage 9 共享样本基准"),
    }
    stage = st.selectbox(
        localize("Evaluation protocol", "评价协议"),
        tuple(labels),
        key=f"{key}_protocol",
        format_func=labels.__getitem__,
    )
    return stage == 9


@st.cache_data(show_spinner=False, max_entries=4)
def _cached_record(config: BenchmarkConfig) -> dict[str, Any]:
    return build_stage9_record(config)


def _interval_label(name: str) -> str:
    return localize(*_SLICE_LABELS.get(name, (name, name)))


def _diagnostic_plot(
    rows: list[dict], slices: tuple[str, ...], metric: str, key: str, *, delta: bool = False
) -> None:
    figure = go.Figure()
    models = list(dict.fromkeys(row["model"] for row in rows))
    for model, color in zip(models, _COLORS, strict=False):
        values = {row["slice"]: row for row in rows if row["model"] == model}
        model_label = localize(*_MODEL_LABELS[model])
        figure.add_bar(
            name=f"{localize('Fusion', '融合')} − {model_label}" if delta else model_label,
            x=[_interval_label(name) for name in slices],
            y=[values[name]["mean"] for name in slices],
            error_y={
                "type": "data",
                "array": [values[name]["std"] for name in slices],
            },
            marker_color=color,
        )
    figure.update_layout(
        barmode="group",
        height=340,
        margin={"l": 40, "r": 16, "t": 16, "b": 52},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": FONT_FAMILY, "color": TEXT_COLOR},
        xaxis={"type": "category", "title": localize("Test slice", "测试分组")},
        yaxis={
            "title": f"Δ {_metric_label(metric)}" if delta else _metric_label(metric),
            "rangemode": "tozero",
            "gridcolor": GRID_COLOR,
        },
        legend={"orientation": "h", "y": -0.23},
    )
    if delta:
        figure.add_hline(y=0, line_color=TEXT_COLOR, line_width=1)
    st.plotly_chart(figure, width="stretch", config=GRAPH_CONFIG, key=key)


def _display_metric(row: dict) -> str:
    if row["mean"] is None:
        return localize("N/A", "不可计算")
    if row["std"] is None:
        return f"{row['mean']:.4f}"
    return f"{row['mean']:.4f} ± {row['std']:.4f}"


def _sampling_table(results: dict) -> pd.DataFrame:
    rows = []
    for group, audit in results["test_sampling"].items():
        for step in audit["steps"]:
            rows.append(
                {
                    localize("Slice", "分组"): _interval_label(group),
                    localize("Time", "时间步"): step["timestep"],
                    localize("Positives", "正例"): step["positives"],
                    localize("Candidates", "候选负例"): step["candidates"],
                    localize("Requested", "请求负例"): step["requested"],
                    localize("Sampled", "采样负例"): step["sampled"],
                    localize("Shortfall", "缺额"): step["shortfall"],
                    localize("Step seed", "时间步种子"): step["seed"],
                }
            )
    return pd.DataFrame(rows)


def _render_results(record: dict, key: str) -> None:
    results = record["report"]
    strategies = results["strategies"]
    strategy_labels = {value: localize(*_STRATEGY_LABELS[value]) for value in strategies}
    regime_labels = {
        SOURCE: localize("Source transfer", "源域迁移"),
        TARGET: localize("Target-supervised reference", "目标域监督参考"),
    }
    metric_labels = {value: _metric_label(value) for value in METRICS}
    controls = st.columns(3)
    strategy = controls[0].selectbox(
        localize("Test negative sampling", "测试负采样"),
        list(strategies),
        index=list(strategies).index(NegativeStrategy.RANDOM),
        format_func=strategy_labels.__getitem__,
        key=f"{key}_strategy",
    )
    regime = controls[1].selectbox(
        localize("Training regime", "训练口径"),
        (SOURCE, TARGET),
        format_func=regime_labels.__getitem__,
        key=f"{key}_regime",
    )
    metric = controls[2].selectbox(
        localize("Chart metric", "图表指标"),
        METRICS,
        format_func=metric_labels.__getitem__,
        key=f"{key}_metric",
    )
    result = strategies[strategy]
    render_section_header(
        PROTOCOL_VERSION,
        localize("Target test benchmark", "目标域测试基准"),
        localize(
            "The learned models share test rows. EdgeBank reads target interaction history "
            "before each prediction and is shown as a history-only baseline.",
            "所有学习模型共享测试样本。EdgeBank 只读取当前预测之前的目标域交互历史，"
            "作为免训练的历史基线展示。",
        ),
    )
    overall = []
    for test_strategy, test_result in strategies.items():
        by_model: dict[str, dict] = {}
        for row in test_result["aggregates"]:
            if row["regime"] in (regime, HISTORY) and row["slice"] == "all":
                model = row["model"]
                by_model.setdefault(
                    model,
                    {
                        localize("Sampling", "采样"): localize(*_STRATEGY_LABELS[test_strategy]),
                        localize("Model", "模型"): localize(*_MODEL_LABELS[model]),
                    },
                )[_metric_label(row["metric"])] = _display_metric(row)
        overall.extend(by_model.values())
    st.dataframe(pd.DataFrame(overall), hide_index=True)

    chart_rows = [
        row
        for row in result["aggregates"]
        if row["regime"] in (regime, HISTORY) and row["metric"] == metric
    ]
    st.subheader(localize("New and repeated pairs", "新边与重复边"))
    _diagnostic_plot(chart_rows, ("all", "new", "repeat"), metric, f"{key}_pair_chart")
    slices = result["runs"][-1]["slices"]
    rows = []
    for name, values in slices.items():
        status = localize(*_REASON_LABELS[values["reason"]]) if values["reason"] else "✓"
        rows.append(
            {
                localize("Slice", "分组"): _interval_label(name),
                localize("Positives", "正例"): values["positives"],
                localize("Negatives", "负例"): values["negatives"],
                localize("Class coverage", "类别覆盖"): status,
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.subheader(localize("Test windows", "测试时间窗口"))
    _diagnostic_plot(chart_rows, tuple(results["windows"]), metric, f"{key}_window_chart")

    st.subheader(localize("Model ablations", "模型消融"))
    ablations = [
        row
        for row in result["paired_differences"]
        if row["regime"] == regime
        and row["metric"] == metric
        and row["model"] == FUSION
        and row["reference_model"] in (GCN, MLP)
        and row["slice"] in _SLICE_LABELS
    ]
    _diagnostic_plot(
        [row | {"model": row["reference_model"]} for row in ablations],
        tuple(_SLICE_LABELS),
        metric,
        f"{key}_ablation_chart",
        delta=True,
    )
    paired = [
        {
            localize("Comparison", "比较"): (
                f"{localize(*_MODEL_LABELS[row['model']])} − "
                f"{localize(*_MODEL_LABELS[row['reference_model']])}"
            ),
            localize("Slice", "分组"): _interval_label(row["slice"]),
            localize("Paired delta", "配对差值"): _display_metric(row),
            localize("Seed pairs", "配对种子数"): row["count"],
        }
        for row in ablations
    ]
    st.dataframe(pd.DataFrame(paired), hide_index=True)
    with st.expander(localize("Inspect sampling counts and seeds", "检查采样数量与种子")):
        st.dataframe(_sampling_table(result), hide_index=True)
    st.download_button(
        localize("Download experiment record", "下载实验记录"),
        stage9_json(record),
        file_name="stage9-temporal-benchmark.json",
        mime="application/json",
        key=f"{key}_download",
    )


def render_stage9(data_seed: int, key: str) -> None:
    render_page_header(
        localize("STAGE 9 / TEMPORAL EVALUATION", "STAGE 9 / 时序评价"),
        localize("Temporal benchmark", "时序基准实验"),
        localize(
            "Compare causal link predictors on one shared target test sample per "
            "negative sampling strategy.",
            "在每种负采样策略下，使用同一份目标域测试样本比较因果链接预测器。",
        ),
    )
    defaults = BenchmarkConfig(data_seed=data_seed)
    st.caption(
        localize(
            f"Data seed {data_seed} (sidebar). Fixed Random training samples, no selection or refit. "
            "The results describe this synthetic pair.",
            f"数据种子 {data_seed}（侧栏）。训练采用固定的随机采样，无选参或重拟合。"
            "结果描述当前合成域对。",
        )
    )
    with st.form(f"{key}_stage9_form"):
        sampling_seed = st.number_input(
            localize("Negative sampling seed", "负采样种子"),
            min_value=0,
            max_value=MAX_SEED,
            value=defaults.sampling_seed,
        )
        model_seeds = st.text_input(
            localize("Model seeds (comma-separated)", "模型种子（逗号分隔）"),
            value=", ".join(map(str, defaults.model_seeds)),
        )
        window = st.number_input(
            localize(
                "EdgeBank history window (0 = all history)", "EdgeBank 历史窗口（0 表示全部）"
            ),
            min_value=0,
            max_value=24,
            value=0,
        )
        submitted = st.form_submit_button(localize("Run Stage 9 benchmark", "运行 Stage 9 基准"))
    record_key = f"{key}_stage9_record"
    if submitted:
        try:
            config = replace(
                defaults,
                sampling_seed=int(sampling_seed),
                model_seeds=tuple(int(value.strip()) for value in model_seeds.split(",")),
                edgebank_window=int(window) or None,
            )
            if len(config.model_seeds) > 8:
                raise ValueError("Too many UI seeds.")
        except ValueError:
            st.error(
                localize(
                    "Enter 1–8 distinct model seeds from 0 to 2,147,483,647.",
                    "请输入 1–8 个互不相同的模型种子，范围为 0 至 2,147,483,647。",
                )
            )
            return
        with st.spinner(localize("Running the benchmark on CPU…", "正在 CPU 上运行基准…")):
            st.session_state[record_key] = _cached_record(config)
    record = st.session_state.get(record_key)
    if record is not None and record["config"]["data_seed"] == data_seed:
        recorded = record["config"]
        seeds = ", ".join(map(str, recorded["model_seeds"]))
        history = recorded["edgebank_window"] or localize("all history", "全部历史")
        st.caption(
            localize(
                f"Run settings · Sampling seed {recorded['sampling_seed']} · Model seeds {seeds} "
                f"· EdgeBank window {history}",
                f"本次实验 · 负采样种子 {recorded['sampling_seed']} · 模型种子 {seeds} "
                f"· EdgeBank 窗口 {history}",
            )
        )
        st.caption(
            localize(
                "Plots and tables reflect the submitted run. Error bars show sample standard deviation.",
                "图表对应已提交的实验。误差条表示样本标准差。",
            )
        )
        _render_results(record, key)
