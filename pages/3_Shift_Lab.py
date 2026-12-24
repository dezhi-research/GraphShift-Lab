"""Interactive Stage 2 controlled-shift and source-only baseline laboratory."""

from __future__ import annotations

from dataclasses import asdict

import pandas as pd
import streamlit as st

from graphshift.config import load_config
from graphshift.evaluation import EvaluationReport, evaluate_baselines
from graphshift.i18n import localize
from graphshift.seeding import MAX_SEED
from graphshift.simulation import (
    EdgeShiftConfig,
    FeatureShiftConfig,
    LabelNoiseConfig,
    ShiftRecipe,
    apply_shift,
    load_shift_recipe,
)
from graphshift.ui import (
    ROOT,
    get_workspace_selection,
    load_workspace_or_stop,
    render_back_link,
    render_compatibility_banner,
    render_footer,
    render_page_header,
    render_section_header,
)


def _condition_label(key: str) -> str:
    return (
        localize("Unshifted target", "未偏移目标")
        if key == "unshifted_target"
        else localize("Controlled shift", "受控偏移")
    )


def _role_label(key: str) -> str:
    return {
        "source_test": localize("same-domain check", "同域检查"),
        "target_val": localize("diagnostic only", "仅用于诊断"),
        "target_test": localize("final held-out", "最终留出测试"),
    }[key]


def _render_recipe_controls(default: ShiftRecipe) -> ShiftRecipe:
    feature = default.feature or FeatureShiftConfig()
    edge = default.edge or EdgeShiftConfig()
    label_noise = default.label_noise or LabelNoiseConfig()

    first_row = st.columns(4, gap="small")
    feature_offset = first_row[0].slider(
        localize("Feature offset", "特征偏移"),
        min_value=-1.0,
        max_value=1.0,
        value=float(feature.offset),
        step=0.05,
        key="s2_feature_offset",
    )
    feature_scale = first_row[1].slider(
        localize("Feature scale", "特征缩放"),
        min_value=0.5,
        max_value=1.5,
        value=float(feature.scale),
        step=0.05,
        key="s2_feature_scale",
    )
    feature_noise = first_row[2].slider(
        localize("Feature noise std.", "特征噪声标准差"),
        min_value=0.0,
        max_value=0.5,
        value=float(feature.noise_std),
        step=0.01,
        key="s2_feature_noise",
    )
    recipe_seed = first_row[3].number_input(
        localize("Shift seed", "偏移随机种子"),
        min_value=0,
        max_value=MAX_SEED,
        value=int(default.seed),
        step=1,
        key="s2_recipe_seed",
    )

    second_row = st.columns(4, gap="small")
    edge_drop_percent = second_row[0].slider(
        localize("Edge drop", "删边比例"),
        min_value=0,
        max_value=50,
        value=int(round(edge.drop_fraction * 100)),
        step=1,
        format="%d%%",
        key="s2_edge_drop",
    )
    edge_add_percent = second_row[1].slider(
        localize("Edge add", "加边比例"),
        min_value=0,
        max_value=50,
        value=int(round(edge.add_fraction * 100)),
        step=1,
        format="%d%%",
        key="s2_edge_add",
    )
    label_flip_percent = second_row[2].slider(
        localize("Label flip", "标签翻转比例"),
        min_value=0,
        max_value=30,
        value=int(round(label_noise.flip_fraction * 100)),
        step=1,
        format="%d%%",
        key="s2_label_flip",
    )
    second_row[3].caption(
        localize(
            "All random sub-steps use local generators derived from the shift seed.",
            "所有随机子步骤都使用由偏移种子派生出的局部随机生成器。",
        )
    )

    feature_config = FeatureShiftConfig(
        offset=round(float(feature_offset), 2),
        scale=round(float(feature_scale), 2),
        noise_std=round(float(feature_noise), 2),
    )
    edge_config = EdgeShiftConfig(
        drop_fraction=round(float(edge_drop_percent) / 100.0, 4),
        add_fraction=round(float(edge_add_percent) / 100.0, 4),
    )
    label_config = LabelNoiseConfig(flip_fraction=round(float(label_flip_percent) / 100.0, 4))
    try:
        return ShiftRecipe(
            name="interactive-shift",
            seed=int(recipe_seed),
            feature=None if feature_config.is_identity else feature_config,
            edge=None if edge_config.is_identity else edge_config,
            label_noise=None if label_config.is_identity else label_config,
        )
    except ValueError as exc:
        st.info(
            localize(
                f"Set at least one non-identity change to run the Shift lab. ({exc})",
                f"请至少设置一项非恒等变化，才能运行偏移实验室。（{exc}）",
            )
        )
        st.stop()
        raise RuntimeError("Streamlit did not stop after an identity recipe.") from exc


def _feature_equation(recipe: ShiftRecipe) -> str:
    if recipe.feature is None:
        return localize("Features unchanged", "特征未变化")
    return (
        f"x' = {recipe.feature.scale:.2f} x {recipe.feature.offset:+.2f}"
        f" + N(0, {recipe.feature.noise_std:.2f}²)"
    )


def _results_table(reports: dict[str, EvaluationReport]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for condition_key, report in reports.items():
        for baseline in report.baselines:
            for split in report.protocol.reported_splits:
                metrics = baseline.metrics[split]
                rows.append(
                    {
                        localize("Condition", "条件"): _condition_label(condition_key),
                        localize("Baseline", "基线"): baseline.baseline,
                        localize("Split", "切分"): split,
                        localize("Role", "作用"): _role_label(split),
                        localize("Rows", "样本数"): metrics.rows,
                        localize("Accuracy", "准确率"): metrics.accuracy,
                        localize("Balanced accuracy", "平衡准确率"): metrics.balanced_accuracy,
                        localize("Macro F1", "宏 F1"): metrics.macro_f1,
                    }
                )
    return pd.DataFrame(rows)


def _selection_payload(reports: dict[str, EvaluationReport]) -> dict[str, object]:
    return {
        _condition_label(condition): {
            baseline.baseline: baseline.selection for baseline in report.baselines
        }
        for condition, report in reports.items()
    }


def main() -> None:
    """Render interactive shift controls, provenance, and held-out baseline results."""

    config = load_config(ROOT / "configs" / "stage1.json")
    workspace = load_workspace_or_stop(get_workspace_selection(config), config)
    render_back_link()
    render_page_header(
        localize("STAGE 2 / CONTROLLED SHIFT", "STAGE 2 / 受控偏移"),
        localize("Shift lab", "偏移实验室"),
        localize(
            "Add a typed perturbation to the target domain, inspect its provenance, and "
            "check source-only baselines under a leakage-separated evaluation protocol.",
            "给目标域添加带类型的扰动，检查其来源记录，并在防泄漏评估协议下检查源域基线。",
        ),
    )
    render_compatibility_banner(workspace.compatibility)
    if not workspace.compatibility.compatible:
        st.info(
            localize(
                "The Shift lab only evaluates schema-compatible pairs. Return to Overview "
                "and choose a compatible source/target combination.",
                "偏移实验室只评估模式兼容的域对。请返回总览并选择兼容的源域/目标域组合。",
            )
        )
        st.stop()

    default_recipe = load_shift_recipe(ROOT / "configs" / "stage2_shift.json")
    with st.expander(localize("Controlled shift recipe", "受控偏移配方"), expanded=True):
        st.caption(
            localize(
                "The recipe is applied to the target domain only. Sliders are percentages "
                "of the original canonical edge count or node count; all changes are "
                "recorded in the reproducibility record.",
                "该配方只作用于目标域。滑块是按原始规范化边数或节点数计算的百分比；"
                "所有改动都会写入可复现记录。",
            )
        )
        recipe = _render_recipe_controls(default_recipe)

    fit_seed = get_workspace_selection(config).seed
    try:
        with st.spinner(
            localize(
                "Applying the controlled shift and fitting source-only baselines…",
                "正在应用受控偏移并拟合源域基线…",
            )
        ):
            shifted = apply_shift(workspace.pair.target, recipe)
            reports = {
                "unshifted_target": evaluate_baselines(
                    workspace.pair.source,
                    workspace.pair.target,
                    fit_seed=fit_seed,
                ),
                "shifted_target": evaluate_baselines(
                    workspace.pair.source,
                    shifted.bundle,
                    fit_seed=fit_seed,
                ),
            }
    except ValueError as exc:
        st.error(
            localize(
                "Could not run this shift recipe on the selected domains.",
                "无法在所选域上运行该偏移配方。",
            )
        )
        st.caption(str(exc))
        st.stop()
        raise RuntimeError("Streamlit did not stop after a shift lab error.") from exc

    summary = shifted.summary
    render_section_header(
        localize("01 / INTERVENTION", "01 / 干预"),
        localize("Controlled shift summary", "受控偏移摘要"),
        localize(
            "The recipe creates a new validated target object; the original target domain "
            "is unchanged.",
            "配方返回一个新的、通过校验的目标域对象；原始目标域保持不变。",
        ),
    )
    metric_columns = st.columns(5, gap="small")
    cards = (
        (localize("Base edges", "原始边数"), f"{summary.base_edges:,}"),
        (localize("Shifted edges", "偏移后边数"), f"{summary.shifted_edges:,}"),
        (localize("Edges dropped", "删除边数"), f"{summary.dropped_edges:,}"),
        (localize("Edges added", "新增边数"), f"{summary.added_edges:,}"),
        (localize("Labels flipped", "翻转标签数"), f"{summary.changed_labels:,}"),
    )
    for column, (label, value) in zip(metric_columns, cards, strict=True):
        column.metric(label, value)
    feature_note = _feature_equation(recipe)
    st.caption(
        localize(
            f"{feature_note}. Shift seed: {recipe.seed}. The target graph's masks are "
            "preserved exactly; labels and edges are changed only by the configured operators.",
            f"{feature_note}。偏移种子：{recipe.seed}。目标图的掩码原样保留；"
            "标签与边只通过配置的算子修改。",
        )
    )
    with st.expander(localize("Inspect controlled-shift provenance", "查看受控偏移来源记录")):
        st.json(
            {
                "recipe": recipe.to_dict(),
                "summary": asdict(summary),
                "base_target_provenance": asdict(workspace.pair.target.provenance),
            }
        )

    render_section_header(
        localize("02 / SOURCE-ONLY BASELINES", "02 / 源域基线"),
        localize("Leakage-separated held-out evaluation", "隔离泄漏的留出评估"),
        localize(
            "Scores are descriptive metrics from actual fits on the selected domains, "
            "not fabricated or illustrative values.",
            "这些分数来自所选域上的真实拟合，是描述性指标，不是虚构或示意数值。",
        ),
    )
    st.markdown(
        localize(
            """
        <div class="gs-callout good">
          <div class="gs-callout-icon" aria-hidden="true">✓</div>
          <div>
            <div class="gs-callout-title">Fit and selection use source data only</div>
            <div class="gs-callout-body">
              Both baselines are fit on source train nodes and select their
              hyperparameters on source validation nodes only. The target validation
              column is diagnostic; target test labels are read only for the final
              metric rows, after fit and selection are fixed. No target labels enter
              baseline fitting or model selection.
            </div>
          </div>
        </div>
        """,
            """
        <div class="gs-callout good">
          <div class="gs-callout-icon" aria-hidden="true">✓</div>
          <div>
            <div class="gs-callout-title">拟合与选参只使用源域数据</div>
            <div class="gs-callout-body">
              两种基线都只在源域训练节点上拟合，并只在源域验证节点上选择超参数。
              目标域验证列仅用于诊断；在拟合与选参固定后，目标域测试标签只会被读取
              来计算最终指标。目标域标签不参与基线拟合或模型选择。
            </div>
          </div>
        </div>
        """,
        ),
        unsafe_allow_html=True,
    )
    table = _results_table(reports)
    accuracy_col = localize("Accuracy", "准确率")
    balanced_col = localize("Balanced accuracy", "平衡准确率")
    macro_f1_col = localize("Macro F1", "宏 F1")
    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        column_config={
            accuracy_col: st.column_config.NumberColumn(format="%.4f"),
            balanced_col: st.column_config.NumberColumn(format="%.4f"),
            macro_f1_col: st.column_config.NumberColumn(format="%.4f"),
        },
    )
    with st.expander(
        localize(
            "Inspect model selection and protocol record",
            "查看模型选择与协议记录",
        )
    ):
        st.json(_selection_payload(reports))
        st.caption(
            localize(
                "Protocol: source_only_v1 | fit: source_train | selection: source_val | "
                "refit: source_train + source_val | reports: source_test, target_val, "
                "target_test.",
                "协议：source_only_v1 | 拟合：source_train | 选参：source_val | "
                "重拟合：source_train + source_val | 报告：source_test、target_val、"
                "target_test。",
            )
        )
    st.markdown(
        localize(
            """
        <div class="gs-callout warn">
          <div class="gs-callout-icon" aria-hidden="true">!</div>
          <div>
            <div class="gs-callout-title">Interpretation boundary</div>
            <div class="gs-callout-body">
              These are descriptive scores for a controlled simulation using
              non-neural source-only baselines. They are not evidence that a graph
              domain-adaptation method works or that positive transfer occurs; Stage 2
              trains no adaptation algorithm and reports no transfer-gain verdict.
            </div>
          </div>
        </div>
        """,
            """
        <div class="gs-callout warn">
          <div class="gs-callout-icon" aria-hidden="true">!</div>
          <div>
            <div class="gs-callout-title">解释边界</div>
            <div class="gs-callout-body">
              这些是受控模拟中非神经、仅源域基线的描述性分数。它们不能证明某个图域适应方法有效，
              也不能证明存在正向迁移；Stage 2 不训练适应算法，也不给出迁移收益判定。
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
