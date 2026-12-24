"""Interactive Stage 3 GCN / CORAL-GCN adaptation and transfer diagnostic lab."""

from __future__ import annotations

from dataclasses import asdict, replace

import pandas as pd
import streamlit as st

from graphshift.config import load_config
from graphshift.evaluation import (
    Stage3Report,
    load_stage3_config,
    parse_seed_list,
    run_adaptation_study,
)
from graphshift.i18n import localize
from graphshift.models import CORAL_GCN, SOURCE_ONLY_GCN, GCNTrainingConfig
from graphshift.simulation import ShiftRecipe, load_shift_recipe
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

_CONDITION_OPTIONS = ("Controlled shifted target", "Unshifted target")
_ALGORITHM_LABELS = {
    SOURCE_ONLY_GCN: "Source-only GCN",
    CORAL_GCN: "CORAL-GCN",
}


def _condition_display(value: str) -> str:
    return (
        localize("Controlled shifted target", "受控偏移目标域")
        if value == "Controlled shifted target"
        else localize("Unshifted target", "未偏移目标域")
    )


def _role_label(split: str) -> str:
    return {
        "source_test": localize("same-domain check", "同域检查"),
        "target_val": localize("diagnostic only", "仅用于诊断"),
        "target_test": localize("final held-out", "最终留出测试"),
    }[split]


def _format_mean_std(mean: float, std: float) -> str:
    return f"{mean:.4f} ± {std:.4f}"


def _aggregate_table(report: Stage3Report) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for algorithm in (SOURCE_ONLY_GCN, CORAL_GCN):
        if algorithm not in report.aggregates:
            continue
        for split in ("source_test", "target_val", "target_test"):
            metrics = report.aggregates[algorithm][split]
            rows.append(
                {
                    localize("Method", "方法"): _ALGORITHM_LABELS[algorithm],
                    localize("Split", "切分"): split,
                    localize("Role", "作用"): _role_label(split),
                    localize("Macro F1 (mean ± std)", "宏 F1（均值 ± 标准差）"): _format_mean_std(
                        metrics["macro_f1"]["mean"], metrics["macro_f1"]["std"]
                    ),
                    localize("Accuracy (mean ± std)", "准确率（均值 ± 标准差）"): _format_mean_std(
                        metrics["accuracy"]["mean"], metrics["accuracy"]["std"]
                    ),
                    localize(
                        "Balanced acc. (mean ± std)", "平衡准确率（均值 ± 标准差）"
                    ): _format_mean_std(
                        metrics["balanced_accuracy"]["mean"],
                        metrics["balanced_accuracy"]["std"],
                    ),
                    localize("ECE (mean ± std)", "ECE（均值 ± 标准差）"): _format_mean_std(
                        metrics["ece"]["mean"], metrics["ece"]["std"]
                    ),
                    localize("Brier (mean ± std)", "Brier（均值 ± 标准差）"): _format_mean_std(
                        metrics["brier"]["mean"], metrics["brier"]["std"]
                    ),
                }
            )
    return pd.DataFrame(rows)


def _per_seed_summary(report: Stage3Report) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for entry in report.seed_evaluations:
        rows.append(
            {
                "algorithm": entry.algorithm,
                "seed": entry.seed,
                "final_train_loss": entry.final_train_loss,
                "target_test_macro_f1": entry.metrics["target_test"].macro_f1,
                "target_test_accuracy": entry.metrics["target_test"].accuracy,
                "target_test_ece": entry.calibration["target_test"].ece,
                "target_test_brier": entry.calibration["target_test"].brier,
            }
        )
    return rows


def _diagnosis_tone(label: str) -> tuple[str, str, str]:
    if label == "positive_transfer":
        return (
            "good",
            "✓",
            localize("Positive transfer signal — descriptive", "正向迁移信号 — 描述性"),
        )
    if label == "negative_transfer":
        return (
            "warn",
            "!",
            localize("Negative transfer signal — descriptive", "负向迁移信号 — 描述性"),
        )
    return (
        "neutral",
        "i",
        localize("No clear transfer change — descriptive", "未观察到明确迁移变化 — 描述性"),
    )


def main() -> None:
    """Render form-driven Stage 3 training controls, results, and diagnostics."""

    config = load_config(ROOT / "configs" / "stage1.json")
    selection = get_workspace_selection(config)
    workspace = load_workspace_or_stop(selection, config)
    render_back_link()
    render_page_header(
        localize("STAGE 3 / GRAPH ADAPTATION", "STAGE 3 / 图适应"),
        localize("Adaptation lab", "适应实验室"),
        localize(
            "Train a source-only GCN and a CORAL-GCN under a fixed multi-seed budget, "
            "then inspect paired transfer signals, calibration, and seed variability.",
            "在固定多种子预算下训练源域 GCN 与 CORAL-GCN，并查看配对迁移信号、校准与种子波动。",
        ),
    )
    render_compatibility_banner(workspace.compatibility)
    if not workspace.compatibility.compatible:
        st.info(
            localize(
                "The Adaptation lab only evaluates schema-compatible pairs. Return to "
                "Overview and choose a compatible source/target combination.",
                "适应实验室只评估模式兼容的域对。请返回总览并选择兼容的源域/目标域组合。",
            )
        )
        st.stop()

    default_stage3 = load_stage3_config(ROOT / "configs" / "stage3.json")
    default_recipe = load_shift_recipe(ROOT / "configs" / "stage2_shift.json")
    learning_rate_options = sorted(
        {0.001, 0.005, 0.01, 0.02, 0.05, default_stage3.training.learning_rate}
    )

    with st.expander(localize("Experiment controls", "实验控件"), expanded=True):
        st.caption(
            localize(
                "Hyperparameters and epochs are fixed before training for every seed. "
                "The controlled condition applies the default recipe from "
                "configs/stage2_shift.json. Changing controls reruns only when you submit.",
                "超参数与 epoch 在每种种子训练前固定。受控条件使用 "
                "configs/stage2_shift.json 的默认配方。只有提交表单时，修改的控件才会重新运行。",
            )
        )
        with st.form("adaptation_experiment_form"):
            top_row = st.columns(4, gap="small")
            condition_label = top_row[0].selectbox(
                localize("Target condition", "目标域条件"),
                options=_CONDITION_OPTIONS,
                index=0,
                format_func=_condition_display,
                key="s3_condition",
            )
            hidden_channels = top_row[1].number_input(
                localize("Hidden channels", "隐藏通道数"),
                min_value=4,
                max_value=128,
                value=int(default_stage3.training.hidden_channels),
                step=4,
                key="s3_hidden",
            )
            epochs = top_row[2].number_input(
                localize("Epochs", "训练轮数"),
                min_value=1,
                max_value=400,
                value=int(default_stage3.training.epochs),
                step=10,
                key="s3_epochs",
            )
            coral_weight = top_row[3].number_input(
                localize("CORAL weight", "CORAL 权重"),
                min_value=0.0,
                max_value=5.0,
                value=float(default_stage3.training.coral_weight),
                step=0.1,
                format="%.2f",
                key="s3_coral_weight",
            )
            bottom_row = st.columns(3, gap="small")
            learning_rate = bottom_row[0].selectbox(
                localize("Learning rate", "学习率"),
                options=learning_rate_options,
                index=learning_rate_options.index(default_stage3.training.learning_rate),
                format_func=lambda value: f"{value:g}",
                key="s3_learning_rate",
            )
            seeds = bottom_row[1].text_input(
                localize("Seeds (comma-separated)", "随机种子（逗号分隔）"),
                value=", ".join(str(seed) for seed in default_stage3.seeds),
                key="s3_seeds",
            )
            bottom_row[2].caption(
                localize(
                    f"Fixed: weight decay {default_stage3.training.weight_decay:g}, "
                    f"dropout {default_stage3.training.dropout:g}, transfer margin "
                    f"{default_stage3.transfer_margin:g}, ECE bins {default_stage3.ece_bins}.",
                    f"固定：权重衰减 {default_stage3.training.weight_decay:g}、"
                    f"dropout {default_stage3.training.dropout:g}、迁移 margin "
                    f"{default_stage3.transfer_margin:g}、ECE 分箱数 {default_stage3.ece_bins}。",
                )
            )
            submitted = st.form_submit_button(
                localize("Run adaptation experiment", "运行适应实验"),
                type="primary",
            )

    try:
        seeds_tuple = parse_seed_list(seeds)
        training_config = GCNTrainingConfig(
            hidden_channels=int(hidden_channels),
            epochs=int(epochs),
            learning_rate=float(learning_rate),
            weight_decay=default_stage3.training.weight_decay,
            dropout=default_stage3.training.dropout,
            coral_weight=round(float(coral_weight), 2),
        )
        current_config = replace(
            default_stage3,
            training=training_config,
            seeds=seeds_tuple,
        )
    except ValueError as exc:
        st.error(localize("Invalid experiment controls.", "实验控件无效。"))
        st.caption(str(exc))
        st.stop()
        raise RuntimeError(
            "Streamlit did not stop after an invalid Adaptation lab config."
        ) from exc

    is_shifted = condition_label == "Controlled shifted target"
    recipe: ShiftRecipe | None = default_recipe if is_shifted else None
    current_signature = {
        "workspace": [selection.source_key, selection.target_key, selection.seed],
        "condition": condition_label,
        "training": training_config.to_dict(),
        "seeds": list(seeds_tuple),
    }
    stored_signature = st.session_state.get("s3_adapt_signature")
    stored_report = st.session_state.get("s3_adapt_report")
    workspace_changed = (
        stored_signature is None
        or stored_signature.get("workspace") != current_signature["workspace"]
    )

    if submitted or stored_report is None or workspace_changed:
        try:
            with st.spinner(
                localize(
                    "Training GCN and CORAL-GCN across seeds on CPU…",
                    "正在 CPU 上按多种子训练 GCN 与 CORAL-GCN…",
                )
            ):
                report = run_adaptation_study(
                    workspace.pair.source,
                    workspace.pair.target,
                    current_config,
                    shift_recipe=recipe,
                )
        except ValueError as exc:
            st.error(
                localize(
                    "Could not run the adaptation experiment for this configuration.",
                    "无法按当前配置运行适应实验。",
                )
            )
            st.caption(str(exc))
            st.stop()
            raise RuntimeError("Streamlit did not stop after an adaptation error.") from exc
        st.session_state["s3_adapt_report"] = report
        st.session_state["s3_adapt_signature"] = current_signature
        stored_report = report
        stored_signature = current_signature
    elif stored_signature != current_signature:
        st.info(
            localize(
                "Controls changed since the last run. Click 'Run adaptation experiment' "
                "to update; the last completed run is shown below.",
                "控件在上次运行后已更改。点击“运行适应实验”更新；下方仍显示上次完整结果。",
            )
        )

    report = stored_report
    assert report is not None
    diagnosis = report.diagnosis
    if report.condition == "controlled_shift" and report.shift_summary is not None:
        summary = report.shift_summary
        condition_text = localize(
            f"Controlled shift: {summary.base_edges} → {summary.shifted_edges} edges, "
            f"{summary.dropped_edges} dropped, {summary.added_edges} added, "
            f"{summary.changed_labels} labels flipped.",
            f"受控偏移：{summary.base_edges} → {summary.shifted_edges} 条边，"
            f"删除 {summary.dropped_edges}、新增 {summary.added_edges}、"
            f"翻转 {summary.changed_labels} 个标签。",
        )
    else:
        condition_text = localize("Unshifted target domain.", "未偏移目标域。")
    active_signature = stored_signature or current_signature
    active_training = active_signature["training"]
    st.caption(
        localize(
            f"{condition_text} Showing the last completed run: seeds {active_signature['seeds']}, "
            f"{active_training['epochs']} epochs, hidden {active_training['hidden_channels']}, "
            f"learning rate {active_training['learning_rate']:g}, CORAL weight "
            f"{active_training['coral_weight']:g}.",
            f"{condition_text} 显示上次完整运行：种子 {active_signature['seeds']}、"
            f"{active_training['epochs']} 轮、隐藏维度 {active_training['hidden_channels']}、"
            f"学习率 {active_training['learning_rate']:g}、CORAL 权重 "
            f"{active_training['coral_weight']:g}。",
        )
    )

    render_section_header(
        localize("01 / ADAPTATION RESULT", "01 / 适应结果"),
        localize("Source-only GCN vs CORAL-GCN", "源域 GCN 与 CORAL-GCN 对比"),
        localize(
            "Each value is the mean ± sample standard deviation across the configured seeds "
            "on the selected target condition.",
            "每个数值都是所选目标域条件下、配置种子的均值 ± 样本标准差。",
        ),
    )
    mean_target = {
        algorithm: report.aggregates[algorithm]["target_test"]["macro_f1"]
        for algorithm in (SOURCE_ONLY_GCN, CORAL_GCN)
    }
    summary_columns = st.columns(3, gap="small")
    summary_columns[0].metric(
        localize("Source-only GCN · target macro F1", "源域 GCN · 目标宏 F1"),
        _format_mean_std(mean_target[SOURCE_ONLY_GCN]["mean"], mean_target[SOURCE_ONLY_GCN]["std"]),
    )
    summary_columns[1].metric(
        localize("CORAL-GCN · target macro F1", "CORAL-GCN · 目标宏 F1"),
        _format_mean_std(mean_target[CORAL_GCN]["mean"], mean_target[CORAL_GCN]["std"]),
    )
    summary_columns[2].metric(
        localize("Paired mean delta", "配对均值差"),
        f"{diagnosis.mean_delta:+.4f}",
    )
    tone, icon, title = _diagnosis_tone(diagnosis.label)
    st.markdown(
        f"""
        <div class="gs-callout {tone}">
          <div class="gs-callout-icon" aria-hidden="true">{icon}</div>
          <div>
            <div class="gs-callout-title">{title}</div>
            <div class="gs-callout-body">
              {
            localize(
                f"Paired target-test macro-F1 delta (CORAL-GCN minus source-only GCN) is "
                f"<strong>{diagnosis.mean_delta:+.4f} ± {diagnosis.std_delta:.4f}</strong> "
                f"across seeds {', '.join(str(seed) for seed in report.config.seeds)}. "
                f"Positive requires mean delta &gt; {diagnosis.margin:.4f}; negative requires "
                f"&lt; -{diagnosis.margin:.4f}. This is a fixed descriptive rule, not a "
                f"significance test or evidence of general adaptation success.",
                f"配对目标域测试宏 F1 差值（CORAL-GCN 减源域 GCN）为 "
                f"<strong>{diagnosis.mean_delta:+.4f} ± {diagnosis.std_delta:.4f}</strong>，"
                f"种子为 {', '.join(str(seed) for seed in report.config.seeds)}。"
                f"均值差 &gt; {diagnosis.margin:.4f} 记为正，&lt; -{diagnosis.margin:.4f} 记为负。"
                "这是固定的描述性规则，不是显著性检验，也不代表一般性的适应成功。",
            )
        }
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    table = _aggregate_table(report)
    st.dataframe(table, hide_index=True, width="stretch")
    with st.expander(
        localize(
            "Inspect run configuration and controlled-shift summary",
            "查看运行配置与受控偏移摘要",
        )
    ):
        st.json(
            {
                "condition": report.condition,
                "training": report.config.training.to_dict(),
                "seeds": list(report.config.seeds),
                "transfer_margin": report.config.transfer_margin,
                "ece_bins": report.config.ece_bins,
                "shift_recipe": report.shift_recipe.to_dict() if report.shift_recipe else None,
                "shift_summary": asdict(report.shift_summary) if report.shift_summary else None,
            }
        )
    with st.expander(localize("Inspect per-seed metrics and calibration", "查看逐种子指标与校准")):
        st.json(_per_seed_summary(report))
    with st.expander(localize("Inspect protocol and diagnosis record", "查看协议与诊断记录")):
        st.json(
            {
                "protocol": asdict(report.protocol),
                "diagnosis": asdict(diagnosis),
            }
        )

    st.markdown(
        localize(
            """
        <div class="gs-callout good">
          <div class="gs-callout-icon" aria-hidden="true">✓</div>
          <div>
            <div class="gs-callout-title">Leakage-separated adaptation protocol</div>
            <div class="gs-callout-body">
              Only source-train labels supervise learning. Target nodes contribute
              unlabeled features and edges to CORAL alignment and inference. Hidden
              size, epochs, learning rate, dropout, weight decay, CORAL weight, and
              seeds are fixed before training; the final epoch is used for every seed.
              Target validation is diagnostic only. Target-test labels are read after
              every run has been fitted, for final metrics and post-hoc descriptive
              diagnosis only.
            </div>
          </div>
        </div>
        """,
            """
        <div class="gs-callout good">
          <div class="gs-callout-icon" aria-hidden="true">✓</div>
          <div>
            <div class="gs-callout-title">隔离泄漏的适应协议</div>
            <div class="gs-callout-body">
              只有源域训练标签参与监督学习。目标域节点只向 CORAL 对齐与推理提供无标签特征和边。
              隐藏维度、epoch、学习率、dropout、权重衰减、CORAL 权重与随机种子在训练前固定；
              每个种子都使用最后一轮。目标域验证仅用于诊断；所有运行拟合完成后，
              才读取目标域测试标签来计算最终指标与事后描述性诊断。
            </div>
          </div>
        </div>
        """,
        ),
        unsafe_allow_html=True,
    )
    render_section_header(
        localize("02 / INTERPRETATION BOUNDARY", "02 / 解释边界"),
        localize(
            "What this diagnostic does and does not prove",
            "这个诊断能证明什么、不能证明什么",
        ),
        localize(
            "A controlled simulation with two specific models is a sanity check, not a "
            "generalization claim.",
            "两个具体模型在受控模拟上的结果只是合理性检查，不是泛化性结论。",
        ),
    )
    st.markdown(
        localize(
            """
        <div class="gs-callout warn">
          <div class="gs-callout-icon" aria-hidden="true">!</div>
          <div>
            <div class="gs-callout-title">Do not read this as adaptation success in general</div>
            <div class="gs-callout-body">
              The primary endpoint is target-test macro-F1. Positive/negative labels are
              heuristic mean-delta categories with a fixed margin, computed after all
              models are frozen. They are not p-values or proof of transfer. Calibration
              (ECE, multiclass Brier) and seed standard deviations describe stability on
              this selected graph pair and controlled condition only. PyGDA and external
              adaptation libraries are not integrated in this release.
            </div>
          </div>
        </div>
        """,
            """
        <div class="gs-callout warn">
          <div class="gs-callout-icon" aria-hidden="true">!</div>
          <div>
            <div class="gs-callout-title">不要把结果解读为一般性的适应成功</div>
            <div class="gs-callout-body">
              主要终点是目标域测试宏 F1。正/负迁移标签是带有固定 margin 的启发式均值差类别，
              在所有模型冻结后计算；它们不是 p 值或迁移证明。校准（ECE、多分类 Brier）与种子
              标准差只描述这一个图对与受控条件下的稳定性。本版本未集成 PyGDA 或外部适应库。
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
