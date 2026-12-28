"""Interactive Stage 5 neural temporal link-prediction laboratory."""

from __future__ import annotations

from dataclasses import asdict, replace

import pandas as pd
import streamlit as st

from graphshift.config import load_config
from graphshift.i18n import localize
from graphshift.temporal import (
    Stage5Config,
    Stage5StudyReport,
    generate_stage4_pair,
    load_stage5_config,
    run_stage5_study,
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

_PREDICTOR_LABELS = {
    "temporal_gcn_source_transfer": "Temporal GCN · source transfer",
    "temporal_gcn_target_supervised_reference": "Temporal GCN · target-supervised reference",
}
_PREDICTOR_ZH = {
    "temporal_gcn_source_transfer": "Temporal GCN · 源域迁移",
    "temporal_gcn_target_supervised_reference": "Temporal GCN · 目标域监督参考",
}
_SPLIT_ORDER = ("source_test", "target_val", "target_test")
_STAGE4_DEFAULT_TARGET_TEST_ROC_AUC = 0.6862


def _predictor_label(name: str) -> str:
    return localize(_PREDICTOR_LABELS[name], _PREDICTOR_ZH[name])


def _metric_columns() -> tuple[tuple[str, str], ...]:
    return (
        ("roc_auc", "ROC-AUC"),
        ("average_precision", localize("Average precision", "平均精确率")),
        ("accuracy", localize("Accuracy @0.5", "准确率 @0.5")),
        ("f1", "F1 @0.5"),
    )


@st.cache_resource(
    show_spinner="Training Stage 5 Temporal GCN on CPU (first load only)… / 正在 CPU 上训练 Stage 5 Temporal GCN（仅首次加载）…",
    max_entries=8,
)
def _run_stage5_lab(
    seed: int,
) -> tuple[Stage5Config, Stage5StudyReport]:
    config = replace(
        load_stage5_config(ROOT / "configs" / "stage5.json"),
        seed=seed,
    )
    source, _, target, _ = generate_stage4_pair(config.seed)
    return config, run_stage5_study(source, target, config)


def _summary_frame(report: Stage5StudyReport) -> pd.DataFrame:
    rows: list[dict[str, str]] = []
    for evaluation in report.neural_evaluations:
        for split in _SPLIT_ORDER:
            aggregates = evaluation.aggregates.get(split)
            if aggregates is None:
                continue
            row = {
                localize("Predictor", "预测器"): _predictor_label(evaluation.predictor),
                localize("Split", "切分"): split,
            }
            for metric, column in _metric_columns():
                aggregate = aggregates[metric]
                row[column] = f"{aggregate.mean:.4f} ± {aggregate.std:.4f}"
            rows.append(row)
    return pd.DataFrame(rows)


def _per_seed_frame(report: Stage5StudyReport) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for evaluation in report.neural_evaluations:
        for seed_result in evaluation.seeds:
            for split, metrics in seed_result.metrics.items():
                rows.append(
                    {
                        localize("Predictor", "预测器"): _predictor_label(evaluation.predictor),
                        localize("Seed", "种子"): seed_result.seed,
                        localize("Split", "切分"): split,
                        "ROC-AUC": metrics.roc_auc,
                        localize("Average precision", "平均精确率"): metrics.average_precision,
                        localize("Accuracy @0.5", "准确率 @0.5"): metrics.accuracy,
                        "F1 @0.5": metrics.f1,
                        localize("Final train loss", "最终训练损失"): seed_result.final_train_loss,
                    }
                )
    return pd.DataFrame(rows)


def main() -> None:
    """Render Stage 5 neural training controls, metrics, and limits."""

    base_config = load_config(ROOT / "configs" / "stage1.json")
    selection = get_workspace_selection(base_config)
    render_back_link()
    if use_stage9("neural_temporal", 5):
        render_stage9(selection.seed, "neural_temporal")
        render_footer()
        return
    render_page_header(
        localize("STAGE 5 / NEURAL TEMPORAL LINK PREDICTION", "STAGE 5 / 神经时序链接预测"),
        localize("Neural temporal lab", "神经时序实验室"),
        localize(
            "Train a causal snapshot Temporal GCN on source history, fuse Stage 4 causal "
            "pair features in a learned link decoder, and compare with a target-supervised "
            "reference under the same strict chronological protocol.",
            "在源域历史上训练因果 snapshot Temporal GCN，将 Stage 4 因果 pair features "
            "融合进学习式链接解码器，并在同样严格的时间协议下与目标域监督参考比较。",
        ),
    )
    st.markdown(
        localize(
            """
        <div class="gs-callout neutral">
          <div class="gs-callout-icon" aria-hidden="true">i</div>
          <div>
            <div class="gs-callout-title">Stage 5 neural lab: dedicated temporal pair</div>
            <div class="gs-callout-body">
              This lab reuses the dedicated shared-node synthetic temporal domains and
              the sidebar Random seed. It trains a two-layer snapshot Temporal GCN with
              GCNConv layers, a learned symmetric pair decoder, and seven causal pair
              features. The target-supervised reference is trained on target train links
              and is not an unsupervised adaptation method.
            </div>
          </div>
        </div>
        """,
            """
        <div class="gs-callout neutral">
          <div class="gs-callout-icon" aria-hidden="true">i</div>
          <div>
            <div class="gs-callout-title">Stage 5 神经实验室：专用时序域对</div>
            <div class="gs-callout-body">
              本实验室复用共享节点的合成时序域与侧栏随机种子，训练带 GCNConv 层的两层
              snapshot Temporal GCN、学习式对称 pair decoder 与 7 个因果 pair features。
              目标域监督参考在目标域训练链接上拟合，不是无监督适应方法。
            </div>
          </div>
        </div>
        """,
        ),
        unsafe_allow_html=True,
    )
    config, report = _run_stage5_lab(selection.seed)
    source_agg = report.neural_evaluations[0].aggregates["target_test"]["roc_auc"]
    reference_agg = report.neural_evaluations[1].aggregates["target_test"]["roc_auc"]
    gap = report.transfer_gap

    render_section_header(
        localize("01 / NEURAL TRAINING SETUP", "01 / 神经训练设置"),
        localize(
            "Causal snapshots, fixed budget, seed-isolated training",
            "因果快照、固定预算、种子隔离训练",
        ),
        localize(
            "Every prediction time builds its own history adjacency. All models are fitted "
            "before target-test examples are built; validation is diagnostic only.",
            "每个预测时间都单独构建历史邻接矩阵。所有模型拟合完成后才构造目标域测试例子；"
            "验证只用于诊断。",
        ),
    )
    columns = st.columns(4, gap="small")
    cards = (
        (localize("Temporal seeds", "时序种子数"), str(len(config.seeds))),
        (localize("GCN hidden channels", "GCN 隐藏通道数"), str(config.hidden_channels)),
        (localize("Epochs per seed", "每种子轮数"), str(config.epochs)),
        (localize("Train snapshots", "训练快照数"), "13"),
    )
    for column, (label, value) in zip(columns, cards, strict=True):
        column.metric(label, value)
    st.caption(
        localize(
            f"Seeds: {', '.join(str(seed) for seed in config.seeds)}. "
            f"Fixed epoch budget: {config.epochs}; final epoch used; no early stopping or "
            f"checkpoint selection. Decoder inputs: causal pair features + Temporal GCN "
            f"pair representation. Dropout {config.dropout}, learning rate {config.learning_rate}, "
            f"weight decay {config.weight_decay}.",
            f"种子：{', '.join(str(seed) for seed in config.seeds)}。"
            f"固定训练轮数：{config.epochs}；使用最后一轮，不早停、不按验证集选择 checkpoint。"
            f"解码器输入：因果 pair features + Temporal GCN 对表示。"
            f"dropout {config.dropout}、学习率 {config.learning_rate}、"
            f"权重衰减 {config.weight_decay}。",
        )
    )

    render_section_header(
        localize("02 / NEURAL LINK-PREDICTION RESULTS", "02 / 神经链接预测结果"),
        localize(
            "Source transfer vs target-supervised neural reference",
            "源域迁移与目标域监督神经参考对比",
        ),
        localize(
            "Values are mean ± sample standard deviation across the configured seeds on the "
            "strict chronological target-test future edges. No target-test label enters "
            "fitting or model selection.",
            "数值是配置种子在严格时间目标域测试未来边上的均值 ± 样本标准差。"
            "目标域测试标签不进入拟合或模型选择。",
        ),
    )
    result_columns = st.columns(3, gap="small")
    result_cards = (
        (
            localize(
                "Source-transfer GCN · target ROC-AUC",
                "源域迁移 GCN · 目标 ROC-AUC",
            ),
            f"{source_agg.mean:.4f} ± {source_agg.std:.4f}",
        ),
        (
            localize(
                "Target-supervised GCN · target ROC-AUC",
                "目标域监督 GCN · 目标 ROC-AUC",
            ),
            f"{reference_agg.mean:.4f} ± {reference_agg.std:.4f}",
        ),
        (
            localize("Paired ROC-AUC gap", "配对 ROC-AUC 差距"),
            f"{gap.mean_gap:+.4f} ± {gap.std_gap:.4f}",
        ),
    )
    for column, (label, value) in zip(result_columns, result_cards, strict=True):
        column.metric(label, value)
    st.caption(
        localize(
            "Paired gap = per-seed target-supervised reference ROC-AUC minus per-seed "
            "source-transfer ROC-AUC; the displayed interval is sample standard deviation, "
            "not a confidence interval.",
            "配对差距 = 每个 seed 的目标监督参考 ROC-AUC 减该 seed 的源域迁移 ROC-AUC；"
            "显示的是样本标准差，不是置信区间。",
        )
    )
    st.dataframe(_summary_frame(report), hide_index=True, width="stretch")
    if config.seed == 42:
        st.markdown(
            localize(
                f"""
            <div class="gs-callout warn">
              <div class="gs-callout-icon" aria-hidden="true">!</div>
              <div>
                <div class="gs-callout-title">Stage 5 negative result: neural model does not beat the Stage 4 baseline</div>
                <div class="gs-callout-body">
                  On the default seed 42, Stage 4 source-transfer temporal pair-logistic
                  target-test ROC-AUC is {_STAGE4_DEFAULT_TARGET_TEST_ROC_AUC:.4f}
                  (see Temporal lab), while this Stage 5 neural source-transfer mean is
                  {source_agg.mean:.4f} ± {source_agg.std:.4f}. The Temporal GCN with
                  pair-feature fusion does not improve over the engineered-feature linear
                  baseline on this synthetic setup. This is reported as a negative result,
                  not hidden or tuned away; do not infer general neural superiority.
                </div>
              </div>
            </div>
            """,
                f"""
            <div class="gs-callout warn">
              <div class="gs-callout-icon" aria-hidden="true">!</div>
              <div>
                <div class="gs-callout-title">Stage 5 负结果：神经模型没有超过 Stage 4 基线</div>
                <div class="gs-callout-body">
                  在默认 seed 42 下，Stage 4 源域迁移时序 pair-logistic 的目标域测试
                  ROC-AUC 为 {_STAGE4_DEFAULT_TARGET_TEST_ROC_AUC:.4f}（见 Temporal lab），
                  而 Stage 5 神经源域迁移的均值为 {source_agg.mean:.4f} ± {source_agg.std:.4f}。
                  带 pair-feature 融合的 Temporal GCN 这个小型合成设置上没有超过工程化特征
                  线性基线。这里如实报告为负结果，而不是隐藏或挑掉；也不要据此推断神经模型
                  普遍更强或更弱。
                </div>
              </div>
            </div>
            """,
            ),
            unsafe_allow_html=True,
        )
    with st.expander(
        localize(
            "Inspect neural temporal protocol and training config",
            "查看神经时序协议与训练配置",
        )
    ):
        st.json(
            {
                "protocol": asdict(report.protocol),
                "split": report.split.to_dict(),
                "config": config.to_dict(),
                "architecture": {
                    "encoder": "two-layer GCNConv + ReLU + dropout",
                    "decoder": "MLP over [product, absolute difference, sum] of node embeddings + causal pair features",
                    "pair_feature_dim": config.neural_config().pair_feature_dim,
                    "device": "CPU",
                    "optimizer": "Adam",
                    "loss": "BCEWithLogitsLoss",
                },
            }
        )
    with st.expander(localize("Inspect per-seed neural metrics", "查看逐种子神经指标")):
        st.dataframe(_per_seed_frame(report), hide_index=True, width="stretch")
    with st.expander(localize("Inspect Stage 5 training details", "查看 Stage 5 训练细节")):
        st.json(
            {
                "seeds": list(config.seeds),
                "train_rows_per_seed": report.neural_evaluations[0].seeds[0].train_rows,
                "train_snapshots_per_seed": report.neural_evaluations[0].seeds[0].train_snapshots,
                "final_train_loss_by_seed": {
                    str(seed_result.seed): seed_result.final_train_loss
                    for seed_result in report.neural_evaluations[0].seeds
                },
                "scope": "descriptive negative-result neural study only",
            }
        )

    render_section_header(
        localize("03 / INTERPRETATION BOUNDARY", "03 / 解释边界"),
        localize(
            "What this neural temporal diagnostic does and does not prove",
            "这个神经时序诊断能证明什么、不能证明什么",
        ),
        localize(
            "A neural model on a small synthetic temporal simulation is an empirical baseline, "
            "not a production forecasting or adaptation claim.",
            "小型合成时序模拟上的神经模型只是经验基线，不是生产预测或适应结论。",
        ),
    )
    st.markdown(
        localize(
            """
        <div class="gs-callout warn">
          <div class="gs-callout-icon" aria-hidden="true">!</div>
          <div>
            <div class="gs-callout-title">Neural result needs honest interpretation</div>
            <div class="gs-callout-body">
              Temporal GCN here is a snapshot encoder with hand-crafted causal pair
              features, not a TGN/TGAT-style memory network. It uses a small fixed
              training budget and a single synthetic shared-node domain pair. Target-test
              edges are read only after all models are fitted and selected. The target
              reference is not an adaptation method, and the gap is not a significance
              test. A lower neural score is a useful negative result, not a bug.
            </div>
          </div>
        </div>
        """,
            """
        <div class="gs-callout warn">
          <div class="gs-callout-icon" aria-hidden="true">!</div>
          <div>
            <div class="gs-callout-title">神经结果需要诚实解读</div>
            <div class="gs-callout-body">
              这里的 Temporal GCN 是带手工因果 pair features 的 snapshot 编码器，
              不是 TGN/TGAT 类记忆网络。它使用很小的固定训练预算和单一合成共享节点域对。
              目标域测试边只在所有模型拟合与选择之后读取。目标域参考不是适应方法，
              差距不是显著性检验；较低的神经分数是一个有用的负结果，不是程序错误。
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
