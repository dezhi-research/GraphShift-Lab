"""Interactive Stage 5 neural temporal link-prediction laboratory."""

from __future__ import annotations

from dataclasses import asdict, replace

import pandas as pd
import streamlit as st

from graphshift.config import load_config
from graphshift.temporal import (
    Stage5Config,
    Stage5StudyReport,
    generate_stage4_pair,
    load_stage5_config,
    run_stage5_study,
)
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
_SPLIT_ORDER = ("source_test", "target_val", "target_test")
_METRIC_COLUMNS = (
    ("roc_auc", "ROC-AUC"),
    ("average_precision", "Average precision"),
    ("accuracy", "Accuracy @0.5"),
    ("f1", "F1 @0.5"),
)
_STAGE4_DEFAULT_TARGET_TEST_ROC_AUC = 0.6862


@st.cache_resource(
    show_spinner="Training Stage 5 Temporal GCN on CPU (first load only)…", max_entries=8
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
                "Predictor": _PREDICTOR_LABELS[evaluation.predictor],
                "Split": split,
            }
            for metric, column in _METRIC_COLUMNS:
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
                        "Predictor": _PREDICTOR_LABELS[evaluation.predictor],
                        "Seed": seed_result.seed,
                        "Split": split,
                        "ROC-AUC": metrics.roc_auc,
                        "Average precision": metrics.average_precision,
                        "Accuracy @0.5": metrics.accuracy,
                        "F1 @0.5": metrics.f1,
                        "Final train loss": seed_result.final_train_loss,
                    }
                )
    return pd.DataFrame(rows)


def main() -> None:
    """Render Stage 5 neural training controls, metrics, and limits."""

    base_config = load_config(ROOT / "configs" / "stage1.json")
    selection = get_workspace_selection(base_config)
    render_back_link()
    render_page_header(
        "STAGE 5 / NEURAL TEMPORAL LINK PREDICTION",
        "Neural temporal lab",
        "Train a causal snapshot Temporal GCN on source history, fuse Stage 4 causal "
        "pair features in a learned link decoder, and compare with a target-supervised "
        "reference under the same strict chronological protocol.",
    )
    st.markdown(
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
        unsafe_allow_html=True,
    )
    config, report = _run_stage5_lab(selection.seed)
    source_agg = report.neural_evaluations[0].aggregates["target_test"]["roc_auc"]
    reference_agg = report.neural_evaluations[1].aggregates["target_test"]["roc_auc"]
    gap = report.transfer_gap

    render_section_header(
        "01 / NEURAL TRAINING SETUP",
        "Causal snapshots, fixed budget, seed-isolated training",
        "Every prediction time builds its own history adjacency. All models are fitted "
        "before target-test examples are built; validation is diagnostic only.",
    )
    columns = st.columns(4, gap="small")
    cards = (
        ("Temporal seeds", str(len(config.seeds))),
        ("GCN hidden channels", str(config.hidden_channels)),
        ("Epochs per seed", str(config.epochs)),
        ("Train snapshots", "13"),
    )
    for column, (label, value) in zip(columns, cards, strict=True):
        column.metric(label, value)
    st.caption(
        f"Seeds: {', '.join(str(seed) for seed in config.seeds)}. "
        f"Fixed epoch budget: {config.epochs}; final epoch used; no early stopping or "
        f"checkpoint selection. Decoder inputs: causal pair features + Temporal GCN "
        f"pair representation. Dropout {config.dropout}, learning rate {config.learning_rate}, "
        f"weight decay {config.weight_decay}."
    )

    render_section_header(
        "02 / NEURAL LINK-PREDICTION RESULTS",
        "Source transfer vs target-supervised neural reference",
        "Values are mean ± sample standard deviation across the configured seeds on the "
        "strict chronological target-test future edges. No target-test label enters "
        "fitting or model selection.",
    )
    result_columns = st.columns(3, gap="small")
    result_cards = (
        ("Source-transfer GCN · target ROC-AUC", f"{source_agg.mean:.4f} ± {source_agg.std:.4f}"),
        (
            "Target-supervised GCN · target ROC-AUC",
            f"{reference_agg.mean:.4f} ± {reference_agg.std:.4f}",
        ),
        ("Paired ROC-AUC gap", f"{gap.mean_gap:+.4f} ± {gap.std_gap:.4f}"),
    )
    for column, (label, value) in zip(result_columns, result_cards, strict=True):
        column.metric(label, value)
    st.caption(
        "Paired gap = per-seed target-supervised reference ROC-AUC minus per-seed "
        "source-transfer ROC-AUC; the displayed interval is sample standard deviation, "
        "not a confidence interval."
    )
    st.dataframe(_summary_frame(report), hide_index=True, width="stretch")
    if config.seed == 42:
        st.markdown(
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
            unsafe_allow_html=True,
        )
    with st.expander("Inspect neural temporal protocol and training config"):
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
    with st.expander("Inspect per-seed neural metrics"):
        st.dataframe(_per_seed_frame(report), hide_index=True, width="stretch")
    with st.expander("Inspect Stage 5 training details"):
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
        "03 / INTERPRETATION BOUNDARY",
        "What this neural temporal diagnostic does and does not prove",
        "A neural model on a small synthetic temporal simulation is an empirical baseline, "
        "not a production forecasting or adaptation claim.",
    )
    st.markdown(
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
        unsafe_allow_html=True,
    )
    render_footer()


if __name__ == "__main__":
    main()
