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
_SPLIT_ROLES = {
    "source_test": "same-domain check",
    "target_val": "diagnostic only",
    "target_test": "final held-out",
}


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
                    "Method": _ALGORITHM_LABELS[algorithm],
                    "Split": split,
                    "Role": _SPLIT_ROLES[split],
                    "Macro F1 (mean ± std)": _format_mean_std(
                        metrics["macro_f1"]["mean"], metrics["macro_f1"]["std"]
                    ),
                    "Accuracy (mean ± std)": _format_mean_std(
                        metrics["accuracy"]["mean"], metrics["accuracy"]["std"]
                    ),
                    "Balanced acc. (mean ± std)": _format_mean_std(
                        metrics["balanced_accuracy"]["mean"],
                        metrics["balanced_accuracy"]["std"],
                    ),
                    "ECE (mean ± std)": _format_mean_std(
                        metrics["ece"]["mean"], metrics["ece"]["std"]
                    ),
                    "Brier (mean ± std)": _format_mean_std(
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
            "Positive transfer signal — descriptive",
        )
    if label == "negative_transfer":
        return (
            "warn",
            "!",
            "Negative transfer signal — descriptive",
        )
    return (
        "neutral",
        "i",
        "No clear transfer change — descriptive",
    )


def main() -> None:
    """Render form-driven Stage 3 training controls, results, and diagnostics."""

    config = load_config(ROOT / "configs" / "stage1.json")
    selection = get_workspace_selection(config)
    workspace = load_workspace_or_stop(selection, config)
    render_back_link()
    render_page_header(
        "STAGE 3 / GRAPH ADAPTATION",
        "Adaptation lab",
        "Train a source-only GCN and a CORAL-GCN under a fixed multi-seed budget, "
        "then inspect paired transfer signals, calibration, and seed variability.",
    )
    render_compatibility_banner(workspace.compatibility)
    if not workspace.compatibility.compatible:
        st.info(
            "The Adaptation lab only evaluates schema-compatible pairs. Return to "
            "Overview and choose a compatible source/target combination."
        )
        st.stop()

    default_stage3 = load_stage3_config(ROOT / "configs" / "stage3.json")
    default_recipe = load_shift_recipe(ROOT / "configs" / "stage2_shift.json")
    learning_rate_options = sorted(
        {0.001, 0.005, 0.01, 0.02, 0.05, default_stage3.training.learning_rate}
    )

    with st.expander("Experiment controls", expanded=True):
        st.caption(
            "Hyperparameters and epochs are fixed before training for every seed. "
            "The controlled condition applies the default recipe from "
            "configs/stage2_shift.json. Changing controls reruns only when you submit."
        )
        with st.form("adaptation_experiment_form"):
            top_row = st.columns(4, gap="small")
            condition_label = top_row[0].selectbox(
                "Target condition",
                options=_CONDITION_OPTIONS,
                index=0,
                key="s3_condition",
            )
            hidden_channels = top_row[1].number_input(
                "Hidden channels",
                min_value=4,
                max_value=128,
                value=int(default_stage3.training.hidden_channels),
                step=4,
                key="s3_hidden",
            )
            epochs = top_row[2].number_input(
                "Epochs",
                min_value=1,
                max_value=400,
                value=int(default_stage3.training.epochs),
                step=10,
                key="s3_epochs",
            )
            coral_weight = top_row[3].number_input(
                "CORAL weight",
                min_value=0.0,
                max_value=5.0,
                value=float(default_stage3.training.coral_weight),
                step=0.1,
                format="%.2f",
                key="s3_coral_weight",
            )
            bottom_row = st.columns(3, gap="small")
            learning_rate = bottom_row[0].selectbox(
                "Learning rate",
                options=learning_rate_options,
                index=learning_rate_options.index(default_stage3.training.learning_rate),
                format_func=lambda value: f"{value:g}",
                key="s3_learning_rate",
            )
            seeds = bottom_row[1].text_input(
                "Seeds (comma-separated)",
                value=", ".join(str(seed) for seed in default_stage3.seeds),
                key="s3_seeds",
            )
            bottom_row[2].caption(
                f"Fixed: weight decay {default_stage3.training.weight_decay:g}, "
                f"dropout {default_stage3.training.dropout:g}, transfer margin "
                f"{default_stage3.transfer_margin:g}, ECE bins {default_stage3.ece_bins}."
            )
            submitted = st.form_submit_button(
                "Run adaptation experiment",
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
        st.error("Invalid experiment controls.")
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
            with st.spinner("Training GCN and CORAL-GCN across seeds on CPU…"):
                report = run_adaptation_study(
                    workspace.pair.source,
                    workspace.pair.target,
                    current_config,
                    shift_recipe=recipe,
                )
        except ValueError as exc:
            st.error("Could not run the adaptation experiment for this configuration.")
            st.caption(str(exc))
            st.stop()
            raise RuntimeError("Streamlit did not stop after an adaptation error.") from exc
        st.session_state["s3_adapt_report"] = report
        st.session_state["s3_adapt_signature"] = current_signature
        stored_report = report
        stored_signature = current_signature
    elif stored_signature != current_signature:
        st.info(
            "Controls changed since the last run. Click 'Run adaptation experiment' "
            "to update; the last completed run is shown below."
        )

    report = stored_report
    assert report is not None
    diagnosis = report.diagnosis
    if report.condition == "controlled_shift" and report.shift_summary is not None:
        condition_text = (
            f"Controlled shift: {report.shift_summary.base_edges} → "
            f"{report.shift_summary.shifted_edges} edges, "
            f"{report.shift_summary.dropped_edges} dropped, "
            f"{report.shift_summary.added_edges} added, "
            f"{report.shift_summary.changed_labels} labels flipped."
        )
    else:
        condition_text = "Unshifted target domain."
    active_signature = stored_signature or current_signature
    active_training = active_signature["training"]
    st.caption(
        f"{condition_text} Showing the last completed run: seeds {active_signature['seeds']}, "
        f"{active_training['epochs']} epochs, hidden {active_training['hidden_channels']}, "
        f"learning rate {active_training['learning_rate']:g}, CORAL weight "
        f"{active_training['coral_weight']:g}."
    )

    render_section_header(
        "01 / ADAPTATION RESULT",
        "Source-only GCN vs CORAL-GCN",
        "Each value is the mean ± sample standard deviation across the configured seeds "
        "on the selected target condition.",
    )
    mean_target = {
        algorithm: report.aggregates[algorithm]["target_test"]["macro_f1"]
        for algorithm in (SOURCE_ONLY_GCN, CORAL_GCN)
    }
    summary_columns = st.columns(3, gap="small")
    summary_columns[0].metric(
        "Source-only GCN · target macro F1",
        _format_mean_std(mean_target[SOURCE_ONLY_GCN]["mean"], mean_target[SOURCE_ONLY_GCN]["std"]),
    )
    summary_columns[1].metric(
        "CORAL-GCN · target macro F1",
        _format_mean_std(mean_target[CORAL_GCN]["mean"], mean_target[CORAL_GCN]["std"]),
    )
    summary_columns[2].metric(
        "Paired mean delta",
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
              Paired target-test macro-F1 delta (CORAL-GCN minus source-only GCN) is
              <strong>{diagnosis.mean_delta:+.4f} ± {diagnosis.std_delta:.4f}</strong>
              across seeds {", ".join(str(seed) for seed in report.config.seeds)}.
              Positive requires mean delta &gt; {diagnosis.margin:.4f}; negative requires
              &lt; -{diagnosis.margin:.4f}. This is a fixed descriptive rule, not a
              significance test or evidence of general adaptation success.
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    table = _aggregate_table(report)
    st.dataframe(table, hide_index=True, width="stretch")
    with st.expander("Inspect run configuration and controlled-shift summary"):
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
    with st.expander("Inspect per-seed metrics and calibration"):
        st.json(_per_seed_summary(report))
    with st.expander("Inspect protocol and diagnosis record"):
        st.json(
            {
                "protocol": asdict(report.protocol),
                "diagnosis": asdict(diagnosis),
            }
        )

    st.markdown(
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
        unsafe_allow_html=True,
    )
    render_section_header(
        "02 / INTERPRETATION BOUNDARY",
        "What this diagnostic does and does not prove",
        "A controlled simulation with two specific models is a sanity check, not a "
        "generalization claim.",
    )
    st.markdown(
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
        unsafe_allow_html=True,
    )
    render_footer()


if __name__ == "__main__":
    main()
