"""Interactive Stage 2 controlled-shift and source-only baseline laboratory."""

from __future__ import annotations

from dataclasses import asdict

import pandas as pd
import streamlit as st

from graphshift.config import load_config
from graphshift.evaluation import EvaluationReport, evaluate_baselines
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

_CONDITION_LABELS = {
    "unshifted_target": "Unshifted target",
    "shifted_target": "Controlled shift",
}
_SPLIT_ROLES = {
    "source_test": "same-domain check",
    "target_val": "diagnostic only",
    "target_test": "final held-out",
}


def _render_recipe_controls(default: ShiftRecipe) -> ShiftRecipe:
    feature = default.feature or FeatureShiftConfig()
    edge = default.edge or EdgeShiftConfig()
    label_noise = default.label_noise or LabelNoiseConfig()

    first_row = st.columns(4, gap="small")
    feature_offset = first_row[0].slider(
        "Feature offset",
        min_value=-1.0,
        max_value=1.0,
        value=float(feature.offset),
        step=0.05,
        key="s2_feature_offset",
    )
    feature_scale = first_row[1].slider(
        "Feature scale",
        min_value=0.5,
        max_value=1.5,
        value=float(feature.scale),
        step=0.05,
        key="s2_feature_scale",
    )
    feature_noise = first_row[2].slider(
        "Feature noise std.",
        min_value=0.0,
        max_value=0.5,
        value=float(feature.noise_std),
        step=0.01,
        key="s2_feature_noise",
    )
    recipe_seed = first_row[3].number_input(
        "Shift seed",
        min_value=0,
        max_value=MAX_SEED,
        value=int(default.seed),
        step=1,
        key="s2_recipe_seed",
    )

    second_row = st.columns(4, gap="small")
    edge_drop_percent = second_row[0].slider(
        "Edge drop",
        min_value=0,
        max_value=50,
        value=int(round(edge.drop_fraction * 100)),
        step=1,
        format="%d%%",
        key="s2_edge_drop",
    )
    edge_add_percent = second_row[1].slider(
        "Edge add",
        min_value=0,
        max_value=50,
        value=int(round(edge.add_fraction * 100)),
        step=1,
        format="%d%%",
        key="s2_edge_add",
    )
    label_flip_percent = second_row[2].slider(
        "Label flip",
        min_value=0,
        max_value=30,
        value=int(round(label_noise.flip_fraction * 100)),
        step=1,
        format="%d%%",
        key="s2_label_flip",
    )
    second_row[3].caption("All random sub-steps use local generators derived from the shift seed.")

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
        st.info(f"Set at least one non-identity change to run the Shift lab. ({exc})")
        st.stop()
        raise RuntimeError("Streamlit did not stop after an identity recipe.") from exc


def _feature_equation(recipe: ShiftRecipe) -> str:
    if recipe.feature is None:
        return "Features unchanged"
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
                        "Condition": _CONDITION_LABELS[condition_key],
                        "Baseline": baseline.baseline,
                        "Split": split,
                        "Role": _SPLIT_ROLES[split],
                        "Rows": metrics.rows,
                        "Accuracy": metrics.accuracy,
                        "Balanced accuracy": metrics.balanced_accuracy,
                        "Macro F1": metrics.macro_f1,
                    }
                )
    return pd.DataFrame(rows)


def _selection_payload(reports: dict[str, EvaluationReport]) -> dict[str, object]:
    return {
        _CONDITION_LABELS[condition]: {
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
        "STAGE 2 / CONTROLLED SHIFT",
        "Shift lab",
        "Add a typed perturbation to the target domain, inspect its provenance, and "
        "check source-only baselines under a leakage-separated evaluation protocol.",
    )
    render_compatibility_banner(workspace.compatibility)
    if not workspace.compatibility.compatible:
        st.info(
            "The Shift lab only evaluates schema-compatible pairs. Return to Overview "
            "and choose a compatible source/target combination."
        )
        st.stop()

    default_recipe = load_shift_recipe(ROOT / "configs" / "stage2_shift.json")
    with st.expander("Controlled shift recipe", expanded=True):
        st.caption(
            "The recipe is applied to the target domain only. Sliders are percentages "
            "of the original canonical edge count or node count; all changes are "
            "recorded in the reproducibility record."
        )
        recipe = _render_recipe_controls(default_recipe)

    fit_seed = get_workspace_selection(config).seed
    try:
        with st.spinner("Applying the controlled shift and fitting source-only baselines…"):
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
        st.error("Could not run this shift recipe on the selected domains.")
        st.caption(str(exc))
        st.stop()
        raise RuntimeError("Streamlit did not stop after a shift lab error.") from exc

    summary = shifted.summary
    render_section_header(
        "01 / INTERVENTION",
        "Controlled shift summary",
        "The recipe creates a new validated target object; the original target domain "
        "is unchanged.",
    )
    metric_columns = st.columns(5, gap="small")
    cards = (
        ("Base edges", f"{summary.base_edges:,}"),
        ("Shifted edges", f"{summary.shifted_edges:,}"),
        ("Edges dropped", f"{summary.dropped_edges:,}"),
        ("Edges added", f"{summary.added_edges:,}"),
        ("Labels flipped", f"{summary.changed_labels:,}"),
    )
    for column, (label, value) in zip(metric_columns, cards, strict=True):
        column.metric(label, value)
    feature_note = _feature_equation(recipe) if recipe.feature is not None else "Features unchanged"
    st.caption(
        f"{feature_note}. Shift seed: {recipe.seed}. The target graph's masks are "
        "preserved exactly; labels and edges are changed only by the configured operators."
    )
    with st.expander("Inspect controlled-shift provenance"):
        st.json(
            {
                "recipe": recipe.to_dict(),
                "summary": asdict(summary),
                "base_target_provenance": asdict(workspace.pair.target.provenance),
            }
        )

    render_section_header(
        "02 / SOURCE-ONLY BASELINES",
        "Leakage-separated held-out evaluation",
        "Scores are descriptive metrics from actual fits on the selected domains, "
        "not fabricated or illustrative values.",
    )
    st.markdown(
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
        unsafe_allow_html=True,
    )
    table = _results_table(reports)
    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        column_config={
            "Accuracy": st.column_config.NumberColumn(format="%.4f"),
            "Balanced accuracy": st.column_config.NumberColumn(format="%.4f"),
            "Macro F1": st.column_config.NumberColumn(format="%.4f"),
        },
    )
    with st.expander("Inspect model selection and protocol record"):
        st.json(_selection_payload(reports))
        st.caption(
            "Protocol: source_only_v1 | fit: source_train | selection: source_val | "
            "refit: source_train + source_val | reports: source_test, target_val, "
            "target_test."
        )
    st.markdown(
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
        unsafe_allow_html=True,
    )
    render_footer()


if __name__ == "__main__":
    main()
