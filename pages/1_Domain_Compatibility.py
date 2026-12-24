"""Explain whether the chosen source and target define a transferable task."""

from __future__ import annotations

import streamlit as st

from graphshift.config import load_config
from graphshift.i18n import translate as _
from graphshift.ui import (
    ROOT,
    get_workspace_selection,
    load_workspace_or_stop,
    render_back_link,
    render_compatibility_banner,
    render_compatibility_checks,
    render_contract_table,
    render_footer,
    render_page_header,
    render_section_header,
)


def main() -> None:
    """Render contract comparison and required transfer-readiness checks."""

    config = load_config(ROOT / "configs" / "stage1.json")
    selection = get_workspace_selection(config)
    workspace = load_workspace_or_stop(selection, config)

    render_back_link()
    render_page_header(
        _("page.compat.eyebrow"),
        _("page.compat.title"),
        _("page.compat.intro"),
    )
    render_compatibility_banner(workspace.compatibility, show_link=False)

    render_section_header(
        "01 / SCHEMA CONTRACT",
        "Dataset contracts",
        "The contracts below are declared by each dataset adapter, not inferred from "
        "matching tensor shapes.",
    )
    render_contract_table(workspace)

    render_section_header(
        "02 / REQUIRED CHECKS",
        "Transfer-readiness checks",
        "Every condition must pass before Stage 1 treats the pair as a direct "
        "node-classification transfer task.",
    )
    render_compatibility_checks(workspace.compatibility)

    render_section_header(
        "03 / INTERPRETATION",
        "What the verdict means — and what it does not",
        "A schema check is a prerequisite for a meaningful experiment, not evidence of "
        "algorithm effectiveness.",
    )
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown(
            """
            <div class="gs-two-col-title">Compatible is necessary, not sufficient</div>
            <p class="gs-two-col-body">
              A passing verdict means both domains declare the same node-classification
              task, feature space, label space, and class count. It says nothing about how
              large the distribution shift is or whether a model will transfer. Feature,
              structure, and label shifts can still harm performance.
            </p>
            <div class="gs-two-col-title">Incompatible means direct transfer is undefined</div>
            <p class="gs-two-col-body">
              Different feature dimensions or meanings, different label semantics, or a
              different task cannot be treated as one supervised problem. Stage 1 applies
              no feature adapter, label mapping, or domain-adaptation algorithm; a failed
              check is a warning to redesign the comparison, not a number to optimize.
            </p>
            """,
            unsafe_allow_html=True,
        )
    with right:
        st.markdown(
            """
            <div class="gs-two-col-title">No model, training, or selection happens here</div>
            <p class="gs-two-col-body">
              Stage 1 is read-only and observational. No classifier is trained, no
              hyperparameter or checkpoint is selected, and no performance score is
              produced. Class counts are descriptive summaries. Target labels therefore
              cannot enter unsupervised training or model selection in this release.
            </p>
            <div class="gs-two-col-title">Real datasets are optional and cached</div>
            <p class="gs-two-col-body">
              Cora, CiteSeer, and PubMed are loaded through PyG Planetoid and cached as
              normalized tensors after the first successful download. If their download
              host is unavailable, the synthetic domains remain fully functional offline.
            </p>
            """,
            unsafe_allow_html=True,
        )

    render_footer()


if __name__ == "__main__":
    main()
