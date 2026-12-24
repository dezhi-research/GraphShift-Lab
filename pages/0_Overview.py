"""Overview page for the GraphShift-Lab Stage 1 Streamlit dashboard."""

from __future__ import annotations

import streamlit as st

from graphshift.config import load_config
from graphshift.links import LAB_PAGE_BY_KEY, requested_lab_key
from graphshift.ui import (
    ROOT,
    get_workspace_selection,
    load_workspace_or_stop,
    render_comparison_section,
    render_compatibility_banner,
    render_distribution_section,
    render_domain_snapshot,
    render_footer,
    render_graph_section,
    render_hero,
    render_method_note,
    render_quick_launch,
)


def main() -> None:
    """Render the complete observational dashboard."""

    config = load_config(ROOT / "configs" / "stage1.json")
    requested_lab = requested_lab_key(st.query_params)
    if requested_lab is not None and requested_lab != "overview":
        del st.query_params["lab"]
        st.switch_page(LAB_PAGE_BY_KEY[requested_lab])
    selection = get_workspace_selection(config)
    render_hero()
    render_quick_launch()
    workspace = load_workspace_or_stop(selection, config)

    render_compatibility_banner(workspace.compatibility)
    render_domain_snapshot(workspace)
    render_graph_section(workspace)
    render_distribution_section(workspace)
    render_comparison_section(workspace)
    render_method_note()
    render_footer()


if __name__ == "__main__":
    main()
