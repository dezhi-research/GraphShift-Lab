"""Streamlit entrypoint and navigation for the GraphShift-Lab Stage 1 dashboard."""

from __future__ import annotations

import streamlit as st

from graphshift.config import load_config
from graphshift.seeding import validate_seed
from graphshift.ui import ROOT, configure_page, render_sidebar


def _apply_query_seed() -> None:
    """Apply a bookmarkable ``?seed=`` once without overriding later sidebar edits."""

    raw = st.query_params.get("seed")
    if isinstance(raw, list):
        raw = raw[0] if raw else None
    if not isinstance(raw, str):
        return
    try:
        seed = validate_seed(int(raw))
    except (TypeError, ValueError):
        return
    if st.session_state.get("_gs_query_seed") == raw:
        return
    st.session_state["_gs_query_seed"] = raw
    st.session_state["gs_seed"] = seed


def main() -> None:
    """Configure the app shell, register pages with explicit titles, and run the selection."""

    configure_page()
    config = load_config(ROOT / "configs" / "stage1.json")
    _apply_query_seed()
    # Shared widgets live in the entrypoint so their state survives page switches.
    render_sidebar(config)
    navigation = st.navigation(
        {
            "Explore": [
                st.Page(
                    "pages/0_Overview.py",
                    title="Overview",
                    icon=":material/insights:",
                    default=True,
                ),
                st.Page(
                    "pages/3_Shift_Lab.py",
                    title="Shift lab",
                    icon=":material/tune:",
                ),
                st.Page(
                    "pages/4_Adaptation_Lab.py",
                    title="Adaptation lab",
                    icon=":material/auto_graph:",
                ),
                st.Page(
                    "pages/5_Temporal_Lab.py",
                    title="Temporal lab",
                    icon=":material/timeline:",
                ),
                st.Page(
                    "pages/6_Neural_Temporal_Lab.py",
                    title="Neural temporal lab",
                    icon=":material/hub:",
                ),
            ],
            "Reference": [
                st.Page(
                    "pages/1_Domain_Compatibility.py",
                    title="Domain compatibility",
                    icon=":material/fact_check:",
                ),
                st.Page(
                    "pages/2_Methodology.py",
                    title="Methodology",
                    icon=":material/menu_book:",
                ),
            ],
        },
        position="sidebar",
        expanded=True,
    )
    navigation.run()


if __name__ == "__main__":
    main()
