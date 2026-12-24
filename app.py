"""Streamlit entrypoint and navigation for the GraphShift-Lab Stage 1 dashboard."""

from __future__ import annotations

import streamlit as st

from graphshift.config import load_config
from graphshift.i18n import SUPPORTED_LOCALES, localize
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


def _apply_query_language() -> None:
    """Apply a bookmarkable ``?lang=en|zh`` once without overriding later sidebar edits."""

    raw = st.query_params.get("lang")
    if isinstance(raw, list):
        raw = raw[0] if raw else None
    if not isinstance(raw, str) or raw not in SUPPORTED_LOCALES:
        return
    if st.session_state.get("_gs_query_language") == raw:
        return
    st.session_state["_gs_query_language"] = raw
    st.session_state["gs_language"] = raw


def main() -> None:
    """Configure the app shell, register pages with explicit titles, and run the selection."""

    configure_page()
    config = load_config(ROOT / "configs" / "stage1.json")
    _apply_query_seed()
    _apply_query_language()
    # Shared widgets live in the entrypoint so their state survives page switches.
    render_sidebar(config)
    navigation = st.navigation(
        {
            localize("Explore", "探索"): [
                st.Page(
                    "pages/0_Overview.py",
                    title=localize("Overview", "总览"),
                    icon=":material/insights:",
                    default=True,
                ),
                st.Page(
                    "pages/3_Shift_Lab.py",
                    title=localize("Shift lab", "偏移实验室"),
                    icon=":material/tune:",
                    url_path="Shift_Lab",
                ),
                st.Page(
                    "pages/4_Adaptation_Lab.py",
                    title=localize("Adaptation lab", "适应实验室"),
                    icon=":material/auto_graph:",
                    url_path="Adaptation_Lab",
                ),
                st.Page(
                    "pages/5_Temporal_Lab.py",
                    title=localize("Temporal lab", "时序实验室"),
                    icon=":material/timeline:",
                    url_path="Temporal_Lab",
                ),
                st.Page(
                    "pages/6_Neural_Temporal_Lab.py",
                    title=localize("Neural temporal lab", "神经时序实验室"),
                    icon=":material/hub:",
                    url_path="Neural_Temporal_Lab",
                ),
            ],
            localize("Reference", "参考"): [
                st.Page(
                    "pages/1_Domain_Compatibility.py",
                    title=localize("Domain compatibility", "域兼容性"),
                    icon=":material/fact_check:",
                    url_path="Domain_Compatibility",
                ),
                st.Page(
                    "pages/2_Methodology.py",
                    title=localize("Methodology", "方法论"),
                    icon=":material/menu_book:",
                    url_path="Methodology",
                ),
            ],
        },
        position="sidebar",
        expanded=True,
    )
    navigation.run()


if __name__ == "__main__":
    main()
