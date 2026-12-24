"""Direct-link definitions shared by the app launcher, redirects, and documentation."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class LabLink:
    """One bookmarkable lab entry with its Streamlit page path."""

    key: str
    title: str
    page: str
    icon: str
    description: str
    title_zh: str
    description_zh: str


LAB_LINKS: tuple[LabLink, ...] = (
    LabLink(
        "shift",
        "Shift lab",
        "pages/3_Shift_Lab.py",
        ":material/tune:",
        "Open the controlled-shift lab and non-neural baseline evaluation.",
        "偏移实验室",
        "打开受控偏移与非神经基线评估实验。",
    ),
    LabLink(
        "adaptation",
        "Adaptation lab",
        "pages/4_Adaptation_Lab.py",
        ":material/auto_graph:",
        "Open the GCN / CORAL-GCN multi-seed adaptation lab.",
        "适应实验室",
        "打开 GCN / CORAL-GCN 多种子域适应实验。",
    ),
    LabLink(
        "temporal",
        "Temporal lab",
        "pages/5_Temporal_Lab.py",
        ":material/timeline:",
        "Open the Stage 4 causal temporal link-prediction lab.",
        "时序实验室",
        "打开 Stage 4 因果时序链接预测实验。",
    ),
    LabLink(
        "neural",
        "Neural temporal lab",
        "pages/6_Neural_Temporal_Lab.py",
        ":material/hub:",
        "Open the Stage 5 Temporal GCN neural link-prediction lab.",
        "神经时序实验室",
        "打开 Stage 5 Temporal GCN 神经链接预测实验。",
    ),
)

LAB_BY_KEY: dict[str, LabLink] = {link.key: link for link in LAB_LINKS}
LAB_PAGE_BY_KEY: dict[str, str] = {link.key: link.page for link in LAB_LINKS}
LAB_PAGE_BY_KEY.update(
    {
        "overview": "pages/0_Overview.py",
        "compatibility": "pages/1_Domain_Compatibility.py",
        "methodology": "pages/2_Methodology.py",
    }
)


def direct_url(key: str) -> str:
    """Return the root-relative direct URL for a lab key."""

    if key not in LAB_PAGE_BY_KEY:
        raise ValueError(f"Unknown lab link key: {key!r}.")
    return f"/?lab={key}"


def requested_lab_key(query_params: object) -> str | None:
    """Read a single ``lab`` query value from a Streamlit-like mapping."""

    if not hasattr(query_params, "get"):
        return None
    value = query_params.get("lab")
    if isinstance(value, (list, tuple)):
        value = value[0] if value else None
    if isinstance(value, str) and value in LAB_PAGE_BY_KEY:
        return value
    return None
