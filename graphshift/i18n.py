"""Minimal English-first message catalog with a locale fallback hook.

The web interface calls :func:`translate` instead of hard-coding its static
labels. English is the only bundled locale in this release; adding another locale
means adding a dictionary with the same keys. A missing translation falls back
to English rather than crashing the dashboard.
"""

from __future__ import annotations

DEFAULT_LOCALE = "en"

TRANSLATIONS: dict[str, dict[str, str]] = {
    "en": {
        "brand.tagline": "Graph distribution shift, made inspectable.",
        "sidebar.workspace": "WORKSPACE",
        "sidebar.source": "Source domain",
        "sidebar.target": "Target domain",
        "sidebar.seed": "Random seed",
        "sidebar.seed_help": (
            "Controls synthetic generation, subgraph sampling, and graph layout."
        ),
        "sidebar.status": (
            "Stage 5 runs on CPU and needs no PyGDA install. "
            "Default synthetic pairs and direct lab links work offline."
        ),
        "hero.kicker": "GRAPH DISTRIBUTION SHIFT · INTERACTIVE LABORATORY",
        "hero.title": "GraphShift-Lab",
        "hero.subtitle": (
            "An Interactive Laboratory for Graph Distribution Shift and Domain Adaptation"
        ),
        "hero.body": (
            "Inspect graph domains, apply controlled shifts, compare source-only "
            "baselines, run GCN/CORAL-GCN adaptation diagnostics, and evaluate causal "
            "temporal and neural temporal link prediction through a web-first workspace "
            "with direct lab links."
        ),
        "hero.pill.stage": "Stage 5 · Neural temporal link prediction",
        "hero.pill.baselines": "Temporal GCN + direct lab links",
        "hero.pill.cpu": "CPU-first",
        "section.snapshot.eyebrow": "01 / SNAPSHOT",
        "section.snapshot.title": "Domain snapshot",
        "section.snapshot.caption": (
            "Full-graph properties for the selected source and target. "
            "Counts follow the structural view described at the bottom of this page."
        ),
        "section.topology.eyebrow": "02 / TOPOLOGY",
        "section.topology.title": "Graph structure",
        "section.topology.caption": (
            "Scroll to zoom, drag to pan, and hover for node details. A graph larger "
            "than the plotting budget is shown as a seeded induced subgraph."
        ),
        "section.distributions.eyebrow": "03 / COMPOSITION",
        "section.distributions.title": "Degree and class distributions",
        "section.distributions.caption": (
            "These charts always describe the complete graph, independent of any "
            "sampling used for the node-link view."
        ),
        "section.comparison.eyebrow": "04 / SIDE BY SIDE",
        "section.comparison.title": "Dataset profile comparison",
        "section.comparison.caption": (
            "A descriptive comparison, not a performance result. Delta is target minus source."
        ),
        "domain.source": "Source domain",
        "domain.target": "Target domain",
        "metric.nodes": "Nodes",
        "metric.edges": "Edges",
        "metric.features": "Feature dim.",
        "metric.classes": "Classes",
        "metric.average_degree": "Avg. degree",
        "metric.density": "Density",
        "compat.good.title": "Task-compatible domain pair",
        "compat.good.body": (
            "Feature space, label semantics, task, and class counts align. "
            "Compatibility is necessary, not sufficient, for positive transfer."
        ),
        "compat.warn.title": "Transfer compatibility not established",
        "compat.warn.body": (
            "Schema-level checks failed. The graphs can still be inspected, but do not "
            "treat this selection as a valid domain-adaptation benchmark."
        ),
        "compat.failed": "Failed checks: {checks}.",
        "compat.inspect": "Inspect compatibility checks",
        "graph.caption_full": (
            "Full graph shown: {nodes:,} nodes and {edges:,} edges. Node size and hover "
            "degree use the full graph."
        ),
        "graph.caption_sampled": (
            "Sampled view: {shown_nodes:,} of {total_nodes:,} nodes, with {shown_edges:,} "
            "induced edges from {total_edges:,} full-graph edges. Node size and hover "
            "degree use the sampled subgraph only."
        ),
        "graph.scope_full": "FULL GRAPH",
        "graph.scope_sampled": "SAMPLED SUBGRAPH",
        "chart.degree.title": "Degree distribution",
        "chart.class.title": "Class distribution",
        "chart.full_graph": "full graph",
        "chart.nodes": "Nodes",
        "chart.degree_x": "Total degree",
        "page.back": "Back to overview",
        "page.compat.eyebrow": "TRANSFER READINESS",
        "page.compat.title": "Domain compatibility",
        "page.compat.intro": (
            "Direct transfer is only well-defined when both domains share a task, "
            "feature space, and label semantics. This page records each check explicitly."
        ),
        "page.method.eyebrow": "METHODOLOGY",
        "page.method.title": "How GraphShift-Lab counts, shifts, adapts, and evaluates",
        "page.method.intro": (
            "A compact reference for counting rules, controlled shift operators, the "
            "source-only, adaptation, causal temporal, and neural temporal protocols, "
            "diagnostics, and the research boundary of this release."
        ),
        "footer.scope": (
            "Stage 5 reports descriptive diagnostics for controlled synthetic simulations, "
            "including a neural temporal snapshot GCN. The default neural model does not beat "
            "the Stage 4 engineered-feature baseline; no general adaptation, neural "
            "superiority, or forecasting claim is made."
        ),
        "footer.method_link": "Read the methodology",
    }
}

SUPPORTED_LOCALES: tuple[str, ...] = tuple(TRANSLATIONS)


def translate(key: str, *, locale: str = DEFAULT_LOCALE, **values: object) -> str:
    """Look up a message and format named placeholders.

    Unknown locales and missing keys in a known locale fall back to English. An
    unknown key in English raises ``KeyError`` so typos are caught by tests.
    """

    locale_messages = TRANSLATIONS.get(locale, {})
    template = locale_messages.get(key)
    if template is None:
        template = TRANSLATIONS[DEFAULT_LOCALE].get(key)
    if template is None:
        raise KeyError(f"Unknown translation key: {key!r}")
    return template.format(**values) if values else template
