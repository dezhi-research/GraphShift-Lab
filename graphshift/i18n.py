"""Bilingual UI catalog and active-locale helpers for the Streamlit interface.

English is the default/fallback locale. The sidebar language selector stores
``gs_language`` in Streamlit session state; :func:`translate` and
:func:`localize` resolve that state on every rerun. Missing keys in a locale
fall back to English, while an unknown English key raises ``KeyError``.
"""

from __future__ import annotations

DEFAULT_LOCALE = "en"

TRANSLATIONS: dict[str, dict[str, str]] = {
    "en": {
        "brand.tagline": "Graph distribution shift, made inspectable.",
        "sidebar.language": "Language / 语言",
        "sidebar.workspace": "WORKSPACE",
        "sidebar.source": "Source domain",
        "sidebar.target": "Target domain",
        "sidebar.seed": "Random seed",
        "sidebar.seed_help": (
            "Controls synthetic generation, subgraph sampling, and graph layout."
        ),
        "sidebar.status": (
            "Stage 8 · English / 简体中文. Published on GHCR, CPU-first and no PyGDA install. "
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
            "temporal and neural temporal link prediction through a bilingual web-first "
            "workspace with direct lab links."
        ),
        "hero.pill.stage": "Stage 8 · Bilingual · Published on GHCR",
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
    },
    "zh": {
        "brand.tagline": "让图分布偏移清晰可见。",
        "sidebar.language": "界面语言 / Language",
        "sidebar.workspace": "工作区",
        "sidebar.source": "源域",
        "sidebar.target": "目标域",
        "sidebar.seed": "随机种子",
        "sidebar.seed_help": "控制合成数据生成、子图采样与图布局。",
        "sidebar.status": (
            "Stage 8 · 中英双语 · GHCR 镜像已发布。CPU 运行，无需安装 PyGDA。"
            "默认合成数据对与直达实验链接均可离线使用。"
        ),
        "hero.kicker": "图分布偏移 · 交互式实验平台",
        "hero.title": "GraphShift-Lab",
        "hero.subtitle": "面向图分布偏移与域适应的交互式科研实验平台",
        "hero.body": (
            "从网页端检查图域、施加受控偏移、比较源域基线、运行 GCN/CORAL-GCN "
            "适应诊断，并评估因果时序与神经时序链接预测。支持 English / 简体中文切换，"
            "页面内提供直达各实验的链接。"
        ),
        "hero.pill.stage": "Stage 8 · 中英双语 · GHCR 镜像已发布",
        "hero.pill.baselines": "Temporal GCN + 直达实验链接",
        "hero.pill.cpu": "优先 CPU",
        "section.snapshot.eyebrow": "01 / 域快照",
        "section.snapshot.title": "域快照",
        "section.snapshot.caption": ("所选源域与目标域的完整图属性。计数口径与本页底部说明一致。"),
        "section.topology.eyebrow": "02 / 拓扑结构",
        "section.topology.title": "图结构",
        "section.topology.caption": (
            "滚轮缩放、拖拽平移、悬停查看节点详情。节点数超过绘图预算时，"
            "会显示由随机种子确定的诱导子图。"
        ),
        "section.distributions.eyebrow": "03 / 构成分布",
        "section.distributions.title": "度分布与类别分布",
        "section.distributions.caption": (
            "这些图表始终基于完整图统计，与节点-连边视图的采样无关。"
        ),
        "section.comparison.eyebrow": "04 / 并排比较",
        "section.comparison.title": "数据集画像对比",
        "section.comparison.caption": "这是描述性比较，不是性能结果。差值 = 目标域 − 源域。",
        "domain.source": "源域",
        "domain.target": "目标域",
        "metric.nodes": "节点数",
        "metric.edges": "边数",
        "metric.features": "特征维度",
        "metric.classes": "类别数",
        "metric.average_degree": "平均度",
        "metric.density": "密度",
        "compat.good.title": "任务兼容的域对",
        "compat.good.body": (
            "特征空间、标签语义、任务与类别数均对齐。兼容性是正向迁移的必要条件，而非充分条件。"
        ),
        "compat.warn.title": "尚未建立可迁移兼容性",
        "compat.warn.body": (
            "模式级检查未通过。仍可查看图结构，但不要把该组合当作有效的域适应基准。"
        ),
        "compat.failed": "未通过的检查：{checks}。",
        "compat.inspect": "查看兼容性检查",
        "graph.caption_full": (
            "展示完整图：{nodes:,} 个节点、{edges:,} 条边。节点大小与悬停度使用完整图。"
        ),
        "graph.caption_sampled": (
            "采样视图：展示 {shown_nodes:,} / {total_nodes:,} 个节点，"
            "包含 {shown_edges:,} 条诱导边（完整图共 {total_edges:,} 条边）。"
            "节点大小与悬停度仅使用所示子图。"
        ),
        "graph.scope_full": "完整图",
        "graph.scope_sampled": "采样子图",
        "chart.degree.title": "度分布",
        "chart.class.title": "类别分布",
        "chart.full_graph": "完整图",
        "chart.nodes": "节点数",
        "chart.degree_x": "总度",
        "page.back": "返回总览",
        "page.compat.eyebrow": "迁移就绪度",
        "page.compat.title": "域兼容性",
        "page.compat.intro": (
            "只有当两个域共享任务、特征空间与标签语义时，直接迁移才有明确定义。"
            "本页逐项记录检查结果。"
        ),
        "page.method.eyebrow": "方法论",
        "page.method.title": "GraphShift-Lab 如何统计、偏移、适应与评估",
        "page.method.intro": (
            "本页集中说明统计口径、受控偏移算子、源域基线、域适应、因果与神经时序协议、"
            "诊断方法以及本版本的研究边界。"
        ),
        "footer.scope": (
            "Stage 5 报告受控合成模拟下的描述性诊断，包括神经时序 snapshot GCN。"
            "默认神经模型未超过 Stage 4 的工程化特征基线；"
            "不声称一般性的适应效果、神经优越性或生产预测能力。"
        ),
        "footer.method_link": "阅读方法论",
    },
}

SUPPORTED_LOCALES: tuple[str, ...] = tuple(TRANSLATIONS)


def get_active_locale() -> str:
    """Return the Streamlit session locale, falling back to English outside a session."""

    try:
        import streamlit as st

        locale = st.session_state.get("gs_language", DEFAULT_LOCALE)
    except Exception:
        return DEFAULT_LOCALE
    return locale if locale in TRANSLATIONS else DEFAULT_LOCALE


def translate(key: str, *, locale: str | None = None, **values: object) -> str:
    """Look up a message and format named placeholders.

    With ``locale=None`` the current Streamlit session language is used. Unknown
    locales and missing localized keys fall back to English; an unknown English
    key raises ``KeyError`` so typos are caught by tests.
    """

    active_locale = get_active_locale() if locale is None else locale
    locale_messages = TRANSLATIONS.get(active_locale, {})
    template = locale_messages.get(key)
    if template is None:
        template = TRANSLATIONS[DEFAULT_LOCALE].get(key)
    if template is None:
        raise KeyError(f"Unknown translation key: {key!r}")
    return template.format(**values) if values else template


def localize(english: str, chinese: str) -> str:
    """Choose a one-off page string for the active interface language."""

    return chinese if get_active_locale() == "zh" else english
