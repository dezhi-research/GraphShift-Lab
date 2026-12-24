"""Streamlit-specific presentation helpers kept outside statistics and plotting."""

from __future__ import annotations

import base64
import html
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import pandas as pd
import streamlit as st

from graphshift.analysis.statistics import (
    GraphStatistics,
    class_distribution,
    comparison_table,
    degree_distribution,
    summarize_bundle,
)
from graphshift.config import LabConfig
from graphshift.data import (
    CompatibilityReport,
    DatasetLoadError,
    DatasetRepository,
    DatasetSpec,
    DomainPair,
    GraphValidationError,
    check_domain_compatibility,
    load_domain_pair,
)
from graphshift.data.catalog import get_spec, list_specs
from graphshift.i18n import (
    DEFAULT_LOCALE,
    SUPPORTED_LOCALES,
    get_active_locale,
    localize,
)
from graphshift.i18n import translate as _
from graphshift.links import LAB_LINKS
from graphshift.seeding import MAX_SEED
from graphshift.visualization.plotting import (
    GRAPH_CONFIG,
    SOURCE_COLOR,
    TARGET_COLOR,
    build_class_distribution_figure,
    build_degree_distribution_figure,
    build_graph_figure,
)
from graphshift.visualization.transforms import GraphPlotData, prepare_graph_plot_data

ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = ROOT / "assets"
_DATASET_DESCRIPTIONS_ZH = {
    "synthetic-source": "源域风格的合成基准：更强的同质性、更低的特征噪声。",
    "synthetic-target": "目标域风格的合成基准：较弱的同质性、更高特征噪声与平均特征偏移。",
    "cora": "PyG Planetoid 引用网络，使用词袋节点特征。",
    "citeseer": "PyG Planetoid 引用网络，使用词袋节点特征。",
    "pubmed": "PyG Planetoid 糖尿病文献网络，使用 TF-IDF 节点特征。",
}


@dataclass(frozen=True, slots=True)
class WorkspaceSelection:
    """User-controlled dataset pair and seed for one dashboard session."""

    source_key: str
    target_key: str
    seed: int


@dataclass(frozen=True, slots=True)
class Workspace:
    """Cached data, full statistics, compatibility report, and plot-ready views."""

    pair: DomainPair
    source_statistics: GraphStatistics
    target_statistics: GraphStatistics
    source_degree_distribution: pd.DataFrame
    target_degree_distribution: pd.DataFrame
    source_class_distribution: pd.DataFrame
    target_class_distribution: pd.DataFrame
    compatibility: CompatibilityReport
    source_plot: GraphPlotData
    target_plot: GraphPlotData


@lru_cache(maxsize=4)
def _asset_text(name: str) -> str:
    return (ASSETS_DIR / name).read_text(encoding="utf-8")


@lru_cache(maxsize=4)
def _asset_data_uri(name: str) -> str:
    encoded = base64.b64encode(_asset_text(name).encode("utf-8")).decode("ascii")
    return f"data:image/svg+xml;base64,{encoded}"


def _escape(value: object) -> str:
    return html.escape(str(value), quote=True)


def _format_density(value: float) -> str:
    if 0 < value < 0.01:
        return f"{value:.6f}"
    return f"{value:.4f}"


def configure_page() -> None:
    """Set the app-wide Streamlit shell options once, then inject the local theme."""

    st.set_page_config(
        page_title="GraphShift-Lab",
        page_icon="🔬",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(f"<style>{_asset_text('styles.css')}</style>", unsafe_allow_html=True)


def render_sidebar(config: LabConfig) -> WorkspaceSelection:
    """Render shared domain controls and return the current workspace selection."""

    specs = list_specs()
    keys = [spec.key for spec in specs]
    names = {spec.key: spec.display_name for spec in specs}
    descriptions = {spec.key: spec.description for spec in specs}
    current_source = st.session_state.get("gs_source", config.source)
    if current_source not in keys:
        current_source = config.source
    current_target = st.session_state.get("gs_target", config.target)
    if current_target not in keys:
        current_target = config.target

    with st.sidebar:
        brand_mark = _asset_data_uri("logo.svg")
        st.markdown(
            f"""
            <div class="gs-brand">
              <img src="{brand_mark}" alt="" />
              <div>
                <div class="gs-brand-name">{_("hero.title")}</div>
                <div class="gs-brand-tag">{_("brand.tagline")}</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        current_language = st.session_state.get("gs_language", DEFAULT_LOCALE)
        if current_language not in SUPPORTED_LOCALES:
            current_language = DEFAULT_LOCALE
        st.selectbox(
            _("sidebar.language"),
            options=SUPPORTED_LOCALES,
            index=SUPPORTED_LOCALES.index(current_language),
            format_func=lambda locale: "English" if locale == "en" else "简体中文",
            key="gs_language",
            help=localize(
                "Switch the language of the entire web interface.",
                "切换整个网页界面的显示语言。",
            ),
        )
        st.markdown(
            f'<div class="gs-side-label">{_("sidebar.workspace")}</div>',
            unsafe_allow_html=True,
        )
        source_key = st.selectbox(
            _("sidebar.source"),
            options=keys,
            index=keys.index(current_source),
            format_func=lambda key: names[key],
            key="gs_source",
            help=localize(
                descriptions[current_source],
                _DATASET_DESCRIPTIONS_ZH.get(current_source, descriptions[current_source]),
            ),
        )
        source_spec = get_spec(source_key)
        st.caption(_source_meta(source_spec))

        target_key = st.selectbox(
            _("sidebar.target"),
            options=keys,
            index=keys.index(current_target),
            format_func=lambda key: names[key],
            key="gs_target",
            help=localize(
                descriptions[current_target],
                _DATASET_DESCRIPTIONS_ZH.get(current_target, descriptions[current_target]),
            ),
        )
        target_spec = get_spec(target_key)
        st.caption(_source_meta(target_spec))

        seed = st.number_input(
            _("sidebar.seed"),
            min_value=0,
            max_value=MAX_SEED,
            value=config.seed,
            step=1,
            key="gs_seed",
            help=_("sidebar.seed_help"),
        )
        st.divider()
        st.markdown(
            f"""
            <div class="gs-side-status">
              <span class="gs-status-dot" aria-hidden="true"></span>
              <span>{_("sidebar.status")}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    return WorkspaceSelection(
        source_key=str(source_key), target_key=str(target_key), seed=int(seed)
    )


def get_workspace_selection(config: LabConfig) -> WorkspaceSelection:
    """Read the shared sidebar selection without recreating widgets on a page."""

    return WorkspaceSelection(
        source_key=str(st.session_state.get("gs_source", config.source)),
        target_key=str(st.session_state.get("gs_target", config.target)),
        seed=int(st.session_state.get("gs_seed", config.seed)),
    )


def _source_meta(spec: DatasetSpec) -> str:
    origin = (
        localize("downloads on first use", "首次使用时下载")
        if spec.requires_download
        else localize("generated locally", "本地生成")
    )
    return f"{spec.num_features:,} {localize('features', '特征')} · {spec.num_classes} {localize('classes', '类别')} · {origin}"


@st.cache_resource(show_spinner="Loading graph domains… / 正在加载图域…", max_entries=12)
def _load_workspace(
    source_key: str,
    target_key: str,
    seed: int,
    max_plot_nodes: int,
    raw_dir: str,
    cache_dir: str,
) -> Workspace:
    repository = DatasetRepository(raw_dir=raw_dir, cache_dir=cache_dir)
    pair = load_domain_pair(
        source_key,
        target_key,
        seed=seed,
        repository=repository,
    )
    source_statistics = summarize_bundle(pair.source)
    target_statistics = summarize_bundle(pair.target)
    source_degree = degree_distribution(
        pair.source.data.edge_index,
        source_statistics.num_nodes,
        directed=pair.source.spec.directed,
        include_self_loops=pair.source.spec.include_self_loops,
    )
    target_degree = degree_distribution(
        pair.target.data.edge_index,
        target_statistics.num_nodes,
        directed=pair.target.spec.directed,
        include_self_loops=pair.target.spec.include_self_loops,
    )
    source_classes = class_distribution(
        pair.source.data.y,
        pair.source.spec.num_classes,
        label_names=pair.source.spec.label_names,
    )
    target_classes = class_distribution(
        pair.target.data.y,
        pair.target.spec.num_classes,
        label_names=pair.target.spec.label_names,
    )
    source_plot = prepare_graph_plot_data(
        pair.source.data,
        max_nodes=max_plot_nodes,
        seed=seed,
        directed=pair.source.spec.directed,
        include_self_loops=pair.source.spec.include_self_loops,
        label_names=pair.source.spec.label_names,
    )
    target_plot = prepare_graph_plot_data(
        pair.target.data,
        max_nodes=max_plot_nodes,
        seed=seed,
        directed=pair.target.spec.directed,
        include_self_loops=pair.target.spec.include_self_loops,
        label_names=pair.target.spec.label_names,
    )
    return Workspace(
        pair=pair,
        source_statistics=source_statistics,
        target_statistics=target_statistics,
        source_degree_distribution=source_degree,
        target_degree_distribution=target_degree,
        source_class_distribution=source_classes,
        target_class_distribution=target_classes,
        compatibility=check_domain_compatibility(pair.source, pair.target),
        source_plot=source_plot,
        target_plot=target_plot,
    )


def load_workspace_or_stop(selection: WorkspaceSelection, config: LabConfig) -> Workspace:
    """Load the selected pair, showing a concise error and stopping on failure."""

    try:
        return _load_workspace(
            selection.source_key,
            selection.target_key,
            selection.seed,
            config.max_plot_nodes,
            config.raw_dir,
            config.cache_dir,
        )
    except (DatasetLoadError, GraphValidationError, OSError, ValueError) as exc:
        st.error(localize("Could not load the selected graph domains.", "无法加载所选图域。"))
        st.caption(str(exc))
        st.stop()
        raise RuntimeError("Streamlit did not stop after a dataset loading error.") from exc


def render_hero() -> None:
    """Render the project masthead on the overview page."""

    brand_mark = _asset_data_uri("logo.svg")
    st.markdown(
        f"""
        <section class="gs-hero">
          <div class="gs-hero-copy">
            <div class="gs-kicker">{_("hero.kicker")}</div>
            <h1>{_("hero.title")}</h1>
            <div class="gs-hero-subtitle">{_("hero.subtitle")}</div>
            <p class="gs-hero-body">{_("hero.body")}</p>
            <div class="gs-pill-row">
              <span class="gs-pill">{_("hero.pill.stage")}</span>
              <span class="gs-pill">{_("hero.pill.baselines")}</span>
              <span class="gs-pill">{_("hero.pill.cpu")}</span>
            </div>
          </div>
          <div class="gs-hero-art">
            <img src="{brand_mark}" alt="" />
          </div>
        </section>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(eyebrow: str, title: str, intro: str) -> None:
    """Render the compact masthead used by secondary pages."""

    st.markdown(
        f"""
        <section class="gs-page-head">
          <div class="gs-eyebrow">{_escape(eyebrow)}</div>
          <h1>{_escape(title)}</h1>
          <p>{_escape(intro)}</p>
        </section>
        """,
        unsafe_allow_html=True,
    )


def render_section_header(eyebrow: str, title: str, caption: str) -> None:
    """Render a numbered section heading with a right-aligned explanation."""

    st.markdown(
        f"""
        <div class="gs-section-head">
          <div>
            <div class="gs-eyebrow">{_escape(eyebrow)}</div>
            <div class="gs-section-title">{_escape(title)}</div>
          </div>
          <p class="gs-section-caption">{_escape(caption)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_compatibility_banner(
    report: CompatibilityReport,
    *,
    show_link: bool = True,
) -> None:
    """Show a prominent but non-alarmist transfer-readiness verdict."""

    if report.compatible:
        tone = "good"
        icon = "✓"
        title = _("compat.good.title")
        body = _("compat.good.body")
    else:
        tone = "warn"
        icon = "!"
        title = _("compat.warn.title")
        failed_labels = ", ".join(
            _localized_check_label(check.label) for check in report.failed_checks
        )
        body = _("compat.warn.body") + " " + _("compat.failed", checks=failed_labels)
    st.markdown(
        f"""
        <div class="gs-callout {tone}">
          <div class="gs-callout-icon" aria-hidden="true">{icon}</div>
          <div>
            <div class="gs-callout-title">{_escape(title)}</div>
            <div class="gs-callout-body">{_escape(body)}</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if show_link:
        st.page_link(
            "pages/1_Domain_Compatibility.py",
            label=_("compat.inspect"),
            icon=":material/fact_check:",
        )


def render_domain_snapshot(workspace: Workspace) -> None:
    """Render full-graph statistics for source and target in parallel cards."""

    render_section_header(
        _("section.snapshot.eyebrow"),
        _("section.snapshot.title"),
        _("section.snapshot.caption"),
    )
    source_column, target_column = st.columns(2, gap="large")
    with source_column:
        _render_domain_snapshot("source", workspace.pair.source.spec, workspace.source_statistics)
    with target_column:
        _render_domain_snapshot("target", workspace.pair.target.spec, workspace.target_statistics)


def _render_domain_snapshot(role: str, spec: DatasetSpec, statistics: GraphStatistics) -> None:
    role_label = _("domain.source") if role == "source" else _("domain.target")
    provider = localize("Synthetic", "合成") if spec.provider == "synthetic" else "PyG Planetoid"
    model = localize("Directed", "有向") if spec.directed else localize("Undirected", "无向")
    task_label = (
        localize("Node Classification", "节点分类")
        if spec.task == "node_classification"
        else spec.task.replace("_", " ").title()
    )
    st.markdown(
        f"""
        <div class="gs-domain-head gs-domain-{role}">
          <div class="gs-domain-role"><span class="gs-domain-dot"></span>{role_label}</div>
          <div class="gs-domain-name">{_escape(spec.display_name)}</div>
          <div class="gs-domain-desc">{_escape(localize(spec.description, _DATASET_DESCRIPTIONS_ZH.get(spec.key, spec.description)))}</div>
          <div class="gs-tag-row">
            <span class="gs-tag">{provider}</span>
            <span class="gs-tag">{model} {localize("graph", "图")}</span>
            <span class="gs-tag">{_escape(task_label)}</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    rows = (
        (
            (_("metric.nodes"), f"{statistics.num_nodes:,}"),
            (_("metric.edges"), f"{statistics.num_edges:,}"),
            (_("metric.features"), f"{statistics.num_features:,}"),
        ),
        (
            (_("metric.classes"), f"{statistics.num_classes:,}"),
            (_("metric.average_degree"), f"{statistics.average_degree:.2f}"),
            (_("metric.density"), _format_density(statistics.density)),
        ),
    )
    for row in rows:
        metric_columns = st.columns(3, gap="small")
        for column, (label, value) in zip(metric_columns, row, strict=True):
            column.metric(label, value)


def render_graph_section(workspace: Workspace) -> None:
    """Render side-by-side interactive node-link views with explicit sampling scope."""

    render_section_header(
        _("section.topology.eyebrow"),
        _("section.topology.title"),
        _("section.topology.caption"),
    )
    source_column, target_column = st.columns(2, gap="large")
    panels = (
        (source_column, "source", workspace.pair.source, workspace.source_plot),
        (target_column, "target", workspace.pair.target, workspace.target_plot),
    )
    for column, role, bundle, plot_data in panels:
        with column:
            _render_graph_panel(role, bundle.spec.display_name, plot_data)


def _render_graph_panel(
    role: str,
    display_name: str,
    plot_data: GraphPlotData,
) -> None:
    role_label = _("domain.source") if role == "source" else _("domain.target")
    scope = _("graph.scope_sampled") if plot_data.sampled else _("graph.scope_full")
    st.markdown(
        f"""
        <div class="gs-panel-caption-row">
          <span class="gs-panel-domain gs-{role}">{role_label} · {_escape(display_name)}</span>
          <span class="gs-scope-pill">{scope}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    figure = build_graph_figure(plot_data)
    st.plotly_chart(
        figure,
        width="stretch",
        theme=None,
        config=GRAPH_CONFIG,
        key=f"graph-{role}",
    )
    if plot_data.sampled:
        caption = _(
            "graph.caption_sampled",
            shown_nodes=plot_data.shown_nodes,
            total_nodes=plot_data.total_nodes,
            shown_edges=plot_data.shown_edges,
            total_edges=plot_data.total_edges,
        )
    else:
        caption = _(
            "graph.caption_full",
            nodes=plot_data.shown_nodes,
            edges=plot_data.shown_edges,
        )
    st.caption(caption)


def render_distribution_section(workspace: Workspace) -> None:
    """Render full-graph degree and class distributions side by side."""

    render_section_header(
        _("section.distributions.eyebrow"),
        _("section.distributions.title"),
        _("section.distributions.caption"),
    )
    source_column, target_column = st.columns(2, gap="large")
    panels = (
        (
            source_column,
            "source",
            workspace.pair.source.spec.display_name,
            workspace.source_degree_distribution,
            workspace.source_class_distribution,
        ),
        (
            target_column,
            "target",
            workspace.pair.target.spec.display_name,
            workspace.target_degree_distribution,
            workspace.target_class_distribution,
        ),
    )
    for column, role, display_name, degree_frame, class_frame in panels:
        with column:
            _render_distribution_panel(role, display_name, degree_frame, class_frame)


def _render_distribution_panel(
    role: str,
    display_name: str,
    degree_frame: pd.DataFrame,
    class_frame: pd.DataFrame,
) -> None:
    role_label = _("domain.source") if role == "source" else _("domain.target")
    domain_color = SOURCE_COLOR if role == "source" else TARGET_COLOR
    st.markdown(
        f"""
        <div class="gs-panel-caption-row">
          <span class="gs-panel-domain gs-{role}">{role_label} · {_escape(display_name)}</span>
          <span class="gs-scope-pill">{_("chart.full_graph").upper()}</span>
        </div>
        <div class="gs-chart-title">{_("chart.degree.title")}</div>
        """,
        unsafe_allow_html=True,
    )
    degree_figure = build_degree_distribution_figure(degree_frame, color=domain_color)
    st.plotly_chart(
        degree_figure,
        width="stretch",
        theme=None,
        config=GRAPH_CONFIG,
        key=f"degree-{role}",
    )
    st.markdown(
        f'<div class="gs-chart-title">{_("chart.class.title")}</div>',
        unsafe_allow_html=True,
    )
    class_figure = build_class_distribution_figure(class_frame)
    st.plotly_chart(
        class_figure,
        width="stretch",
        theme=None,
        config=GRAPH_CONFIG,
        key=f"class-{role}",
    )


def render_comparison_section(workspace: Workspace) -> None:
    """Render the display-ready full-statistics comparison table."""

    render_section_header(
        _("section.comparison.eyebrow"),
        _("section.comparison.title"),
        _("section.comparison.caption"),
    )
    table = comparison_table(workspace.source_statistics, workspace.target_statistics)
    if get_active_locale() == "zh":
        table = table.rename(
            columns={
                "Metric": "指标",
                "Source": "源域",
                "Target": "目标域",
                "Delta (target - source)": "差值（目标域 − 源域）",
            }
        )
        table["指标"] = table["指标"].replace(
            {
                "Nodes": "节点数",
                "Edges (structural view)": "边数（结构口径）",
                "Features": "特征数",
                "Classes": "类别数",
                "Average degree": "平均度",
                "Density": "密度",
            }
        )
    st.dataframe(table, hide_index=True, width="stretch")


def render_method_note() -> None:
    """Explain the counting rules that underpin every number on the overview."""

    st.markdown(
        localize(
            """
        <div class="gs-method-note">
          <div class="gs-method-note-title">Reading these numbers</div>
          <p>
            Statistics use the complete graph. Edge counts treat it as simple: parallel edges
            are collapsed, reciprocal arcs count once in an undirected domain, and self-loops
            follow the dataset contract (excluded for all built-in domains). Average degree is
            mean total degree; density uses the matching possible-edge denominator. Degree
            and class charts always use full-graph counts. In a sampled node-link view, node
            color still follows class, while node size and hover degree describe only the
            induced subgraph shown.
          </p>
        </div>
        """,
            """
        <div class="gs-method-note">
          <div class="gs-method-note-title">如何阅读这些数字</div>
          <p>
            统计量使用完整图。边计数按简单图处理：平行边会合并，无向域中的双向弧只计一次，
            自环遵循数据集契约（所有内置域均排除）。平均度是平均总度；密度使用对应的
            可能边数分母。度分布与类别分布图始终使用完整图计数。在采样的节点-连边视图中，
            节点颜色仍表示类别，而节点大小和悬停度只描述当前展示的诱导子图。
          </p>
        </div>
        """,
        ),
        unsafe_allow_html=True,
    )


def render_footer(*, show_method_link: bool = True) -> None:
    """Render the shared observational-scope footer."""

    st.markdown(
        f'<div class="gs-footer">{_("footer.scope")}</div>',
        unsafe_allow_html=True,
    )
    if show_method_link:
        st.page_link(
            "pages/2_Methodology.py",
            label=_("footer.method_link"),
            icon=":material/menu_book:",
        )


def render_back_link() -> None:
    """Render a stable link back to the overview from secondary pages."""

    st.page_link("pages/0_Overview.py", label=_("page.back"), icon=":material/arrow_back:")


def render_quick_launch() -> None:
    """Render one-click lab entries and bookmarkable direct-link hints."""

    st.markdown(
        f'<div class="gs-section-eyebrow">{localize("DIRECT ACCESS", "直达入口")}</div>',
        unsafe_allow_html=True,
    )
    columns = st.columns(len(LAB_LINKS), gap="small")
    for column, link in zip(columns, LAB_LINKS, strict=True):
        with column:
            st.page_link(
                link.page,
                label=localize(link.title, link.title_zh),
                icon=link.icon,
                help=localize(link.description, link.description_zh),
            )
    st.caption(
        localize(
            "Bookmark a lab directly: `/?lab=shift`, `/?lab=adaptation`, "
            "`/?lab=temporal`, `/?lab=neural`. Add `&seed=42` to pin the workspace seed. "
            "Windows users can double-click `Open-GraphShift-Lab.cmd` to start and open the "
            "Neural temporal lab in one step.",
            "可直接收藏实验直达地址：`/?lab=shift`、`/?lab=adaptation`、"
            "`/?lab=temporal`、`/?lab=neural`。加上 `&seed=42` 可固定工作区种子；"
            "加上 `&lang=zh` 可固定中文界面。Windows 用户还可以双击 "
            "`Open-GraphShift-Lab.cmd`，一步启动并打开神经时序实验室。",
        )
    )


def _localized_check_label(label: str) -> str:
    return localize(
        label,
        {
            "Task": "任务",
            "Feature dimension": "特征维度",
            "Feature semantics": "特征语义",
            "Class count": "类别数",
            "Label semantics": "标签语义",
        }.get(label, label),
    )


def _localized_check_detail(check: object, workspace: Workspace | None) -> str:
    detail = check.detail
    if get_active_locale() != "zh" or workspace is None:
        return str(detail)
    source = workspace.pair.source.spec
    target = workspace.pair.target.spec
    key = check.key
    passed = bool(check.passed)
    if key == "task":
        if passed:
            return "两个域都声明受支持的节点分类任务。"
        return "任务或任务语义不一致，或任务不受当前版本支持。"
    if key == "feature_dimension":
        if passed:
            return f"两个域都声明 {source.num_features:,} 维输入特征。"
        return (
            f"特征维度不一致：源域 {source.num_features:,} 维，目标域 "
            f"{target.num_features:,} 维；未实现特征适配器。"
        )
    if key == "feature_semantics":
        if passed:
            return f"两个域都声明特征空间 '{source.feature_schema}'。"
        return (
            f"特征空间不同：'{source.feature_schema}' 与 '{target.feature_schema}'。"
            "仅维度相同并不能使特征语义可比。"
        )
    if key == "label_count":
        if passed:
            return f"两个域都声明 {source.num_classes} 个类别。"
        return f"类别数不同：源域 {source.num_classes}，目标域 {target.num_classes}。"
    if key == "label_semantics":
        if passed:
            return f"两个域都声明标签空间 '{source.label_schema}'，且类别名称一致。"
        return (
            f"标签空间不同：'{source.label_schema}' 与 '{target.label_schema}'。"
            "仅类别数相同不能说明标签语义一致。"
        )
    return str(detail)


def render_compatibility_checks(
    report: CompatibilityReport,
    *,
    workspace: Workspace | None = None,
) -> None:
    """Render each schema-level check as an accessible pass/fail row."""

    for check in report.checks:
        status_class = "pass" if check.passed else "fail"
        icon = "✓" if check.passed else "×"
        status_text = localize("Passed", "通过") if check.passed else localize("Failed", "未通过")
        check_label = _localized_check_label(check.label)
        check_detail = _localized_check_detail(check, workspace)
        st.markdown(
            f"""
            <div class="gs-check {status_class}">
              <div class="gs-check-status" aria-hidden="true">{icon}</div>
              <div>
                <div class="gs-check-label">{_escape(check_label)}
                  <span class="gs-sr-only"> — {status_text}</span>
                </div>
                <div class="gs-check-detail">{_escape(check_detail)}</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_contract_table(workspace: Workspace) -> None:
    """Show the two dataset contracts that drive the compatibility verdict."""

    source_spec = workspace.pair.source.spec
    target_spec = workspace.pair.target.spec

    def graph_model(spec: DatasetSpec) -> str:
        direction = (
            localize("Directed", "有向") if spec.directed else localize("Undirected", "无向")
        )
        loops = (
            localize("self-loops included", "包含自环")
            if spec.include_self_loops
            else localize("no self-loops", "无自环")
        )
        return f"{direction} · {loops}"

    rows = [
        (
            localize("Provider", "提供方"),
            source_spec.provider.title(),
            target_spec.provider.title(),
        ),
        (localize("Task", "任务"), source_spec.task, target_spec.task),
        (
            localize("Feature space", "特征空间"),
            source_spec.feature_schema,
            target_spec.feature_schema,
        ),
        (
            localize("Feature dimension", "特征维度"),
            f"{source_spec.num_features:,}",
            f"{target_spec.num_features:,}",
        ),
        (localize("Label space", "标签空间"), source_spec.label_schema, target_spec.label_schema),
        (
            localize("Class count", "类别数"),
            str(source_spec.num_classes),
            str(target_spec.num_classes),
        ),
        (
            localize("Class names", "类别名称"),
            " · ".join(source_spec.label_names),
            " · ".join(target_spec.label_names),
        ),
        (localize("Graph model", "图模型"), graph_model(source_spec), graph_model(target_spec)),
    ]
    st.dataframe(
        pd.DataFrame(
            rows,
            columns=[
                localize("Contract", "契约项"),
                localize("Source", "源域"),
                localize("Target", "目标域"),
            ],
        ),
        hide_index=True,
        width="stretch",
    )
