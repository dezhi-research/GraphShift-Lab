"""Bilingual Chinese/English Streamlit UI tests."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from tests.helpers import assert_neural_metric_values

ROOT = Path(__file__).resolve().parents[1]


def _app(language: str, page: str | None = None, timeout: int = 180) -> AppTest:
    app = AppTest.from_file(ROOT / "app.py", default_timeout=timeout)
    if language != "en":
        app.session_state["gs_language"] = language
    app.run()
    if page is not None:
        app.switch_page(page).run(timeout=timeout)
    return app


def _markdown_text(app: AppTest) -> str:
    return "\n".join(block.value for block in app.markdown)


def test_sidebar_language_selector_switches_overview_to_chinese() -> None:
    app = _app("en")
    language_box = next(box for box in app.selectbox if box.key == "gs_language")
    assert language_box.label == "Language / 语言"
    assert language_box.value == "en"

    language_box.select("zh").run()

    assert not app.exception
    assert not app.error
    assert [metric.label for metric in app.metric[:6]] == [
        "节点数",
        "边数",
        "特征维度",
        "类别数",
        "平均度",
        "密度",
    ]
    assert [metric.value for metric in app.metric[:6]] == [
        "144",
        "302",
        "16",
        "3",
        "4.19",
        "0.0293",
    ]
    markdown = _markdown_text(app)
    assert "图分布偏移 · 交互式实验平台" in markdown
    assert "面向图分布偏移与域适应的交互式科研实验平台" in markdown
    assert "DIRECT ACCESS" not in markdown
    assert "直达入口" in markdown
    assert any("&lang=zh" in caption.value for caption in app.caption)


def test_chinese_overview_quick_links_and_graph_captions_render() -> None:
    app = _app("zh")
    assert not app.exception
    assert not app.error
    labels = [link.label for link in app.page_link]
    for label in ("偏移实验室", "适应实验室", "时序实验室", "神经时序实验室"):
        assert label in labels
    markdown = _markdown_text(app)
    assert "域快照" in markdown
    assert "图结构" in markdown
    assert "度分布与类别分布" in markdown
    assert "如何阅读这些数字" in markdown
    captions = "\n".join(caption.value for caption in app.caption)
    assert "完整图" in captions or "展示完整图" in captions


def test_chinese_methodology_is_curated_and_complete() -> None:
    app = _app("zh", "pages/2_Methodology.py", timeout=120)
    assert not app.exception
    assert not app.error
    markdown = _markdown_text(app)
    for heading in (
        "1. 本版本实现了什么",
        "4. 受控偏移",
        "6. 图适应与迁移诊断",
        "7. 时序图链接预测",
        "8. 神经时序链接预测",
        "10. 科研护栏",
        "11. 已知限制",
    ):
        assert heading in markdown
    assert "默认 seed 42 的神经源域迁移" in markdown
    assert "负结果" in markdown
    assert "What is implemented in this release" not in markdown


def test_chinese_shift_lab_controls_results_and_callouts() -> None:
    app = _app("zh", "pages/3_Shift_Lab.py")
    assert not app.exception
    assert not app.error
    assert [slider.label for slider in app.slider] == [
        "特征偏移",
        "特征缩放",
        "特征噪声标准差",
        "删边比例",
        "加边比例",
        "标签翻转比例",
    ]
    assert [metric.label for metric in app.metric] == [
        "原始边数",
        "偏移后边数",
        "删除边数",
        "新增边数",
        "翻转标签数",
    ]
    assert [expander.label for expander in app.expander] == [
        "受控偏移配方",
        "查看受控偏移来源记录",
        "查看模型选择与协议记录",
    ]
    results = app.dataframe[0].value
    assert set(results["条件"]) == {"未偏移目标", "受控偏移"}
    assert set(results["作用"]) == {"同域检查", "仅用于诊断", "最终留出测试"}
    markdown = _markdown_text(app)
    assert "拟合与选参只使用源域数据" in markdown
    assert "解释边界" in markdown


def test_chinese_adaptation_lab_form_and_results() -> None:
    app = _app("zh", "pages/4_Adaptation_Lab.py", timeout=240)
    assert not app.exception
    assert not app.error
    assert [metric.label for metric in app.metric] == [
        "源域 GCN · 目标宏 F1",
        "CORAL-GCN · 目标宏 F1",
        "配对均值差",
    ]
    assert [metric.value for metric in app.metric] == [
        "0.5089 ± 0.0691",
        "0.6496 ± 0.0132",
        "+0.1406",
    ]
    assert [button.label for button in app.button] == ["运行适应实验"]
    assert [expander.label for expander in app.expander] == [
        "实验控件",
        "查看运行配置与受控偏移摘要",
        "查看逐种子指标与校准",
        "查看协议与诊断记录",
    ]
    markdown = _markdown_text(app)
    assert "隔离泄漏的适应协议" in markdown
    assert "不要把结果解读为一般性的适应成功" in markdown


def test_chinese_temporal_lab_domains_tables_and_expanders() -> None:
    app = _app("zh", "pages/5_Temporal_Lab.py")
    assert not app.exception
    assert not app.error
    assert [metric.label for metric in app.metric[:4]] == [
        "节点数",
        "时间跨度",
        "源域边数",
        "目标域边数",
    ]
    assert [metric.value for metric in app.metric[:4]] == ["48", "24 步", "480", "480"]
    assert [frame.value.shape for frame in app.dataframe] == [(4, 5), (7, 9)]
    assert [expander.label for expander in app.expander] == [
        "查看时序协议与 pair features",
        "查看模型选择记录",
        "查看 Stage 4 配置",
    ]
    markdown = _markdown_text(app)
    assert "专用时序域对" in markdown
    assert "跨域差距只用于描述" in markdown


def test_chinese_neural_temporal_lab_metrics_and_negative_result() -> None:
    app = _app("zh", "pages/6_Neural_Temporal_Lab.py", timeout=300)
    assert not app.exception
    assert not app.error
    assert [metric.label for metric in app.metric[:7]] == [
        "时序种子数",
        "GCN 隐藏通道数",
        "每种子轮数",
        "训练快照数",
        "源域迁移 GCN · 目标 ROC-AUC",
        "目标域监督 GCN · 目标 ROC-AUC",
        "配对 ROC-AUC 差距",
    ]
    assert [metric.value for metric in app.metric[:4]] == ["3", "16", "80", "13"]
    assert_neural_metric_values([metric.value for metric in app.metric[4:7]])
    assert [frame.value.shape for frame in app.dataframe] == [(4, 6), (12, 8)]
    assert [expander.label for expander in app.expander] == [
        "查看神经时序协议与训练配置",
        "查看逐种子神经指标",
        "查看 Stage 5 训练细节",
    ]
    markdown = _markdown_text(app)
    assert "Stage 5 负结果：神经模型没有超过 Stage 4 基线" in markdown
    assert "神经结果需要诚实解读" in markdown
