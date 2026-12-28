"""Real Streamlit runtime smoke tests through the testing ``AppTest`` harness."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from tests.helpers import assert_neural_metric_values

ROOT = Path(__file__).resolve().parents[1]


def _overview() -> AppTest:
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    return app.run()


def test_overview_renders_full_metrics_graphs_and_sidebar() -> None:
    app = _overview()

    assert not app.exception
    assert not app.error
    assert [(box.label, box.value) for box in app.selectbox] == [
        ("Language / 语言", "en"),
        ("Source domain", "synthetic-source"),
        ("Target domain", "synthetic-target"),
    ]
    assert app.number_input[0].value == 42
    assert [(metric.label, metric.value) for metric in app.metric] == [
        ("Nodes", "144"),
        ("Edges", "302"),
        ("Feature dim.", "16"),
        ("Classes", "3"),
        ("Avg. degree", "4.19"),
        ("Density", "0.0293"),
        ("Nodes", "180"),
        ("Edges", "360"),
        ("Feature dim.", "16"),
        ("Classes", "3"),
        ("Avg. degree", "4.00"),
        ("Density", "0.0223"),
    ]
    assert len(app.get("plotly_chart")) == 6
    assert len(app.dataframe) == 1

    markdown = "\n".join(block.value for block in app.markdown)
    assert "GraphShift-Lab" in markdown
    assert "Task-compatible domain pair" in markdown
    assert "Graph structure" in markdown
    assert "FULL GRAPH" in markdown
    assert "Reading these numbers" in markdown


def test_secondary_pages_render_through_multipage_navigation() -> None:
    app = _overview()
    app.switch_page("pages/1_Domain_Compatibility.py").run()

    assert not app.exception
    assert not app.error
    assert len(app.dataframe) == 1
    compatibility_markdown = "\n".join(block.value for block in app.markdown)
    assert "Domain compatibility" in compatibility_markdown
    assert compatibility_markdown.count("gs-check pass") == 5
    assert "gs-check fail" not in compatibility_markdown

    app.switch_page("pages/2_Methodology.py").run()
    assert not app.exception
    assert not app.error
    assert not app.dataframe
    methodology_markdown = "\n".join(block.value for block in app.markdown)
    assert "How GraphShift-Lab counts, shifts, adapts, and evaluates" in methodology_markdown
    assert "Sampling versus complete-graph statistics" in methodology_markdown
    assert "No fabricated metrics" in methodology_markdown
    assert "Controlled target-domain shift operators" in methodology_markdown
    assert "Source-only baselines and leakage-safe evaluation" in methodology_markdown
    assert "Target test labels never enter baseline/GCN/CORAL fitting" in methodology_markdown
    assert "Graph-aware adaptation and transfer diagnostics" in methodology_markdown


def test_shift_lab_renders_recipe_summary_and_leakage_separated_results() -> None:
    app = _overview()
    app.switch_page("pages/3_Shift_Lab.py").run(timeout=90)

    assert not app.exception
    assert not app.error
    assert [slider.label for slider in app.slider] == [
        "Feature offset",
        "Feature scale",
        "Feature noise std.",
        "Edge drop",
        "Edge add",
        "Label flip",
    ]
    assert [slider.value for slider in app.slider] == [0.3, 0.9, 0.12, 15, 10, 5]
    assert [(metric.label, metric.value) for metric in app.metric] == [
        ("Base edges", "360"),
        ("Shifted edges", "342"),
        ("Edges dropped", "54"),
        ("Edges added", "36"),
        ("Labels flipped", "9"),
    ]
    assert [expander.label for expander in app.expander] == [
        "Controlled shift recipe",
        "Inspect controlled-shift provenance",
        "Inspect model selection and protocol record",
    ]
    assert len(app.dataframe) == 1
    results = app.dataframe[0].value
    assert results.shape == (12, 8)
    assert results["Condition"].unique().tolist() == ["Unshifted target", "Controlled shift"]
    assert set(results["Split"]) == {"source_test", "target_val", "target_test"}
    assert set(results["Baseline"]) == {"majority_class", "logistic_regression"}
    assert set(results["Role"]) == {"same-domain check", "diagnostic only", "final held-out"}
    markdown = "\n".join(block.value for block in app.markdown)
    assert "Fit and selection use source data only" in markdown
    assert "Interpretation boundary" in markdown
    assert "no transfer-gain verdict" in markdown


def test_adaptation_lab_renders_default_multiseed_results_and_form_submit_reruns() -> None:
    app = _overview()
    app.switch_page("pages/4_Adaptation_Lab.py").run(timeout=180)

    assert not app.exception
    assert not app.error
    assert [metric.label for metric in app.metric] == [
        "Source-only GCN · target macro F1",
        "CORAL-GCN · target macro F1",
        "Paired mean delta",
    ]
    assert [metric.value for metric in app.metric] == [
        "0.5089 ± 0.0691",
        "0.6496 ± 0.0132",
        "+0.1406",
    ]
    assert [expander.label for expander in app.expander] == [
        "Experiment controls",
        "Inspect run configuration and controlled-shift summary",
        "Inspect per-seed metrics and calibration",
        "Inspect protocol and diagnosis record",
    ]
    assert [(box.label, box.value) for box in app.selectbox] == [
        ("Target condition", "Controlled shifted target"),
        ("Learning rate", 0.01),
    ]
    assert [(box.label, box.value) for box in app.number_input] == [
        ("Hidden channels", 32),
        ("Epochs", 120),
        ("CORAL weight", 0.5),
    ]
    assert [(box.label, box.value) for box in app.text_input] == [
        ("Seeds (comma-separated)", "7, 17, 27")
    ]
    assert [button.label for button in app.button] == ["Run adaptation experiment"]
    results = app.dataframe[0].value
    assert results.shape == (6, 8)
    assert results["Method"].unique().tolist() == ["Source-only GCN", "CORAL-GCN"]
    assert set(results["Split"]) == {"source_test", "target_val", "target_test"}
    assert set(results["Role"]) == {"same-domain check", "diagnostic only", "final held-out"}
    markdown = "\n".join(block.value for block in app.markdown)
    assert "Positive transfer signal — descriptive" in markdown
    assert "Leakage-separated adaptation protocol" in markdown
    assert "Do not read this as adaptation success in general" in markdown
    assert "significance test" in markdown

    app.selectbox[0].select("Unshifted target")
    app.button[0].click()
    app.run(timeout=180)
    assert not app.exception
    assert not app.error
    assert any("Unshifted target domain" in caption.value for caption in app.caption)
    assert app.metric[0].value != "0.5089 ± 0.0691"


def test_temporal_lab_renders_causal_split_and_link_prediction_results() -> None:
    app = _overview()
    app.switch_page("pages/5_Temporal_Lab.py").run(timeout=120)

    assert not app.exception
    assert not app.error
    assert [(metric.label, metric.value) for metric in app.metric] == [
        ("Nodes", "48"),
        ("Time horizon", "24 steps"),
        ("Source edges", "480"),
        ("Target edges", "480"),
        ("Feature similarity · ROC-AUC", "0.4899"),
        ("Source transfer · ROC-AUC", "0.6862"),
        ("Target-supervised reference · ROC-AUC", "0.6611"),
        ("Reference − source transfer", "-0.0251"),
    ]
    assert [frame.value.shape for frame in app.dataframe] == [(4, 5), (7, 9)]
    assert [expander.label for expander in app.expander] == [
        "Inspect temporal protocol and pair features",
        "Inspect model selection records",
        "Inspect Stage 4 configuration",
    ]
    split = app.dataframe[0].value
    assert split["Segment"].tolist() == ["Warmup", "Train", "Validation", "Test"]
    results = app.dataframe[1].value
    assert results["Predictor"].nunique() == 3
    assert set(results["Split"]) == {"source_test", "target_val", "target_test"}
    assert len(results) == 7
    markdown = "\n".join(block.value for block in app.markdown)
    assert "Dedicated temporal domain pair" in markdown
    assert "Cross-domain gap is descriptive only" in markdown
    assert "Synthetic event stream, not a production forecast" in markdown
    assert "significance test" in markdown


def test_overview_quick_links_and_neural_temporal_lab_stage5() -> None:
    app = _overview()
    link_labels = [link.label for link in app.page_link]
    for label in ("Shift lab", "Adaptation lab", "Temporal lab", "Neural temporal lab"):
        assert label in link_labels
    assert any("/?lab=neural" in caption.value for caption in app.caption)

    app.switch_page("pages/6_Neural_Temporal_Lab.py").run(timeout=180)
    assert not app.exception
    assert not app.error
    assert [metric.label for metric in app.metric] == [
        "Temporal seeds",
        "GCN hidden channels",
        "Epochs per seed",
        "Train snapshots",
        "Source-transfer GCN · target ROC-AUC",
        "Target-supervised GCN · target ROC-AUC",
        "Paired ROC-AUC gap",
    ]
    assert [metric.value for metric in app.metric[:4]] == ["3", "16", "80", "13"]
    assert_neural_metric_values([metric.value for metric in app.metric[4:7]])
    assert [frame.value.shape for frame in app.dataframe] == [(4, 6), (12, 8)]
    assert [expander.label for expander in app.expander] == [
        "Inspect neural temporal protocol and training config",
        "Inspect per-seed neural metrics",
        "Inspect Stage 5 training details",
    ]
    summary = app.dataframe[0].value
    assert summary["Split"].tolist() == [
        "source_test",
        "target_val",
        "target_test",
        "target_test",
    ]
    per_seed = app.dataframe[1].value
    assert per_seed["Seed"].unique().tolist() == [7, 17, 27]
    assert len(per_seed) == 12
    markdown = "\n".join(block.value for block in app.markdown)
    normalized_markdown = " ".join(markdown.split())
    assert "Stage 5 negative result: neural model does not beat the Stage 4 baseline" in markdown
    assert "significance test" in normalized_markdown
    assert "not a TGN/TGAT-style memory network" in normalized_markdown


def test_stage9_benchmark_runs_from_temporal_lab_in_english_and_neural_lab_in_chinese() -> None:
    app = _overview().switch_page("pages/5_Temporal_Lab.py").run(timeout=120)
    app.selectbox(key="temporal_protocol").set_value(9).run()
    app.text_input[0].set_value("7")
    next(button for button in app.button if button.label == "Run Stage 9 benchmark").click()
    app.run(timeout=120)
    assert not app.exception and not app.error
    assert len(app.get("plotly_chart")) == 3
    assert len(app.dataframe[0].value) == 15
    assert set(app.dataframe[0].value["Model"]) == {
        "Temporal Logistic",
        "EdgeBank",
        "Pair-feature MLP",
        "Temporal GCN Only",
        "Temporal GCN + Pair Features",
    }
    app.selectbox(key="temporal_strategy").set_value("historical").run()
    coverage = app.dataframe[1].value.set_index("Slice")
    assert coverage.loc["New pairs", "Class coverage"] == "Single class"
    assert coverage.loc["New pairs", "Negatives"] == 0

    app = AppTest.from_file(ROOT / "app.py", default_timeout=120)
    app.session_state["gs_language"] = "zh"
    app.run().switch_page("pages/6_Neural_Temporal_Lab.py").run(timeout=180)
    app.selectbox(key="neural_temporal_protocol").set_value(9).run()
    app.text_input[0].set_value("7")
    next(button for button in app.button if button.label == "运行 Stage 9 基准").click()
    app.run(timeout=120)
    assert not app.exception and not app.error
    assert len(app.get("plotly_chart")) == 3
    assert "新边与重复边" in [block.value for block in app.subheader]
    assert "模型消融" in [block.value for block in app.subheader]
