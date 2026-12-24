"""Direct-link launcher and Windows one-click launch-file tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from graphshift.links import (
    LAB_BY_KEY,
    LAB_LINKS,
    LAB_PAGE_BY_KEY,
    direct_url,
    requested_lab_key,
)

ROOT = Path(__file__).resolve().parents[1]


def test_lab_links_cover_all_explore_labs_and_files_exist() -> None:
    assert [link.key for link in LAB_LINKS] == ["shift", "adaptation", "temporal", "neural"]
    assert [link.title for link in LAB_LINKS] == [
        "Shift lab",
        "Adaptation lab",
        "Temporal lab",
        "Neural temporal lab",
    ]
    for link in LAB_LINKS:
        assert LAB_BY_KEY[link.key] is link
        assert LAB_PAGE_BY_KEY[link.key] == link.page
        assert (ROOT / link.page).is_file()
        assert link.icon.startswith(":material/")
        assert link.description
    assert LAB_PAGE_BY_KEY["compatibility"] == "pages/1_Domain_Compatibility.py"
    assert LAB_PAGE_BY_KEY["methodology"] == "pages/2_Methodology.py"
    assert LAB_PAGE_BY_KEY["overview"] == "pages/0_Overview.py"


def test_direct_url_and_query_param_reading() -> None:
    assert direct_url("neural") == "/?lab=neural"
    assert direct_url("temporal") == "/?lab=temporal"
    with pytest.raises(ValueError, match="Unknown lab link key"):
        direct_url("does-not-exist")
    assert requested_lab_key({"lab": "neural"}) == "neural"
    assert requested_lab_key({"lab": ["temporal", "ignored"]}) == "temporal"
    assert requested_lab_key({"lab": "unknown"}) is None
    assert requested_lab_key({"lab": []}) is None
    assert requested_lab_key({"lab": 7}) is None
    assert requested_lab_key({}) is None
    assert requested_lab_key(None) is None


def test_one_click_launcher_files_present_and_wired_to_neural_default() -> None:
    script = (ROOT / "scripts" / "open_lab.ps1").read_text(encoding="utf-8")
    launcher = (ROOT / "Open-GraphShift-Lab.cmd").read_text(encoding="utf-8")
    assert "$Lab = 'neural'" in script
    assert "/_stcore/health" in script
    assert "/?lab=$Lab" in script
    assert "$NoBrowser" in script
    assert "Start-Process $url" in script
    assert (
        "ValidateSet('overview', 'compatibility', 'methodology', 'shift', 'adaptation', 'temporal', 'neural')"
        in script
    )
    assert "scripts\\open_lab.ps1" in launcher
    assert "%~dp0" in launcher
