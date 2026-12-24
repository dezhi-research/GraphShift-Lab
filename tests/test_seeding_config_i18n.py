"""Validation and extension-hook tests for seeds, config files, and messages."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from graphshift.config import ConfigError, LabConfig, load_config
from graphshift.i18n import DEFAULT_LOCALE, SUPPORTED_LOCALES, TRANSLATIONS, translate
from graphshift.seeding import MAX_SEED, validate_seed


def test_validate_seed_accepts_bounds() -> None:
    assert validate_seed(0) == 0
    assert validate_seed(MAX_SEED) == MAX_SEED


@pytest.mark.parametrize("seed", [-1, MAX_SEED + 1, True, 1.5, "42"])
def test_validate_seed_rejects_invalid_values(seed: object) -> None:
    with pytest.raises(ValueError):
        validate_seed(seed)  # type: ignore[arg-type]


def test_default_config_file_loads_expected_workspace() -> None:
    config = load_config("configs/stage1.json")

    assert config.source == "synthetic-source"
    assert config.target == "synthetic-target"
    assert config.seed == 42
    assert config.max_plot_nodes == 500
    assert config.cache_dir == "data/cache"


def _write_config(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_custom_config_round_trip(tmp_path: Path) -> None:
    payload = {
        "source": "synthetic-source",
        "target": "synthetic-source",
        "seed": 7,
        "max_plot_nodes": 20,
        "raw_dir": "raw-here",
        "cache_dir": "cache-here",
    }
    path = tmp_path / "lab.json"
    _write_config(path, payload)

    config = load_config(path)

    assert config == LabConfig(**payload)
    assert config.to_dict() == payload


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda p: p.pop("seed"), "missing fields"),
        (lambda p: p.update({"unexpected": 1}), "unexpected fields"),
        (lambda p: p.update({"source": "not-a-dataset"}), "Unknown dataset"),
        (lambda p: p.update({"seed": -3}), "seed"),
        (lambda p: p.update({"max_plot_nodes": 0}), "max_plot_nodes"),
    ],
)
def test_load_config_rejects_malformed_documents(
    tmp_path: Path, mutation: object, message: str
) -> None:
    payload = LabConfig().to_dict()
    mutation(payload)  # type: ignore[operator]
    path = tmp_path / "bad.json"
    _write_config(path, payload)

    with pytest.raises(ConfigError, match=message):
        load_config(path)


def test_load_config_rejects_invalid_json_and_missing_file(tmp_path: Path) -> None:
    invalid = tmp_path / "invalid.json"
    invalid.write_text("{not json", encoding="utf-8")

    with pytest.raises(ConfigError, match="valid JSON"):
        load_config(invalid)
    with pytest.raises(ConfigError, match="Could not read"):
        load_config(tmp_path / "absent.json")


def test_dataclass_replace_validates_overrides() -> None:
    config = LabConfig()
    assert replace(config, seed=9).seed == 9
    with pytest.raises(ValueError):
        replace(config, seed=-1)


def test_every_bundled_message_is_non_empty() -> None:
    assert DEFAULT_LOCALE == "en"
    assert SUPPORTED_LOCALES == ("en", "zh")
    for locale, messages in TRANSLATIONS.items():
        assert messages
        for key, value in messages.items():
            assert key and value.strip(), f"empty message for {locale}:{key}"
    assert set(TRANSLATIONS["zh"]) == set(TRANSLATIONS["en"])


def test_translate_formats_and_falls_back_to_english() -> None:
    assert translate("brand.tagline") == "Graph distribution shift, made inspectable."
    assert "7 nodes" in translate("graph.caption_full", locale="not-bundled", nodes=7, edges=9)
    assert "{nodes" not in translate("graph.caption_full", nodes=3, edges=2)


def test_translate_unknown_key_is_not_silently_ignored() -> None:
    with pytest.raises(KeyError, match="Unknown translation key"):
        translate("missing.key")


def test_chinese_messages_and_explicit_locale_are_bundled() -> None:
    assert translate("sidebar.source", locale="zh") == "源域"
    assert translate("metric.nodes", locale="zh") == "节点数"
    assert "中英双语" in translate("hero.pill.stage", locale="zh")
    assert translate("sidebar.source", locale="not-bundled") == "Source domain"
