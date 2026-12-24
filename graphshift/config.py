"""Typed Stage 1 configuration shared by the dashboard and audit CLI."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from graphshift.data.catalog import get_spec
from graphshift.seeding import validate_seed

_REQUIRED_FIELDS = (
    "source",
    "target",
    "seed",
    "max_plot_nodes",
    "raw_dir",
    "cache_dir",
)


class ConfigError(ValueError):
    """Raised when the experiment configuration is missing or malformed."""


@dataclass(frozen=True, slots=True)
class LabConfig:
    """Validated Stage 1 workspace defaults.

    Relative data directories are interpreted from the process working
    directory. Launch Streamlit and the audit CLI from the repository root.
    """

    source: str = "synthetic-source"
    target: str = "synthetic-target"
    seed: int = 42
    max_plot_nodes: int = 500
    raw_dir: str = "data/raw"
    cache_dir: str = "data/cache"

    def __post_init__(self) -> None:
        get_spec(self.source)
        get_spec(self.target)
        validate_seed(self.seed)
        if (
            isinstance(self.max_plot_nodes, bool)
            or not isinstance(self.max_plot_nodes, int)
            or self.max_plot_nodes < 1
        ):
            raise ValueError("max_plot_nodes must be a positive integer.")
        for field_name in ("raw_dir", "cache_dir"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must be a non-empty path string.")

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable snapshot used in run provenance."""

        return asdict(self)


def load_config(path: str | Path = "configs/stage1.json") -> LabConfig:
    """Load and validate the JSON configuration without silently filling fields."""

    config_path = Path(path)
    try:
        text = config_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"Could not read configuration file: {config_path}.") from exc
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ConfigError(f"Configuration is not valid JSON: {config_path}.") from exc
    if not isinstance(payload, dict):
        raise ConfigError("Configuration root must be a JSON object.")

    missing = [field for field in _REQUIRED_FIELDS if field not in payload]
    unexpected = sorted(field for field in payload if field not in _REQUIRED_FIELDS)
    if missing:
        raise ConfigError("Configuration is missing fields: " + ", ".join(missing) + ".")
    if unexpected:
        raise ConfigError("Configuration has unexpected fields: " + ", ".join(unexpected) + ".")

    try:
        return LabConfig(**{field: payload[field] for field in _REQUIRED_FIELDS})
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"Invalid configuration value: {exc}") from exc
