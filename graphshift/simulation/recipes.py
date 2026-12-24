"""Typed, JSON-serializable recipes for controlled graph-domain shifts."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from graphshift.seeding import validate_seed


class ShiftConfigError(ValueError):
    """Raised when a shift recipe is malformed or describes no intervention."""


def _finite_number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number.")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number.")
    return number


def _fraction(name: str, value: object) -> float:
    number = _finite_number(name, value)
    if not 0.0 <= number <= 1.0:
        raise ValueError(f"{name} must be within [0, 1].")
    return number


@dataclass(frozen=True, slots=True)
class FeatureShiftConfig:
    """Apply ``x -> scale * x + offset + N(0, noise_std^2)`` to target features."""

    offset: float = 0.0
    scale: float = 1.0
    noise_std: float = 0.0

    def __post_init__(self) -> None:
        offset = _finite_number("offset", self.offset)
        scale = _finite_number("scale", self.scale)
        noise_std = _finite_number("noise_std", self.noise_std)
        if scale <= 0.0:
            raise ValueError("scale must be positive.")
        if noise_std < 0.0:
            raise ValueError("noise_std must be non-negative.")
        object.__setattr__(self, "offset", offset)
        object.__setattr__(self, "scale", scale)
        object.__setattr__(self, "noise_std", noise_std)

    @property
    def is_identity(self) -> bool:
        """Whether this feature configuration leaves features unchanged."""

        return self.offset == 0.0 and self.scale == 1.0 and self.noise_std == 0.0

    def to_dict(self) -> dict[str, float]:
        """Return a JSON-serializable representation."""

        return {"offset": self.offset, "scale": self.scale, "noise_std": self.noise_std}


@dataclass(frozen=True, slots=True)
class EdgeShiftConfig:
    """Drop and add fractions of the original canonical edge count.

    Additions are sampled only from non-edges of the original graph, so dropped
    edges are never re-added and ``shifted_edges == base_edges - dropped + added``.
    """

    drop_fraction: float = 0.0
    add_fraction: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "drop_fraction", _fraction("drop_fraction", self.drop_fraction))
        object.__setattr__(self, "add_fraction", _fraction("add_fraction", self.add_fraction))

    @property
    def is_identity(self) -> bool:
        """Whether this edge configuration leaves edges unchanged."""

        return self.drop_fraction == 0.0 and self.add_fraction == 0.0

    def to_dict(self) -> dict[str, float]:
        """Return a JSON-serializable representation."""

        return {"drop_fraction": self.drop_fraction, "add_fraction": self.add_fraction}


@dataclass(frozen=True, slots=True)
class LabelNoiseConfig:
    """Flip a fraction of node labels to a uniformly chosen different class."""

    flip_fraction: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "flip_fraction", _fraction("flip_fraction", self.flip_fraction))

    @property
    def is_identity(self) -> bool:
        """Whether this label configuration leaves labels unchanged."""

        return self.flip_fraction == 0.0

    def to_dict(self) -> dict[str, float]:
        """Return a JSON-serializable representation."""

        return {"flip_fraction": self.flip_fraction}


@dataclass(frozen=True, slots=True)
class ShiftRecipe:
    """One explicit, seeded controlled-shift intervention on a target domain."""

    name: str
    seed: int
    feature: FeatureShiftConfig | None = None
    edge: EdgeShiftConfig | None = None
    label_noise: LabelNoiseConfig | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Shift recipe name must be a non-empty string.")
        validate_seed(self.seed)
        if self.feature is not None and not isinstance(self.feature, FeatureShiftConfig):
            raise ValueError("feature must be a FeatureShiftConfig or None.")
        if self.edge is not None and not isinstance(self.edge, EdgeShiftConfig):
            raise ValueError("edge must be an EdgeShiftConfig or None.")
        if self.label_noise is not None and not isinstance(self.label_noise, LabelNoiseConfig):
            raise ValueError("label_noise must be a LabelNoiseConfig or None.")
        if self.is_identity:
            raise ValueError("Shift recipe must include at least one non-identity shift.")

    @property
    def is_identity(self) -> bool:
        """Whether every configured operator is absent or a no-op."""

        return all(
            config is None or config.is_identity
            for config in (self.feature, self.edge, self.label_noise)
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable recipe snapshot for audit records."""

        return {
            "name": self.name,
            "seed": self.seed,
            "feature": self.feature.to_dict() if self.feature is not None else None,
            "edge": self.edge.to_dict() if self.edge is not None else None,
            "label_noise": (self.label_noise.to_dict() if self.label_noise is not None else None),
        }


def _parse_feature(value: object) -> FeatureShiftConfig | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ShiftConfigError("shift.feature must be an object or null.")
    allowed = {"offset", "scale", "noise_std"}
    unknown = sorted(str(key) for key in value if key not in allowed)
    if unknown:
        raise ShiftConfigError("Unexpected shift.feature fields: " + ", ".join(unknown) + ".")
    try:
        return FeatureShiftConfig(
            offset=value.get("offset", 0.0),
            scale=value.get("scale", 1.0),
            noise_std=value.get("noise_std", 0.0),
        )
    except ValueError as exc:
        raise ShiftConfigError(f"Invalid shift.feature: {exc}") from exc


def _parse_edge(value: object) -> EdgeShiftConfig | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ShiftConfigError("shift.edge must be an object or null.")
    allowed = {"drop_fraction", "add_fraction"}
    unknown = sorted(str(key) for key in value if key not in allowed)
    if unknown:
        raise ShiftConfigError("Unexpected shift.edge fields: " + ", ".join(unknown) + ".")
    try:
        return EdgeShiftConfig(
            drop_fraction=value.get("drop_fraction", 0.0),
            add_fraction=value.get("add_fraction", 0.0),
        )
    except ValueError as exc:
        raise ShiftConfigError(f"Invalid shift.edge: {exc}") from exc


def _parse_label_noise(value: object) -> LabelNoiseConfig | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ShiftConfigError("shift.label_noise must be an object or null.")
    allowed = {"flip_fraction"}
    unknown = sorted(str(key) for key in value if key not in allowed)
    if unknown:
        raise ShiftConfigError("Unexpected shift.label_noise fields: " + ", ".join(unknown) + ".")
    try:
        return LabelNoiseConfig(flip_fraction=value.get("flip_fraction", 0.0))
    except ValueError as exc:
        raise ShiftConfigError(f"Invalid shift.label_noise: {exc}") from exc


def shift_recipe_from_dict(payload: object) -> ShiftRecipe:
    """Parse and validate a shift recipe JSON object."""

    if not isinstance(payload, Mapping):
        raise ShiftConfigError("Shift recipe root must be a JSON object.")
    allowed = {"name", "seed", "feature", "edge", "label_noise"}
    unknown = sorted(str(key) for key in payload if key not in allowed)
    if unknown:
        raise ShiftConfigError("Unexpected shift recipe fields: " + ", ".join(unknown) + ".")
    try:
        recipe = ShiftRecipe(
            name=payload.get("name", "controlled-shift"),  # type: ignore[arg-type]
            seed=payload.get("seed", 0),  # type: ignore[arg-type]
            feature=_parse_feature(payload.get("feature")),
            edge=_parse_edge(payload.get("edge")),
            label_noise=_parse_label_noise(payload.get("label_noise")),
        )
    except (TypeError, ValueError) as exc:
        raise ShiftConfigError(f"Invalid shift recipe: {exc}") from exc
    return recipe


def load_shift_recipe(path: str | Path) -> ShiftRecipe:
    """Read a shift recipe from UTF-8 JSON and validate its intervention."""

    recipe_path = Path(path)
    try:
        text = recipe_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ShiftConfigError(f"Could not read shift recipe file: {recipe_path}.") from exc
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ShiftConfigError(f"Shift recipe is not valid JSON: {recipe_path}.") from exc
    return shift_recipe_from_dict(payload)
