"""Seeded synthetic temporal domains with shared node identities and shifted dynamics."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from graphshift.seeding import validate_seed
from graphshift.temporal.graphs import TemporalGraph, TemporalGraphSpec, validate_temporal_graph


@dataclass(frozen=True, slots=True)
class SyntheticTemporalConfig:
    """Parameters for a shared-node dynamic graph with periodic node activity."""

    num_nodes: int = 48
    num_features: int = 8
    num_timesteps: int = 24
    edges_per_step: int = 20
    period: float = 12.0
    activity_gain: float = 0.65
    phase: float = 0.0
    feature_noise: float = 0.45
    feature_shift: float = 0.0
    latent_seed: int = 17

    def __post_init__(self) -> None:
        if (
            isinstance(self.num_nodes, bool)
            or not isinstance(self.num_nodes, int)
            or not 4 <= self.num_nodes <= 300
        ):
            raise ValueError("num_nodes must be an integer between 4 and 300.")
        if (
            isinstance(self.num_features, bool)
            or not isinstance(self.num_features, int)
            or not 1 <= self.num_features <= 256
        ):
            raise ValueError("num_features must be an integer between 1 and 256.")
        if (
            isinstance(self.num_timesteps, bool)
            or not isinstance(self.num_timesteps, int)
            or not 5 <= self.num_timesteps <= 200
        ):
            raise ValueError("num_timesteps must be an integer between 5 and 200.")
        max_edges = self.num_nodes * (self.num_nodes - 1) // 2
        if (
            isinstance(self.edges_per_step, bool)
            or not isinstance(self.edges_per_step, int)
            or not 1 <= self.edges_per_step <= max_edges
        ):
            raise ValueError(
                "edges_per_step must be within the number of possible undirected pairs."
            )
        for name, minimum in (
            ("period", 0.0),
            ("activity_gain", 0.0),
            ("feature_noise", 0.0),
        ):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or float(value) < minimum
                or (name == "period" and float(value) == 0.0)
            ):
                qualifier = "positive" if name == "period" else "non-negative"
                raise ValueError(f"{name} must be a {qualifier} finite number.")
            object.__setattr__(self, name, float(value))
        for name in ("phase", "feature_shift"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
            ):
                raise ValueError(f"{name} must be finite.")
            object.__setattr__(self, name, float(value))
        validate_seed(self.latent_seed)

    def to_dict(self) -> dict[str, int | float]:
        """Return a JSON-serializable configuration snapshot."""

        return {
            "num_nodes": self.num_nodes,
            "num_features": self.num_features,
            "num_timesteps": self.num_timesteps,
            "edges_per_step": self.edges_per_step,
            "period": self.period,
            "activity_gain": self.activity_gain,
            "phase": self.phase,
            "feature_noise": self.feature_noise,
            "feature_shift": self.feature_shift,
            "latent_seed": self.latent_seed,
        }


TEMPORAL_PRESETS: dict[str, SyntheticTemporalConfig] = {
    "temporal-source": SyntheticTemporalConfig(
        activity_gain=0.65,
        phase=0.0,
        feature_noise=0.45,
        feature_shift=0.0,
        latent_seed=17,
    ),
    "temporal-target": SyntheticTemporalConfig(
        activity_gain=0.80,
        phase=1.15,
        feature_noise=0.65,
        feature_shift=0.25,
        latent_seed=17,
    ),
}


def _temporal_specs() -> dict[str, TemporalGraphSpec]:
    template = TEMPORAL_PRESETS["temporal-source"]
    common = {
        "num_nodes": template.num_nodes,
        "num_features": template.num_features,
        "num_timesteps": template.num_timesteps,
        "feature_schema": "synthetic-temporal-node-embedding-8-v1",
        "node_space_schema": "synthetic-temporal-nodes-48-v1",
    }
    return {
        "temporal-source": TemporalGraphSpec(
            key="temporal-source",
            display_name="Temporal Source",
            description="Shared-node dynamic graph with source-period node activity and lower noise.",
            **common,
        ),
        "temporal-target": TemporalGraphSpec(
            key="temporal-target",
            display_name="Temporal Target",
            description="Same node identities with shifted activity phase, higher feature noise and offset.",
            **common,
        ),
    }


TEMPORAL_SPECS: dict[str, TemporalGraphSpec] = _temporal_specs()


def get_temporal_spec(key: str) -> TemporalGraphSpec:
    """Look up a temporal domain contract."""

    try:
        return TEMPORAL_SPECS[key]
    except KeyError as exc:
        choices = ", ".join(TEMPORAL_SPECS)
        raise ValueError(f"Unknown temporal domain '{key}'. Choose one of: {choices}.") from exc


def list_temporal_specs() -> tuple[TemporalGraphSpec, ...]:
    """Return temporal domain contracts in presentation order."""

    return tuple(TEMPORAL_SPECS.values())


def generate_synthetic_temporal_graph(
    config: SyntheticTemporalConfig,
    *,
    seed: int,
) -> TemporalGraph:
    """Generate one undirected edge-event stream from a shared latent node space.

    Source and target configs with the same ``latent_seed`` share node latent
    positions and node activity phases; their own ``phase``, noise, feature
    shift, and generator seed can differ. Each time step samples edges without
    replacement using activity-modulated latent similarity.
    """

    validate_seed(seed)
    validate_seed(config.latent_seed)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    latent_generator = torch.Generator(device="cpu")
    latent_generator.manual_seed(config.latent_seed)

    latent = torch.randn(
        (config.num_nodes, config.num_features), generator=latent_generator
    ) / math.sqrt(config.num_features)
    node_phase = torch.rand(config.num_nodes, generator=latent_generator) * (2.0 * math.pi)
    features = (
        latent
        + config.feature_shift
        + config.feature_noise
        * torch.randn((config.num_nodes, config.num_features), generator=generator)
    )
    features = features.to(torch.float32).contiguous()

    upper_source, upper_target = torch.triu_indices(config.num_nodes, config.num_nodes, offset=1)
    edge_parts: list[torch.Tensor] = []
    time_parts: list[torch.Tensor] = []
    for timestep in range(config.num_timesteps):
        stride = 2.0 * math.pi * timestep / config.period + config.phase
        activity = 1.0 + config.activity_gain * torch.cos(node_phase + stride)
        similarity = (latent @ latent.transpose(0, 1)) / math.sqrt(config.num_features)
        pair_logits = similarity + 1.2 * (activity.unsqueeze(0) + activity.unsqueeze(1))
        upper_logits = pair_logits[upper_source, upper_target]
        selected = torch.multinomial(
            torch.softmax(upper_logits, dim=0),
            num_samples=config.edges_per_step,
            replacement=False,
            generator=generator,
        )
        selected = torch.sort(selected).values
        edge_parts.append(torch.stack((upper_source[selected], upper_target[selected])))
        time_parts.append(torch.full((config.edges_per_step,), timestep, dtype=torch.long))

    if edge_parts:
        edge_index = torch.cat(edge_parts, dim=1).contiguous()
        timestamps = torch.cat(time_parts, dim=0).contiguous()
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        timestamps = torch.empty((0,), dtype=torch.long)
    spec = _spec_from_config(config, key="custom-temporal")
    graph = TemporalGraph(
        spec=spec,
        features=features,
        edge_index=edge_index,
        timestamps=timestamps,
    )
    validate_temporal_graph(graph)
    return graph


def _spec_from_config(config: SyntheticTemporalConfig, *, key: str) -> TemporalGraphSpec:
    return TemporalGraphSpec(
        key=key,
        display_name="Custom Temporal",
        description="Custom synthetic temporal configuration.",
        num_nodes=config.num_nodes,
        num_features=config.num_features,
        num_timesteps=config.num_timesteps,
        feature_schema=f"synthetic-temporal-node-embedding-{config.num_features}-v1",
        node_space_schema=f"synthetic-temporal-nodes-{config.num_nodes}-v1",
    )


def generate_temporal_dataset(key: str, *, seed: int) -> TemporalGraph:
    """Generate one catalog temporal domain deterministically."""

    spec = get_temporal_spec(key)
    config = TEMPORAL_PRESETS[key]
    generated = generate_synthetic_temporal_graph(config, seed=seed)
    if (
        generated.features.shape != (spec.num_nodes, spec.num_features)
        or generated.spec.num_timesteps != spec.num_timesteps
    ):
        raise ValueError("Temporal catalog spec disagrees with its generator configuration.")
    return TemporalGraph(
        spec=spec,
        features=generated.features,
        edge_index=generated.edge_index,
        timestamps=generated.timestamps,
    )
