"""Temporal graph contracts and cross-domain compatibility checks for Stage 4."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from graphshift.data.validation import CompatibilityCheck, CompatibilityReport


@dataclass(frozen=True, slots=True)
class TemporalGraphSpec:
    """Schema and identity contract for one dynamic link-prediction domain."""

    key: str
    display_name: str
    description: str
    num_nodes: int
    num_features: int
    num_timesteps: int
    feature_schema: str
    node_space_schema: str
    task: str = "dynamic_link_prediction"


@dataclass(frozen=True, slots=True)
class TemporalGraph:
    """Undirected edge events with static node features and integer timestamps."""

    spec: TemporalGraphSpec
    features: torch.Tensor
    edge_index: torch.Tensor
    timestamps: torch.Tensor

    def edges_at(self, timestep: int) -> torch.Tensor:
        """Return canonical edges whose timestamp is exactly ``timestep``."""

        if not 0 <= timestep < self.spec.num_timesteps:
            raise ValueError("timestep is outside the temporal graph horizon.")
        return self.edge_index[:, self.timestamps == timestep]

    def edges_before(self, timestep: int) -> torch.Tensor:
        """Return causal history edges strictly earlier than ``timestep``."""

        if not 0 <= timestep <= self.spec.num_timesteps:
            raise ValueError("timestep is outside the temporal graph horizon.")
        return self.edge_index[:, self.timestamps < timestep]


def validate_temporal_graph(graph: TemporalGraph) -> None:
    """Raise ``ValueError`` when a temporal graph violates its data contract."""

    spec = graph.spec
    if (
        not isinstance(graph.features, torch.Tensor)
        or graph.features.ndim != 2
        or graph.features.shape != (spec.num_nodes, spec.num_features)
    ):
        raise ValueError("features must have shape [num_nodes, num_features].")
    if not graph.features.is_floating_point():
        raise ValueError("features must be floating-point.")
    if not bool(torch.isfinite(graph.features).all()):
        raise ValueError("features must contain only finite values.")
    if not isinstance(graph.edge_index, torch.Tensor) or graph.edge_index.ndim != 2:
        raise ValueError("edge_index must have shape [2, num_edges].")
    if graph.edge_index.shape[0] != 2:
        raise ValueError("edge_index must have shape [2, num_edges].")
    if graph.edge_index.dtype == torch.bool or graph.edge_index.is_floating_point():
        raise ValueError("edge_index must contain integer node IDs.")
    if not isinstance(graph.timestamps, torch.Tensor) or graph.timestamps.ndim != 1:
        raise ValueError("timestamps must be one-dimensional.")
    if graph.timestamps.numel() != graph.edge_index.shape[1]:
        raise ValueError("timestamps must have one entry per edge event.")
    if graph.timestamps.is_floating_point() or graph.timestamps.dtype == torch.bool:
        raise ValueError("timestamps must contain integer time steps.")
    edges = graph.edge_index.detach().to(device="cpu", dtype=torch.long)
    times = graph.timestamps.detach().to(device="cpu", dtype=torch.long)
    if edges.numel():
        if int(edges.min()) < 0 or int(edges.max()) >= spec.num_nodes:
            raise ValueError("edge_index contains a node ID outside the domain.")
        if bool((edges[0] >= edges[1]).any()):
            raise ValueError("undirected edges must be canonical (source < target), without loops.")
        if int(times.min()) < 0 or int(times.max()) >= spec.num_timesteps:
            raise ValueError("timestamps must be within [0, num_timesteps).")
        if not bool((times[1:] >= times[:-1]).all()):
            raise ValueError("edge events must be sorted by non-decreasing timestamp.")
        codes = times * (spec.num_nodes * spec.num_nodes) + edges[0] * spec.num_nodes + edges[1]
        if int(torch.unique(codes).numel()) != codes.numel():
            raise ValueError("duplicate (source, target, timestamp) edge events are not allowed.")


def temporal_domain_compatibility(
    source_spec: TemporalGraphSpec,
    target_spec: TemporalGraphSpec,
) -> CompatibilityReport:
    """Check task, node identity, feature space, and time-horizon compatibility."""

    task_ok = source_spec.task == target_spec.task == "dynamic_link_prediction"
    task_detail = (
        "Both domains declare dynamic_link_prediction."
        if task_ok
        else "Both domains must declare the supported dynamic_link_prediction task."
    )
    node_space_ok = source_spec.node_space_schema == target_spec.node_space_schema
    node_detail = (
        f"Both domains use node space '{source_spec.node_space_schema}'."
        if node_space_ok
        else "Node spaces differ; link endpoints must refer to the same semantic nodes."
    )
    feature_dim_ok = source_spec.num_features == target_spec.num_features
    feature_dim_detail = (
        f"Both domains declare {source_spec.num_features:,} node features."
        if feature_dim_ok
        else "Feature dimensions differ between temporal domains."
    )
    feature_semantics_ok = source_spec.feature_schema == target_spec.feature_schema
    feature_sem_detail = (
        f"Both domains declare feature space '{source_spec.feature_schema}'."
        if feature_semantics_ok
        else "Feature semantics differ even when dimensions happen to match."
    )
    horizon_ok = source_spec.num_timesteps == target_spec.num_timesteps
    horizon_detail = (
        f"Both domains use {source_spec.num_timesteps} aligned integer time steps."
        if horizon_ok
        else "Temporal domains must use the same time horizon for aligned chronological splits."
    )
    return CompatibilityReport(
        source_key=source_spec.key,
        target_key=target_spec.key,
        checks=(
            CompatibilityCheck("task", "Task", task_ok, task_detail),
            CompatibilityCheck("node_space", "Node space", node_space_ok, node_detail),
            CompatibilityCheck(
                "feature_dimension", "Feature dimension", feature_dim_ok, feature_dim_detail
            ),
            CompatibilityCheck(
                "feature_semantics", "Feature semantics", feature_semantics_ok, feature_sem_detail
            ),
            CompatibilityCheck("time_horizon", "Time horizon", horizon_ok, horizon_detail),
        ),
    )
