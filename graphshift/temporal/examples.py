"""Causal pair-feature construction and negative sampling for temporal link prediction."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch

from graphshift.seeding import validate_seed
from graphshift.temporal.graphs import TemporalGraph, validate_temporal_graph
from graphshift.temporal.splits import resolve_negative_seed

PAIR_FEATURE_NAMES: tuple[str, ...] = (
    "feature_cosine",
    "feature_neg_l2",
    "common_neighbors",
    "jaccard",
    "adamic_adar",
    "preferential_attachment",
    "recency_weighted",
)


@dataclass(frozen=True, slots=True)
class TemporalExamples:
    """Sampled future-link pairs, labels, and causal pair features."""

    pairs: torch.Tensor
    labels: torch.Tensor
    features: np.ndarray
    time_steps: tuple[int, ...]
    row_timesteps: torch.Tensor

    @property
    def num_positives(self) -> int:
        """Number of positive edge events in this example set."""

        return int(self.labels.sum().item())

    @property
    def num_negatives(self) -> int:
        """Number of sampled negative non-edges."""

        return int(self.labels.numel() - self.num_positives)


def all_undirected_pairs(num_nodes: int) -> torch.Tensor:
    """Return every canonical non-loop node pair sorted by ``(source, target)``."""

    if isinstance(num_nodes, bool) or not isinstance(num_nodes, int) or num_nodes < 2:
        raise ValueError("num_nodes must be an integer of at least two.")
    source, target = torch.triu_indices(num_nodes, num_nodes, offset=1)
    return torch.stack((source, target), dim=1)


def _canonical_pairs(pairs: torch.Tensor, num_nodes: int) -> torch.Tensor:
    if not isinstance(pairs, torch.Tensor) or pairs.ndim != 2 or pairs.shape[1] != 2:
        raise ValueError("pairs must have shape [num_pairs, 2].")
    if pairs.is_floating_point() or pairs.dtype == torch.bool:
        raise ValueError("pairs must contain integer node IDs.")
    values = pairs.detach().to(device="cpu", dtype=torch.long)
    if values.numel():
        if int(values.min()) < 0 or int(values.max()) >= num_nodes:
            raise ValueError("pairs contain a node ID outside the graph.")
        if bool((values[:, 0] >= values[:, 1]).any()):
            raise ValueError("pairs must be canonical undirected pairs with source < target.")
    return values


def extract_pair_features(
    graph: TemporalGraph,
    pairs: torch.Tensor,
    *,
    cutoff: int,
    recency_decay: float = 3.0,
) -> np.ndarray:
    """Build pair features using ONLY edges with timestamp strictly below ``cutoff``."""

    if not isinstance(graph, TemporalGraph):
        raise ValueError("graph must be a TemporalGraph.")
    validate_temporal_graph(graph)
    if isinstance(cutoff, bool) or not isinstance(cutoff, int):
        raise ValueError("cutoff must be an integer.")
    if not 0 <= cutoff <= graph.spec.num_timesteps:
        raise ValueError("cutoff is outside the temporal graph horizon.")
    if (
        isinstance(recency_decay, bool)
        or not isinstance(recency_decay, (int, float))
        or not math.isfinite(float(recency_decay))
        or float(recency_decay) <= 0.0
    ):
        raise ValueError("recency_decay must be a positive finite number.")
    canonical = _canonical_pairs(pairs, graph.spec.num_nodes)
    num_pairs = int(canonical.shape[0])
    if num_pairs == 0:
        return np.empty((0, len(PAIR_FEATURE_NAMES)), dtype=np.float32)

    num_nodes = graph.spec.num_nodes
    source = canonical[:, 0]
    target = canonical[:, 1]
    features = graph.features.detach().to(device="cpu", dtype=torch.float32)
    row_norm = features.norm(dim=1).clamp_min(1e-12)
    cosine = (
        (features[source] * features[target]).sum(dim=1) / (row_norm[source] * row_norm[target])
    ).clamp(-1.0, 1.0)
    neg_l2 = -torch.linalg.vector_norm(features[source] - features[target], dim=1)

    history_mask = graph.timestamps.detach().to(device="cpu") < cutoff
    history_edges = graph.edge_index[:, history_mask].detach().to(device="cpu", dtype=torch.long)
    history_times = graph.timestamps[history_mask].detach().to(device="cpu", dtype=torch.float32)
    adjacency = torch.zeros((num_nodes, num_nodes), dtype=torch.float32)
    recency = torch.zeros((num_nodes, num_nodes), dtype=torch.float32)
    if history_edges.numel():
        history_source, history_target = history_edges[0], history_edges[1]
        adjacency[history_source, history_target] = 1.0
        adjacency[history_target, history_source] = 1.0
        ages = float(cutoff - 1) - history_times
        decays = torch.exp(-ages / float(recency_decay))
        recency.index_put_((history_source, history_target), decays, accumulate=True)
        recency.index_put_((history_target, history_source), decays, accumulate=True)
    degrees = adjacency.sum(dim=1)
    common = (adjacency[source] * adjacency[target]).sum(dim=1)
    union = degrees[source] + degrees[target] - common
    jaccard = common / union.clamp_min(1.0)
    adamic_weights = 1.0 / torch.log(degrees + 2.0)
    adamic = (adjacency[source] * adamic_weights.unsqueeze(0) * adjacency[target]).sum(dim=1)
    preferential = torch.log((degrees[source] + 1.0) * (degrees[target] + 1.0))
    recency_weighted = recency[source, target]
    return (
        torch.stack(
            (cosine, neg_l2, common, jaccard, adamic, preferential, recency_weighted),
            dim=1,
        )
        .numpy()
        .astype(np.float32, copy=False)
    )


def build_temporal_examples(
    graph: TemporalGraph,
    time_steps: Sequence[int],
    *,
    seed: int,
    negatives_per_positive: int = 1,
    recency_decay: float = 3.0,
) -> TemporalExamples:
    """Create positive future-edge and negative non-edge examples per time step.

    For prediction time ``t``, positives are edges stamped ``t``. Negatives are
    sampled without replacement from pairs that are not in the graph up to and
    including ``t``. All pair features use history strictly before ``t``.
    """

    validate_temporal_graph(graph)
    seed = validate_seed(seed)
    if (
        isinstance(negatives_per_positive, bool)
        or not isinstance(negatives_per_positive, int)
        or negatives_per_positive < 1
    ):
        raise ValueError("negatives_per_positive must be a positive integer.")
    steps = tuple(sorted(set(int(step) for step in time_steps)))
    if not steps:
        raise ValueError("time_steps must contain at least one prediction time.")
    if steps[0] < 0 or steps[-1] >= graph.spec.num_timesteps:
        raise ValueError("time_steps contain a value outside the graph horizon.")
    all_pairs = all_undirected_pairs(graph.spec.num_nodes)
    all_codes = all_pairs[:, 0] * graph.spec.num_nodes + all_pairs[:, 1]
    pair_parts: list[torch.Tensor] = []
    label_parts: list[torch.Tensor] = []
    row_time_parts: list[torch.Tensor] = []
    feature_parts: list[np.ndarray] = []
    used_steps: list[int] = []

    for timestep in steps:
        positive_pairs = (
            graph.edges_at(timestep).transpose(0, 1).detach().to(device="cpu", dtype=torch.long)
        )
        if positive_pairs.numel() == 0:
            raise ValueError(f"No positive edge events exist at timestep {timestep}.")
        observed_mask = graph.timestamps <= timestep
        observed = graph.edge_index[:, observed_mask].detach().to(device="cpu", dtype=torch.long)
        observed_codes = observed[0] * graph.spec.num_nodes + observed[1]
        candidate_mask = ~torch.isin(all_codes, observed_codes)
        candidates = all_pairs[candidate_mask]
        needed = int(positive_pairs.shape[0]) * negatives_per_positive
        if needed > int(candidates.shape[0]):
            raise ValueError(
                f"Cannot sample {needed} negatives at timestep {timestep}; "
                f"only {int(candidates.shape[0])} unseen pairs are available."
            )
        sampling_generator = torch.Generator(device="cpu")
        sampling_generator.manual_seed(resolve_negative_seed(seed, timestep))
        negative_indices = torch.randperm(candidates.shape[0], generator=sampling_generator)[
            :needed
        ]
        negative_pairs = candidates[negative_indices]
        step_pairs = torch.cat((positive_pairs, negative_pairs), dim=0)
        step_labels = torch.cat(
            (
                torch.ones(positive_pairs.shape[0], dtype=torch.long),
                torch.zeros(negative_pairs.shape[0], dtype=torch.long),
            ),
            dim=0,
        )
        step_features = extract_pair_features(
            graph,
            step_pairs,
            cutoff=timestep,
            recency_decay=recency_decay,
        )
        pair_parts.append(step_pairs)
        label_parts.append(step_labels)
        row_time_parts.append(torch.full((step_labels.numel(),), timestep, dtype=torch.long))
        feature_parts.append(step_features)
        used_steps.append(timestep)

    return TemporalExamples(
        pairs=torch.cat(pair_parts, dim=0).contiguous(),
        labels=torch.cat(label_parts, dim=0).contiguous(),
        features=np.concatenate(feature_parts, axis=0),
        time_steps=tuple(used_steps),
        row_timesteps=torch.cat(row_time_parts, dim=0).contiguous(),
    )
