"""Seeded, class-aware synthetic graph generation for offline Stage 1 use."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch_geometric.data import Data

from graphshift.seeding import validate_seed

MAX_SYNTHETIC_NODES = 1_500
TRAIN_FRACTION = 0.6
VALIDATION_FRACTION = 0.2


@dataclass(frozen=True, slots=True)
class SyntheticGraphConfig:
    """Parameters for one synthetic graph domain.

    The edge generator first samples ``round(num_nodes * mean_degree / 2)``
    undirected edges (with the matching total-degree target for directed
    graphs), splitting them into within-class and between-class pools according
    to ``homophily``. It then samples candidate pairs without replacement.
    Node labels are balanced to within one node of each other.

    ``latent_seed`` optionally makes class-conditional feature centers shared
    across independently sampled domains. Two compatible synthetic domains
    should use the same ``latent_seed`` so equal class labels keep a common
    feature meaning; per-domain seeds still control samples, noise, edges, and
    splits. When ``latent_seed`` is ``None``, centers are drawn from the domain
    generator for backward-compatible standalone generation.
    """

    num_nodes: int
    num_features: int
    num_classes: int
    mean_degree: float
    homophily: float
    feature_noise: float = 0.65
    feature_shift: float = 0.0
    directed: bool = False
    latent_seed: int | None = None

    def __post_init__(self) -> None:
        if isinstance(self.num_nodes, bool) or not isinstance(self.num_nodes, int):
            raise ValueError("num_nodes must be an integer.")
        if not 3 <= self.num_nodes <= MAX_SYNTHETIC_NODES:
            raise ValueError(f"num_nodes must be between 3 and {MAX_SYNTHETIC_NODES}.")
        if (
            isinstance(self.num_features, bool)
            or not isinstance(self.num_features, int)
            or self.num_features < 1
        ):
            raise ValueError("num_features must be a positive integer.")
        if (
            isinstance(self.num_classes, bool)
            or not isinstance(self.num_classes, int)
            or not 1 <= self.num_classes <= self.num_nodes
        ):
            raise ValueError("num_classes must be an integer between 1 and num_nodes.")
        if not math.isfinite(self.mean_degree) or self.mean_degree <= 0:
            raise ValueError("mean_degree must be a positive finite number.")
        if not math.isfinite(self.homophily) or not 0.0 <= self.homophily <= 1.0:
            raise ValueError("homophily must be within [0, 1].")
        if not math.isfinite(self.feature_noise) or self.feature_noise < 0:
            raise ValueError("feature_noise must be a non-negative finite number.")
        if not math.isfinite(self.feature_shift):
            raise ValueError("feature_shift must be finite.")
        if self.latent_seed is not None:
            validate_seed(self.latent_seed)


SYNTHETIC_PRESETS: dict[str, SyntheticGraphConfig] = {
    "synthetic-source": SyntheticGraphConfig(
        num_nodes=144,
        num_features=16,
        num_classes=3,
        mean_degree=4.2,
        homophily=0.82,
        feature_noise=0.65,
        feature_shift=0.0,
        latent_seed=7,
    ),
    "synthetic-target": SyntheticGraphConfig(
        num_nodes=180,
        num_features=16,
        num_classes=3,
        mean_degree=4.0,
        homophily=0.58,
        feature_noise=0.90,
        feature_shift=0.40,
        latent_seed=7,
    ),
}


def _balanced_labels(num_nodes: int, num_classes: int, generator: torch.Generator) -> torch.Tensor:
    base, remainder = divmod(num_nodes, num_classes)
    counts = torch.tensor(
        [base + (1 if class_index < remainder else 0) for class_index in range(num_classes)],
        dtype=torch.long,
    )
    labels = torch.repeat_interleave(torch.arange(num_classes), counts)
    return labels[torch.randperm(num_nodes, generator=generator)]


def _class_pair_pools(
    labels: torch.Tensor,
    *,
    directed: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    same = labels.unsqueeze(0) == labels.unsqueeze(1)
    if directed:
        same_candidates = same.clone()
        same_candidates.fill_diagonal_(False)
        cross_candidates = ~same
        cross_candidates.fill_diagonal_(False)
    else:
        same_candidates = torch.triu(same, diagonal=1)
        cross_candidates = torch.triu(~same, diagonal=1)
    return (
        same_candidates.nonzero(as_tuple=False).t().contiguous(),
        cross_candidates.nonzero(as_tuple=False).t().contiguous(),
    )


def _sample_edges(
    labels: torch.Tensor,
    config: SyntheticGraphConfig,
    generator: torch.Generator,
) -> torch.Tensor:
    num_nodes = config.num_nodes
    same_pool, cross_pool = _class_pair_pools(labels, directed=config.directed)
    total_possible = same_pool.shape[1] + cross_pool.shape[1]
    requested = max(1, round(num_nodes * config.mean_degree / 2))
    edge_count = min(requested, total_possible)

    same_count = min(round(edge_count * config.homophily), same_pool.shape[1])
    cross_count = edge_count - same_count
    if cross_count > cross_pool.shape[1]:
        cross_count = cross_pool.shape[1]
        same_count = min(edge_count - cross_count, same_pool.shape[1])

    parts: list[torch.Tensor] = []
    if same_count:
        selected = torch.randperm(same_pool.shape[1], generator=generator)[:same_count]
        parts.append(same_pool[:, selected])
    if cross_count:
        selected = torch.randperm(cross_pool.shape[1], generator=generator)[:cross_count]
        parts.append(cross_pool[:, selected])
    edges = torch.cat(parts, dim=1)
    return torch.unique(edges, dim=1, sorted=True)


def _split_masks(num_nodes: int, generator: torch.Generator) -> tuple[torch.Tensor, ...]:
    train_count = max(1, int(num_nodes * TRAIN_FRACTION))
    val_count = max(1, int(num_nodes * VALIDATION_FRACTION))
    if train_count + val_count >= num_nodes:
        train_count, val_count = num_nodes - 2, 1
    permutation = torch.randperm(num_nodes, generator=generator)
    train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    val_mask = torch.zeros(num_nodes, dtype=torch.bool)
    test_mask = torch.zeros(num_nodes, dtype=torch.bool)
    train_mask[permutation[:train_count]] = True
    val_mask[permutation[train_count : train_count + val_count]] = True
    test_mask[permutation[train_count + val_count :]] = True
    return train_mask, val_mask, test_mask


def generate_synthetic_graph(config: SyntheticGraphConfig, seed: int) -> Data:
    """Generate one CPU ``torch_geometric.data.Data`` graph deterministically.

    Randomness is isolated in a local CPU generator, so calling this function
    neither depends on nor advances PyTorch's global random state. Undirected
    adjacency is stored in both directions for PyG compatibility; structural
    statistics should still be computed with ``directed=False``.
    """

    seed = validate_seed(seed)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)

    labels = _balanced_labels(config.num_nodes, config.num_classes, generator)
    if config.latent_seed is None:
        centers = torch.randn(
            (config.num_classes, config.num_features),
            generator=generator,
        )
    else:
        center_generator = torch.Generator(device="cpu")
        center_generator.manual_seed(config.latent_seed)
        centers = torch.randn(
            (config.num_classes, config.num_features),
            generator=center_generator,
        )
    features = centers[labels] + config.feature_noise * torch.randn(
        (config.num_nodes, config.num_features),
        generator=generator,
    )
    features = (features + config.feature_shift).to(torch.float32).contiguous()

    edges = _sample_edges(labels, config, generator)
    if not config.directed:
        edges = torch.cat((edges, edges.flip(0)), dim=1)
        edges = torch.unique(edges, dim=1, sorted=True)

    train_mask, val_mask, test_mask = _split_masks(config.num_nodes, generator)
    return Data(
        x=features,
        edge_index=edges.contiguous(),
        y=labels.contiguous(),
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
    )
