"""Stage 5: causal snapshot Temporal GCN link predictor and training utilities."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

from graphshift.seeding import validate_seed
from graphshift.temporal.examples import TemporalExamples
from graphshift.temporal.graphs import TemporalGraph, validate_temporal_graph


@dataclass(frozen=True, slots=True)
class TemporalGCNConfig:
    """Fixed neural training budget for the Stage 5 snapshot GCN."""

    hidden_channels: int = 16
    epochs: int = 80
    learning_rate: float = 0.01
    weight_decay: float = 5e-4
    dropout: float = 0.2
    pair_feature_dim: int = 7

    def __post_init__(self) -> None:
        for name, minimum, maximum in (
            ("hidden_channels", 1, 256),
            ("epochs", 1, 5000),
            ("pair_feature_dim", 0, 64),
        ):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or not minimum <= value <= maximum
            ):
                raise ValueError(f"{name} must be an integer between {minimum} and {maximum}.")
        for name, minimum, maximum in (
            ("learning_rate", 0.0, 10.0),
            ("weight_decay", 0.0, 10.0),
            ("dropout", 0.0, 1.0),
        ):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or not minimum <= float(value) <= maximum
                or (name == "learning_rate" and float(value) == 0.0)
                or (name == "dropout" and float(value) >= 1.0)
            ):
                raise ValueError(f"{name} is outside the supported range.")
            object.__setattr__(self, name, float(value))


def history_edge_index(graph: TemporalGraph, cutoff: int) -> torch.Tensor:
    """Return a bidirectional PyG edge index containing ONLY edges before ``cutoff``."""

    validate_temporal_graph(graph)
    if isinstance(cutoff, bool) or not isinstance(cutoff, int):
        raise ValueError("cutoff must be an integer.")
    if not 0 <= cutoff <= graph.spec.num_timesteps:
        raise ValueError("cutoff is outside the temporal graph horizon.")
    mask = graph.timestamps.detach().to(device="cpu") < cutoff
    edges = graph.edge_index[:, mask].detach().to(device="cpu", dtype=torch.long)
    if edges.numel() == 0:
        return torch.empty((2, 0), dtype=torch.long)
    edges = torch.unique(edges, dim=1)
    return torch.cat((edges, edges.flip(0)), dim=1).contiguous()


class TemporalGCNLinkModel(torch.nn.Module):
    """Two-layer snapshot GCN with a learned symmetric pair decoder."""

    def __init__(
        self,
        num_features: int,
        *,
        hidden_channels: int = 16,
        dropout: float = 0.2,
        pair_feature_dim: int = 0,
    ) -> None:
        super().__init__()
        if isinstance(num_features, bool) or not isinstance(num_features, int) or num_features < 1:
            raise ValueError("num_features must be a positive integer.")
        if (
            isinstance(hidden_channels, bool)
            or not isinstance(hidden_channels, int)
            or hidden_channels < 1
        ):
            raise ValueError("hidden_channels must be a positive integer.")
        if (
            isinstance(dropout, bool)
            or not isinstance(dropout, (int, float))
            or not 0.0 <= float(dropout) < 1.0
        ):
            raise ValueError("dropout must be in [0, 1).")
        if (
            isinstance(pair_feature_dim, bool)
            or not isinstance(pair_feature_dim, int)
            or not 0 <= pair_feature_dim <= 64
        ):
            raise ValueError("pair_feature_dim must be an integer between 0 and 64.")
        self.num_features = num_features
        self.hidden_channels = hidden_channels
        self.dropout = float(dropout)
        self.pair_feature_dim = pair_feature_dim
        self.conv1 = GCNConv(num_features, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        self.decoder = torch.nn.Sequential(
            torch.nn.Linear(hidden_channels * 3 + pair_feature_dim, hidden_channels),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_channels, 1),
        )

    def encode(self, features: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Encode all nodes using one causal history snapshot."""

        hidden = F.relu(self.conv1(features, edge_index))
        hidden = F.dropout(hidden, p=self.dropout, training=self.training)
        return self.conv2(hidden, edge_index)

    def forward(
        self,
        features: torch.Tensor,
        edge_index: torch.Tensor,
        pairs: torch.Tensor,
        pair_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return raw link logits from product, difference, and sum pair representations."""

        hidden = self.encode(features, edge_index)
        source = hidden[pairs[:, 0]]
        target = hidden[pairs[:, 1]]
        pair_repr = torch.cat((source * target, (source - target).abs(), source + target), dim=1)
        if self.pair_feature_dim:
            if pair_features is None:
                raise ValueError("pair_features are required by this model configuration.")
            if pair_features.ndim != 2 or pair_features.shape != (
                pairs.shape[0],
                self.pair_feature_dim,
            ):
                raise ValueError("pair_features do not match the decoder input shape.")
            pair_repr = torch.cat((pair_repr, pair_features), dim=1)
        return self.decoder(pair_repr).squeeze(-1)


@dataclass(slots=True)
class TemporalGCNRun:
    """One fitted seed run; the model is used only inside this process."""

    model: TemporalGCNLinkModel
    seed: int
    final_train_loss: float
    train_rows: int
    train_snapshots: int
    config: TemporalGCNConfig
    pair_feature_mean: torch.Tensor | None = None
    pair_feature_std: torch.Tensor | None = None


def _snapshot_groups(
    graph: TemporalGraph,
    examples: TemporalExamples,
    *,
    pair_features: torch.Tensor | None = None,
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]]:
    if not isinstance(examples, TemporalExamples):
        raise ValueError("examples must be a TemporalExamples instance.")
    if not isinstance(examples.pairs, torch.Tensor) or examples.pairs.ndim != 2:
        raise ValueError("examples.pairs must have shape [num_rows, 2].")
    if examples.pairs.shape[1] != 2:
        raise ValueError("examples.pairs must have shape [num_rows, 2].")
    if (
        not isinstance(examples.labels, torch.Tensor)
        or examples.labels.ndim != 1
        or examples.labels.shape[0] != examples.pairs.shape[0]
    ):
        raise ValueError("examples.labels must align with examples.pairs.")
    if (
        not isinstance(examples.row_timesteps, torch.Tensor)
        or examples.row_timesteps.ndim != 1
        or examples.row_timesteps.shape[0] != examples.pairs.shape[0]
    ):
        raise ValueError("examples.row_timesteps must align with examples.pairs.")
    if examples.pairs.shape[0] == 0:
        raise ValueError("examples must contain at least one row.")
    pairs = examples.pairs.detach().to(device="cpu", dtype=torch.long)
    labels = examples.labels.detach().to(device="cpu", dtype=torch.float32)
    row_timesteps = examples.row_timesteps.detach().to(device="cpu", dtype=torch.long)
    if bool((pairs < 0).any()) or bool((pairs >= graph.spec.num_nodes).any()):
        raise ValueError("examples contain a node ID outside the graph.")
    if pair_features is not None and (
        not isinstance(pair_features, torch.Tensor)
        or pair_features.ndim != 2
        or pair_features.shape[0] != examples.pairs.shape[0]
    ):
        raise ValueError("pair_features must have one row per example.")
    groups: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]] = []
    for timestep in examples.time_steps:
        mask = row_timesteps == timestep
        if not bool(mask.any()):
            raise ValueError(f"No example rows exist for declared timestep {timestep}.")
        step_labels = labels[mask]
        if not bool(((step_labels == 0.0) | (step_labels == 1.0)).all()):
            raise ValueError("examples.labels must be binary 0/1 values.")
        groups.append(
            (
                history_edge_index(graph, timestep),
                pairs[mask],
                step_labels,
                None if pair_features is None else pair_features[mask],
            )
        )
    return groups


def fit_temporal_gcn(
    graph: TemporalGraph,
    examples: TemporalExamples,
    config: TemporalGCNConfig,
    *,
    seed: int,
) -> TemporalGCNRun:
    """Fit one Temporal GCN on causal snapshot examples with a fixed epoch budget.

    Every snapshot group uses ``history_edge_index(graph, timestep)``; labels are
    only the training-row targets passed in ``examples``. Global torch/random
    state is restored before returning, even when fitting raises.
    """

    if not isinstance(config, TemporalGCNConfig):
        raise ValueError("config must be a TemporalGCNConfig.")
    if not isinstance(graph, TemporalGraph):
        raise ValueError("graph must be a TemporalGraph.")
    validate_temporal_graph(graph)
    seed = validate_seed(seed)
    all_labels = examples.labels.detach().to(device="cpu")
    if set(torch.unique(all_labels).tolist()) != {0, 1}:
        raise ValueError("training examples must contain both binary classes 0 and 1.")
    features = graph.features.detach().to(device="cpu", dtype=torch.float32)
    train_rows = int(examples.pairs.shape[0])
    pair_feature_mean: torch.Tensor | None = None
    pair_feature_std: torch.Tensor | None = None
    if config.pair_feature_dim:
        pair_array = np.asarray(examples.features, dtype=np.float32)
        if pair_array.ndim != 2 or pair_array.shape != (train_rows, config.pair_feature_dim):
            raise ValueError(
                "examples.features must have shape [num_rows, config.pair_feature_dim]."
            )
        if not np.isfinite(pair_array).all():
            raise ValueError("examples.features must be finite.")
        raw_pair_features = torch.from_numpy(pair_array)
        pair_feature_mean = raw_pair_features.mean(dim=0)
        pair_feature_std = raw_pair_features.std(dim=0, unbiased=False).clamp_min(1e-6)
        normalized_pair_features = (raw_pair_features - pair_feature_mean) / pair_feature_std
    else:
        normalized_pair_features = None
    groups = _snapshot_groups(graph, examples, pair_features=normalized_pair_features)
    torch_state = torch.random.get_rng_state().clone()
    python_state = random.getstate()
    try:
        torch.manual_seed(seed)
        model = TemporalGCNLinkModel(
            graph.spec.num_features,
            hidden_channels=config.hidden_channels,
            dropout=config.dropout,
            pair_feature_dim=config.pair_feature_dim,
        )
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        final_loss = 0.0
        model.train()
        for _ in range(config.epochs):
            optimizer.zero_grad()
            loss_sum = torch.zeros((), dtype=torch.float32)
            for edge_index, pairs, labels, pair_batch in groups:
                logits = model(features, edge_index, pairs, pair_batch)
                loss_sum = loss_sum + F.binary_cross_entropy_with_logits(
                    logits,
                    labels,
                    reduction="sum",
                )
            loss = loss_sum / float(train_rows)
            loss.backward()
            optimizer.step()
            final_loss = float(loss.detach().item())
        model.eval()
        return TemporalGCNRun(
            model=model,
            seed=seed,
            final_train_loss=final_loss,
            train_rows=train_rows,
            train_snapshots=len(groups),
            config=config,
            pair_feature_mean=pair_feature_mean,
            pair_feature_std=pair_feature_std,
        )
    finally:
        torch.random.set_rng_state(torch_state)
        random.setstate(python_state)


def predict_temporal_gcn(
    run: TemporalGCNRun,
    graph: TemporalGraph,
    examples: TemporalExamples,
) -> np.ndarray:
    """Return probabilities for examples, constructing each cutoff's history itself."""

    if not isinstance(run, TemporalGCNRun):
        raise ValueError("run must be a TemporalGCNRun.")
    if not isinstance(graph, TemporalGraph):
        raise ValueError("graph must be a TemporalGraph.")
    validate_temporal_graph(graph)
    if graph.spec.num_features != run.model.num_features:
        raise ValueError("graph feature dimension does not match the fitted model.")
    if run.model.pair_feature_dim:
        if run.pair_feature_mean is None or run.pair_feature_std is None:
            raise ValueError("The fitted model is missing training pair-feature statistics.")
        pair_array = np.asarray(examples.features, dtype=np.float32)
        if pair_array.ndim != 2 or pair_array.shape != (
            examples.pairs.shape[0],
            run.model.pair_feature_dim,
        ):
            raise ValueError("examples.features do not match the fitted model.")
        if not np.isfinite(pair_array).all():
            raise ValueError("examples.features must be finite.")
        raw_pair_features = torch.from_numpy(pair_array)
        normalized_pair_features = (
            raw_pair_features - run.pair_feature_mean
        ) / run.pair_feature_std
    else:
        normalized_pair_features = None
    groups = _snapshot_groups(graph, examples, pair_features=normalized_pair_features)
    probabilities = torch.empty(examples.pairs.shape[0], dtype=torch.float64)
    row_timesteps = examples.row_timesteps.detach().to(device="cpu", dtype=torch.long)
    run.model.eval()
    with torch.no_grad():
        features = graph.features.detach().to(device="cpu", dtype=torch.float32)
        for (edge_index, pairs, _labels, pair_batch), timestep in zip(
            groups, examples.time_steps, strict=True
        ):
            logits = run.model(features, edge_index, pairs, pair_batch)
            step_probs = torch.sigmoid(logits.detach().to(device="cpu", dtype=torch.float64))
            probabilities[row_timesteps == timestep] = step_probs
    if not bool(torch.isfinite(probabilities).all()):
        raise ValueError("The fitted model produced non-finite probabilities.")
    return probabilities.numpy()
