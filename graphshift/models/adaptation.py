"""CPU graph-aware baseline and unsupervised CORAL-GCN adaptation for Stage 3."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv

from graphshift.seeding import validate_seed

SOURCE_ONLY_GCN = "source_only_gcn"
CORAL_GCN = "coral_gcn"
ADAPTATION_ALGORITHMS = (SOURCE_ONLY_GCN, CORAL_GCN)


@dataclass(frozen=True, slots=True)
class GCNTrainingConfig:
    """Fixed-budget training configuration; no target-test-driven selection."""

    hidden_channels: int = 32
    epochs: int = 120
    learning_rate: float = 0.01
    weight_decay: float = 5e-4
    dropout: float = 0.5
    coral_weight: float = 0.5

    def __post_init__(self) -> None:
        if (
            isinstance(self.hidden_channels, bool)
            or not isinstance(self.hidden_channels, int)
            or self.hidden_channels < 1
        ):
            raise ValueError("hidden_channels must be a positive integer.")
        if isinstance(self.epochs, bool) or not isinstance(self.epochs, int) or self.epochs < 1:
            raise ValueError("epochs must be a positive integer.")
        for name, minimum in (
            ("learning_rate", 0.0),
            ("weight_decay", 0.0),
            ("coral_weight", 0.0),
        ):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or float(value) < minimum
                or (name == "learning_rate" and float(value) == 0.0)
            ):
                qualifier = "positive" if name == "learning_rate" else "non-negative"
                raise ValueError(f"{name} must be a {qualifier} finite number.")
            object.__setattr__(self, name, float(value))
        if (
            isinstance(self.dropout, bool)
            or not isinstance(self.dropout, (int, float))
            or not math.isfinite(float(self.dropout))
            or not 0.0 <= float(self.dropout) < 1.0
        ):
            raise ValueError("dropout must be within [0, 1).")
        object.__setattr__(self, "dropout", float(self.dropout))

    def to_dict(self) -> dict[str, int | float]:
        """Return a JSON-serializable configuration snapshot."""

        return {
            "hidden_channels": self.hidden_channels,
            "epochs": self.epochs,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "dropout": self.dropout,
            "coral_weight": self.coral_weight,
        }


@dataclass(frozen=True, slots=True)
class SeedRun:
    """Full-node logits and training metadata for one algorithm and seed."""

    algorithm: str
    seed: int
    source_logits: torch.Tensor
    target_logits: torch.Tensor
    final_train_loss: float


class GCNEncoder(nn.Module):
    """Two-layer GCN with a shared encoder for source classification and alignment."""

    def __init__(
        self,
        input_channels: int,
        hidden_channels: int,
        num_classes: int,
        *,
        dropout: float,
    ) -> None:
        super().__init__()
        if input_channels < 1 or num_classes < 1:
            raise ValueError("input_channels and num_classes must be positive.")
        self.conv1 = GCNConv(input_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, num_classes)
        self.dropout = dropout

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Return penultimate node embeddings (with training-time dropout)."""

        hidden = F.relu(self.conv1(x, edge_index))
        return F.dropout(hidden, p=self.dropout, training=self.training)

    def classify(self, embeddings: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Map penultimate embeddings to class logits with the second GCN layer."""

        return self.conv2(embeddings, edge_index)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Return class logits."""

        return self.classify(self.encode(x, edge_index), edge_index)


def coral_loss(source_embeddings: torch.Tensor, target_embeddings: torch.Tensor) -> torch.Tensor:
    """Deep CORAL second-order alignment: squared covariance difference in feature space.

    The unbiased feature covariance is computed with denominator ``max(n-1, 1)``
    for each domain. Only unlabeled target embeddings are needed.
    """

    if source_embeddings.ndim != 2 or target_embeddings.ndim != 2:
        raise ValueError("source and target embeddings must both be 2-D.")
    if source_embeddings.shape[1] != target_embeddings.shape[1]:
        raise ValueError("source and target embedding dimensions must match.")

    def covariance(embeddings: torch.Tensor) -> torch.Tensor:
        centered = embeddings - embeddings.mean(dim=0, keepdim=True)
        denominator = max(int(embeddings.shape[0]) - 1, 1)
        return centered.transpose(0, 1) @ centered / denominator

    return F.mse_loss(covariance(source_embeddings), covariance(target_embeddings))


def _validate_source(source: Data) -> torch.Tensor:
    if not isinstance(source, Data):
        raise ValueError("source must be a torch_geometric.data.Data object.")
    train_mask = getattr(source, "train_mask", None)
    if not isinstance(train_mask, torch.Tensor) or train_mask.dtype != torch.bool:
        raise ValueError("source.train_mask must be a Boolean tensor.")
    if not bool(train_mask.any()):
        raise ValueError("source.train_mask must contain at least one node.")
    if not isinstance(source.x, torch.Tensor) or source.x.ndim != 2:
        raise ValueError("source.x must have shape [num_nodes, num_features].")
    if not isinstance(source.edge_index, torch.Tensor) or source.edge_index.ndim != 2:
        raise ValueError("source.edge_index must have shape [2, num_edges].")
    if not isinstance(source.y, torch.Tensor) or source.y.ndim != 1:
        raise ValueError("source.y must be one-dimensional.")
    if source.x.shape[0] != source.y.shape[0]:
        raise ValueError("source.x and source.y must have the same number of rows.")
    return train_mask.detach().to(device="cpu")


def _normalize_features(
    source_x: torch.Tensor,
    source_train_mask: torch.Tensor,
    target_x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    source_features = source_x.detach().to(device="cpu", dtype=torch.float32)
    target_features = target_x.detach().to(device="cpu", dtype=torch.float32)
    if target_features.ndim != 2 or target_features.shape[1] != source_features.shape[1]:
        raise ValueError("target_x must have the same feature dimension as source.x.")
    reference = source_features[source_train_mask]
    mean = reference.mean(dim=0, keepdim=True)
    std = reference.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-6)
    return (source_features - mean) / std, (target_features - mean) / std


def fit_gcn(
    source: Data,
    target_x: torch.Tensor,
    target_edge_index: torch.Tensor,
    *,
    algorithm: str,
    num_classes: int,
    config: GCNTrainingConfig,
    seed: int = 0,
) -> SeedRun:
    """Fit source-only GCN or CORAL-GCN and return full-node logits for both graphs.

    Only source labels are used for supervision. ``target_x`` and
    ``target_edge_index`` are the only target inputs (no target labels); target
    graphs are used unlabeled for adaptation or final inference. The global CPU
    RNG state is restored before returning, so experiments are seed-isolated.
    """

    if algorithm not in ADAPTATION_ALGORITHMS:
        raise ValueError(f"Unknown adaptation algorithm: {algorithm!r}.")
    if isinstance(num_classes, bool) or not isinstance(num_classes, int) or num_classes < 2:
        raise ValueError("num_classes must be an integer of at least two.")
    if not isinstance(config, GCNTrainingConfig):
        raise ValueError("config must be a GCNTrainingConfig.")
    seed = validate_seed(seed)
    train_mask = _validate_source(source)
    if not isinstance(target_x, torch.Tensor) or not isinstance(target_edge_index, torch.Tensor):
        raise ValueError("target_x and target_edge_index must be tensors.")
    if target_edge_index.ndim != 2 or target_edge_index.shape[0] != 2:
        raise ValueError("target_edge_index must have shape [2, num_edges].")
    target_rows = int(target_x.shape[0]) if target_x.ndim == 2 else 0
    if target_edge_index.numel() and (
        int(target_edge_index.min()) < 0 or int(target_edge_index.max()) >= target_rows
    ):
        raise ValueError("target_edge_index contains a node ID outside the target graph.")
    labels = source.y.detach().to(device="cpu", dtype=torch.long)
    if int(labels.min()) < 0 or int(labels.max()) >= num_classes:
        raise ValueError("source.y contains a class outside [0, num_classes).")
    if not bool(torch.isfinite(source.x).all()) or not bool(torch.isfinite(target_x).all()):
        raise ValueError("source.x and target_x must contain only finite values.")

    source_x_norm, target_x_norm = _normalize_features(source.x, train_mask, target_x)
    source_edge_index = source.edge_index.detach().to(device="cpu", dtype=torch.long)
    target_edge_index = target_edge_index.detach().to(device="cpu", dtype=torch.long)

    python_state = random.getstate()
    rng_state = torch.random.get_rng_state().clone()
    try:
        torch.manual_seed(seed)
        model = GCNEncoder(
            source_x_norm.shape[1],
            config.hidden_channels,
            num_classes,
            dropout=config.dropout,
        )
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        training_labels = labels[train_mask]
        model.train()
        final_loss = 0.0
        for _ in range(config.epochs):
            optimizer.zero_grad()
            source_embeddings = model.encode(source_x_norm, source_edge_index)
            source_logits = model.classify(source_embeddings, source_edge_index)
            loss = F.cross_entropy(source_logits[train_mask], training_labels)
            if algorithm == CORAL_GCN and config.coral_weight > 0.0:
                target_embeddings = model.encode(target_x_norm, target_edge_index)
                loss = loss + config.coral_weight * coral_loss(
                    source_embeddings,
                    target_embeddings,
                )
            loss.backward()
            optimizer.step()
            final_loss = float(loss.detach().item())

        model.eval()
        with torch.no_grad():
            source_logits_out = model(source_x_norm, source_edge_index).detach().cpu()
            target_logits_out = model(target_x_norm, target_edge_index).detach().cpu()
    finally:
        torch.random.set_rng_state(rng_state)
        random.setstate(python_state)

    return SeedRun(
        algorithm=algorithm,
        seed=seed,
        source_logits=source_logits_out.contiguous(),
        target_logits=target_logits_out.contiguous(),
        final_train_loss=final_loss,
    )
