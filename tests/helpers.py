"""Small PyG ``Data`` factories shared by tests."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import torch
from torch_geometric.data import Data


def make_data(
    num_nodes: int = 4,
    num_features: int = 2,
    *,
    edges: Iterable[tuple[int, int]] = (),
    labels: Sequence[int] | None = None,
    with_masks: bool = False,
) -> Data:
    """Create a CPU PyG ``Data`` object, including a valid option for an empty graph."""

    x = (
        torch.arange(num_nodes * num_features, dtype=torch.float32).reshape(num_nodes, num_features)
        if num_nodes
        else torch.empty((0, num_features), dtype=torch.float32)
    )
    edge_pairs = list(edges)
    edge_index = (
        torch.tensor(edge_pairs, dtype=torch.long).t().contiguous()
        if edge_pairs
        else torch.empty((2, 0), dtype=torch.long)
    )
    if labels is None:
        y = (
            torch.arange(num_nodes, dtype=torch.long) % 2
            if num_nodes
            else torch.empty(0, dtype=torch.long)
        )
    else:
        y = torch.tensor(labels, dtype=torch.long)
    data = Data(x=x, edge_index=edge_index, y=y)
    if with_masks:
        if num_nodes < 3:
            raise ValueError("with_masks requires at least three nodes.")
        train_mask = torch.zeros(num_nodes, dtype=torch.bool)
        val_mask = torch.zeros(num_nodes, dtype=torch.bool)
        test_mask = torch.zeros(num_nodes, dtype=torch.bool)
        train_mask[:-2] = True
        val_mask[-2] = True
        test_mask[-1] = True
        data.train_mask = train_mask
        data.val_mask = val_mask
        data.test_mask = test_mask
    return data
