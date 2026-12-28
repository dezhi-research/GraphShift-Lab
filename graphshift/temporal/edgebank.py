"""Causal, label-free EdgeBank for canonical undirected interaction streams."""

from __future__ import annotations

import numpy as np

from graphshift.temporal.examples import TemporalExamples
from graphshift.temporal.graphs import TemporalGraph, validate_temporal_graph


def validate_history_window(window: int | None) -> None:
    if window is not None and (type(window) is not int or window < 1):
        raise ValueError("EdgeBank window must be None or a positive integer.")


def predict_edgebank(
    graph: TemporalGraph, examples: TemporalExamples, *, window: int | None = None
) -> np.ndarray:
    """Score 1 for a pair seen in [t - window, t), or in all earlier history."""

    validate_temporal_graph(graph)
    validate_history_window(window)
    history = zip(graph.timestamps.tolist(), graph.edge_index.T.tolist(), strict=True)
    event = next(history, None)
    last_seen: dict[tuple[int, int], int] = {}
    scores = np.zeros(examples.pairs.shape[0], dtype=np.float64)
    for row in examples.row_timesteps.argsort(stable=True).tolist():
        time = int(examples.row_timesteps[row])
        while event is not None and event[0] < time:
            last_seen[tuple(event[1])] = event[0]
            event = next(history, None)
        previous = last_seen.get(tuple(examples.pairs[row].tolist()))
        scores[row] = previous is not None and (window is None or previous >= time - window)
    return scores
