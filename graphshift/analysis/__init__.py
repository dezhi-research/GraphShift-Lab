"""Decoupled, testable graph statistics used by the dashboard and audit CLI."""

from graphshift.analysis.statistics import (
    GraphStatistics,
    class_distribution,
    comparison_table,
    compute_statistics,
    degree_distribution,
    summarize_bundle,
)

__all__ = [
    "GraphStatistics",
    "class_distribution",
    "comparison_table",
    "compute_statistics",
    "degree_distribution",
    "summarize_bundle",
]
