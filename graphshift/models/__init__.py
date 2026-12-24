"""Non-neural sanity baselines and graph-aware Stage 3 adaptation models."""

from graphshift.models.adaptation import (
    ADAPTATION_ALGORITHMS,
    CORAL_GCN,
    SOURCE_ONLY_GCN,
    GCNEncoder,
    GCNTrainingConfig,
    SeedRun,
    coral_loss,
    fit_gcn,
)
from graphshift.models.baselines import (
    LogisticRegressionBaseline,
    MajorityBaseline,
    SourceOnlyBaseline,
)

__all__ = [
    "ADAPTATION_ALGORITHMS",
    "CORAL_GCN",
    "SOURCE_ONLY_GCN",
    "GCNEncoder",
    "GCNTrainingConfig",
    "LogisticRegressionBaseline",
    "MajorityBaseline",
    "SeedRun",
    "SourceOnlyBaseline",
    "coral_loss",
    "fit_gcn",
]
