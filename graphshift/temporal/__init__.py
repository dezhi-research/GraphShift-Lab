"""Stage 4 temporal graph contracts, synthetic domains, causal link prediction, and records."""

from graphshift.temporal.examples import (
    PAIR_FEATURE_NAMES,
    TemporalExamples,
    build_temporal_examples,
    extract_pair_features,
)
from graphshift.temporal.graphs import (
    TemporalGraph,
    TemporalGraphSpec,
    temporal_domain_compatibility,
    validate_temporal_graph,
)
from graphshift.temporal.models import (
    TemporalPairLogisticModel,
    feature_similarity_probability,
)
from graphshift.temporal.splits import TemporalSplit, chronological_split
from graphshift.temporal.study import (
    LinkPredictionMetrics,
    TemporalConfigError,
    TemporalEvaluation,
    TemporalStudyConfig,
    TemporalStudyProtocol,
    TemporalStudyReport,
    TransferGap,
    build_stage4_record,
    evaluate_link_predictions,
    generate_stage4_pair,
    load_temporal_study_config,
    run_temporal_study,
)
from graphshift.temporal.synthetic import (
    TEMPORAL_PRESETS,
    TEMPORAL_SPECS,
    SyntheticTemporalConfig,
    generate_synthetic_temporal_graph,
    generate_temporal_dataset,
    get_temporal_spec,
    list_temporal_specs,
)

__all__ = [
    "PAIR_FEATURE_NAMES",
    "TEMPORAL_PRESETS",
    "TEMPORAL_SPECS",
    "LinkPredictionMetrics",
    "SyntheticTemporalConfig",
    "TemporalConfigError",
    "TemporalEvaluation",
    "TemporalExamples",
    "TemporalGraph",
    "TemporalGraphSpec",
    "TemporalPairLogisticModel",
    "TemporalSplit",
    "TemporalStudyConfig",
    "TemporalStudyProtocol",
    "TemporalStudyReport",
    "TransferGap",
    "build_stage4_record",
    "build_temporal_examples",
    "chronological_split",
    "evaluate_link_predictions",
    "extract_pair_features",
    "feature_similarity_probability",
    "generate_stage4_pair",
    "generate_synthetic_temporal_graph",
    "generate_temporal_dataset",
    "get_temporal_spec",
    "list_temporal_specs",
    "load_temporal_study_config",
    "run_temporal_study",
    "temporal_domain_compatibility",
    "validate_temporal_graph",
]
