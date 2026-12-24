"""Graph data generation, validation, compatibility checking, and caching."""

from graphshift.data.catalog import DATASET_SPECS, DatasetSpec, get_spec, list_specs
from graphshift.data.repository import (
    DatasetBundle,
    DatasetLoadError,
    DatasetRepository,
    DomainPair,
    Provenance,
    load_dataset,
    load_domain_pair,
)
from graphshift.data.synthetic import (
    SYNTHETIC_PRESETS,
    SyntheticGraphConfig,
    generate_synthetic_graph,
)
from graphshift.data.validation import (
    CompatibilityCheck,
    CompatibilityReport,
    GraphValidationError,
    check_domain_compatibility,
    validate_graph_data,
)

__all__ = [
    "DATASET_SPECS",
    "SYNTHETIC_PRESETS",
    "CompatibilityCheck",
    "CompatibilityReport",
    "DatasetBundle",
    "DatasetLoadError",
    "DatasetRepository",
    "DatasetSpec",
    "DomainPair",
    "GraphValidationError",
    "Provenance",
    "SyntheticGraphConfig",
    "check_domain_compatibility",
    "generate_synthetic_graph",
    "get_spec",
    "list_specs",
    "load_dataset",
    "load_domain_pair",
    "validate_graph_data",
]
