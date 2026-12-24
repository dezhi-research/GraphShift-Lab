"""Static catalog of Stage 1 synthetic and Planetoid benchmark datasets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from graphshift.data.synthetic import SYNTHETIC_PRESETS, SyntheticGraphConfig

Provider = Literal["synthetic", "planetoid"]


@dataclass(frozen=True, slots=True)
class DatasetSpec:
    """Schema and provenance contract for one selectable graph dataset."""

    key: str
    display_name: str
    provider: Provider
    description: str
    num_features: int
    num_classes: int
    feature_schema: str
    label_schema: str
    label_names: tuple[str, ...]
    task: str = "node_classification"
    directed: bool = False
    include_self_loops: bool = False
    planetoid_name: str | None = None
    synthetic_config: SyntheticGraphConfig | None = None

    def __post_init__(self) -> None:
        if len(self.label_names) != self.num_classes:
            raise ValueError(f"{self.key}: label_names must contain num_classes entries.")
        if self.provider == "synthetic" and self.synthetic_config is None:
            raise ValueError(f"{self.key}: synthetic datasets require synthetic_config.")
        if self.provider == "planetoid":
            if self.planetoid_name is None:
                raise ValueError(f"{self.key}: Planetoid datasets require planetoid_name.")
            if self.synthetic_config is not None:
                raise ValueError(f"{self.key}: Planetoid datasets cannot set synthetic_config.")

    @property
    def requires_download(self) -> bool:
        """Whether this dataset is downloaded by PyTorch Geometric on first use."""

        return self.provider == "planetoid"


_CORA_LABELS = (
    "Case Based",
    "Genetic Algorithms",
    "Neural Networks",
    "Probabilistic Methods",
    "Reinforcement Learning",
    "Rule Learning",
    "Theory",
)
_CITESEER_LABELS = (
    "Agents",
    "Artificial Intelligence",
    "Database Systems",
    "Information Retrieval",
    "Machine Learning",
    "Human Computer Interaction",
)
_PUBMED_LABELS = (
    "Diabetes Mellitus Experimental",
    "Diabetes Mellitus Type 1",
    "Diabetes Mellitus Type 2",
)


def _specs() -> dict[str, DatasetSpec]:
    source_config = SYNTHETIC_PRESETS["synthetic-source"]
    target_config = SYNTHETIC_PRESETS["synthetic-target"]
    specs = (
        DatasetSpec(
            key="synthetic-source",
            display_name="Synthetic Source",
            provider="synthetic",
            description=(
                "Source-style synthetic benchmark with stronger homophily and lower feature noise."
            ),
            num_features=source_config.num_features,
            num_classes=source_config.num_classes,
            feature_schema="synthetic-gaussian-16-v2",
            label_schema="synthetic-community-3-v1",
            label_names=("Community A", "Community B", "Community C"),
            directed=source_config.directed,
            synthetic_config=source_config,
        ),
        DatasetSpec(
            key="synthetic-target",
            display_name="Synthetic Target",
            provider="synthetic",
            description=(
                "Target-style synthetic benchmark with weaker homophily, noisier features, "
                "and a mean feature offset."
            ),
            num_features=target_config.num_features,
            num_classes=target_config.num_classes,
            feature_schema="synthetic-gaussian-16-v2",
            label_schema="synthetic-community-3-v1",
            label_names=("Community A", "Community B", "Community C"),
            directed=target_config.directed,
            synthetic_config=target_config,
        ),
        DatasetSpec(
            key="cora",
            display_name="Cora",
            provider="planetoid",
            description="PyG Planetoid citation network with bag-of-words node features.",
            num_features=1_433,
            num_classes=7,
            feature_schema="cora-bag-of-words-1433-v1",
            label_schema="planetoid-cora-7-v1",
            label_names=_CORA_LABELS,
            planetoid_name="Cora",
        ),
        DatasetSpec(
            key="citeseer",
            display_name="CiteSeer",
            provider="planetoid",
            description="PyG Planetoid citation network with bag-of-words node features.",
            num_features=3_703,
            num_classes=6,
            feature_schema="citeseer-bag-of-words-3703-v1",
            label_schema="planetoid-citeseer-6-v1",
            label_names=_CITESEER_LABELS,
            planetoid_name="CiteSeer",
        ),
        DatasetSpec(
            key="pubmed",
            display_name="PubMed",
            provider="planetoid",
            description="PyG Planetoid diabetes-publication network with TF-IDF node features.",
            num_features=500,
            num_classes=3,
            feature_schema="pubmed-tfidf-500-v1",
            label_schema="planetoid-pubmed-3-v1",
            label_names=_PUBMED_LABELS,
            planetoid_name="PubMed",
        ),
    )
    return {spec.key: spec for spec in specs}


DATASET_SPECS: dict[str, DatasetSpec] = _specs()


def get_spec(key: str) -> DatasetSpec:
    """Look up a dataset contract, raising a helpful error for an unknown key."""

    try:
        return DATASET_SPECS[key]
    except KeyError as exc:
        choices = ", ".join(DATASET_SPECS)
        raise ValueError(f"Unknown dataset '{key}'. Choose one of: {choices}.") from exc


def list_specs() -> tuple[DatasetSpec, ...]:
    """Return dataset contracts in their presentation order."""

    return tuple(DATASET_SPECS.values())
