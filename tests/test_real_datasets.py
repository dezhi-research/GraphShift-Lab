"""Optional live Planetoid integration tests; excluded unless explicitly requested."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from graphshift.analysis import summarize_bundle
from graphshift.data import DatasetRepository
from graphshift.data.catalog import get_spec

pytestmark = [
    pytest.mark.network,
    pytest.mark.skipif(
        os.environ.get("GRAPHSHIFT_RUN_NETWORK_TESTS") != "1",
        reason="set GRAPHSHIFT_RUN_NETWORK_TESTS=1 to download real Planetoid datasets",
    ),
]
_STAGED_RAW_DIR = os.environ.get("GRAPHSHIFT_RAW_DIR")


@pytest.mark.parametrize(
    ("key", "display_name"),
    [("cora", "Cora"), ("citeseer", "CiteSeer"), ("pubmed", "PubMed")],
)
def test_planetoid_dataset_loads_from_pyg_and_matches_its_catalog_contract(
    key: str, display_name: str, tmp_path: Path
) -> None:
    raw_dir = Path(_STAGED_RAW_DIR) if _STAGED_RAW_DIR else tmp_path / "raw"
    repository = DatasetRepository(raw_dir=raw_dir, cache_dir=tmp_path / "cache")
    bundle = repository.load(key, seed=0)
    statistics = summarize_bundle(bundle)
    spec = get_spec(key)

    assert spec.display_name == display_name
    assert bundle.data.x.shape[1] == statistics.num_features == spec.num_features
    assert statistics.num_classes == spec.num_classes
    assert statistics.num_nodes > 0
    assert statistics.num_edges > 0
    assert 0.0 < statistics.density < 1.0
    assert statistics.average_degree == pytest.approx(
        2 * statistics.num_edges / statistics.num_nodes
    )
    assert not bundle.data.has_self_loops()
    assert bundle.data.is_undirected()
    assert int(bundle.data.train_mask.sum()) > 0
    assert int(bundle.data.val_mask.sum()) > 0
    assert int(bundle.data.test_mask.sum()) > 0
    assert repository.cache_path(key, 0).exists()
    assert "Planetoid" in bundle.provenance.source
