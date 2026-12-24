"""Offline quickstart: load two graph domains, compare them, and print full statistics."""

from __future__ import annotations

from graphshift.analysis import summarize_bundle
from graphshift.config import load_config
from graphshift.data import DatasetRepository, check_domain_compatibility, load_domain_pair


def main() -> None:
    """Run the core Stage 1 pipeline without Streamlit or network access."""

    config = load_config("configs/stage1.json")
    repository = DatasetRepository(raw_dir=config.raw_dir, cache_dir=config.cache_dir)
    pair = load_domain_pair(
        config.source,
        config.target,
        seed=config.seed,
        repository=repository,
    )

    for role, bundle in (("source", pair.source), ("target", pair.target)):
        statistics = summarize_bundle(bundle)
        print(
            f"{role:>6}: {bundle.spec.display_name} | "
            f"{statistics.num_nodes} nodes, {statistics.num_edges} edges, "
            f"{statistics.num_features} features, {statistics.num_classes} classes, "
            f"mean degree {statistics.average_degree:.2f}, density {statistics.density:.6f}"
        )

    report = check_domain_compatibility(pair.source, pair.target)
    print(f"schema-compatible for direct node classification: {report.compatible}")
    if not report.compatible:
        print("failed checks: " + "; ".join(check.label for check in report.failed_checks))


if __name__ == "__main__":
    main()
