"""Traceable Stage 2 controlled-shift benchmark records."""

from __future__ import annotations

from dataclasses import asdict
from datetime import UTC, datetime
from typing import Any

from graphshift.analysis.statistics import compute_statistics
from graphshift.audit import runtime_versions
from graphshift.config import LabConfig
from graphshift.data import (
    DatasetBundle,
    DatasetRepository,
    check_domain_compatibility,
    load_domain_pair,
)
from graphshift.evaluation.protocol import evaluate_baselines
from graphshift.seeding import validate_seed
from graphshift.simulation import ShiftedTarget, ShiftRecipe, apply_shift

STAGE2_SCOPE_NOTE = (
    "Controlled-shift sanity benchmark only. Non-neural source-only baselines are "
    "trained and scored; these numbers describe this simulation and are not evidence "
    "of domain-adaptation effectiveness or positive transfer."
)


def _domain_summary(bundle: DatasetBundle) -> dict[str, Any]:
    statistics = compute_statistics(
        bundle.data,
        directed=bundle.spec.directed,
        include_self_loops=bundle.spec.include_self_loops,
        num_classes=bundle.spec.num_classes,
    )
    return {
        "spec": asdict(bundle.spec),
        "provenance": asdict(bundle.provenance),
        "integrity": "passed",
        "statistics": asdict(statistics),
    }


def build_stage2_record(
    config: LabConfig,
    recipe: ShiftRecipe,
    *,
    fit_seed: int | None = None,
    include_unshifted: bool = True,
    shifted_target: ShiftedTarget | None = None,
) -> dict[str, Any]:
    """Load a base pair, apply the recipe, and run source-only baseline evaluation.

    ``shifted_target`` lets an interactive caller reuse an already computed
    intervention while keeping the exact same audit assembly. The unshifted
    condition uses the selected target domain before the recipe is applied.
    """

    validate_seed(recipe.seed)
    if fit_seed is None:
        fit_seed = config.seed
    fit_seed = validate_seed(fit_seed)

    repository = DatasetRepository(raw_dir=config.raw_dir, cache_dir=config.cache_dir)
    pair = load_domain_pair(
        config.source,
        config.target,
        seed=config.seed,
        repository=repository,
    )
    shifted = shifted_target if shifted_target is not None else apply_shift(pair.target, recipe)
    if shifted.recipe != recipe:
        raise ValueError("shifted_target was created with a different ShiftRecipe.")

    compatibility = check_domain_compatibility(pair.source, pair.target)
    conditions: dict[str, Any] = {}
    if include_unshifted:
        conditions["unshifted_target"] = evaluate_baselines(
            pair.source,
            pair.target,
            fit_seed=fit_seed,
        ).to_dict()
    conditions["shifted_target"] = evaluate_baselines(
        pair.source,
        shifted.bundle,
        fit_seed=fit_seed,
    ).to_dict()

    return {
        "schema_version": 2,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "scope": {
            "stage": 2,
            "mode": "controlled_shift_baseline_benchmark",
            "model_training": True,
            "performance_metrics": True,
            "model_family": "non-neural source-only baselines",
            "note": STAGE2_SCOPE_NOTE,
        },
        "config": config.to_dict(),
        "shift_recipe": recipe.to_dict(),
        "shift_summary": asdict(shifted.summary),
        "condition_order": list(conditions),
        "conditions": conditions,
        "runtime": runtime_versions(),
        "source": _domain_summary(pair.source),
        "base_target": _domain_summary(pair.target),
        "compatibility": {
            "compatible": compatibility.compatible,
            "checks": [asdict(check) for check in compatibility.checks],
        },
    }
