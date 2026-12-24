"""Run one offline controlled-shift intervention and print source-only baseline scores."""

from __future__ import annotations

from graphshift.config import load_config
from graphshift.data import DatasetRepository, load_domain_pair
from graphshift.evaluation import evaluate_baselines
from graphshift.simulation import apply_shift, load_shift_recipe


def main() -> None:
    """Apply the default JSON recipe and compare unshifted vs shifted target scores."""

    config = load_config("configs/stage1.json")
    recipe = load_shift_recipe("configs/stage2_shift.json")
    repository = DatasetRepository(raw_dir=config.raw_dir, cache_dir=config.cache_dir)
    pair = load_domain_pair(
        config.source,
        config.target,
        seed=config.seed,
        repository=repository,
    )
    shifted = apply_shift(pair.target, recipe)
    print("shift:", shifted.summary)
    for condition, target in (
        ("unshifted_target", pair.target),
        ("shifted_target", shifted.bundle),
    ):
        report = evaluate_baselines(pair.source, target, fit_seed=config.seed)
        print(f"[{condition}]")
        for baseline in report.baselines:
            metrics = baseline.metrics["target_test"]
            print(
                f"  {baseline.baseline}: target_test accuracy={metrics.accuracy:.4f} "
                f"macro_f1={metrics.macro_f1:.4f} "
                f"selected={baseline.selection['selected_hyperparameters']}"
            )
    print(
        "Descriptive sanity scores for a controlled simulation only; "
        "this does not establish domain-adaptation effectiveness."
    )


if __name__ == "__main__":
    main()
