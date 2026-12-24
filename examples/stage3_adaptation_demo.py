"""Run the offline multi-seed GCN / CORAL-GCN adaptation diagnostic."""

from __future__ import annotations

from graphshift.config import load_config
from graphshift.data import DatasetRepository, load_domain_pair
from graphshift.evaluation import load_stage3_config, run_adaptation_study
from graphshift.simulation import load_shift_recipe


def main() -> None:
    """Apply the default recipe, run all configured seeds, and print the diagnosis."""

    config = load_config("configs/stage1.json")
    stage3_config = load_stage3_config("configs/stage3.json")
    recipe = load_shift_recipe("configs/stage2_shift.json")
    repository = DatasetRepository(raw_dir=config.raw_dir, cache_dir=config.cache_dir)
    pair = load_domain_pair(
        config.source,
        config.target,
        seed=config.seed,
        repository=repository,
    )
    report = run_adaptation_study(
        pair.source,
        pair.target,
        stage3_config,
        shift_recipe=recipe,
    )
    print("condition:", report.condition)
    for algorithm, per_split in report.aggregates.items():
        target = per_split["target_test"]
        print(
            f"{algorithm}: macro_f1={target['macro_f1']['mean']:.4f} ± "
            f"{target['macro_f1']['std']:.4f}, ece={target['ece']['mean']:.4f}"
        )
    diagnosis = report.diagnosis
    print(
        f"diagnosis: {diagnosis.label} (paired mean delta={diagnosis.mean_delta:+.4f}, "
        f"margin={diagnosis.margin:.4f})"
    )
    print(
        "Descriptive controlled-simulation diagnostic only; not a significance test "
        "or evidence of general adaptation success."
    )


if __name__ == "__main__":
    main()
