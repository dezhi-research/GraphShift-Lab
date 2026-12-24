"""Run a traceable Stage 2 controlled-shift baseline benchmark."""

from __future__ import annotations

import argparse
from pathlib import Path

from graphshift.audit import write_audit
from graphshift.config import ConfigError, load_config
from graphshift.data import DatasetLoadError, GraphValidationError
from graphshift.evaluation.benchmark import build_stage2_record
from graphshift.evaluation.protocol import EvaluationProtocolError
from graphshift.simulation import ShiftConfigError, load_shift_recipe


def parse_args() -> argparse.Namespace:
    """Parse configuration paths, optional seeds, and output destination."""

    parser = argparse.ArgumentParser(
        description="Run the Stage 2 controlled-shift non-neural baseline sanity benchmark."
    )
    parser.add_argument("--config", default="configs/stage1.json", help="Path to a JSON config.")
    parser.add_argument(
        "--shift-config",
        default="configs/stage2_shift.json",
        help="Path to a JSON controlled-shift recipe.",
    )
    parser.add_argument("--fit-seed", type=int, help="Override the baseline fitting seed.")
    parser.add_argument(
        "--skip-unshifted",
        action="store_true",
        help="Do not evaluate the target domain before applying the recipe.",
    )
    parser.add_argument(
        "--output",
        default="experiments/results/stage2-benchmark.json",
        help="Destination JSON file.",
    )
    return parser.parse_args()


def _print_summary(record: dict[str, object]) -> None:
    summary = record["shift_summary"]
    print(
        "controlled shift: "
        f"{summary['base_edges']} -> {summary['shifted_edges']} edges "
        f"(-{summary['dropped_edges']} / +{summary['added_edges']}), "
        f"{summary['changed_labels']} labels changed, "
        f"features transformed: {summary['feature_transformed']}"
    )
    conditions = record["conditions"]
    for condition, evaluation in conditions.items():
        print(f"[{condition}]")
        for baseline in evaluation["baselines"]:
            metrics = baseline["metrics"]["target_test"]
            selected = baseline["selection"]["selected_hyperparameters"]
            print(
                f"  {baseline['baseline']}: target_test "
                f"accuracy={metrics['accuracy']:.4f} "
                f"balanced_accuracy={metrics['balanced_accuracy']:.4f} "
                f"macro_f1={metrics['macro_f1']:.4f} selected={selected}"
            )


def main() -> None:
    """Load config/recipe, run the benchmark, write JSON, and print a short summary."""

    args = parse_args()
    try:
        config = load_config(args.config)
        recipe = load_shift_recipe(args.shift_config)
        record = build_stage2_record(
            config,
            recipe,
            fit_seed=args.fit_seed,
            include_unshifted=not args.skip_unshifted,
        )
        destination = write_audit(record, Path(args.output))
    except (
        ConfigError,
        ShiftConfigError,
        EvaluationProtocolError,
        DatasetLoadError,
        GraphValidationError,
        ValueError,
    ) as exc:
        raise SystemExit(f"Stage 2 benchmark failed: {exc}") from exc

    print(f"Stage 2 controlled-shift benchmark saved to {destination}")
    _print_summary(record)
    print(
        "Scope note: these are descriptive non-neural baseline scores for a "
        "controlled simulation, not evidence of domain-adaptation effectiveness."
    )


if __name__ == "__main__":
    main()
