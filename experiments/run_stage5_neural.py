"""Run the Stage 5 neural snapshot temporal link-prediction study."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from graphshift.audit import write_audit
from graphshift.temporal import (
    Stage5ConfigError,
    build_stage5_record,
    load_stage5_config,
)


def parse_args() -> argparse.Namespace:
    """Parse Stage 5 config, optional seed override, and output path."""

    parser = argparse.ArgumentParser(
        description="Run the Stage 5 neural temporal link-prediction study."
    )
    parser.add_argument("--config", default="configs/stage5.json", help="Stage 5 JSON config.")
    parser.add_argument("--seed", type=int, help="Override the Stage 5 generator seed.")
    parser.add_argument(
        "--output",
        default="experiments/results/stage5-neural.json",
        help="Destination JSON file.",
    )
    return parser.parse_args()


def _print_summary(record: dict[str, object]) -> None:
    report = record["report"]
    print(
        f"chronological split: train={report['split']['train_steps']} "
        f"val={report['split']['val_steps']} test={report['split']['test_steps']}"
    )
    for evaluation in report["neural_evaluations"]:
        for split, aggregates in evaluation["aggregates"].items():
            if split == "target_test":
                auc = aggregates["roc_auc"]
                ap = aggregates["average_precision"]
                print(
                    f"{evaluation['predictor']}: target_test ROC-AUC="
                    f"{auc['mean']:.4f} ± {auc['std']:.4f}, AP="
                    f"{ap['mean']:.4f} ± {ap['std']:.4f}"
                )
    gap = report["transfer_gap"]
    print(
        f"paired neural target-test ROC-AUC gap (reference - source transfer): "
        f"{gap['mean_gap']:+.4f} ± {gap['std_gap']:.4f}"
    )
    print(
        "Scope note: synthetic causal snapshot simulation; target-supervised reference "
        "is not an adaptation method and the gap is not a significance test."
    )


def main() -> None:
    """Run Stage 5, write a JSON record, and print measured summaries."""

    args = parse_args()
    try:
        config = load_stage5_config(args.config)
        if args.seed is not None:
            config = replace(config, seed=args.seed)
        record = build_stage5_record(config)
        destination = write_audit(record, Path(args.output))
    except (Stage5ConfigError, ValueError) as exc:
        raise SystemExit(f"Stage 5 neural study failed: {exc}") from exc
    print(f"Stage 5 neural temporal study saved to {destination}")
    _print_summary(record)


if __name__ == "__main__":
    main()
