"""Run the Stage 4 cross-domain dynamic link-prediction study."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from graphshift.audit import write_audit
from graphshift.temporal import (
    TemporalConfigError,
    build_stage4_record,
    load_temporal_study_config,
)


def parse_args() -> argparse.Namespace:
    """Parse Stage 4 config path, optional seed override, and output path."""

    parser = argparse.ArgumentParser(
        description="Run the Stage 4 cross-domain temporal link-prediction study."
    )
    parser.add_argument("--config", default="configs/stage4.json", help="Stage 4 JSON config.")
    parser.add_argument("--seed", type=int, help="Override the Stage 4 generator seed.")
    parser.add_argument(
        "--output",
        default="experiments/results/stage4-temporal.json",
        help="Destination JSON file.",
    )
    return parser.parse_args()


def _print_summary(record: dict[str, object]) -> None:
    report = record["report"]
    split = report["split"]
    print(
        f"chronological split: train={split['train_steps']} val={split['val_steps']} "
        f"test={split['test_steps']} (warmup={split['warmup_steps']})"
    )
    print(
        f"temporal graphs: source edges={record['source']['num_edges']}, "
        f"target edges={record['target']['num_edges']}, nodes={record['source']['num_nodes']}"
    )
    for evaluation in report["evaluations"]:
        metrics = evaluation["metrics"].get("target_test")
        if metrics:
            print(
                f"{evaluation['predictor']}: target_test ROC-AUC={metrics['roc_auc']:.4f}, "
                f"AP={metrics['average_precision']:.4f}, accuracy={metrics['accuracy']:.4f}, "
                f"F1={metrics['f1']:.4f}"
            )
    gap = report["transfer_gap"]
    print(f"descriptive target-test ROC-AUC gap (reference - source transfer): {gap['gap']:+.4f}")
    print(
        "Scope note: synthetic shared-node temporal simulation; target-supervised reference "
        "is not an adaptation method and the gap is not a significance test."
    )


def main() -> None:
    """Run the study, write a Stage 4 JSON record, and print measured summaries."""

    args = parse_args()
    try:
        config = load_temporal_study_config(args.config)
        if args.seed is not None:
            config = replace(config, seed=args.seed)
        record = build_stage4_record(config)
        destination = write_audit(record, Path(args.output))
    except (TemporalConfigError, ValueError) as exc:
        raise SystemExit(f"Stage 4 temporal study failed: {exc}") from exc

    print(f"Stage 4 temporal study saved to {destination}")
    _print_summary(record)


if __name__ == "__main__":
    main()
