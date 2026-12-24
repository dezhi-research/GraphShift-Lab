"""Run a traceable multi-seed Stage 3 GCN / CORAL-GCN adaptation study."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from graphshift.audit import write_audit
from graphshift.config import ConfigError, load_config
from graphshift.data import DatasetLoadError, GraphValidationError
from graphshift.evaluation import (
    AdaptationConfigError,
    EvaluationProtocolError,
    build_stage3_record,
    load_stage3_config,
    parse_seed_list,
)
from graphshift.simulation import ShiftConfigError, load_shift_recipe


def parse_args() -> argparse.Namespace:
    """Parse Stage 3 input configs, optional seeds/condition, and output path."""

    parser = argparse.ArgumentParser(
        description="Run the Stage 3 multi-seed GCN/CORAL-GCN adaptation diagnostic."
    )
    parser.add_argument("--config", default="configs/stage1.json", help="Workspace JSON config.")
    parser.add_argument(
        "--stage3-config",
        default="configs/stage3.json",
        help="Stage 3 training and diagnosis JSON config.",
    )
    parser.add_argument(
        "--shift-config",
        default="configs/stage2_shift.json",
        help="Controlled target-shift recipe; ignored with --unshifted.",
    )
    parser.add_argument(
        "--unshifted",
        action="store_true",
        help="Evaluate the unshifted target instead of applying --shift-config.",
    )
    parser.add_argument("--seeds", help="Comma-separated seed override, e.g. 7,17,27.")
    parser.add_argument(
        "--output",
        default="experiments/results/stage3-adaptation.json",
        help="Destination JSON file.",
    )
    return parser.parse_args()


def _print_summary(record: dict[str, object]) -> None:
    report = record["report"]
    print(f"condition: {record['condition']}")
    summary = record["shift_summary"]
    if summary:
        print(
            f"controlled shift: {summary['base_edges']} -> {summary['shifted_edges']} edges, "
            f"{summary['dropped_edges']} dropped, {summary['added_edges']} added, "
            f"{summary['changed_labels']} labels flipped"
        )
    for algorithm, per_split in report["aggregates"].items():
        target = per_split["target_test"]
        print(
            f"{algorithm}: target_test macro_f1="
            f"{target['macro_f1']['mean']:.4f} ± {target['macro_f1']['std']:.4f}, "
            f"ece={target['ece']['mean']:.4f} ± {target['ece']['std']:.4f}"
        )
    diagnosis = report["diagnosis"]
    print(
        f"transfer diagnosis ({diagnosis['metric']} on {diagnosis['split']}): "
        f"{diagnosis['label']} (mean paired delta={diagnosis['mean_delta']:+.4f}, "
        f"margin={diagnosis['margin']:.4f})"
    )
    print(
        "Scope note: these are descriptive multi-seed scores for the selected controlled "
        "condition, not a significance test or evidence of general adaptation success."
    )


def main() -> None:
    """Load configs, fit all seeds, write JSON, and print a concise summary."""

    args = parse_args()
    try:
        config = load_config(args.config)
        stage3_config = load_stage3_config(args.stage3_config)
        if args.seeds:
            stage3_config = replace(stage3_config, seeds=parse_seed_list(args.seeds))
        recipe = None if args.unshifted else load_shift_recipe(args.shift_config)
        record = build_stage3_record(config, stage3_config, shift_recipe=recipe)
        destination = write_audit(record, Path(args.output))
    except (
        ConfigError,
        AdaptationConfigError,
        ShiftConfigError,
        EvaluationProtocolError,
        DatasetLoadError,
        GraphValidationError,
        ValueError,
    ) as exc:
        raise SystemExit(f"Stage 3 adaptation study failed: {exc}") from exc

    print(f"Stage 3 adaptation diagnostic saved to {destination}")
    _print_summary(record)


if __name__ == "__main__":
    main()
