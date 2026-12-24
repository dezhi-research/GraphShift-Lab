"""Run a traceable Stage 1 descriptive audit of a configured domain pair."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from graphshift.audit import build_audit_record, write_audit
from graphshift.config import LabConfig, load_config
from graphshift.seeding import validate_seed


def parse_args() -> argparse.Namespace:
    """Parse optional overrides for the audited dataset pair and output location."""

    parser = argparse.ArgumentParser(
        description="Build a descriptive Stage 1 GraphShift-Lab audit record."
    )
    parser.add_argument("--config", default="configs/stage1.json", help="Path to a JSON config.")
    parser.add_argument("--source", help="Override the configured source dataset key.")
    parser.add_argument("--target", help="Override the configured target dataset key.")
    parser.add_argument("--seed", type=int, help="Override the configured random seed.")
    parser.add_argument(
        "--output",
        default="experiments/results/stage1-audit.json",
        help="Destination JSON file.",
    )
    return parser.parse_args()


def main() -> None:
    """Load the config, run the read-only audit, and write one JSON artifact."""

    args = parse_args()
    base = load_config(args.config)
    overrides: dict[str, object] = {}
    if args.source is not None:
        overrides["source"] = args.source
    if args.target is not None:
        overrides["target"] = args.target
    if args.seed is not None:
        overrides["seed"] = validate_seed(args.seed)
    config: LabConfig = replace(base, **overrides) if overrides else base

    record = build_audit_record(config)
    destination = write_audit(record, Path(args.output))
    source_stats = record["source"]["statistics"]
    target_stats = record["target"]["statistics"]
    compatible = record["compatibility"]["compatible"]

    print(f"Stage 1 descriptive audit saved to {destination}")
    print(
        f"  source: {config.source} ({source_stats['num_nodes']} nodes, {source_stats['num_edges']} edges)"
    )
    print(
        f"  target: {config.target} ({target_stats['num_nodes']} nodes, {target_stats['num_edges']} edges)"
    )
    print(f"  compatible: {compatible}")
    print("  no model training or performance metric was run")


if __name__ == "__main__":
    main()
