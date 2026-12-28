"""Run the Stage 9 temporal benchmark and save its full JSON record."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import torch

from graphshift.temporal.benchmark import (
    BenchmarkConfig,
    build_stage9_record,
    stage9_json,
)
from graphshift.temporal.examples import NegativeStrategy


def main() -> None:
    defaults = BenchmarkConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-seed", type=int, default=defaults.data_seed)
    parser.add_argument("--sampling-seed", type=int, default=defaults.sampling_seed)
    parser.add_argument("--model-seeds", type=int, nargs="+", default=defaults.model_seeds)
    parser.add_argument(
        "--strategies", nargs="+", choices=tuple(NegativeStrategy), default=defaults.strategies
    )
    parser.add_argument(
        "--training-strategy", choices=tuple(NegativeStrategy), default=defaults.training_strategy
    )
    parser.add_argument("--epochs", type=int, default=defaults.neural.epochs)
    parser.add_argument("--edgebank-window", type=int)
    parser.add_argument("--test-window", type=int, default=defaults.test_window)
    parser.add_argument("--output", type=Path, default=Path("experiments/results/stage9.json"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    try:
        config = replace(
            defaults,
            data_seed=args.data_seed,
            sampling_seed=args.sampling_seed,
            model_seeds=tuple(args.model_seeds),
            strategies=tuple(args.strategies),
            training_strategy=args.training_strategy,
            neural=replace(defaults.neural, epochs=args.epochs),
            edgebank_window=args.edgebank_window,
            test_window=args.test_window,
        )
        record = build_stage9_record(config)
    except ValueError as error:
        parser.error(str(error))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(stage9_json(record), encoding="utf-8")
    print(f"Saved {record['protocol']['version']} to {args.output}")
    for strategy, report in record["report"]["strategies"].items():
        for row in report["aggregates"]:
            if row["slice"] == "all" and row["metric"] == "roc_auc":
                score = "N/A" if row["mean"] is None else f"{row['mean']:.4f}"
                print(f"{strategy:10s} {row['regime']:17s} {row['model']:26s} ROC-AUC {score}")


if __name__ == "__main__":
    main()
