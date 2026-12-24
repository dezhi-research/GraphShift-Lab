"""Run one offline Stage 5 neural temporal link-prediction study."""

from __future__ import annotations

from graphshift.temporal import Stage5Config, build_stage5_record, load_stage5_config


def main() -> None:
    """Load the default Stage 5 config, run the study, and print measured metrics."""

    config: Stage5Config = load_stage5_config("configs/stage5.json")
    record = build_stage5_record(config)
    report = record["report"]
    for evaluation in report["neural_evaluations"]:
        aggregates = evaluation["aggregates"]["target_test"]
        auc = aggregates["roc_auc"]
        ap = aggregates["average_precision"]
        print(
            f"{evaluation['predictor']}: target_test ROC-AUC={auc['mean']:.4f} ± "
            f"{auc['std']:.4f}, AP={ap['mean']:.4f} ± {ap['std']:.4f}"
        )
    gap = report["transfer_gap"]
    print(f"paired target-test ROC-AUC gap: {gap['mean_gap']:+.4f} ± {gap['std_gap']:.4f}")
    print("Descriptive synthetic neural temporal analysis only; not an adaptation claim.")


if __name__ == "__main__":
    main()
