"""Run one offline Stage 4 cross-domain dynamic link-prediction study."""

from __future__ import annotations

from graphshift.temporal import (
    build_stage4_record,
    load_temporal_study_config,
)


def main() -> None:
    """Load the default temporal config, run the study, and print measured metrics."""

    config = load_temporal_study_config("configs/stage4.json")
    record = build_stage4_record(config)
    report = record["report"]
    print("chronological split:", report["split"])
    for evaluation in report["evaluations"]:
        metrics = evaluation["metrics"].get("target_test")
        if metrics:
            print(
                f"{evaluation['predictor']}: target_test ROC-AUC={metrics['roc_auc']:.4f}, "
                f"AP={metrics['average_precision']:.4f}"
            )
    print("target-test ROC-AUC gap:", f"{report['transfer_gap']['gap']:+.4f}")
    print(
        "Descriptive synthetic temporal analysis only; not a significance test or "
        "general adaptation claim."
    )


if __name__ == "__main__":
    main()
