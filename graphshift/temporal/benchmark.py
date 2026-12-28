"""Stage 9 shared-sample temporal benchmark and its reproducible record."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from importlib.metadata import version
from statistics import mean, stdev
from typing import Any

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from graphshift.audit import runtime_versions
from graphshift.seeding import isolated_training_seed, validate_seed
from graphshift.temporal.edgebank import predict_edgebank, validate_history_window
from graphshift.temporal.examples import (
    PAIR_FEATURE_NAMES,
    NegativeStrategy,
    PairGroup,
    TemporalExamples,
    TemporalSample,
    sample_temporal_examples,
)
from graphshift.temporal.graphs import TemporalGraph, temporal_domain_compatibility
from graphshift.temporal.neural import TemporalGCNConfig, fit_temporal_gcn, predict_temporal_gcn
from graphshift.temporal.splits import chronological_split
from graphshift.temporal.study import evaluate_link_predictions, generate_stage4_pair
from graphshift.temporal.synthetic import TEMPORAL_PRESETS

PROTOCOL_VERSION = "temporal_shared_sample_benchmark_v1"
LOGISTIC = "temporal_logistic"
EDGEBANK = "edgebank"
MLP = "pair_feature_mlp"
GCN = "temporal_gcn_only"
FUSION = "temporal_gcn_pair_features"
SOURCE = "source_transfer"
TARGET = "target_supervised"
HISTORY = "history_only"
METRICS = ("roc_auc", "average_precision", "f1")
THRESHOLD = 0.5
LOGISTIC_C = 1.0
LOGISTIC_MAX_ITER = 2_000

Predictor = Callable[[TemporalExamples], np.ndarray]


@dataclass(frozen=True, slots=True)
class BenchmarkConfig:
    """Independent seeds and a fixed training/evaluation budget."""

    data_seed: int = 42
    sampling_seed: int = 7
    model_seeds: tuple[int, ...] = (7, 17, 27)
    strategies: tuple[NegativeStrategy, ...] = tuple(NegativeStrategy)
    training_strategy: NegativeStrategy = NegativeStrategy.RANDOM
    train_end: int = 14
    val_end: int = 19
    warmup: int = 1
    negatives_per_positive: int = 1
    test_window: int = 2
    edgebank_window: int | None = None
    neural: TemporalGCNConfig = TemporalGCNConfig(epochs=40)

    def __post_init__(self) -> None:
        validate_seed(self.data_seed)
        validate_seed(self.sampling_seed)
        seeds = tuple(validate_seed(seed) for seed in self.model_seeds)
        if not seeds or len(set(seeds)) != len(seeds):
            raise ValueError("model_seeds must be non-empty and unique.")
        strategies = tuple(NegativeStrategy(value) for value in self.strategies)
        if not strategies or len(set(strategies)) != len(strategies):
            raise ValueError("strategies must be non-empty and unique.")
        object.__setattr__(self, "model_seeds", seeds)
        object.__setattr__(self, "strategies", strategies)
        object.__setattr__(self, "training_strategy", NegativeStrategy(self.training_strategy))
        for name in ("test_window", "negatives_per_positive"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer.")
        validate_history_window(self.edgebank_window)
        # The actual graph horizon is checked by the runner.
        chronological_split(
            self.val_end + 1, train_end=self.train_end, val_end=self.val_end, warmup=self.warmup
        )
        if self.neural.pair_feature_dim != len(PAIR_FEATURE_NAMES):
            raise ValueError("neural.pair_feature_dim must match the causal pair features.")


def _fit_pair_mlp(train: TemporalExamples, config: TemporalGCNConfig, model_seed: int) -> Predictor:
    scaler = StandardScaler().fit(train.features)
    features = torch.from_numpy(scaler.transform(train.features))
    labels = train.labels.float()
    with isolated_training_seed(model_seed):
        model = torch.nn.Sequential(
            torch.nn.Linear(features.shape[1], config.hidden_channels),
            torch.nn.ReLU(),
            torch.nn.Dropout(config.dropout),
            torch.nn.Linear(config.hidden_channels, 1),
        )
        optimizer = torch.optim.Adam(
            model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
        )
        for _ in range(config.epochs):
            optimizer.zero_grad()
            logits = model(features).squeeze(-1)
            torch.nn.functional.binary_cross_entropy_with_logits(logits, labels).backward()
            optimizer.step()
    model.eval()

    @torch.no_grad()
    def predict(examples: TemporalExamples) -> np.ndarray:
        features = torch.from_numpy(scaler.transform(examples.features))
        return model(features).squeeze(-1).double().sigmoid().numpy()

    return predict


def _fit_logistic(train: TemporalExamples) -> Predictor:
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=LOGISTIC_C, solver="lbfgs", max_iter=LOGISTIC_MAX_ITER),
    ).fit(train.features, train.labels.numpy())

    def predict(examples: TemporalExamples) -> np.ndarray:
        return model.predict_proba(examples.features)[:, 1]

    return predict


def _fit_gcn(
    graph: TemporalGraph,
    train: TemporalExamples,
    target: TemporalGraph,
    neural: TemporalGCNConfig,
    seed: int,
) -> Predictor:
    fitted = fit_temporal_gcn(graph, train, neural, seed=seed)

    def predict(examples: TemporalExamples) -> np.ndarray:
        return predict_temporal_gcn(fitted, target, examples)

    return predict


def evaluate_benchmark_slice(labels: np.ndarray, scores: np.ndarray | None) -> dict[str, Any]:
    """Return explicit unavailability for empty, single-class, or unfit slices."""

    positives = int(np.count_nonzero(labels == 1))
    negatives = int(np.count_nonzero(labels == 0))
    metrics: dict[str, float | None] = dict.fromkeys(METRICS)
    reason = None
    if not labels.size:
        reason = "empty"
    elif not positives or not negatives:
        reason = "single_class"
    elif scores is None:
        reason = "training_requires_both_classes"
    else:
        result = evaluate_link_predictions(labels, scores, split="target_test", threshold=THRESHOLD)
        metrics = {metric: getattr(result, metric) for metric in METRICS}
    return {"positives": positives, "negatives": negatives, "reason": reason, **metrics}


def _sample_id(sample: TemporalSample) -> str:
    examples = sample.examples
    rows = torch.column_stack((examples.row_timesteps, examples.pairs, examples.labels))
    # Canonical little-endian int64 rows make the ordered identity platform independent.
    return hashlib.sha256(rows.numpy().astype("<i8", copy=False).tobytes()).hexdigest()


def _sample_audit(sample: TemporalSample) -> dict[str, Any]:
    return {
        "sample_id": _sample_id(sample),
        "strategy": sample.strategy,
        "group": sample.group,
        "seed": sample.seed,
        "shortage_policy": sample.shortage_policy,
        "steps": [asdict(step) | {"shortfall": step.shortfall} for step in sample.steps],
    }


def _evaluate(
    predictor: Predictor | None,
    test: dict[str, TemporalSample],
    windows: dict[str, tuple[int, ...]],
) -> dict[str, Any]:
    slices = {}
    for group, sample in test.items():
        examples = sample.examples
        labels = examples.labels.numpy()
        scores = predictor(examples) if predictor is not None and labels.size else None
        slices[group] = evaluate_benchmark_slice(labels, scores)
        if group == PairGroup.ALL:
            for name, steps in windows.items():
                mask = np.isin(examples.row_timesteps.numpy(), steps)
                slices[name] = evaluate_benchmark_slice(
                    labels[mask], None if scores is None else scores[mask]
                )
    return slices


def _aggregate(values: list[float]) -> dict[str, float | int | None]:
    return {
        "mean": mean(values) if values else None,
        "std": stdev(values) if len(values) > 1 else None,
        "count": len(values),
    }


def _summarize(runs: list[dict[str, Any]]) -> tuple[list[dict], list[dict]]:
    by_model: dict[tuple[str, str], dict[int, dict]] = {}
    for row in runs:
        key = (row["regime"], row["model"])
        by_model.setdefault(key, {})[row["model_seed"]] = row["slices"]
    aggregates = []
    differences = []
    for (regime, model), seeds in by_model.items():
        references = []
        if model != LOGISTIC:
            references.append((SOURCE if regime == HISTORY else regime, LOGISTIC))
        if model == FUSION:
            references.extend(((regime, GCN), (regime, MLP)))
        for name in next(iter(seeds.values())):
            for metric in METRICS:
                axes = {"regime": regime, "model": model, "slice": name, "metric": metric}
                values = [slices[name][metric] for slices in seeds.values()]
                aggregates.append(axes | _aggregate([v for v in values if v is not None]))
                for reference in references:
                    reference_seeds = by_model[reference]
                    paired = []
                    for seed, slices in seeds.items():
                        left = slices[name][metric]
                        right = reference_seeds[seed][name][metric]
                        if left is not None and right is not None:
                            paired.append({"model_seed": seed, "delta": left - right})
                    differences.append(
                        axes
                        | {"reference_regime": reference[0], "reference_model": reference[1]}
                        | _aggregate([item["delta"] for item in paired])
                        | {"pairs": paired}
                    )
    return aggregates, differences


def run_temporal_benchmark(
    source: TemporalGraph, target: TemporalGraph, config: BenchmarkConfig
) -> dict[str, Any]:
    """Fit on the declared domain's train split and evaluate a common target test."""

    compatibility = temporal_domain_compatibility(source.spec, target.spec)
    if not compatibility.compatible or source.spec.num_timesteps != target.spec.num_timesteps:
        raise ValueError("Benchmark domains must have compatible schemas and the same horizon.")
    split = chronological_split(
        target.spec.num_timesteps,
        train_end=config.train_end,
        val_end=config.val_end,
        warmup=config.warmup,
    )
    windows = {
        f"[{steps[0]}, {steps[-1] + 1})": steps
        for offset in range(0, len(split.test_steps), config.test_window)
        if (steps := split.test_steps[offset : offset + config.test_window])
    }
    sampling = {
        "seed": config.sampling_seed,
        "negatives_per_positive": config.negatives_per_positive,
    }
    train = {
        regime: sample_temporal_examples(
            graph, split.train_steps, strategy=config.training_strategy, **sampling
        )
        for regime, graph in ((SOURCE, source), (TARGET, target))
    }
    fitted = {}
    for regime, graph in ((SOURCE, source), (TARGET, target)):
        examples = train[regime].examples
        can_fit = bool(examples.num_positives and examples.num_negatives)
        logistic = _fit_logistic(examples) if can_fit else None
        gcn_only = replace(config.neural, pair_feature_dim=0)
        for seed in config.model_seeds:
            fitted[regime, seed] = {
                LOGISTIC: logistic,
                MLP: _fit_pair_mlp(examples, config.neural, seed) if can_fit else None,
                GCN: _fit_gcn(graph, examples, target, gcn_only, seed) if can_fit else None,
                FUSION: _fit_gcn(graph, examples, target, config.neural, seed) if can_fit else None,
            }

    train_audit = {key: _sample_audit(value) for key, value in train.items()}
    reports = {}
    for strategy in config.strategies:
        test = {
            group.value: sample_temporal_examples(
                target, split.test_steps, strategy=strategy, group=group, **sampling
            )
            for group in PairGroup
        }
        ids = {group: _sample_id(sample) for group, sample in test.items()}
        bank_slices = _evaluate(
            lambda examples: predict_edgebank(target, examples, window=config.edgebank_window),
            test,
            windows,
        )
        runs = [
            {
                "regime": regime,
                "model": model,
                "model_seed": seed,
                "fit_status": "fitted" if predict is not None else "training_requires_both_classes",
                "train_sample_id": train_audit[regime]["sample_id"],
                "test_sample_ids": ids,
                "slices": _evaluate(predict, test, windows),
            }
            for (regime, seed), predictors in fitted.items()
            for model, predict in predictors.items()
        ]
        runs.extend(
            {
                "regime": HISTORY,
                "model": EDGEBANK,
                "model_seed": seed,
                "fit_status": "no_fit",
                "train_sample_id": None,
                "test_sample_ids": ids,
                "slices": bank_slices,
            }
            for seed in config.model_seeds
        )
        aggregates, paired_differences = _summarize(runs)
        reports[strategy.value] = {
            "test_sampling": {key: _sample_audit(value) for key, value in test.items()},
            "runs": runs,
            "aggregates": aggregates,
            "paired_differences": paired_differences,
        }
    return {
        "split": split.to_dict(),
        "windows": windows,
        "train_sampling": train_audit,
        "strategies": reports,
    }


def build_stage9_record(config: BenchmarkConfig = BenchmarkConfig()) -> dict[str, Any]:
    """Run the synthetic benchmark and capture the protocol and runtime."""

    source, source_seed, target, target_seed = generate_stage4_pair(config.data_seed)
    return {
        "schema_version": 9,
        "protocol": {
            "version": PROTOCOL_VERSION,
            "source_transfer": "Fit and scale on source train rows only.",
            "target_supervised": "Independent target train supervision for reference.",
            "selection": "Fixed settings. Validation is reserved and unused.",
            "refit": "None. The same fitted models score every test strategy.",
            "pair_features": {"names": PAIR_FEATURE_NAMES, "recency_decay": 3.0},
            "sampling_shortage": "Take available candidates, retain positives, and record shortfall.",
            "history": "Online evaluation. At t, only interactions with timestamp < t are visible.",
            "edgebank": "Target history membership without fitting.",
            "logistic": {"C": LOGISTIC_C, "max_iter": LOGISTIC_MAX_ITER, "solver": "lbfgs"},
            "neural": "CPU Adam, BCE with logits, one full-data update per epoch.",
            "threshold": THRESHOLD,
            "seed_aggregation": "Sample SD over initialization seeds on a fixed data pair and sample.",
        },
        "config": asdict(config),
        "domains": {
            role: {
                "spec": asdict(graph.spec),
                "generator_preset": asdict(TEMPORAL_PRESETS[graph.spec.key]),
                "seed": seed,
                "nodes": graph.spec.num_nodes,
                "events": graph.timestamps.numel(),
                "timesteps": graph.spec.num_timesteps,
            }
            for role, graph, seed in (
                ("source", source, source_seed),
                ("target", target, target_seed),
            )
        },
        "runtime": runtime_versions()
        | {
            "scikit_learn": version("scikit-learn"),
            "torch_threads": torch.get_num_threads(),
        },
        "report": run_temporal_benchmark(source, target, config),
    }


def stage9_json(record: dict[str, Any]) -> str:
    """Strict JSON with explicit nulls for unavailable metrics."""

    return json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n"
