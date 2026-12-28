"""Stage 9 sampling, causal predictions, and matched comparison contracts."""

from __future__ import annotations

import hashlib
from dataclasses import replace

import numpy as np
import pytest
import torch

from graphshift.temporal import (
    BenchmarkConfig,
    NegativeStrategy,
    PairGroup,
    TemporalExamples,
    TemporalGraph,
    TemporalGraphSpec,
    build_temporal_examples,
    fit_temporal_gcn,
    generate_stage4_pair,
    predict_edgebank,
    predict_temporal_gcn,
    sample_temporal_examples,
)
from graphshift.temporal import benchmark as bench


def _graph(*events: tuple[int, int, int]) -> TemporalGraph:
    spec = TemporalGraphSpec("tiny", "Tiny", "", 4, 2, 5, "tiny-features", "tiny-nodes")
    return TemporalGraph(
        spec,
        torch.tensor([[0.0, 1.0], [1.0, 0.0], [1.0, 1.0], [2.0, 1.0]]),
        torch.tensor([(u, v) for _, u, v in events], dtype=torch.long).reshape(-1, 2).T,
        torch.tensor([time for time, _, _ in events], dtype=torch.long),
    )


@pytest.fixture
def graph() -> TemporalGraph:
    return _graph((0, 0, 1), (0, 0, 2), (1, 0, 1), (1, 1, 2), (2, 2, 3), (3, 1, 3), (4, 0, 3))


def _rows(examples: TemporalExamples, label: int) -> set[tuple[int, int]]:
    return {tuple(pair) for pair in examples.pairs[examples.labels == label].tolist()}


@pytest.mark.parametrize("strategy", list(NegativeStrategy))
def test_sampling_reproducibility_and_candidate_legality(graph, strategy) -> None:
    history = {(0, 1), (0, 2)}
    current = {(0, 1), (1, 2)}
    unseen = {(0, 3), (1, 3), (2, 3)}
    candidates = {
        NegativeStrategy.LEGACY: unseen,
        NegativeStrategy.RANDOM: unseen | (history - current),
        NegativeStrategy.HISTORICAL: history - current,
    }[strategy]
    params = {"strategy": strategy, "seed": 19, "negatives_per_positive": 3}
    sample = sample_temporal_examples(graph, (1,), **params)
    again = sample_temporal_examples(graph, (1,), **params)
    assert torch.equal(sample.examples.pairs, again.examples.pairs)
    assert sample.steps == again.steps
    positives = _rows(sample.examples, 1)
    negatives = _rows(sample.examples, 0)
    assert positives == current
    assert negatives == candidates
    assert not positives & negatives
    assert sample.examples.num_negatives == len(negatives)
    assert sample.steps[0].candidates == len(candidates)
    assert sample.steps[0].sampled == len(candidates)
    assert sample.steps[0].shortfall == 6 - len(candidates)
    assert sample.shortage_policy == "take_available"
    assert sample.seed == 19 and sample.strategy == strategy
    with pytest.raises(ValueError, match="Cannot sample"):
        sample_temporal_examples(graph, (1,), shortage_policy="raise", **params)


def test_v08_legacy_preserves_order_and_results() -> None:
    source, _, _, _ = generate_stage4_pair(42)
    steps = tuple(range(1, 24))
    original_api = build_temporal_examples(source, steps, seed=7)
    sample = sample_temporal_examples(source, steps, strategy=NegativeStrategy.LEGACY, seed=7)
    np.testing.assert_array_equal(original_api.features, sample.examples.features)
    rows = torch.column_stack((original_api.row_timesteps, original_api.pairs, original_api.labels))
    digest = hashlib.sha256(rows.numpy().astype("<i8").tobytes()).hexdigest()
    assert digest == "2254a934bf706ce1fe6adbbcf6a93737f631bc64d6a0fd1a2ae458a070f50e1e"
    other_seed = sample_temporal_examples(source, steps, strategy=NegativeStrategy.LEGACY, seed=8)
    assert not torch.equal(sample.examples.pairs, other_seed.examples.pairs)


@pytest.mark.parametrize(
    ("group", "positive", "negative_candidates"),
    [(PairGroup.NEW, (1, 2), {(0, 3), (1, 3), (2, 3)}), (PairGroup.REPEAT, (0, 1), {(0, 2)})],
)
def test_group_membership_applies_to_both_classes(graph, group, positive, negative_candidates):
    sample = sample_temporal_examples(
        graph, (1,), strategy=NegativeStrategy.RANDOM, group=group, seed=5, negatives_per_positive=4
    )
    assert _rows(sample.examples, 1) == {positive}
    assert _rows(sample.examples, 0) == negative_candidates


def test_empty_candidates_and_metric_availability(graph) -> None:
    first = sample_temporal_examples(graph, (0,), strategy=NegativeStrategy.HISTORICAL, seed=3)
    assert first.steps[0].candidates == 0 and first.steps[0].shortfall == 2
    assert first.examples.num_positives == 2
    repeat = sample_temporal_examples(
        graph, (0,), strategy=NegativeStrategy.RANDOM, group=PairGroup.REPEAT, seed=3
    )
    assert repeat.examples.pairs.shape == (0, 2) and repeat.examples.time_steps == ()
    legacy = sample_temporal_examples(graph, (4,), strategy=NegativeStrategy.LEGACY, seed=3)
    assert legacy.steps[0].candidates == 0 and legacy.steps[0].shortfall == 1
    gap = sample_temporal_examples(_graph((0, 0, 1)), (0, 1), strategy="random", seed=3)
    assert gap.examples.time_steps == (0,)
    assert gap.steps[1].positives == gap.steps[1].requested == gap.steps[1].sampled == 0
    for labels, expected in ((np.array([]), "empty"), (np.array([1]), "single_class")):
        evaluation = bench.evaluate_benchmark_slice(labels, np.ones(labels.shape))
        assert evaluation["reason"] == expected
        assert all(evaluation[key] is None for key in bench.METRICS)


def test_future_events_leave_early_features_and_predictions_unchanged(graph) -> None:
    changed = _graph((0, 0, 1), (0, 0, 2), (1, 0, 1), (1, 1, 2), (2, 0, 3), (4, 0, 2))
    options = {"strategy": NegativeStrategy.RANDOM, "seed": 55}
    train = sample_temporal_examples(graph, (0,), **options).examples
    first = sample_temporal_examples(graph, (1,), **options).examples
    second = sample_temporal_examples(changed, (1,), **options).examples
    assert torch.equal(first.pairs, second.pairs)
    np.testing.assert_array_equal(first.features, second.features)
    np.testing.assert_array_equal(predict_edgebank(graph, first), predict_edgebank(changed, second))
    neural = replace(BenchmarkConfig().neural, epochs=1)
    for dims in (0, 7):
        run = fit_temporal_gcn(graph, train, replace(neural, pair_feature_dim=dims), seed=3)
        np.testing.assert_array_equal(
            predict_temporal_gcn(run, graph, first), predict_temporal_gcn(run, changed, second)
        )
    for predictor in (bench._fit_logistic(train), bench._fit_pair_mlp(train, neural, 3)):
        np.testing.assert_array_equal(predictor(first), predictor(second))


def test_edgebank_strict_cutoff_window_and_row_order(graph) -> None:
    examples = TemporalExamples(
        pairs=torch.tensor([[0, 2], [0, 1], [1, 2], [0, 1], [0, 3]]),
        labels=torch.tensor([0, 0, 1, 1, 1]),
        features=np.empty((5, 0)),
        time_steps=(0, 1, 2, 4),
        row_timesteps=torch.tensor([2, 4, 1, 0, 4]),
    )
    assert predict_edgebank(graph, examples).tolist() == [1, 1, 0, 0, 0]
    assert predict_edgebank(graph, examples, window=2).tolist() == [1, 0, 0, 0, 0]
    assert predict_edgebank(graph, examples, window=1).tolist() == [0, 0, 0, 0, 0]
    with pytest.raises(ValueError, match="window"):
        predict_edgebank(graph, examples, window=0)


def test_comparisons_use_identical_rows_and_fit_once_per_regime_seed(monkeypatch) -> None:
    source, _, target, _ = generate_stage4_pair(42)
    config = BenchmarkConfig(
        model_seeds=(7, 17), neural=replace(BenchmarkConfig().neural, epochs=1)
    )
    fitted = []
    seen = []
    fit_gcn = bench._fit_gcn
    evaluate = bench._evaluate

    def observe_fit(graph, train, target_graph, neural, seed):
        assert set(train.time_steps) == set(range(config.warmup, config.train_end))
        fitted.append((graph.spec.key, neural.pair_feature_dim, seed))
        return fit_gcn(graph, train, target_graph, neural, seed)

    def observe_evaluation(predictor, test, windows):
        batches = []

        def observe_rows(examples):
            batches.append(examples)
            return predictor(examples)

        result = evaluate(observe_rows, test, windows)
        assert all(
            batch is test[group].examples for batch, group in zip(batches, test, strict=True)
        )
        seen.append(tuple(batches))
        return result

    monkeypatch.setattr(bench, "_fit_gcn", observe_fit)
    monkeypatch.setattr(bench, "_evaluate", observe_evaluation)
    report = bench.run_temporal_benchmark(source, target, config)
    assert len(fitted) == len(set(fitted)) == 8
    assert set(report["windows"]) == {"[19, 21)", "[21, 23)", "[23, 24)"}
    evaluations_per_strategy = 1 + len(config.model_seeds) * 8
    for index, (strategy, result) in enumerate(report["strategies"].items()):
        offset = index * evaluations_per_strategy
        first = seen[offset]
        assert all(
            all(a is b for a, b in zip(first, batches, strict=True))
            for batches in seen[offset : offset + evaluations_per_strategy]
        )
        ids = {name: item["sample_id"] for name, item in result["test_sampling"].items()}
        assert {row["model"] for row in result["runs"]} == {
            bench.EDGEBANK,
            bench.LOGISTIC,
            bench.MLP,
            bench.GCN,
            bench.FUSION,
        }
        assert all(run["test_sample_ids"] == ids for run in result["runs"])
        assert all(
            row["train_sample_id"] == report["train_sampling"][row["regime"]]["sample_id"]
            for row in result["runs"]
            if row["regime"] != bench.HISTORY
        )
        if strategy != NegativeStrategy.RANDOM:
            group = PairGroup.NEW if strategy == NegativeStrategy.HISTORICAL else PairGroup.REPEAT
            assert all(run["slices"][group]["reason"] == "single_class" for run in result["runs"])
        paired = next(
            row
            for row in result["paired_differences"]
            if (row["model"], row["reference_model"], row["regime"], row["slice"], row["metric"])
            == (bench.FUSION, bench.GCN, bench.SOURCE, "all", "roc_auc")
        )
        assert paired["count"] == 2
        assert paired["mean"] == pytest.approx(np.mean([row["delta"] for row in paired["pairs"]]))
        assert paired["std"] == pytest.approx(
            np.std([row["delta"] for row in paired["pairs"]], ddof=1)
        )


def test_concurrent_neural_fits_preserve_seeded_predictions(graph) -> None:
    from concurrent.futures import ThreadPoolExecutor

    config = replace(BenchmarkConfig().neural, epochs=2)
    examples = sample_temporal_examples(graph, (1,), strategy="random", seed=55).examples

    def fit_and_predict(model, seed):
        if model == "mlp":
            return bench._fit_pair_mlp(examples, config, seed)(examples)
        return predict_temporal_gcn(
            fit_temporal_gcn(graph, examples, config, seed=seed), graph, examples
        )

    rng = torch.random.get_rng_state()
    expected = [fit_and_predict("mlp", 5), fit_and_predict("gcn", 15)]
    with ThreadPoolExecutor(max_workers=2) as pool:
        concurrent = list(pool.map(fit_and_predict, ("mlp", "gcn"), (5, 15)))
    assert torch.equal(rng, torch.random.get_rng_state())
    np.testing.assert_array_equal(concurrent, expected)
