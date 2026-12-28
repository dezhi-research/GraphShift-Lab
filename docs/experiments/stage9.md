# Stage 9 temporal benchmark

The protocol identifier is `temporal_shared_sample_benchmark_v1`. It uses a
fixed node roster and static node features provisioned before prediction, as
defined by the synthetic graph contract. It scores canonical undirected pairs
`u < v` without self-loops. At step `t`, positive labels are the observed
events at `t`. History features, GCN adjacency and EdgeBank only see events
with timestamp strictly below `t`. Evaluation is rolling. Once a held-out
step has been scored, its observed events are available as history at later
steps. Earlier validation and warmup events are also available as history.

## Sampling and slices

Let `U` be all pairs from the fixed roster, `P(t)` the current positives,
and `H(t)` the pairs observed before `t`.

| Negative strategy | Candidate pool |
| --- | --- |
| Legacy | `U ∖ (H(t) ∪ P(t))` |
| Random | `U ∖ P(t)` |
| Historical | `H(t) ∖ P(t)` |

Each timestamp uses a local CPU generator with a seed derived from the
sampling seed and timestamp. The sampler draws without replacement, with one
negative requested per positive by default. It retains all positives and
draws up to the available negatives from the chosen pool. The record reports
the pool size, requested and sampled counts, shortfall, and effective seed for
every step. The original Stage 4/5 entry point retains its strict error on
shortage and original draws, ordering and features.

For **new pairs**, eligible positives and candidates are outside `H(t)`.
For **repeated pairs**, both classes must belong to `H(t)`. Both diagnostics
sample independently from their eligible pools and can contain rows absent
from the overall sample. Legacy has no repeat-negative pool, and Historical
has no new-negative pool. These combinations can therefore be single-class.
The overall sample is also sliced into nonoverlapping chronological windows.
The default windows are `[19, 21)`, `[21, 23)`, and `[23, 24)`.

## Fitting and comparison

The default split uses time 0 for warmup, 1–13 for training, 14–18 as reserved
validation, and 19–23 for target testing. All learned models fit and scale on
the training examples of their own regime. Source-transfer models fit on
source labels only. Target-supervised models fit on target train labels and
are an independent supervised reference. The fixed protocol uses zero model
selection, zero refits, and the final epoch for every neural fit. Validation
labels are unused. Changing the test sampler leaves the training rows,
settings and weights fixed.

| Model | Inputs and fitting budget |
| --- | --- |
| Temporal Logistic | Seven causal pair features, standardized on training rows. L2 logistic regression with fixed `C=1`, L-BFGS, and up to 2,000 iterations. |
| EdgeBank | Target interaction history only. A binary score indicates membership in all past history, or in `[t − w, t)` when configured with window `w`. No fit. |
| Pair-feature MLP | The same seven features standardized on training rows. One 16-unit ReLU hidden layer with dropout and a scalar output. |
| Temporal GCN Only | Two GCN layers on accumulated causal snapshots with static node features. The decoder combines the endpoints' elementwise product, absolute difference and sum. |
| Temporal GCN + Pair Features | The same GCN architecture with the seven standardized pair features appended to the decoder input. |

Each neural model uses 40 epochs on CPU, Adam at learning rate 0.01 and
weight decay 0.0005, dropout 0.2, and one full-data BCE-with-logits update per
epoch. These budgets align optimization steps. Parameter counts and compute
differ across models. Test batches are built once per strategy and slice and
shared across models, regimes and initialization seeds. The record identifies
each ordered batch by the SHA-256 digest of its little-endian int64 rows
`(timestamp, u, v, label)`.

The record includes ROC-AUC, average precision (AP), and F1 at 0.5. Empty
and single-class slices store null metrics and a reason. Each metric needs
at least one example of each class. The report summarizes
valid runs as mean and sample standard deviation, with SD omitted when fewer
than two runs are available. Paired deltas use matching initialization seeds on
the same test sample. The reported differences compare learned models to
Logistic within their regime, EdgeBank to source-transfer Logistic, and
fusion to both GCN Only and the pair-feature MLP. Deterministic Logistic
and EdgeBank retain the same scores across seed pairs.

## Recorded experiment

Run from the repository root to reproduce the settings in the committed
[Stage 9 JSON record](stage9-v1.json).

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.run_stage9_benchmark \
  --output experiments/results/stage9.json
```

One synthetic source/target pair used generation seeds 42/43. The negative
sampling seed was 7, the neural initialization seeds were 7, 17 and 27, and
EdgeBank used all earlier history. The default training sampler was Random.
The run used Python 3.11.18 and PyTorch 2.7.1+cpu. The record includes runtime
versions, the split, training and test sampling audits, per-seed metrics,
aggregates and per-seed differences.

**Overall target-test ROC-AUC, mean ± sample SD**

| Regime | Model | Legacy | Random | Historical |
| --- | --- | ---: | ---: | ---: |
| Source transfer | Temporal Logistic | 0.5470 | 0.4661 | 0.4445 |
| Source transfer | Pair-feature MLP | 0.6102 ± 0.0085 | 0.5095 ± 0.0075 | 0.4403 ± 0.0127 |
| Source transfer | Temporal GCN Only | 0.4197 ± 0.0223 | 0.3576 ± 0.0040 | 0.3523 ± 0.0179 |
| Source transfer | Temporal GCN + Pair Features | 0.5641 ± 0.0516 | 0.4455 ± 0.0481 | 0.3749 ± 0.0448 |
| History only | EdgeBank | 0.6500 | 0.4950 | 0.1500 |
| Target-supervised reference | Temporal Logistic | 0.5944 | 0.5760 | 0.5472 |
| Target-supervised reference | Pair-feature MLP | 0.5213 ± 0.0054 | 0.5169 ± 0.0020 | 0.5312 ± 0.0028 |
| Target-supervised reference | Temporal GCN Only | 0.4788 ± 0.0016 | 0.4772 ± 0.0299 | 0.4698 ± 0.0416 |
| Target-supervised reference | Temporal GCN + Pair Features | 0.5035 ± 0.0059 | 0.4962 ± 0.0057 | 0.5229 ± 0.0177 |

Every overall test batch contained 100 positives and 100 negatives. Of the
positives, 70 were new and 30 repeated. Legacy repeated-pair and Historical
new-pair metrics were unavailable because these slices had zero eligible
negatives. With full-history EdgeBank, Legacy negatives all score zero, while
Historical negatives all score one. This explains the strong change in its
ranking metrics across protocols. In the Random test, source-transfer fusion
minus GCN Only yielded a paired ROC-AUC delta of +0.0879 ± 0.0469. Fusion
minus the pair-feature MLP yielded −0.0640 ± 0.0507 on those same rows.

The results describe one graph pair, one sampling seed and a small fixed
budget. The SD measures initialization variation conditional on those graphs
and samples. Paired differences are descriptive, and AP and F1 depend on
the sampled class balance and, for F1, the fixed threshold. Evidence for
general model superiority, significance, robustness to other graph or
sampling seeds, or performance on real temporal graphs would require a
broader study. The sampler enumerates the quadratic pair space, and the
snapshot features use dense adjacency, restricting practical graph size.
The historical Stage 4/5 results use their own training
and sampling rules and are preserved in the README and original lab views.
