# Architecture

GraphShift-Lab is a layered web-first research application for graph-domain
analysis, controlled distribution shifts, and graph adaptation diagnostics.
Data loading, statistics, shift operators, baseline/GCN models, evaluation,
calibration, plotting, and Streamlit presentation are separate so each layer can
be tested without launching a browser.

Stage 1 provides the observational graph workspace. Stage 2 adds controlled
shift recipes, non-neural source-only baselines, a leakage-separated evaluation
protocol, and the Shift lab. Stage 3 adds a graph-aware GCN baseline,
unsupervised CORAL-GCN adaptation, multi-seed evaluation, ECE/Brier calibration,
descriptive transfer diagnostics, and the Adaptation lab. Stage 4 adds causal
dynamic link prediction in the Temporal lab. Stage 5 adds a snapshot Temporal
GCN, Neural temporal lab, and direct lab links / one-click local launch. Stage 6
adds an English / 简体中文 interface toggle, localized charts/methodology and
query-parameter language selection. Stage 7 adds CPU-only Docker packaging,
Compose, a stdlib container health check, deployment documentation and hosted
container CI (build, Streamlit health, HTTP 200 and import smoke tests).
Stage 8 publishes the verified CPU-only image to GHCR on `main`, adds a GitHub
Release/changelog, and contributes community and security documentation. The
publish step is gated after the same health/HTTP/import checks and is skipped on
pull requests.

## Module map

| Area | Responsibility | Key files |
| --- | --- | --- |
| Dataset adapters | Synthetic graphs with optional shared latent centers, Planetoid loading, edge normalization, validation, caching, isolated source/target bundles | `graphshift/data/`, `graphshift/graph_ops.py` |
| Analysis | Full-graph structural and label statistics with explicit directed, self-loop, and duplicate-edge semantics | `graphshift/analysis/statistics.py` |
| Controlled shifts | Typed seeded recipes for target features, edges, and labels; immutable transformed copies and exact summaries | `graphshift/simulation/` |
| Baselines and models | Majority/logistic source-only baselines, two-layer GCN, Deep CORAL loss, seeded GCN/CORAL-GCN training, temporal pair-logistic and snapshot Temporal GCN | `graphshift/models/`, `graphshift/temporal/` |
| Evaluation | Split roles, source-only fitting/selection, metrics, ECE/Brier calibration, multi-seed adaptation study, transfer diagnosis, causal temporal link prediction, neural temporal study, JSON records | `graphshift/evaluation/`, `graphshift/temporal/` |
| Visualization | Seeded subgraph sampling, deterministic layout, pure Plotly figure builders | `graphshift/visualization/` |
| Presentation | Streamlit entrypoint, shared sidebar, Overview/Compatibility/Shift/Adaptation/Temporal/Neural temporal/Methodology pages, theme, i18n lookups | `app.py`, `pages/`, `graphshift/ui.py`, `graphshift/i18n.py`, `assets/` |
| Direct links | Key/page mapping, `?lab=...` redirect on Overview, `?seed=...` one-time seed application, Overview quick-launch row, launcher script | `graphshift/links.py`, `pages/0_Overview.py`, `scripts/open_lab.ps1`, `Open-GraphShift-Lab.cmd` |
| Reproducibility | Typed configs, seed validation, Stage 1–5 CLIs and JSON records | `graphshift/config.py`, `graphshift/seeding.py`, `graphshift/audit.py`, `experiments/`, `configs/` |
| Planned | External/PyGDA adapters, richer diagnostics, TGN/TGAT memory networks, real event streams, public hosting | `graphshift/diagnosis/` |

## Data flow

```text
configs/stage1.json + configs/stage2_shift.json + configs/stage3.json
        │
        ▼
DatasetRepository.load(key, seed) ──► DatasetBundle(spec, Data, provenance)
        │
        ├──► summarize_bundle / prepare_graph_plot_data / compatibility
        │
        └──► load_domain_pair(source, target)
                    │
                    ├──► apply_shift(target, ShiftRecipe) ──► ShiftedTarget(bundle, recipe, summary)
                    │
                    ├──► Stage 2: evaluate_baselines(source, target/shifted) ──► non-neural reports
                    │
                    └──► Stage 3: run_adaptation_study(source, target, Stage3Config, shift_recipe)
                                  │
                                  ├── fit_gcn(source, target_x, target_edge_index) for each seed × algorithm
                                  ├── read target labels only after all fits ──► split metrics + ECE/Brier
                                  └── mean±std aggregates + paired transfer diagnosis
                                                │
                                                ▼
                         Streamlit pages / traceable JSON records
```

`DatasetRepository.load` returns a fresh `Data.clone()` on every call, including
cache hits. `load_domain_pair` loads source and target separately, so they never
share tensor storage. `apply_shift` returns another validated target object and
never mutates its input. `fit_gcn` receives source `Data` plus target features
and edge indices as separate arguments, so target labels are not available to
training code.

Synthetic source and target presets share latent class-conditional feature
centers through `latent_seed=7`. Each domain seed still controls samples, noise,
edges, splits, and layout. The normalized cache is `data/cache/v2/` because this
generator semantics changed from Stage 1.

## Shared Streamlit state

`app.py` is the entrypoint. It configures the page, applies a bookmarkable
`?seed=...` once, renders sidebar controls, registers the Overview, Domain
compatibility, Shift lab, Adaptation lab, Temporal lab, Neural temporal lab, and
Methodology pages with `st.navigation`, and runs the selected page. Shared
sidebar widgets live in the entrypoint because Streamlit scopes widgets created
inside a page to that page and clears them on page changes. Pages read the
stored keys through `get_workspace_selection`.

Shift lab recipe widgets and Adaptation lab experiment controls are page-scoped
and reset on a full page switch, but their completed results can remain in
session state. Adaptation lab uses `st.form`: changing controls does not train
until **Run adaptation experiment** is submitted. If controls differ from the
last submitted signature, the page says so and keeps showing the last completed
run. If the shared workspace (`source`, `target`, seed) changes, it automatically
runs with the current form values. This avoids accidental CPU training on every
slider drag while keeping the web workflow responsive.

`pages/0_Overview.py` reads `st.query_params["lab"]`; for known lab keys it
removes that parameter and calls `st.switch_page` to the mapped page. This gives
bookmarkable root URLs such as `/?lab=neural&seed=42` without duplicating page
logic. The Overview also renders a `DIRECT ACCESS` row using `st.page_link`.
`scripts/open_lab.ps1` starts the local `.venv` Streamlit process when needed,
waits for `/_stcore/health`, and opens the selected lab URL; the Windows wrapper
is `Open-GraphShift-Lab.cmd`. These are local convenience routes only and do
not change training, split, or comparison rules.

## Graph contract

Structural statistics use unweighted simple-graph semantics:

- Parallel edges are collapsed before every count.
- `directed=False` treats `(u, v)` and `(v, u)` as one unordered edge. Built-in
  datasets use this mode; `edge_index` stores both arcs for PyG convention while
  structural counts report one edge.
- `directed=True` keeps ordered arcs distinct. Total degree is in-degree plus
  out-degree; both means are in `GraphStatistics`.
- `include_self_loops=False` removes loops. A retained loop contributes two to
  total degree.
- Density is `m / C(n, 2)` for loop-free undirected graphs, `m / (n(n-1))` for
  loop-free directed graphs, with `n` diagonal pairs added when loops are
  retained. Empty graphs return zero ratios.

`prepare_graph_plot_data` performs the only sampling. When
`num_nodes > max_plot_nodes`, it uses a seeded breadth-first snowball (continuing
in another component if needed) and induced edges. Hover degrees are recomputed
within the shown subgraph; full-graph distributions are never sampled. Isolated
nodes are placed in a compact deterministic tray below the edge-bearing core.
Plot positions are visualization artifacts, not learned embeddings.

## Stage 2 controlled shifts and baselines

`ShiftRecipe` contains a name, seed, and optional `FeatureShiftConfig`,
`EdgeShiftConfig`, and `LabelNoiseConfig`; identity-only recipes are rejected.
Operators run features → edges → labels, each using an independent local RNG
stream derived from the recipe seed. The input target is not mutated.

1. **Features:** `x' = scale*x + offset + N(0, noise_std^2)`.
2. **Edges:** drop/add counts are rounded half up from the original canonical
   edge count. Added edges sample only from original non-edges (no loops, no
   dropped edges), so `shifted_edges = base_edges - dropped + added`.
3. **Labels:** `flip_fraction` of nodes are chosen without replacement and get
   a uniformly chosen different class.

`ShiftSummary` records exact changes. Stage 2 `source_only_v1` fits
Majority/logistic baselines using source train, selects on source validation,
refits on source train+validation, and only then scores source test, target
validation (diagnostic), and target test (final). Metrics are accuracy, balanced
accuracy, macro-F1 over the fixed class schema, per-class F1, support, and a
confusion matrix.

## Stage 3 graph adaptation study

`fit_gcn` trains `source_only_gcn` or `coral_gcn` for one seed. Both use a
two-layer `GCNConv` encoder/classifier. Features are standardized with
source-train mean/std only. Source-only training minimizes cross-entropy on
source-train nodes. CORAL-GCN adds `coral_weight` times the mean squared
difference between source and target penultimate-feature covariances. Target
labels are never passed to `fit_gcn`; target features and edge indices are
unlabeled inputs for alignment/inference. Global PyTorch and Python RNG states
are saved and restored around each run.

`run_adaptation_study` validates schema compatibility and undirected,
loop-free graph contracts, applies an optional shift recipe, fits every
algorithm for every configured seed, then evaluates full-node logits on
`source_test`, `target_val`, and `target_test`. Training uses the configured
fixed epochs and final epoch for every seed: no target-validation or target-test
checkpoint/hyperparameter selection. Target-test labels are read only after all
seed runs are fitted.

For each split, `evaluate_split` and `calibration_from_logits` produce
accuracy, balanced accuracy, macro-F1, per-class metrics, confusion matrix, ECE
(equal-width confidence bins), and multiclass Brier score. Aggregates store
mean and sample standard deviation across seeds. The transfer diagnostic is the
paired target-test macro-F1 difference `CORAL-GCN - source-only GCN`: mean delta
> `transfer_margin` → `positive_transfer`; < -margin → `negative_transfer`;
otherwise `no_clear_change`. This fixed-margin description is not a
significance test.

`configs/stage3.json` stores training budget, seeds, margin, and ECE bins.
`experiments/run_stage3_adaptation.py` writes the traceable Stage 3 JSON record;
`pages/4_Adaptation_Lab.py` runs the same study core through a form-driven UI.
PyGDA or external adaptation adapters and other neural encoders are not
implemented.

## Bilingual interface

`graphshift/i18n.py` keeps parallel `en` and `zh` message catalogs plus
`get_active_locale`, `translate` and `localize` helpers. The active locale comes
from Streamlit session state (`gs_language`), defaults to English outside a
session, and falls back to English for missing locale messages. The sidebar adds
a **Language / 语言** selectbox (`English` / `简体中文`) before the workspace
controls, so a language change reruns the current page while retaining the
selected source, target, seed and any completed experiment state.

`app.py` also accepts `?lang=en|zh` once, mirroring `?seed=42`; later sidebar
edits are not overwritten. `pages/0_Overview.py` clears `lab` while redirecting.
All pages and shared UI helpers use the catalog or bilingual `localize(en, zh)`
for controls, metrics, tables, chart labels, callouts and interpretation
boundaries. `pages/2_Methodology.py` renders a curated 11-section Chinese
methodology when Chinese is active and preserves the full English reference
otherwise. Raw JSON keys, code identifiers and schema IDs remain technical
English. Bilingual tests cover catalog parity, the sidebar toggle and each page's
Chinese rendering in AppTest; live browser checks cover switching both ways,
Chinese navigation, `&lang=zh` deep links and persistence across pages.

## Stage 4 temporal link prediction

`graphshift/temporal/graphs.py` defines an undirected canonical `TemporalGraph`
with static node features, edge_index, and integer event timestamps. Temporal
Source/Target share 48 node identities and 8 feature dimensions (same node-space
and feature schemas) while their activity phase, feature noise, feature offset,
and generator seed differ. Each stream has 24 aligned time steps and 20 edges
per step. `splits.py` defines warmup 0, train 1–13, validation 14–18, test 19–23
and rejects overlapping/disordered splits.

`examples.py` builds causal pair features (feature cosine, negative L2, common
neighbors, Jaccard, Adamic-Adar, preferential attachment, recency-weighted
interaction) using ONLY edges with timestamp `< t`; negatives are sampled without
replacement from pairs absent through `t` with per-time local seeds. Stage 4
compares feature similarity, temporal pair-logistic source transfer, and a
target-supervised reference; see `study.py`, `configs/stage4.json`,
`experiments/run_stage4_temporal.py`, and `pages/5_Temporal_Lab.py`.

## Stage 5 neural temporal link prediction

`neural.py` defines `history_edge_index` (bidirectional history adjacency,
strictly earlier edges only), a two-layer `GCNConv` snapshot encoder, and a
symmetric pair decoder. The decoder concatenates product, absolute difference,
and sum of endpoint embeddings with 7 standardized causal pair features and
applies an MLP to produce link logits. Pair-feature normalization uses training
rows only and is stored in `TemporalGCNRun`; prediction uses the same training
statistics. `fit_temporal_gcn` trains with Adam + BCEWithLogits on CPU for a
fixed epoch budget, restores torch/random RNG state, and uses dropout under the
seed-isolated torch RNG. Every seed uses the final epoch: no validation early
stopping or checkpoint selection.

`neural_study.py` builds source/target train and validation examples, fits both
source-transfer and target-supervised reference models for every seed, and only
then builds/scoring target-test examples. It aggregates ROC-AUC, average
precision, accuracy@0.5, and F1@0.5 as mean ± sample std; the paired gap is
per-seed target-reference minus per-seed source-transfer target-test ROC-AUC.
On the default seed-42 split the neural source-transfer target-test ROC-AUC is
0.4996 ± 0.0101, below the Stage 4 pair-logistic baseline 0.6862; pages,
Methodology, README and the record state this negative result explicitly.
`configs/stage5.json`, `experiments/run_stage5_neural.py`, and
`pages/6_Neural_Temporal_Lab.py` expose the study.

## Stage 9 shared-sample benchmark

`temporal/examples.py` now exposes one sampler and an audit per timestamp.
The original builder calls it with the Legacy strategy and strict shortages.
`temporal/edgebank.py` assigns binary scores from the last interaction before
each cutoff. `temporal/benchmark.py` fits one set of predictors on the fixed
training samples for each supervision regime. It passes the same target
example objects by strategy and slice to each predictor. Evaluation and
aggregation happen after fitting. The report carries ordered row digests,
sample coverage, missing-metric reasons, and paired differences.

Both Streamlit temporal pages use `temporal/benchmark_ui.py` to render the
benchmark under an explicit protocol choice. The CLI and UI share the backend
and its JSON schema. The original Stage 4 and 5 studies retain their report
schemas. See the [protocol and experiment](experiments/stage9.md) for exact
candidate pools, budgets and interpretation.

## Reproducibility and isolation

- Seeds are validated integers in `[0, 2_147_483_647]`, explicit across sidebar,
  configs, CLIs, shift recipes, GCN/CORAL training, and public functions.
- Synthetic generation, shifts, sampling, and GCN training use local seeded RNG
  state. CPU training that uses global RNGs guards their state with a shared
  lock and restores it before returning.
- Normalized graph tensors live under `data/cache/v2/` with atomic replacement.
  Downloaded datasets, if any, live under `data/raw/` and are git-ignored.
- Stage 1 audit records config, runtime, provenance, full statistics,
  distributions, integrity, compatibility, and explicitly no model/metrics.
- Stage 2 records shift recipe/summary and unshifted+shifted evaluation reports
  with per-split metrics and selection records.
- Stage 3 records configs, condition, shift summary, compatibility, runtime,
  per-seed metrics/calibration, aggregates, protocol, and diagnosis.
- Stage 4/5 records temporal specs, split steps, compatibility, configs, runtime,
  per-predictor/per-seed metrics, aggregates, protocols, and descriptive gaps.
  Stage 5 also records per-seed final train losses.
- `check_domain_compatibility` checks task, feature dimension, feature
  semantics, class count, and label semantics separately.
- Streamlit `AppTest` smoke tests cover rendering and multipage navigation.
  Interactive behavior (sidebar changes, Plotly hover/zoom/pan, form submission
  in Adaptation lab, real-data selection, direct lab URLs, quick-launch links,
  and seed URL parameters) is verified in a real browser during
  release verification because this Streamlit version's AppTest element tree
  drops shared sidebar widgets after a widget-triggered rerun.

## Extension points

Richer diagnostics can use `graphshift/diagnosis/`. TGN/TGAT-style temporal
memory networks, real timestamped event streams, a managed public hosted URL,
external/PyGDA adapters, significance testing of transfer, and extra encoders
remain planned and must preserve current label-isolation and protocol rules.
Stage 5 currently implements only a fixed-budget snapshot Temporal GCN; no
general neural superiority is claimed. Stage 7 provides portable deployment
artifacts, not a public hosted Streamlit URL.
