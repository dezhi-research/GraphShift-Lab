<div align="center">

# GraphShift-Lab

### An Interactive Laboratory for Graph Distribution Shift and Domain Adaptation

**Inspect. Shift. Adapt. Predict. Explain.**

[![CI](https://github.com/dezhi-research/GraphShift-Lab/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/dezhi-research/GraphShift-Lab/actions/workflows/ci.yml)
[![Container](https://github.com/dezhi-research/GraphShift-Lab/actions/workflows/docker.yml/badge.svg?branch=main)](https://github.com/dezhi-research/GraphShift-Lab/actions/workflows/docker.yml)
[![Release v0.8.0](https://img.shields.io/badge/release-v0.8.0-0F766E)](https://github.com/dezhi-research/GraphShift-Lab/releases/tag/v0.8.0)
[![GHCR image](https://img.shields.io/badge/GHCR-graphshift--lab-2496ED?logo=docker&logoColor=white)](https://github.com/dezhi-research/GraphShift-Lab/pkgs/container/graphshift-lab)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.7.1](https://img.shields.io/badge/PyTorch-2.7.1-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Streamlit 1.69](https://img.shields.io/badge/Streamlit-1.69.0-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Tests 292 passed](https://img.shields.io/badge/tests-292%20passed-success)](#testing-and-linting)
[![License MIT](https://img.shields.io/badge/license-MIT-22C55E)](LICENSE)
[![UI Bilingual](https://img.shields.io/badge/UI-English%20%2F%20%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-0F766E)](#bilingual-web-interface)

[English](README.md) · [简体中文](README.zh-CN.md) · [Quick start](#quick-start) · [Direct links](#direct-lab-links) · [Bilingual UI](#bilingual-web-interface) · [Roadmap](#roadmap)

<img src="docs/images/neural-temporal-lab.png" alt="GraphShift-Lab Neural temporal lab with Temporal GCN metrics and negative-result callout" width="94%" />

**Nine stages, one browser workspace, zero GPU required.**

From inspecting graph domains and applying controlled shifts to GCN adaptation,
causal dynamic link prediction, neural temporal models, a fully bilingual
English / 简体中文 interface, a CPU-only Docker deployment package, and a
published GHCR container + community release, through to matched temporal evaluation.

</div>

GraphShift-Lab is a research-oriented, CPU-first Python project for **understanding
graph distribution shift through measurable experiments**. It is designed for
researchers, students, and engineers who want more than a single accuracy number:
you get the graph, the intervention, the baseline, the protocol, the calibration
signal, the failure mode, and the reproducibility record in one place.

**New in 0.8.0:** see the [latest release](https://github.com/dezhi-research/GraphShift-Lab/releases/latest) and the [complete changelog](CHANGELOG.md). We added a **public CPU-only image on GitHub Container Registry**
(`ghcr.io/dezhi-research/graphshift-lab`) with `latest`, `v0.8.0` and `sha-<12>`
tags, plus a **GitHub Release v0.8.0**, `CONTRIBUTING.md`, `SECURITY.md`,
changelog, and issue/PR templates. The Container workflow publishes only from
`main` after health/HTTP/import smoke gates pass. Stage 7's Dockerfile,
Compose, deployment guide and Stage 6's full **English / 简体中文** UI remain
included. A public hosted Streamlit URL is still not claimed.

> **Research integrity is part of the product.** Stage 5 reports an explicit
> negative result: its neural source-transfer Temporal GCN does **not** beat the
> Stage 4 engineered-feature baseline on the default synthetic split. We show it
> prominently instead of hiding it. All experiments are controlled synthetic
> simulations, not production forecasting or evidence of general adaptation success.

## Why GraphShift-Lab?

- **One coherent research story.** Observational statistics → controlled shift →
  source-only baselines → GCN / CORAL-GCN adaptation → causal temporal link
  prediction → neural temporal GCN. Each stage builds on the previous protocol.
- **Leakage is treated as a first-class design constraint.** Target-test labels
  never enter fitting or model selection; temporal features only see history
  strictly before the predicted time; target-test edges are constructed and
  scored only after every model is fitted.
- **Honest, traceable results.** Every headline number comes with its split,
  seed configuration, protocol and caveats. JSON records capture configs,
  runtime versions, per-seed metrics and descriptions. Negative results stay in
  the UI and README.
- **Web-first and bilingual.** Five interactive labs, a direct-access launcher,
  bookmarkable URLs, a one-click Windows starter, and a one-click
  **English / 简体中文** switch that covers navigation, controls, charts, callouts,
  tables and methodology.
- **CPU-first and reproducible.** Seeded synthetic data and CPU-only models work
  offline; explicit seeds, isolated RNG state, typed configs, 292 passing
offline tests, Ruff checks and real Planetoid adapter tests are included.
- **Permission to explore.** MIT licensed, modular packages, documented
  extension points and a roadmap that names what is still *Planned*.

## Nine stages at a glance

| Stage | Web lab | What it demonstrates | Headline result (default synthetic setup) |
| --- | --- | --- | --- |
| **1 — Observe** | Overview · Domain compatibility | Full-graph statistics, compatibility checks, interactive source/target views | Source 144 nodes / 302 edges; target 180 / 360; 5/5 compatibility checks pass |
| **2 — Shift** | Shift lab | Typed feature / edge / label interventions and leakage-separated non-neural baselines | Controlled shift: 360 → 342 edges, 54 dropped, 36 added, 9 labels flipped |
| **3 — Adapt** | Adaptation lab | Source-only GCN vs CORAL-GCN, multi-seed calibration and paired descriptive diagnosis | Target macro-F1 0.5089 → 0.6496; paired delta +0.1406 |
| **4 — Predict (causal)** | Temporal lab | Chronological link prediction with causal pair features and seeded negatives | Source-transfer temporal logistic target ROC-AUC 0.6862 vs target reference 0.6611 |
| **5 — Predict (neural)** | Neural temporal lab | Snapshot Temporal GCN with causal pair-feature fusion, 3 seeds and explicit limits | Neural source transfer 0.4996 ± 0.0101 — **does not beat Stage 4 baseline** |
| **6 — Share** | Bilingual web UI | English / 简体中文 switching, direct lab URLs, one-click launch, public documentation | Toggle in sidebar; `/?lab=neural&lang=zh&seed=42` |
| **7 — Deploy** | CPU-only Docker · Compose · Container CI | Reproducible non-root image, `PORT` support, stdlib health check, image build + HTTP smoke workflow, deployment guide | `docker build -t graphshift-lab:local .` → `http://127.0.0.1:8501/` |
| **8 — Distribute** | GHCR · GitHub Release · community files | Pullable versioned CPU image, release notes, contributing/security/conduct docs, issue forms and PR checklist | `docker pull ghcr.io/dezhi-research/graphshift-lab:latest` |
| **9 — Evaluate** | Temporal lab · Neural temporal lab | Shared test samples, three negative samplers, EdgeBank, ablations and temporal slices | See the [measured Stage 9 run](docs/experiments/stage9.md) |

> The table is a quick orientation, **not** a leaderboard. See
> [Selected measured results](#selected-measured-results) for full metric names,
> seed variability and interpretation boundaries. No significance tests are claimed.

## Stage 9 temporal benchmark

In **Temporal lab** or **Neural temporal lab**, choose **Stage 9 shared-sample
benchmark** under **Evaluation protocol**. Run it to compare Temporal Logistic,
EdgeBank, Pair-feature MLP, Temporal GCN Only, and Temporal GCN + Pair Features.
Use the strategy and training-regime controls to inspect overall, new-pair,
repeat-pair and time-window diagnostics. Both pages open on their original
Stage 4/5 protocols by default.

```bash
python -m experiments.run_stage9_benchmark --output experiments/results/stage9.json
```

The benchmark uses fixed source-only training for transfer and a separate
target-train reference. It records data, sampling and model seeds independently.
See the [protocol and measured experiment](docs/experiments/stage9.md) and the
[full JSON record](docs/experiments/stage9-v1.json) for counts, missing metrics
and paired comparisons.

## What is implemented

| Area | Status | What you can do |
| --- | --- | --- |
| Unified graph data interface | Implemented | Work with CPU `torch_geometric.data.Data` objects for source and target domains |
| Synthetic graphs | Implemented | Generate reproducible, class-aware graphs locally; compatible presets share latent class centers |
| Real graph datasets | Implemented, network required on first load | Select Cora, CiteSeer, or PubMed through PyTorch Geometric Planetoid |
| Validation and caching | Implemented | Validate tensors/splits, normalize edges, cache isolated tensor payloads in memory and on disk |
| Transfer compatibility checks | Implemented | Separate checks for task, feature dimension, feature semantics, class count, and label semantics |
| Full-graph statistics | Implemented | Node/edge counts, feature and class counts, mean total degree, density, degree/class distributions |
| Interactive graph dashboard | Implemented | Compare domains side by side, zoom/pan/hover graph views, inspect labeled sampled subgraphs |
| Seeded visualization sampling | Implemented | Breadth-first snowball, induced edges, fixed-seed spring layout, explicit sample badges |
| Controlled shift recipes | Implemented | Feature affine/noise shift, edge drop/add, label noise; typed, seeded, JSON-serializable recipes with summaries |
| Non-neural sanity baselines | Implemented | Source-only majority-class and standardized multinomial logistic regression baselines |
| Leakage-separated evaluation | Implemented | Source train fit, source validation selection, source-only refit, held-out target diagnostics and final target test scoring |
| Interactive Shift lab | Implemented | Configure a recipe, inspect provenance, and compare unshifted vs controlled-shift baseline scores |
| Graph-aware GCN baseline | Implemented | Two-layer source-only GCN using edge structure, fixed CPU training budget, multiple seeds |
| CORAL-GCN adaptation | Implemented | Unsupervised Deep CORAL covariance alignment using target features/edges without target labels |
| Interactive Adaptation lab | Implemented | Web form to run GCN/CORAL-GCN, view mean ± std scores, calibration, protocol records, and diagnosis |
| Transfer diagnostic | Implemented | Paired target-test macro-F1 delta with a fixed margin; descriptive, not a significance test |
| Calibration and seed stability | Implemented | ECE, multiclass Brier, per-seed records, and mean ± sample standard deviation |
| Traceable CLI records | Implemented | Stage 1–5 descriptive audits, benchmarks, adaptation and temporal JSON records |
| Temporal graph contract | Implemented | Undirected timestamped edge events, static node features, shared node-space contracts, causal history access |
| Synthetic temporal domains | Implemented | Seeded shared-node source/target streams with periodic activity shift, feature noise and offset |
| Causal link-prediction study | Implemented | Chronological train/val/test steps, causal pair features, seeded negatives, temporal pair-logistic transfer model, target-supervised reference, ROC-AUC/AP metrics |
| Interactive Temporal lab | Implemented | View temporal domains, chronological split, edge-activity chart, link-prediction metrics, selection records, and protocol limits |
| Snapshot Temporal GCN | Implemented | Two-layer GCNConv encoder with learned symmetric pair decoder fusing causal pair features; seed-isolated CPU training |
| Neural temporal link-prediction study | Implemented | Fixed-epoch source-transfer and target-supervised neural reference, per-seed metrics, mean ± sample std aggregates, descriptive paired ROC-AUC gap |
| Interactive Neural temporal lab | Implemented | Stage 5 metrics, per-seed table, protocol/config, and explicit negative-result interpretation |
| Direct lab links / one-click launcher | Implemented | Bookmarkable `/?lab=...&seed=...` URLs, Overview quick links, Windows `Open-GraphShift-Lab.cmd` |
| Bilingual UI (English / 简体中文) | Implemented | Sidebar language switch, translated navigation / controls / charts / callouts / tables / methodology, `&lang=zh` URL pins Chinese |
| Bilingual documentation | Implemented | Promotional English README, web-first Chinese guide, bilingual screenshot set |
| Public repository release | Implemented | Public GitHub repository with topics, issue tracker, citation metadata and GitHub Actions CI configuration |
| CPU-only Docker image | Implemented | `Dockerfile`: Python 3.11 slim, pinned CPU PyTorch wheel installed first, non-root `appuser`, `EXPOSE 8501`, `HEALTHCHECK`, env-aware `PORT`; `.dockerignore` hides dev/data surfaces |
| Compose service | Implemented | `compose.yaml` builds the image, publishes `8501:8501`, mounts named `graphshift-data` volume for optional real-data caches, healthcheck + restart policy |
| Container CI | Implemented | `.github/workflows/docker.yml`: build image → run container → wait for `/_stcore/health` + HTTP 200 → import/language smoke check → logs + cleanup |
| Deployment guide | Implemented | Docker, Compose, Streamlit Community Cloud instructions and small CPU VM guidance in `docs/deployment.md`; honest no-public-URL boundary |
| Public GHCR image | Implemented | `ghcr.io/dezhi-research/graphshift-lab:latest`, `:v0.8.0`, `:sha-<12>`; published by GitHub Actions from `main` after container smoke gates |
| GitHub Release & changelog | Implemented | Tagged release `v0.8.0`, release notes, [CHANGELOG.md](CHANGELOG.md) covering Stages 1–8 |
| Community & security files | Implemented | [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md), [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md), bug/feature issue forms and PR template |
| PyGDA / external adaptation adapters | **Planned** | Not integrated; Stage 3 implements only the in-house GCN and CORAL-GCN |
| TGN / TGAT-style temporal memory networks | **Planned** | Stage 5 adds only a fixed-budget snapshot Temporal GCN with pair-feature fusion |
| Real-world event-stream validation | **Planned** | No real timestamped event dataset or production forecasting claim |

“Compatible” means the two dataset contracts define the same
node-classification schema. It is necessary for a meaningful direct transfer
experiment, not sufficient for positive transfer.

## Contents

- [Why GraphShift-Lab?](#why-graphshift-lab) · [Eight stages at a glance](#eight-stages-at-a-glance)
- [What is implemented](#what-is-implemented) · [Selected measured results](#selected-measured-results)
- [Bilingual web interface](#bilingual-web-interface) · [Quick start](#quick-start) · [Direct lab links](#direct-lab-links)
- [Deployment](#deployment) · [GHCR package](https://github.com/dezhi-research/GraphShift-Lab/pkgs/container/graphshift-lab) · [Release v0.8.0](https://github.com/dezhi-research/GraphShift-Lab/releases/tag/v0.8.0)
- [Graph and shift semantics](#graph-and-shift-semantics) · [Neural temporal link prediction (Stage 5)](#neural-temporal-link-prediction-stage-5) · [Reproducible CLI records](#reproducible-cli-records)
- [Project architecture](#project-architecture) · [Testing and linting](#testing-and-linting) · [Research integrity](#research-integrity)
- [Roadmap](#roadmap) · [Citation](#citation) · [License](#license)

## Selected measured results

These are actual local runs from the shipped configs. They are *descriptive
controlled simulations*, not a leaderboard or significance claim.

| Experiment | Primary metric | Result |
| --- | --- | --- |
| Stage 3 · Adaptation lab (controlled shift) | target-test macro-F1, mean ± sample std over seeds 7/17/27 | Source-only GCN **0.5089 ± 0.0691** · CORAL-GCN **0.6496 ± 0.0132** |
| Stage 3 · paired diagnosis | CORAL-GCN minus source-only GCN | **+0.1406** → descriptive `positive_transfer` with fixed margin 0.01 |
| Stage 4 · Temporal lab | target-test ROC-AUC / Average Precision | Source-temporal-logistic **0.6862 / 0.7553** · target-supervised reference 0.6611 / 0.7280 |
| Stage 5 · Neural temporal lab | target-test ROC-AUC, mean ± sample std | Source-transfer Temporal GCN **0.4996 ± 0.0101** · target-supervised reference **0.6191 ± 0.0344** |
| Stage 5 · paired neural gap | reference minus source transfer | **+0.1194 ± 0.0278** |

**The headline finding is a negative one:** on the default synthetic split the
Stage 4 engineered-feature source-transfer baseline (ROC-AUC 0.6862) beats the
Stage 5 neural source-transfer Temporal GCN (0.4996 ± 0.0101). Stage 5 reports
this directly in the lab and methodology. It is a property of this small fixed
budget and synthetic setup, not a general statement about neural temporal models.

## Bilingual web interface

No more all-English web UI. Use the **Language / 语言** selector in the sidebar to
switch the whole Streamlit interface between English and 简体中文. The switch
persists across pages in the session and translates:

- sidebar, navigation titles, page headers and hero;
- controls, buttons, spinners and validation messages;
- section headings, metric labels, table columns and expander labels;
- callouts, methodology, interpretation boundaries and footers;
- graph/chart labels, hover text and axis titles;
- Chinese Methodology with 12 sections (including the Stage 5 negative result).

You can also pin the language in a bookmarkable URL:
`/?lab=neural&lang=zh&seed=42` opens the Neural temporal lab in Chinese with seed
42. Use `lang=en` for English. The language setting is applied once from the URL,
so later sidebar changes are not overridden.

<p align="center">
  <img src="docs/images/dashboard-zh.png" alt="Chinese Overview with language selector and direct lab links" width="48%" />
  <img src="docs/images/neural-temporal-lab-zh.png" alt="Chinese Neural temporal lab with Temporal GCN metrics and negative-result callout" width="48%" />
</p>

*English and 简体中文 screenshots from the running app. The `English | 简体中文`
switch is visible at the top of every sidebar.*

## Project architecture

```text
GraphShift-Lab/
├── app.py                              # Streamlit entrypoint, shared sidebar, page navigation, ?seed handling
├── Open-GraphShift-Lab.cmd             # One-click Windows launcher (defaults to ?lab=neural)
├── Dockerfile                          # CPU-only Stage 7 image: non-root, EXPOSE 8501, HEALTHCHECK, PORT
├── compose.yaml                        # Docker Compose service with persistent optional data volume
├── .dockerignore                       # Keeps local environments, tests, docs and data out of the image
├── scripts/open_lab.ps1                # Starts server if needed, waits for health, opens direct lab URL
├── scripts/docker_healthcheck.py       # Stdlib-only container health probe for /_stcore/health
├── pages/
│   ├── 0_Overview.py                   # Stage 1 source/target observational dashboard
│   ├── 1_Domain_Compatibility.py       # Contract and compatibility details
│   ├── 2_Methodology.py                # Counts, shifts, adaptation protocol, diagnostics, limitations
│   ├── 3_Shift_Lab.py                  # Stage 2 controlled-shift and baseline laboratory
│   ├── 4_Adaptation_Lab.py             # Stage 3 GCN / CORAL-GCN adaptation laboratory
│   ├── 5_Temporal_Lab.py               # Stage 4 dynamic link-prediction laboratory
│   └── 6_Neural_Temporal_Lab.py        # Stage 5 neural Temporal GCN laboratory
├── graphshift/
│   ├── data/
│   │   ├── catalog.py                  # Dataset contracts and semantic schemas
│   │   ├── synthetic.py                # Seeded synthetic graphs with shared latent class centers
│   │   ├── repository.py               # PyG loading, normalization, disk/memory cache
│   │   └── validation.py               # Integrity and compatibility checks
│   ├── analysis/statistics.py           # Full-graph statistics and distributions
│   ├── visualization/
│   │   ├── transforms.py               # Sampling, layout, plot-ready data
│   │   └── plotting.py                 # Pure Plotly figure builders
│   ├── simulation/
│   │   ├── recipes.py                  # Typed shift recipes, validation, JSON loading
│   │   └── operations.py               # Seeded feature/edge/label operators and summaries
│   ├── models/
│   │   ├── baselines.py                # Majority and source-only logistic regression baselines
│   │   └── adaptation.py               # Two-layer GCN, Deep CORAL loss, seeded GCN/CORAL training
│   ├── evaluation/
│   │   ├── protocol.py                 # Split roles, leakage-safe fitting, metrics
│   │   ├── benchmark.py                # Traceable Stage 2 benchmark record assembly
│   │   ├── calibration.py              # ECE, Brier score, stable softmax probabilities
│   │   └── adaptation.py               # Multi-seed study, transfer diagnosis, Stage 3 record
│   ├── temporal/
│   │   ├── graphs.py                   # TemporalGraph contract and cross-domain compatibility
│   │   ├── synthetic.py                # Shared-node synthetic temporal domain generator
│   │   ├── splits.py                   # Strict chronological split and causal-history rules
│   │   ├── examples.py                 # Causal pair features and seeded negative sampling
│   │   ├── models.py                   # Feature-similarity and temporal pair-logistic predictors
│   │   ├── study.py                    # Stage 4 study protocol, metrics, transfer gap, JSON record
│   │   ├── neural.py                   # Stage 5 snapshot GCN, causal adjacency, training/prediction
│   │   └── neural_study.py             # Stage 5 seeds, aggregates, neural gap, JSON record
│   ├── graph_ops.py                    # Directed/undirected, loop, duplicate semantics
│   ├── config.py                       # Typed workspace configuration
│   ├── audit.py                        # Stage 1 descriptive audit record
│   ├── i18n.py                         # Bilingual English / 简体中文 catalog and locale helpers
│   ├── links.py                        # Direct lab link keys, pages, URL helpers
│   ├── seeding.py                      # Shared bounded seed validation
│   ├── ui.py                           # Streamlit-only presentation helpers
│   └── diagnosis/                      # Planned transfer-diagnosis extension point
├── configs/
│   ├── stage1.json                     # Default workspace configuration
│   ├── stage2_shift.json               # Default controlled target-shift recipe
│   ├── stage3.json                     # GCN/CORAL-GCN training budget, seeds, calibration/diagnosis config
│   ├── stage4.json                     # Temporal split, negative sampling, pair-model settings
│   └── stage5.json                     # Neural GCN budget, seeds, temporal split/sampling settings
├── experiments/
│   ├── run_stage1_audit.py             # Stage 1 descriptive audit CLI
│   ├── run_stage2_benchmark.py         # Stage 2 controlled-shift benchmark CLI
│   ├── run_stage3_adaptation.py        # Stage 3 multi-seed GCN/CORAL-GCN diagnostic CLI
│   ├── run_stage4_temporal.py          # Stage 4 cross-domain dynamic link-prediction CLI
│   └── run_stage5_neural.py            # Stage 5 neural temporal link-prediction CLI
├── examples/
│   ├── quickstart.py                   # Offline Stage 1 library example
│   ├── stage2_shift_demo.py            # Offline Stage 2 shift + evaluation example
│   ├── stage3_adaptation_demo.py       # Offline Stage 3 multi-seed adaptation example
│   ├── stage4_temporal_demo.py         # Offline Stage 4 temporal study example
│   └── stage5_neural_demo.py           # Offline Stage 5 neural temporal study example
├── tests/                              # Pytest suite
├── docs/architecture.md                # Data flow, invariants, extension points
├── docs/deployment.md                  # Docker, Compose, Streamlit Cloud, small VM deployment guide
├── docs/images/                        # Screenshots captured from the running app
├── README.zh-CN.md                     # Chinese web-first user guide
├── CITATION.cff                        # Machine-readable citation metadata
├── CHANGELOG.md                        # Stage 1–8 release and change history
├── CONTRIBUTING.md                     # Development, tests, integrity rules and PR checklist
├── SECURITY.md                         # Private vulnerability reporting and deployment notes
├── CODE_OF_CONDUCT.md                  # Contributor Covenant 2.1
├── .github/ISSUE_TEMPLATE/             # Bug report and feature request issue forms
├── .github/pull_request_template.md    # Integrity, tests and documentation checklist
├── assets/                             # Local CSS theme and SVG brand mark
├── .github/workflows/ci.yml            # Ruff + Pytest on Python 3.11
├── .github/workflows/docker.yml        # Container build + health/HTTP/import smoke workflow
│                                       # ...and GHCR publish on main after all smoke gates
├── pyproject.toml / requirements.txt
└── LICENSE                             # MIT
```

Data loading, statistics, shift operations, evaluation, plotting, and Streamlit
presentation are layered. `graphshift/analysis/`, `graphshift/simulation/`,
`graphshift/models/`, `graphshift/evaluation/`, and plotting transforms do not
import Streamlit. See [docs/architecture.md](docs/architecture.md) for the data
flow and invariants.

## Installation

Requirements: **Python 3.11**, a CPU is sufficient, and no CUDA or PyGDA
installation is required. Direct dependency pins validated for this release are
in `requirements.txt`; project metadata admits `torch>=2.7,<2.8` because
PyTorch 2.7.1 is the CPU wheel validated on the Windows 10 host used for this
build.

### Recommended reproducible setup

Run from the repository root.

```powershell
# Windows PowerShell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

# CPU-only PyTorch wheel avoids unused CUDA downloads on Linux/Windows.
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

```bash
# Linux / macOS
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

# macOS users may skip this CPU-index line and let requirements resolve torch.
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

To install test and lint tools as well:

```bash
python -m pip install -e ".[dev]"
```

If an alternative index or platform does not provide the pinned wheel, adapt
the version within the bounds declared in `pyproject.toml`. PyGDA is
deliberately not listed: Stages 1–2 neither import nor require it.

## Quick start

```bash
streamlit run app.py
```

Open the URL printed by Streamlit (by default `http://localhost:8501`). Launch
from the repository root so relative paths in `configs/stage1.json` resolve.

<a id="direct-lab-links"></a>

### Open a lab directly (bookmarkable links)

The Overview now starts with a **DIRECT ACCESS** row of one-click lab links, and
every lab has a bookmarkable root URL with a `lab` query parameter:

| Direct URL | Opens |
| --- | --- |
| `http://127.0.0.1:8501/?lab=shift` | Shift lab |
| `http://127.0.0.1:8501/?lab=adaptation` | Adaptation lab |
| `http://127.0.0.1:8501/?lab=temporal` | Temporal lab |
| `http://127.0.0.1:8501/?lab=neural` | Neural temporal lab (Stage 5) |

Add `&seed=42` to pin the workspace seed, for example
`http://127.0.0.1:8501/?lab=neural&seed=42`. The seed is applied once on the
first request, so later sidebar edits still work. Direct routes are convenience
redirects; they do not change any evaluation or leakage rule.

Add `&lang=zh` for a Chinese interface or `&lang=en` for English:
`http://127.0.0.1:8501/?lab=neural&lang=zh&seed=42`. You can also switch at any
time with the **Language / 语言** selector in the sidebar.

On Windows, double-click the repository's **`Open-GraphShift-Lab.cmd`** to
start Streamlit if it is not already running, wait for the health endpoint,
and open the Neural temporal lab in your default browser. To choose another
lab from a terminal:

```powershell
.\Open-GraphShift-Lab.cmd temporal
.\Open-GraphShift-Lab.cmd adaptation
.\Open-GraphShift-Lab.cmd neural
```

The launcher only uses the local virtual environment and a hidden Streamlit
process; edit `scripts/open_lab.ps1` if you need another port. These links are
local to a running server; a public hosted URL would require a hosting account
and is not claimed here.

What to try:

0. Use the **Language / 语言** selector at the top of the sidebar to switch the
   entire interface to 简体中文. Switch back to English at any time.
1. Keep **Synthetic Source** and **Synthetic Target** selected. Both are
   generated locally and need no download. Compatible synthetic presets share
   latent class-conditional feature centers, so equal class names have a shared
   feature meaning before any controlled shift.
2. Change **Random seed** in the sidebar. Synthetic samples, split masks,
   sampled views, and layouts change deterministically; the selection persists
   when you move between pages.
3. Scroll to zoom and drag to pan either graph in **Overview**. Hover a node
   for its original ID, class, and degree in the relevant view.
4. When a graph exceeds `max_plot_nodes`, its node-link panel shows a
   **Sampled subgraph** badge and reports shown versus total counts. The metric
   cards and distribution charts always describe the complete graph.
5. Select Cora, CiteSeer, or PubMed to inspect a real citation graph. The first
   successful load downloads through PyTorch Geometric Planetoid. Mixing real
   datasets, or a real dataset with synthetic data, normally fails compatibility
   checks and is not presented as a valid transfer benchmark.
6. Open **Shift lab** in the sidebar. The default recipe applies feature
   affine/noise shift, edge drop/add, and label noise. Inspect the summary and
   provenance, then compare **Unshifted target** and **Controlled shift** rows
   for both baselines across `source_test`, `target_val`, and `target_test`.
7. Expand **Inspect model selection and protocol record** to see that
   hyperparameters were selected on source validation only. Read the
   **Interpretation boundary** callout before drawing conclusions from scores.
8. Open **Adaptation lab** in the sidebar. Keep the default controlled-shift
   condition and click **Run adaptation experiment**. Inspect the mean ± std
   target-test macro-F1 for Source-only GCN and CORAL-GCN, the paired delta and
   descriptive transfer label, the aggregate metrics table, ECE/Brier values,
   and the per-seed/protocol expanders. Hyperparameters and epochs are fixed;
   target-test labels are used only after all models are fitted.
9. Open **Temporal lab** in the sidebar. It uses a dedicated shared-node
   synthetic temporal pair and the sidebar seed. Inspect source/target temporal
   domains, the chronological split, the edge-activity chart, link-prediction
   metrics for feature similarity, source-trained temporal logistic transfer,
   and the target-supervised reference, plus causal-pair-feature and selection
   expanders.
10. Open **Neural temporal lab** (or use `?lab=neural`) to run the Stage 5
    snapshot Temporal GCN. Inspect the negative-result callout, mean ± std
    target-test ROC-AUC, per-seed table, protocol/config expanders, and limits.

![Side-by-side source and target graph views with full-graph distributions](docs/images/graph-structure.png)

![The Shift lab with a controlled shift recipe and leakage-separated baseline scores](docs/images/shift-lab.png)

![Shift lab held-out baseline results and the interpretation boundary](docs/images/shift-lab-results.png)

![The Adaptation lab with GCN/CORAL-GCN multi-seed scores, calibration, transfer diagnosis, and protocol guardrails](docs/images/adaptation-lab.png)

![Adaptation lab held-out results, calibration table, protocol record, and interpretation boundary](docs/images/adaptation-lab-results.png)

![The compatibility page flags a Cora source against a synthetic target](docs/images/incompatible-pair.png)

Real dataset downloads may be unavailable on restricted networks. The loader
then shows an actionable error and the synthetic workspace remains usable. In
the build environment, PyG's built-in downloader timed out against
`github.com`, but the official `kimiyoung/planetoid` raw files were retrievable
from the jsDelivr mirror. Those files were staged in the git-ignored
`data/raw/` tree; PyG then processed them and all three real datasets loaded
through the repository. The repository itself continues to use standard PyG
Planetoid URLs. Live Planetoid tests are opt-in and skipped by default; adapter
behavior is covered offline by mocked Planetoid tensors and cache tests.

## Deployment

Stage 8 publishes the CPU-only image to GitHub Container Registry; Stage 7
provides the Dockerfile, Compose and deployment guide behind it. No hosting
account, uploaded data, API key or GPU is needed for the default synthetic demo.

### Pull the published image from GHCR

```bash
docker pull ghcr.io/dezhi-research/graphshift-lab:latest
docker run --rm --name graphshift-lab --publish 8501:8501 \
  ghcr.io/dezhi-research/graphshift-lab:latest
```

Published tags:

- `ghcr.io/dezhi-research/graphshift-lab:latest`
- `ghcr.io/dezhi-research/graphshift-lab:v0.8.0`
- `ghcr.io/dezhi-research/graphshift-lab:sha-<12>` (immutable commit tag)

The image is built on `ubuntu-latest` as **linux/amd64**. Package page:
<https://github.com/dezhi-research/GraphShift-Lab/pkgs/container/graphshift-lab>.

### Build locally in two commands

```bash
docker build --tag graphshift-lab:local .
docker run --rm --name graphshift-lab --publish 8501:8501 graphshift-lab:local
```

Open <http://127.0.0.1:8501/> (or add `?lang=zh&lab=neural&seed=42`). The image
uses Python 3.11 slim, installs the pinned CPU PyTorch wheel before the other
requirements, runs as non-root `appuser`, supports a custom `PORT`, and exposes a
`HEALTHCHECK` against `/_stcore/health`.

Or use Compose (persists optional real-data caches in a named volume):

```bash
docker compose up --build
```

The GitHub Actions **Container** workflow (`.github/workflows/docker.yml`) builds
the image, starts the container, waits for a healthy `/_stcore/health` plus HTTP
200 root response, runs an import/bilingual smoke check inside the image, prints
logs on failure, and always cleans up the container. On pushes/manual dispatch
from `main` only, it then logs in with `GITHUB_TOKEN` (`packages: write`) and
publishes `latest`, `v<pyproject version>` and `sha-<12>` to GHCR. Pull requests
build and smoke-test only; they never publish.

**Deployment guide:** [docs/deployment.md](docs/deployment.md) covers Docker,
Compose, Streamlit Community Cloud and small CPU VM/container hosts. A public
hosted Streamlit URL is **not** included yet: creating one requires a hosting
account or server, so the repository honestly distinguishes “public repo and
portable package” from “live hosted demo”. Docker was not available in the local
Windows verification VM; the build/smoke path is verified in hosted GitHub
Actions instead.

## Controlled shifts and evaluation

### Shift recipes

`ShiftRecipe` is a frozen dataclass with a name, bounded seed, and optional
typed operators:

- **Feature shift:** `x' = scale * x + offset + N(0, noise_std²)` on all target
  features. `scale > 0`, `noise_std >= 0`.
- **Edge shift:** `drop_fraction` and `add_fraction` of the original canonical
  edge count, rounded half up. Dropped edges are sampled without replacement.
  Added edges are sampled uniformly from non-edges of the original graph, so
  dropped edges are never re-added and
  `shifted_edges = base_edges - dropped + added`. Insufficient non-edges raise
  a descriptive error.
- **Label noise:** `flip_fraction` of nodes are chosen without replacement and
  assigned uniformly to a different class. Requires at least two classes.

Operators run in the order features → edges → labels, each with an independent
local RNG stream derived from the recipe seed. The input target is never
mutated. The returned `ShiftedTarget` carries the new bundle, exact recipe, and
`ShiftSummary` (base/shifted edges, dropped/added edges, flipped labels,
whether features changed). The default recipe is in
`configs/stage2_shift.json`.

### Baselines and leakage-separated protocol

Two non-neural, source-only sanity baselines are implemented:

- `majority_class`: selects the source-train majority class, computes its
  source-validation macro-F1, then refits the constant on source train +
  validation.
- `logistic_regression`: fits `StandardScaler` + multinomial logistic regression
  for each candidate `C ∈ {0.01, 0.1, 1, 10}` on source train, selects the best
  source-validation macro-F1 (ties keep the earlier grid entry; with the default
  ascending grid this is the more regularized value),
  then refits scaler and classifier on source train + validation.

The protocol `source_only_v1` is explicit:

1. Fit and select using **source** data only. `baseline.fit` receives only the
   source `Data` object and source class count.
2. Refit on `source_train + source_val` after selection.
3. Only then score `source_test`, `target_val`, and `target_test`.
   `target_val` is diagnostic only and is not used for selection; `target_test`
   labels are read for final metrics only. No target label or target feature
   enters baseline fitting or model selection.
4. Report accuracy, balanced accuracy (mean recall over classes present in true
   labels), macro-F1 over the fixed schema, per-class F1, support, and a
   confusion matrix.

Use the library directly:

```python
from graphshift.config import load_config
from graphshift.data import DatasetRepository, load_domain_pair
from graphshift.evaluation import evaluate_baselines
from graphshift.simulation import apply_shift, load_shift_recipe

config = load_config("configs/stage1.json")
recipe = load_shift_recipe("configs/stage2_shift.json")
repository = DatasetRepository(raw_dir=config.raw_dir, cache_dir=config.cache_dir)
pair = load_domain_pair(config.source, config.target, seed=config.seed, repository=repository)

shifted = apply_shift(pair.target, recipe)
report = evaluate_baselines(pair.source, shifted.bundle, fit_seed=config.seed)
for baseline in report.baselines:
    print(baseline.baseline, baseline.metrics["target_test"].macro_f1)
```

Run the complete offline Stage 2 example:

```bash
python examples/stage2_shift_demo.py
```

The scores describe this controlled simulation with non-neural baselines only.
They are not evidence that a graph domain-adaptation method works or that
positive transfer occurs. Stage 2 trains no adaptation algorithm and reports no
transfer-gain verdict.

## Graph adaptation and transfer diagnostics

Stage 3 keeps the same web-first workflow and adds two graph-aware methods:

- **Source-only GCN:** a two-layer `GCNConv` encoder/classifier trained with
  cross-entropy on source-train nodes; target features/edges are used only for
  inference.
- **CORAL-GCN:** the same two-layer GCN trained with source cross-entropy plus
  a `coral_weight`-scaled Deep CORAL penalty between source and target
  penultimate-feature covariances. Target nodes contribute unlabeled features
  and edges only.

Features are standardized using source-train statistics. Every configured seed
trains each algorithm for the configured fixed number of epochs and uses the
final model; there is no target-validation or target-test-driven checkpoint or
hyperparameter selection. `configs/stage3.json` sets hidden size, epochs,
learning rate, weight decay, dropout, CORAL weight, seeds, ECE bins, and the
transfer margin. `fit_gcn` receives target features/edges separately from
labels, uses local seed-isolated RNG state, and restores global RNG state.

For each method and split (`source_test`, `target_val`, `target_test`) the study
reports mean ± sample standard deviation across seeds for macro-F1, accuracy,
balanced accuracy, ECE (equal-width confidence bins), and multiclass Brier
score. Target validation is diagnostic only. After every seed for every method
has been fitted, target-test labels are read for final metrics, calibration,
and descriptive diagnosis only.

The transfer diagnostic is the paired target-test macro-F1 difference
`CORAL-GCN - source-only GCN` across the same seeds. With the configured
`transfer_margin`, mean delta > margin is labelled `positive_transfer`, mean
delta < -margin `negative_transfer`, otherwise `no_clear_change`. This is a
fixed descriptive rule, not a significance test, p-value, or general
adaptation-success claim.

With the default synthetic pair, controlled shift, 3 seeds, 120 epochs, and
hidden size 32, an actual local run produced:

| Method | Target-test macro-F1 (mean ± sample std) | Target-test ECE |
| --- | ---: | ---: |
| Source-only GCN | 0.5089 ± 0.0691 | 0.3932 ± 0.0735 |
| CORAL-GCN | 0.6496 ± 0.0132 | 0.2583 ± 0.0299 |

The paired mean delta was `+0.1406`, labelled `positive_transfer` under the
default 0.01 margin. These are descriptive scores for one controlled synthetic
simulation with two specific models and are not evidence of general adaptation
success or a significance result.

Library usage mirrors the web flow:

```python
from graphshift.config import load_config
from graphshift.data import DatasetRepository, load_domain_pair
from graphshift.evaluation import load_stage3_config, run_adaptation_study
from graphshift.simulation import load_shift_recipe

config = load_config("configs/stage1.json")
stage3 = load_stage3_config("configs/stage3.json")
recipe = load_shift_recipe("configs/stage2_shift.json")
repo = DatasetRepository(raw_dir=config.raw_dir, cache_dir=config.cache_dir)
pair = load_domain_pair(config.source, config.target, seed=config.seed, repository=repo)
report = run_adaptation_study(pair.source, pair.target, stage3, shift_recipe=recipe)
print(report.diagnosis.label, report.diagnosis.mean_delta)
```

Run the complete offline example:

```bash
python examples/stage3_adaptation_demo.py
```

PyGDA and other external adaptation libraries are **Planned** and are not
integrated. Stage 3 covers only the in-house GCN/CORAL-GCN comparison.

## Cross-domain dynamic link prediction

Stage 4 adds a dedicated **Temporal lab**. The synthetic Temporal Source and
Temporal Target domains share a 48-node identity space and 8-dimensional node
feature schema, while activity phase, feature noise, and feature offset differ.
Each domain has 24 time steps with 20 undirected edge events per step.

The temporal contract and protocol are deliberately causal and leakage-resistant:

1. **Chronological split:** warmup step `0` is history only; steps `1–13` train,
   `14–18` validate, and `19–23` test. Time steps never overlap or shuffle.
2. **Causal history:** pair features for predicting edges at time `t` use only
   edges with timestamp strictly less than `t`. No current or future edge is
   visible to feature construction.
3. **Seeded negatives:** per time step, negative pairs are sampled without
   replacement from pairs absent from history plus current edges, using a local
   generator. The same pairs are used across compared predictors.
4. **Causal pair features:** feature cosine, negative L2 distance, common
   neighbors, Jaccard, Adamic-Adar, preferential attachment, and exponentially
   recency-weighted interaction.
5. **Models:** zero-shot feature similarity, a source-trained and source-selected
   temporal pair-logistic transfer model, and a target-supervised reference
   trained/selected on target train/val links. The target reference is an
   explicit reference bound, **not an unsupervised adaptation method**.
6. **Target-test isolation:** target-test edges are sampled and scored only after
   all models are fitted and selected. Metrics are ROC-AUC, average precision,
   accuracy at threshold 0.5, and F1 at 0.5.

Actual default local run (`configs/stage4.json`, seeds as configured):

| Predictor | Target-test ROC-AUC | Target-test AP |
| --- | ---: | ---: |
| Feature similarity (zero-shot) | 0.4899 | 0.5487 |
| Source-trained temporal logistic | 0.6862 | 0.7553 |
| Target-supervised reference | 0.6611 | 0.7280 |

The descriptive target-test ROC-AUC gap (reference minus source transfer) was
`-0.0251`. A negative gap means source transfer had higher ROC-AUC on this
particular synthetic split; it does not show that adaptation is unnecessary or
that either predictor generalizes. This is not a significance test, causal
effect, or production forecasting claim. Stage 4 uses hand-crafted causal pair
features and a linear model, not a neural temporal graph network.

![Temporal lab: shared-node temporal domains, chronological split, and link-prediction diagnostics](docs/images/temporal-lab.png)

![Temporal lab: target-test link-prediction metrics, selection records, and interpretation boundary](docs/images/temporal-lab-results.png)

`configs/stage4.json` controls the seed, split boundaries, warmup, negatives per
positive, negative-sampling seed, recency decay, logistic `C` grid, and maximum
iterations. The library exposes temporal graph contracts, synthetic generation,
chronological splits, causal pair features, seeded examples, and the complete
study/report from `graphshift.temporal`.

## Neural temporal link prediction (Stage 5)

Stage 5 adds the **Neural temporal lab**. It uses the same dedicated synthetic
shared-node temporal pair and strict chronological split as Stage 4, but adds
two neural models: a source-transfer Temporal GCN and a target-supervised
Temporal GCN reference. The target reference trains on target train links and is
**not an unsupervised adaptation method**.

Architecture and protocol:

- **Causal snapshot encoder:** for each prediction time `t`, build a bidirectional
  history adjacency from only edges with timestamp `< t`; encode all nodes with
  two `GCNConv` layers (`ReLU`, dropout).
- **Pair decoder:** concatenate elementwise product, absolute difference, and
  sum of the two endpoint embeddings, plus the seven standardized Stage 4
  causal pair features, then apply an MLP to produce a link logit.
- **Fixed budget, seeds 7/17/27:** 80 epochs, hidden size 16, learning rate 0.01,
  weight decay 0.0005, dropout 0.2, Adam/BCEWithLogits on CPU. Every seed uses
  the final epoch; no validation-based early stopping or checkpoint selection.
- **Target-test isolation:** all source and target models for all seeds are
  fitted before target-test examples are constructed and scored. The target
  train split, negatives, pair feature normalization and history rule remain
  causal exactly as in Stage 4.
- **Aggregation:** ROC-AUC, average precision, accuracy at 0.5, and F1 at 0.5;
  mean ± sample standard deviation across seeds. The paired gap is per-seed
  target-reference minus per-seed source-transfer target-test ROC-AUC.

Default local run (`configs/stage5.json`, seed 42):

| Neural predictor | Target-test ROC-AUC | Target-test AP |
| --- | ---: | ---: |
| Temporal GCN · source transfer | 0.4996 ± 0.0101 | 0.5891 ± 0.0209 |
| Temporal GCN · target-supervised reference | 0.6191 ± 0.0344 | 0.6729 ± 0.0426 |

Paired target-test ROC-AUC gap: `+0.1194 ± 0.0278`.

**Negative result, reported explicitly:** on the default split the Stage 4
source-transfer pair-logistic baseline achieved target-test ROC-AUC `0.6862`,
whereas the Stage 5 neural source-transfer model is `0.4996 ± 0.0101`. The
Temporal GCN with pair-feature fusion does **not** improve over the
engineered-feature linear baseline on this small synthetic setup. This is a
useful negative result for this setup, not evidence against neural temporal
models in general. Stage 5 is a snapshot GCN, not TGN/TGAT-style temporal
memory; no production forecasting claim is made.

![Neural temporal lab: Stage 5 Temporal GCN setup, metrics, and negative-result callout](docs/images/neural-temporal-lab.png)

![Neural temporal lab: per-seed neural metrics and interpretation boundary](docs/images/neural-temporal-lab-results.png)

Direct access: `/?lab=neural` opens this lab; add `&seed=42` to pin the
workspace seed. Use `Open-GraphShift-Lab.cmd` for a one-click local launch.

`configs/stage5.json` stores generator seed, chronological split, negative
sampling, neural seeds, hidden channels, epochs, learning rate, weight decay,
and dropout. The neural study is exposed through `graphshift.temporal` classes
`TemporalGCNLinkModel`, `Stage5Config`, `run_stage5_study`, and
`build_stage5_record`.

## Reproducible CLI records

### Stage 1 descriptive audit

```bash
python experiments/run_stage1_audit.py \
  --config configs/stage1.json \
  --seed 42 \
  --output experiments/results/stage1-audit.json
```

The record includes config, runtime versions, dataset provenance, full
statistics, distributions, integrity/compatibility results, and explicitly
marks that Stage 1 performs no model training or performance measurement.

### Stage 2 controlled-shift benchmark

```bash
python experiments/run_stage2_benchmark.py \
  --config configs/stage1.json \
  --shift-config configs/stage2_shift.json \
  --output experiments/results/stage2-benchmark.json
```

The Stage 2 record contains the config snapshot, shift recipe, exact shift
summary, base source/target summaries, compatibility verdict, both unshifted
and shifted evaluation reports (per-split metrics, per-baseline selection
records, protocol fields), and runtime versions. Generated records are ignored
by Git; `experiments/results/` is created on demand. `--fit-seed`,
and `--skip-unshifted` are supported by the benchmark CLI; source and target
are set in the workspace config file.

With the default settings, an actual local run during verification produced:

| Baseline | Target-test macro-F1, unshifted | Target-test macro-F1, shifted |
| --- | ---: | ---: |
| Majority class | 0.1085 | 0.1212 |
| Logistic regression | 0.9633 | 0.8739 |

Those values are descriptive measurements from the stated seeds on synthetic
data, not a benchmark claim or evidence of adaptation effectiveness.

### Stage 3 adaptation diagnostic

```bash
python experiments/run_stage3_adaptation.py \
  --config configs/stage1.json \
  --stage3-config configs/stage3.json \
  --shift-config configs/stage2_shift.json \
  --output experiments/results/stage3-adaptation.json
```

The Stage 3 record contains the workspace/config snapshots, condition, shift
recipe/summary (or nulls for `--unshifted`), compatibility checks, runtime
versions, source/base-target summaries, and a report with per-seed metrics,
calibration, aggregates, protocol fields, and the paired transfer diagnosis.
`--seeds 7,17,27` overrides configured seeds and `--unshifted` evaluates the
target without applying the shift recipe.

Actual default-run output during verification:

```text
source_only_gcn: target_test macro_f1=0.5089 ± 0.0691, ece=0.3932 ± 0.0735
coral_gcn: target_test macro_f1=0.6496 ± 0.0132, ece=0.2583 ± 0.0299
transfer diagnosis (macro_f1 on target_test): positive_transfer (mean paired delta=+0.1406, margin=0.0100)
```

These are descriptive multi-seed scores on the selected controlled synthetic
simulation, not a significance test or evidence of general adaptation success.

### Stage 4 temporal link-prediction study

```bash
python experiments/run_stage4_temporal.py \
  --config configs/stage4.json \
  --output experiments/results/stage4-temporal.json
```

The Stage 4 record contains temporal domain specs/summaries, seeds, chronological
split steps, compatibility checks, protocol text, causal pair-feature names,
per-predictor metrics and selection records, and the descriptive ROC-AUC gap.
`--seed` overrides the temporal generator seed. A default local run reproduced
the measured values in the table above.

### Stage 5 neural temporal study

```bash
python experiments/run_stage5_neural.py \
  --config configs/stage5.json \
  --output experiments/results/stage5-neural.json
```

The Stage 5 record contains temporal domain specs/summaries, chronological split
steps, neural configuration/seeds, per-seed final losses, per-split metrics,
mean ± sample std aggregates, protocol text, and the paired neural gap. `--seed`
overrides the generator seed. All Stage 5 models run on CPU.

## Configuration

`configs/stage1.json` contains:

| Key | Default | Meaning |
| --- | --- | --- |
| `source` | `synthetic-source` | Dataset key for the source domain |
| `target` | `synthetic-target` | Dataset key for the target domain |
| `seed` | `42` | Bounded non-negative seed for generation, sampling, layout, and baseline fitting |
| `max_plot_nodes` | `500` | Node budget for node-link views; never used to estimate full statistics |
| `raw_dir` | `data/raw` | PyG download root, relative to the process working directory |
| `cache_dir` | `data/cache` | Normalized tensor cache root |

`configs/stage2_shift.json` defines the default recipe: feature offset `0.3`,
scale `0.9`, noise std `0.12`; edge drop `0.15`, add `0.1`; label-noise flip
`0.05`; recipe seed `43`. Unknown/missing fields, invalid fractions, non-finite
values, negative seeds, and identity-only recipes are rejected. Stage 2
recipes also have a validated JSON parser for user-supplied files.

`configs/stage3.json` sets the GCN/CORAL-GCN training budget and study settings:
`hidden_channels=32`, `epochs=120`, `learning_rate=0.01`, `weight_decay=0.0005`,
`dropout=0.5`, `coral_weight=0.5`, `seeds=[7, 17, 27]`, `transfer_margin=0.01`,
and `ece_bins=10`. Unknown fields, empty/duplicate/too-many seeds, invalid
training values, and negative margins are rejected.

`configs/stage4.json` controls the temporal study: generator seed 42, split
`train_end=14`, `val_end=19`, `warmup=1`, `negatives_per_positive=1`,
`negative_seed=7`, `recency_decay=3.0`, logistic `C` grid
`[0.01, 0.1, 1.0, 10.0]`, and `max_iter=2000`. Invalid split orders, negative
seeds/ratios, non-positive decay, malformed JSON, and unknown fields are
rejected.

`configs/stage5.json` controls the neural study: generator/split/sampling fields
match Stage 4, with `seeds=[7,17,27]`, `hidden_channels=16`, `epochs=80`,
`learning_rate=0.01`, `weight_decay=0.0005`, and `dropout=0.2`. Invalid seeds,
split ordering, negative sampling settings, malformed JSON, and unknown fields
are rejected. The pair-feature fusion decoder always uses the seven causal pair
features described above.

## Graph and shift semantics

- **Duplicates:** structural calculations run on a simple canonical edge set;
  parallel edges never inflate counts.
- **Undirected graphs:** `(u, v)` and `(v, u)` are one unordered edge;
  `edge_index` stores both arcs for PyG convention. Built-in datasets use this
  mode.
- **Directed graphs:** `(u, v)` and `(v, u)` are distinct arcs; total degree is
  in-degree plus out-degree and both means are in `GraphStatistics`.
- **Self-loops:** excluded by every built-in contract. If explicitly retained,
  a loop contributes two to total degree and its node pair to the density
  denominator.
- **Density:** `m / (n(n-1)/2)` for simple undirected graphs,
  `m / (n(n-1))` for loop-free directed graphs; denominators include `n`
  diagonal pairs when self-loops are allowed.
- **Empty/tiny graphs:** empty inputs return zero statistics and empty degree
  distributions; a single node, edge-less graphs, and three-node synthetic
  graphs are tested.
- **Sampling versus statistics:** metric cards and distribution charts always
  use the complete graph. Node-link views use a seeded breadth-first snowball
  (continuing across components if needed), induced edges, and degrees
  recomputed inside the shown subgraph. This view favors locally connected
  structure and is not a representative sample for estimation.
- **Shared synthetic meaning:** compatible synthetic presets use the same
  `latent_seed=7` for class-conditional feature centers. The domain seed still
  controls samples, noise, edges, masks, and layout; the feature schema is
  `synthetic-gaussian-16-v2`.
- **Cache:** normalized tensors are cached under `data/cache/v2/` with atomic
  replacement and isolated clones returned to callers.

## Research integrity

- Stage 1 is observational. Stage 2 trains non-neural source-only baselines.
  Stage 3 trains an in-house source-only GCN and CORAL-GCN for controlled
  simulations; neither claims general adaptation effectiveness.
- Target-test labels never enter baseline/GCN/CORAL fitting or hyperparameter
  selection. Target validation is diagnostic only and is not used for model
  selection. In Stage 3, every model for every seed is fitted before target-test
  labels are read for final metrics, calibration, and diagnosis.
- The transfer label is a fixed-margin paired mean-delta description after all
  models are frozen. It is not a significance test, causal claim, or
  general-purpose transfer predictor.
- Temporal pair features use only edges with timestamp strictly earlier than the
  predicted time. Target-test temporal edges are sampled and scored only after
  all temporal models are fitted/selected; negatives use seeded local generators.
- The target-supervised temporal reference is an upper-bound reference, not an
  adaptation method. The cross-domain ROC-AUC gap is descriptive, not a
  significance test or forecasting claim.
- Stage 5 neural snapshots use only edges with timestamp strictly earlier than
  the predicted time; all neural models for all seeds are fitted before
  target-test examples are constructed. Fixed-epoch final weights are used with
  no validation-based checkpoint selection.
- The Stage 5 default neural source-transfer model underperforms the Stage 4
  pair-logistic baseline on target-test ROC-AUC. This is a small synthetic
  negative result, not evidence against neural temporal models in general.
- Schema compatibility is necessary but not sufficient for positive transfer.
- Shift recipes are controlled interventions on synthetic/selected domains, not
  causal models of real-world distribution shift. Shared synthetic latent
  centers are a benchmark design choice, not a claim about real label/feature
  semantics.
- Seeds are explicit; local generators avoid consuming global RNG state; cache
  versions, config snapshots, recipes, selection records, runtime versions, and
  timestamps are recorded in CLI outputs.
- No fabricated metrics, experiment tables, benchmark claims, or citations.

## Testing and linting

The default suite is offline:

```bash
ruff check .
ruff format --check .
pytest
```

It covers synthetic generation (including shared latent centers and seed
reproducibility), the loading interface, validation, mocked Planetoid
normalization, disk/memory caching, source/target storage isolation, node/edge
statistics, degree/class distributions, directed/self-loop/duplicate rules,
empty and small graphs, visualization conversion, breadth-first sampling and
layout determinism, compatibility checks, controlled shift recipes/operators,
Majority/logistic baselines, leakage-separated protocol behavior, the audit and
Stage 2/Stage 3 CLIs, GCN and CORAL-GCN training/seed determinism, ECE/Brier
calibration, multi-seed aggregation and transfer diagnosis, target-test-label
isolation for neural training, and Streamlit `AppTest` coverage of Overview,
reference pages, Shift lab, Adaptation lab, and Temporal lab. Stage 4 tests cover
temporal graph validation, shared-node synthetic generation, chronological
splits, causal pair features (future-edge perturbation invariance), seeded
negative sampling, temporal pair-logistic selection, link-prediction metrics,
target-test isolation, and JSON record assembly. Stage 5 tests cover causal
history adjacency, snapshot Temporal GCN shapes/training/prediction, RNG
restoration, seed reproducibility, mean ± sample std aggregation, neural
target-test isolation, config validation, JSON record assembly, direct-link
mapping, and Streamlit `AppTest` coverage of the Neural temporal lab.
Stage 6 tests cover English/Chinese catalog completeness, sidebar language
toggle, Chinese Overview / Methodology / Shift / Adaptation / Temporal/ Neural
temporal lab rendering, translated charts/controls/tables, and `localize`
fallback behavior.
Stage 7 tests cover the Dockerfile's CPU install, non-root user, health and
`PORT` contract, `.dockerignore`, Compose service/volume, Container workflow
smoke gates, deployment guide claims and the stdlib container healthcheck
against an ephemeral HTTP server.
Stage 8 tests cover GHCR login/publish gates and main-only conditions, versioned
image tags, community/contributing/security/conduct files, Issue Forms, PR
template, changelog, release references and prebuilt-image deployment docs.

Live Planetoid tests are opt-in because they download real data:

```powershell
$env:GRAPHSHIFT_RUN_NETWORK_TESTS = "1"
# Optional: reuse already-staged Planetoid raw files instead of downloading.
$env:GRAPHSHIFT_RAW_DIR = "data/raw"
pytest -m network
```

```bash
GRAPHSHIFT_RUN_NETWORK_TESTS=1 GRAPHSHIFT_RAW_DIR=data/raw pytest -m network
```

GitHub Actions (`.github/workflows/ci.yml`) runs Ruff lint/format checks and
the offline Pytest suite on Python 3.11 with CPU PyTorch. It does not run the
network-marked tests.

### Stage 8 verification record

Verified before delivery on Windows 10 with Python 3.11.18, CPU-only PyTorch
2.7.1, and the pinned direct dependencies:

- `ruff check .` — all checks passed.
- `ruff format --check .` — all project files formatted.
- `pytest -q` — **280 passed, 3 skipped**; the skips are the opt-in live
  Planetoid tests.
- Live adapter tests — **3 passed** for real Cora, CiteSeer, and PubMed raw
  files staged from the official Planetoid mirror and processed by PyG.
- `python experiments/run_stage3_adaptation.py ...` — wrote the actual Stage 3
  diagnostic record and printed the measured default-run scores shown above.
- `python experiments/run_stage4_temporal.py ...` — wrote the actual Stage 4
  temporal record and printed the measured target-test link-prediction metrics.
- `python experiments/run_stage5_neural.py ...` — wrote the actual Stage 5
  neural record and printed the measured mean ± sample std target-test metrics.
- `streamlit run app.py` — served successfully; headless Chrome checks
  exercised Overview, Shift lab, Adaptation lab, the Adaptation form submit,
  Temporal lab, Neural temporal lab, direct `/?lab=...&seed=...` links, quick
  launch row, the **English → 简体中文** sidebar toggle, Chinese navigation and
  page content, `&lang=zh` direct links, inspection expanders, results tables,
  navigation/state retention, and the incompatible-pair guard.
- Container workflow — GitHub Actions builds the CPU-only image, starts the
  container, waits for `/_stcore/health` + HTTP 200, runs the import/bilingual
  smoke check, and removes the container. Local Docker is not installed in the
  Windows verification VM; the hosted container result is the evidence.
  On `main`, after the smoke gates pass, the workflow publishes `latest`,
  `v0.8.0` and a `sha-<12>` tag to
  `ghcr.io/dezhi-research/graphshift-lab`; PR builds never publish. The public
  tags are verifiable through the GHCR registry without repository credentials.
- `pip check` — no broken requirements.

These checks validate the software path and the stated controlled simulations
only. They are not a significance result, model-quality, or general adaptation
claim.

## Roadmap

| Stage | Status | Scope |
| --- | --- | --- |
| **Stage 1** | Implemented | Data interface, schema checks, observational statistics, interactive comparison, descriptive audit |
| **Stage 2** | **Implemented in this repository** | Typed controlled-shift recipes and provenance, Majority/logistic non-neural baselines, leakage-separated source-only evaluation, interactive Shift lab, Stage 2 benchmark record |
| **Stage 3** | **Implemented in this repository** | In-house two-layer GCN and CORAL-GCN, multi-seed CPU study, ECE/Brier calibration, fixed-margin paired transfer diagnosis, interactive Adaptation lab |
| **Stage 4** | **Implemented in this repository** | Shared-node synthetic temporal domains, strict chronological causal splits, temporal pair features and negative sampling, source-transfer temporal logistic and target-supervised reference, Temporal lab and JSON record |
| **Stage 5** | **Implemented in this repository** | Causal snapshot Temporal GCN with pair-feature fusion, fixed-budget seeds, source-transfer + target-supervised neural reference, mean ± std aggregates, Neural temporal lab, negative-result record |
| **Stage 6** | **Implemented in this repository** | English / 简体中文 web UI switch, translated controls/charts/callouts/methodology, `&lang=zh` URL support, promotional bilingual README, public repository release |
| **Stage 7** | **Implemented in this repository** | CPU-only Dockerfile, Compose service, stdlib container healthcheck, GitHub Actions Container build/HTTP/import smoke workflow, bilingual deployment guide and local/portable launch paths |
| **Stage 8** | **Implemented in this repository** | Public GHCR CPU image (`latest`, `v0.8.0`, `sha-<12>`), GitHub Release v0.8.0, changelog, contributing/security/conduct docs, issue forms and PR template |

PyGDA or external adaptation adapters, TGN/TGAT-style temporal memory networks,
real-world event-stream validation, a managed public hosted Streamlit URL, and
statistical significance testing of transfer remain **Planned** and are not
implemented. Direct links work against a locally running server; Docker and
deployment files and a public GHCR image are provided, but no public hosted
Streamlit URL is claimed.

## Known limitations

- Stage 3 integrates only an in-house two-layer GCN and CORAL-GCN; PyGDA or
  external adaptation adapters and other neural encoders are not implemented.
- Stage 2 Majority/logistic baselines use node features only and ignore graph
  edges. Stage 3 GCN/CORAL-GCN use edges but require undirected, loop-free graph
  contracts; directed inputs are rejected by the Adaptation lab/CLI.
- Transfer diagnosis is a fixed-margin paired mean-delta rule for one selected
  condition and seed set; it is not a significance test, causal claim, or
  general transferability predictor.
- GCN/CORAL-GCN use a fixed training budget with no early stopping or
  hyperparameter search; results may change with a different budget.
- Stage 4 temporal analysis is limited to synthetic shared-node, undirected event
  streams with static node features, 24 aligned time steps, one negative per
  positive, hand-crafted causal pair features, and linear predictors. Neural
  temporal graph networks beyond the Stage 5 snapshot GCN and real timestamped
  event logs are not covered.
- The target-supervised temporal reference is not an adaptation method; the
  source-transfer vs reference ROC-AUC gap is one descriptive sample, not a
  significance test or forecasting result.
- Stage 5 uses a small fixed CPU training budget and a two-layer snapshot
  Temporal GCN with hand-crafted pair features, not a TGN/TGAT-style temporal
  memory network. On the default split its source-transfer target-test ROC-AUC
  (0.4996 ± 0.0101) underperforms the Stage 4 pair-logistic baseline (0.6862);
  this is a small synthetic negative result, not a general neural limitation.
- CPU/BLAS floating-point differences across operating systems can move the last
  decimal digits of neural metrics. The Stage 5 tables above come from the
  Windows verification run; Linux CI produced tiny variations in the
  target-reference mean/std. Tests assert metric invariants rather than pinning
  OS-specific neural floats.
- The one-click launcher and direct links require the local `.venv` and a
  running local Streamlit server. They are not a public hosted deployment;
  setting up a hosted URL needs an external hosting account/configuration.
- Docker is not installed in the local Windows verification VM, so the image is
  built and smoke-tested by the hosted GitHub Actions **Container** workflow;
  local `docker build` was not executed here. The image is CPU-only; GPU models
  and multi-user production hardening are out of scope.
- Streamlit Community Cloud instructions require a hosting-account sign-in and
  are not configured or verified in this release. There is no maintainer-owned
  public demo URL yet.
- The published GHCR image is built for `linux/amd64` only. No Docker Hub mirror,
  multi-architecture image, signed-image supply-chain attestation, or hosted
  Streamlit demo is provided.
- The synthetic generator supports simple graphs with at most 1,500 nodes and
  enumerates candidate node pairs in memory. Edge/label operators reject
  impossible requests (e.g. adding more non-edges than exist) with descriptive
  errors.
- Controlled shifts are simulations, not causal or realistic shift models;
  results on synthetic presets do not establish behavior on real domains.
- Real dataset coverage is limited to PyG Planetoid Cora, CiteSeer, and PubMed.
  They need network on first download; PyG's `github.com` downloader timed out
  in the verification network, while staging official raw files from a mirror
  resolved local loading. No dataset files are redistributed here.
- Built-in graph contracts are simple, undirected, unweighted, and loop-free.
  Directed statistics work on custom `Data`, but node-link views omit
  arrowheads and no directed preset is exposed.
- The UI ships English and Simplified Chinese. Raw JSON fields, code identifiers,
  dataset schema IDs and model metric keys remain in English technical form;
  translations can drift if new copy is added without updating the bilingual
  catalog/tests. CI does not run browser end-to-end tests.
- Python is restricted to 3.11 and PyTorch to the 2.7 series for the validated
  CPU dependency set; GPU execution is not implemented or tested.

## Contributing

Contributions are welcome through focused issues or pull requests:

1. Open an issue describing the scientific or usability problem before a large
   change. Keep Stage 6 claims proportional: fixed-margin diagnostics,
   controlled-simulation scores, and the neural negative result are not evidence
   of general adaptation or forecasting success.
2. Branch from the main line, keep changes small and typed, and preserve the
   separation between data, simulation, evaluation, visualization, and UI.
3. Add deterministic tests for new behavior, including invalid-input and
   small-graph cases. Do not add tests requiring network access to the default
   suite; mark them `network`.
4. Run `ruff check .`, `ruff format --check .`, and `pytest`.
5. Never commit downloaded datasets, model weights, secrets, or generated local
   caches. Mark future features as **Planned** and update the methodology/README.

Please respect third-party licenses. PyTorch, PyTorch Geometric, Streamlit,
Plotly, NetworkX, NumPy, Pandas, and Scikit-learn are used under their
respective licenses; Planetoid datasets are obtained through PyTorch Geometric
on first use and are not redistributed here.

## Citation

If GraphShift-Lab is useful in teaching, a report or a research prototype,
please cite the repository:

```bibtex
@misc{graphshiftlab2026,
  title  = {GraphShift-Lab: An Interactive Laboratory for Graph Distribution Shift and Domain Adaptation},
  author = {GraphShift-Lab Contributors},
  year   = {2026},
  url    = {https://github.com/dezhi-research/GraphShift-Lab},
  note   = {MIT licensed research software, version 0.8.0}
}
```

Machine-readable metadata is in [`CITATION.cff`](CITATION.cff). A citation is
appreciated; it is not a claim of peer review or external validation.

## License

GraphShift-Lab is released under the [MIT License](LICENSE).
