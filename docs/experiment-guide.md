# Historical experiment guide

These commands and results document the Stage 1–8 workflows. The current temporal benchmark has its own [Stage 9 protocol and run record](experiments/stage9.md). Run commands from the repository root after [installing dependencies](#python-setup).

## Python setup

Create and activate a virtual environment in the repository root.

| Platform | Commands |
| --- | --- |
| Linux / macOS | `python3.11 -m venv .venv`, then `source .venv/bin/activate` |
| Windows PowerShell | `py -3.11 -m venv .venv`, then `.\.venv\Scripts\Activate.ps1` |

Install the CPU build of PyTorch first, followed by the pinned project dependencies.

```bash
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
python -m streamlit run app.py
```

On Windows, [Open-GraphShift-Lab.cmd](../Open-GraphShift-Lab.cmd) can start an installed checkout and open a lab directly.

## Eight stages at a glance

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
the measured values in the selected results above.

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
