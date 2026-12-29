# GraphShift-Lab

**An interactive research lab for graph distribution shift, domain adaptation, and temporal link prediction.**

[![CI](https://github.com/dezhi-research/GraphShift-Lab/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/dezhi-research/GraphShift-Lab/actions/workflows/ci.yml)
[![Release v0.8.0](https://img.shields.io/badge/release-v0.8.0-0F766E)](https://github.com/dezhi-research/GraphShift-Lab/releases/tag/v0.8.0)
[![License MIT](https://img.shields.io/badge/license-MIT-22C55E)](LICENSE)

[简体中文](README.zh-CN.md) · [Open or deploy](#quick-start) · [Explore the labs](#explore-the-labs) · [Temporal benchmark](#temporal-benchmark) · [Documentation](#documentation)

Compare source and target graphs, apply a controlled shift, and see how models respond on held-out data. The Streamlit interface runs on CPU and supports English and Simplified Chinese. Built-in synthetic graphs let you start without downloading a dataset.

![GraphShift-Lab overview with side-by-side graph views and domain statistics](docs/images/dashboard.png)

## Quick start

### Share a public demo

A hosted GraphShift-Lab demo is not yet listed. To give visitors a browser link, deploy this repository's `main` branch with `app.py` on Streamlit Community Cloud, enable public access, and share the HTTPS URL assigned by the host. Visitors can then open the app without installing Docker or Python. See [public deployment and visitor checks](docs/deployment.md#public-access).

<details>
<summary>Run the published Docker image on your own computer</summary>

Use the published image to try the `v0.8.0` release. The image supports `linux/amd64`.

```bash
docker pull ghcr.io/dezhi-research/graphshift-lab:latest
docker run --rm -p 127.0.0.1:8501:8501 ghcr.io/dezhi-research/graphshift-lab:latest
```

Once Docker is running, open [http://127.0.0.1:8501](http://127.0.0.1:8501) on the same computer. To run the temporal benchmark below, install from a source checkout that includes it. The [deployment guide](docs/deployment.md) covers pinned image tags, local builds, and Compose.

</details>

<details>
<summary>Run a source checkout with Python 3.11</summary>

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

On Windows, [Open-GraphShift-Lab.cmd](Open-GraphShift-Lab.cmd) can start an installed checkout and open a lab directly.

</details>

## Explore the labs

| Lab | What you can investigate |
| --- | --- |
| **Overview / Domain compatibility** | Inspect graph statistics, interactive node-link views, and whether the source and target have compatible tasks and feature schemas. |
| **Shift lab** | Change features, edges, or labels and compare majority and logistic baselines before and after the intervention. |
| **Adaptation lab** | Compare source-only GCN with CORAL-GCN across seeds, including calibration and paired transfer diagnostics. |
| **Temporal lab** | Compare causal pair-feature predictors on a chronological split. Open the temporal benchmark to inspect negative sampling, baselines, and edge cohorts. |
| **Neural temporal lab** | Explore snapshot Temporal GCNs and compare pair-feature and graph-only ablations in the temporal benchmark. |

Use **Language / 语言** in the sidebar to switch languages. On a public deployment, append `/?lab=temporal&lang=en` to the deployed origin to share a direct link.

<details>
<summary>See the shift, adaptation, and temporal labs</summary>

![Shift lab with controls for target graph perturbations](docs/images/shift-lab.png)
![Adaptation lab comparing source-only and CORAL GCNs](docs/images/adaptation-lab-results.png)
![Neural temporal lab showing the original snapshot GCN study](docs/images/neural-temporal-lab.png)

</details>

## Temporal benchmark

Open either temporal lab and choose the **shared-sample benchmark** in the **Evaluation protocol** menu.

- **Compare models** on identical target-test rows. The benchmark includes EdgeBank, temporal logistic regression, a pair-feature MLP, and temporal GCNs with and without pair features.
- **Inspect sampling effects** by switching among Legacy, Random, and Historical negatives. Training is held fixed while the test candidate pool changes.
- **Explore diagnostics** for new and repeated edges, time windows, and paired model differences. Source transfer and target-supervised reference are reported separately.

### Reproduce the recorded experiment

Run from the repository root.

```bash
python -m experiments.run_stage9_benchmark --output experiments/results/stage9.json
```

Across three model initialization seeds on one synthetic domain pair, the source-transfer MLP scored **0.610 / 0.510 / 0.440** mean target-test ROC-AUC under Legacy, Random, and Historical sampling, respectively. The [protocol and full results](docs/experiments/stage9.md) explain the different candidate pools and show variability. The [JSON record](docs/experiments/stage9-v1.json) contains seeds, per-run metrics, and sampling counts.

## Documentation

| Topic | Where to go |
| --- | --- |
| Earlier protocols, CLI commands, and measured results | [Historical experiment guide](docs/experiment-guide.md) |
| Repository architecture and evaluation isolation | [Architecture](docs/architecture.md) |
| Docker, Compose, and health checks | [Deployment](docs/deployment.md) |
| Version history | [Changelog](CHANGELOG.md) · [Latest release](https://github.com/dezhi-research/GraphShift-Lab/releases/latest) |
| Working on the project | [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Code of conduct](CODE_OF_CONDUCT.md) |

The temporal benchmark uses synthetic event streams with shared nodes and static features. Its findings describe those streams and the tested training budgets. Cora, CiteSeer, and PubMed are available for static graph inspection through PyTorch Geometric and download on first use.

## Development checks

```bash
python -m pip install -e ".[dev]"
ruff check .
ruff format --check .
pytest
```

GitHub citation metadata is in [CITATION.cff](CITATION.cff). GraphShift-Lab is released under the [MIT License](LICENSE).
