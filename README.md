# GraphShift-Lab

**An interactive research lab for graph distribution shift, domain adaptation, and temporal link prediction.**

[![CI](https://github.com/dezhi-research/GraphShift-Lab/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/dezhi-research/GraphShift-Lab/actions/workflows/ci.yml)
[![Release v0.8.0](https://img.shields.io/badge/release-v0.8.0-0F766E)](https://github.com/dezhi-research/GraphShift-Lab/releases/tag/v0.8.0)
[![License MIT](https://img.shields.io/badge/license-MIT-22C55E)](LICENSE)

[简体中文](README.zh-CN.md) · [Try online](https://graphshift-lab.pithyebony2048.chatgpt.site) · [Explore the labs](#explore-the-labs) · [Temporal benchmark](#temporal-benchmark) · [Documentation](#documentation)

Compare source and target graphs, apply a controlled shift, and see how models respond on held-out data. The Streamlit interface runs on CPU and supports English and Simplified Chinese. Built-in synthetic graphs let you start without downloading a dataset.

![GraphShift-Lab overview with side-by-side graph views and domain statistics](docs/images/dashboard.png)

## Online access

**[Open the browser lab](https://graphshift-lab.pithyebony2048.chatgpt.site)** to compare synthetic graphs, adjust edge and label shifts, and download your experiment record. The browser lab computes structural metrics. The full Python lab below provides model training and benchmark runs.

## Explore the labs

| Lab | What you can investigate |
| --- | --- |
| **Overview / Domain compatibility** | Inspect graph statistics, interactive node-link views, and whether the source and target have compatible tasks and feature schemas. |
| **Shift lab** | Change features, edges, or labels and compare majority and logistic baselines before and after the intervention. |
| **Adaptation lab** | Compare source-only GCN with CORAL-GCN across seeds, including calibration and paired transfer diagnostics. |
| **Temporal lab** | Compare causal pair-feature predictors on a chronological split. Open the temporal benchmark to inspect negative sampling, baselines, and edge cohorts. |
| **Neural temporal lab** | Explore snapshot Temporal GCNs and compare pair-feature and graph-only ablations in the temporal benchmark. |

Use **Language / 语言** in the sidebar to switch languages.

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

### Recorded results

Across three model initialization seeds on one synthetic domain pair, the source-transfer MLP scored **0.610 / 0.510 / 0.440** mean target-test ROC-AUC under Legacy, Random, and Historical sampling, respectively. The [protocol and full results](docs/experiments/stage9.md) explain the different candidate pools and show variability. The [JSON record](docs/experiments/stage9-v1.json) contains seeds, per-run metrics, and sampling counts.

## Documentation

| Topic | Where to go |
| --- | --- |
| Earlier protocols, CLI commands, and measured results | [Historical experiment guide](docs/experiment-guide.md) |
| Repository architecture and evaluation isolation | [Architecture](docs/architecture.md) |
| Hosting and distribution | [Public deployment](docs/deployment.md#public-access) · [Deployment guide](docs/deployment.md) · [Container image](https://github.com/dezhi-research/GraphShift-Lab/pkgs/container/graphshift-lab) |
| Version history | [Changelog](CHANGELOG.md) · [Latest release](https://github.com/dezhi-research/GraphShift-Lab/releases/latest) |
| Working on the project | [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Code of conduct](CODE_OF_CONDUCT.md) |

The temporal benchmark uses synthetic event streams with shared nodes and static features. Its findings describe those streams and the tested training budgets. Cora, CiteSeer, and PubMed are available for static graph inspection through PyTorch Geometric and download on first use.

GitHub citation metadata is in [CITATION.cff](CITATION.cff). GraphShift-Lab is released under the [MIT License](LICENSE).
