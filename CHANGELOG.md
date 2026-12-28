# Changelog

All notable public changes to GraphShift-Lab. This project follows semantic
versioning for the Python package and web app.

## [Unreleased]

- Added Stage 9 and the separately versioned shared-sample temporal evaluation protocol.
- Added auditable Legacy, Random and Historical negative sampling, causal EdgeBank
  with an optional window, and matched Logistic, MLP and Temporal GCN comparisons.
- Added new/repeated pair and time-window diagnostics, paired seed differences,
  a reproducible measured record, and bilingual controls in both temporal labs.

## [0.8.0] — 2026-12-25

### Added

- **Public CPU-only container image on GitHub Container Registry (GHCR):**
  `ghcr.io/dezhi-research/graphshift-lab`, with `latest`, version (`v0.8.0`) and
  `sha-<12>` tags. The Container workflow builds, smoke-tests, and publishes from
  `main`; pull requests build/smoke only.
- **GitHub Release v0.8.0** with release notes and links to the image, deployment
  guide and changelog.
- Community files: `CONTRIBUTING.md`, `SECURITY.md`, issue forms for bug reports
  and feature requests, a pull request template, and tests for all community /
  distribution assets.
- Prebuilt-image instructions in README and `docs/deployment.md`.

### Changed

- README now presents eight stages and the GHCR / release badges.
- Container workflow grants `packages: write` only for the publish job step and
  publishes only from `main` (never from pull requests).

## [0.7.0] — 2026-12-25

### Added

- CPU-only `Dockerfile`, `.dockerignore`, `compose.yaml`, stdlib container health
  check, deployment guide and GitHub Actions **Container** workflow (build, run,
  Streamlit health, HTTP 200, import/localization smoke check, cleanup).
- Packaging tests for image contract, Compose, workflow gates and health checker.
- Deployment sections in English and Chinese READMEs.

## [0.6.0] — 2026-12-25

### Added

- Full **English / 简体中文** web UI: sidebar language switch, bookmarkable
  `?lang=en|zh`, bilingual navigation/controls/charts/tables/callouts, 11-section
  Chinese methodology, bilingual screenshots and catalog tests.
- Promotional README refresh with badges, stage overview, why-use highlights,
  selected results, citation metadata (`CITATION.cff`) and public repository.

## [0.5.0] — 2026-12-24

### Added

- **Stage 5 neural temporal link prediction:** causal snapshot Temporal GCN with
  GCNConv encoder, symmetric MLP decoder fused with seven causal pair features,
  fixed CPU budget, seeds 7/17/27, per-seed metrics and mean ± sample std.
- `Neural temporal lab`, Stage 5 CLI/example/config, negative-result reporting:
  default neural source transfer ROC-AUC 0.4996 ± 0.0101 does not beat the
  Stage 4 pair-logistic baseline 0.6862.
- Direct lab links (`?lab=...&seed=...`), Overview quick-launch row, Windows
  one-click launcher and tests.

## [0.4.0] — 2026-12-24

### Added

- **Stage 4 causal dynamic link prediction:** shared-node temporal graphs,
  chronological train/val/test split, causal pair features, seeded negatives,
  source-trained temporal logistic vs target-supervised reference, ROC-AUC/AP
  metrics and `Temporal lab`.

## [0.3.0] — 2026-12-24

### Added

- **Stage 3 graph adaptation:** source-only two-layer GCN, CORAL-GCN,
  multi-seed studies, ECE / multiclass Brier calibration, fixed-margin paired
  transfer diagnosis and `Adaptation lab`.

## Earlier stages (0.1.0–0.2.0)

- **Stage 1:** unified PyTorch Geometric graph loading, synthetic and optional
  Planetoid datasets, validation, caching, full-graph statistics, compatibility
  checks, interactive visualizations and descriptive audit.
- **Stage 2:** typed controlled shift recipes (features / edges / labels),
  non-neural source-only baselines, leakage-separated protocol, `Shift lab` and
  benchmark records.

[0.8.0]: https://github.com/dezhi-research/GraphShift-Lab/releases/tag/v0.8.0
[0.7.0]: https://github.com/dezhi-research/GraphShift-Lab/releases/tag/v0.7.0
[0.6.0]: https://github.com/dezhi-research/GraphShift-Lab/releases/tag/v0.6.0
