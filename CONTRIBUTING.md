# Contributing to GraphShift-Lab

Thank you for considering a contribution! GraphShift-Lab is a research-oriented,
CPU-first laboratory for graph distribution shift. Contributions that improve
scientific rigor, usability, documentation, accessibility, or bilingual support
are all welcome.

## Good ways to contribute

- **Report a bug or confusing result** with the web lab, CLI, or docs. Use the
  GitHub issue templates and include exact reproduction steps.
- **Improve a protocol** (for example, leakage guards, temporal splits,
  calibration metrics, or statistical diagnostics).
- **Add a model or baseline** while keeping target-test isolation intact.
- **Improve the web app** (Streamlit UI/UX, English / 简体中文 translations,
  accessibility, direct links).
- **Strengthen deployment and packaging** (Docker, CI, docs, compatibility).
- **Share a clear negative result.** GraphShift-Lab deliberately reports when a
  model does not beat a baseline; please keep that standard.

## Development setup

Requirements: Python 3.11, CPU-only PyTorch 2.7.x, no GPU required.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip install -e ".[dev]"
```

On Linux/macOS use `source .venv/bin/activate`; macOS may omit the CPU index line.

## Checks before opening a pull request

```bash
ruff check .
ruff format --check .
pytest
```

The default suite is offline and should stay that way. Live Planetoid tests are
opt-in with `GRAPHSHIFT_RUN_NETWORK_TESTS=1` and `GRAPHSHIFT_RAW_DIR=data/raw`.
Never commit downloaded datasets, caches, checkpoints, `.venv`, secrets, or
`experiments/results/`.

For UI changes, run the app and check at least the default English page and the
简体中文 language switch:

```bash
streamlit run app.py
```

## Scientific integrity rules

1. **No target-test leakage.** Target-test labels/edges/events may only be read
   after every model for every seed is fitted and selected. Target validation is
   diagnostic unless it is explicitly part of a named supervised reference.
2. **Report negatives and limitations.** Do not hide a model that loses to a
   baseline or tune on the target test set.
3. **Keep claims proportional.** Fixed-margin diagnostics are not significance
   tests; synthetic simulations are not general adaptation/forecasting claims.
4. **Seeds and provenance matter.** Use explicit seeds, isolate RNG state, record
   configs/runtime versions, and update the JSON record for any new metric.
5. **No fabricated metrics, benchmark rankings, references, or screenshots.**

See [docs/architecture.md](docs/architecture.md) for data flow and invariants,
and [pages/2_Methodology.py](pages/2_Methodology.py) for the user-facing rules.

## Bilingual UI changes

- English is the default and fallback locale in
  [graphshift/i18n.py](graphshift/i18n.py).
- Add/update both `en` and `zh` catalog entries for shared labels, or use
  `localize(english, chinese)` for one-off page strings.
- Keep the key sets of `en` and `zh` aligned; tests cover catalog parity.
- Update both [README.md](README.md) and [README.zh-CN.md](README.zh-CN.md) when
  user-facing usage changes.

## Pull request checklist

- [ ] The change is focused and typed where practical.
- [ ] I added deterministic tests, including invalid-input cases where relevant.
- [ ] `ruff check .`, `ruff format --check .`, and `pytest` pass.
- [ ] Documentation/methodology/README are updated if behavior changed.
- [ ] No secrets, downloaded data, caches, checkpoints, or generated artifacts.
- [ ] Research claims remain proportionate and target-test isolation is preserved.

By contributing you agree that your contributions are licensed under the
project's [MIT License](LICENSE). Please follow the
[Code of Conduct](CODE_OF_CONDUCT.md) in all project spaces.
