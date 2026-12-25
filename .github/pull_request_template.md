## Summary

<!-- What problem does this PR solve, and for whom? -->

## Type of change

- [ ] Bug fix
- [ ] Feature / model / protocol
- [ ] UI / bilingual text
- [ ] Docs / deployment / CI
- [ ] Refactor or tests only

## How was it tested?

```bash
ruff check .
ruff format --check .
pytest
```

<!-- For UI changes, note English and 简体中文 browser checks. For Docker changes, mention Container workflow. -->

## Research integrity and scope

- [ ] Target-test labels/edges are read only after all fits/selection (or not touched).
- [ ] Claims stay descriptive; no significance/generalization overclaim.
- [ ] Negative results and limitations are reported.
- [ ] Seeds, configs, and JSON records are updated if behavior changed.

## Checklist

- [ ] Tests were added or updated for the new behavior.
- [ ] Docs, Methodology, README (English and 简体中文) updated where needed.
- [ ] No secrets, downloaded datasets, caches, checkpoints, or generated artifacts committed.
- [ ] `CHANGELOG.md` updated for user-visible changes.
