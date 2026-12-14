# Contributing to lmfit

Thanks for considering a contribution! lmfit is small on purpose — every line
should earn its place. The bar is simple:

## Ground rules

1. **Zero required dependencies.** The core stays pure stdlib. Optional extras
   (`psutil`, `rich`, `toml`) are fine; required deps are not.
2. **No network calls in the core.** Detection and math only. Anything that
   phones home belongs behind an explicit flag, if it exists at all.
3. **Never crash on bad hardware.** Detection returns a value or `None`; the
   CLI degrades gracefully (breakeven-only mode).
4. **Honest heuristics.** If a number is an estimate, say so in the output and
   in the docs. No fanboi math.

## Setup

```bash
git clone https://github.com/FrenchVictor/lmfit
cd lmfit
pip install -e ".[dev]"
pytest
```

Tests run on Python 3.9–3.12 across Linux/Windows/macOS in CI. Make sure
`pytest` passes locally before opening a PR.

## What to contribute

- **New models** for the curated set: open an issue with the model card link
  and public spec numbers first, so we can agree on `params_b`.
- **Better detection**: new GPU families, RAM quirks, OS edge cases.
- **Roadmap items**: see the README — `compare`, throughput-aware breakeven
  and the web dashboard are all open. Comment on an issue before starting
  big work so we don't duplicate effort.

## PR flow

Fork → branch → PR. Keep PRs focused: one feature or fix per PR, with a test.
User-facing CLI flags need a smoke-test line in `.github/workflows/ci.yml`.