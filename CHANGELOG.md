# Changelog

All notable changes to this project are documented here.
Format loosely follows [Keep a Changelog](https://keepachangelog.com/).

## [0.5.2] — 2026-12-14

### Changed
- **Dropped Python 3.9 from the support matrix** (EOL October 2025; GitHub no
  longer ships 3.9 builds for Ubuntu 26.04, which `ubuntu-latest` now is).
  `requires-python` is now `>=3.10`. Added Python 3.13 to CI.
- Bumped `actions/checkout` v4 → v7 and `actions/setup-python` v5 → v7
  (silences the Node.js 20 deprecation warnings on GitHub runners).

### Fixed
- CI run #5 failure: "The version '3.9' with architecture 'x64' was not found
  for Ubuntu 26.04". The macOS runner-acquisition errors in the same run were
  transient GitHub infrastructure issues, not code failures — re-run to clear.

## [0.5.1] — 2026-12-14

### Added
- DeepSeek-V4.1-Flash (552B backbone + 196B Engram table, SSD-offloadable) and
  Qwen3.8-Flash-Next (125B main + 51B n-gram embeddings + ~4B MTP): entries for
  conditional-memory architectures. The engine sizes the backbone — what must sit
  in RAM/VRAM under default lazy/SSD mode, as published — and flags the
  offloadable tables in the note (same handling as Qwen4-35B-A3B).

### Changed
- Qwen4-35B-A3B note now spells out the +20B n-gram / +2B MTP offloadable tables.

## [0.5.0] — 2026-12-14

### Added
- Model set refreshed to **36 curated models** through December 2026, every size
  cross-checked against published GGUF file sizes:
  - Qwen4-35B-A3B (Dec 2026), Qwen3.8-27B (Aug 2026), Qwen3-Next-80B-A3B,
    Qwen3-Coder-480B-A35B
  - DeepSeek-V4-Flash / V4-Pro (Apr–Jul 2026)
  - Gemma 4 family: 12B, 31B, 26B A4B (Apr–Jun 2026)
  - MiniCPM5-15B-A2.5B (Dec 2026), Flint 1.1 (Dec 2026), Bienenelfe-Mini (Dec 2026)
  - Mistral Large 3 (Dec 2025), Muse Spark Open (Oct 2026), Llama 4 Maverick

### Changed
- README: model count and family list updated.

## [0.4.0] — 2026-12-14

### Added
- Capacity verdict: "can the box keep up?" — time/request (decode + prefill),
  sequential req/day capacity, utilization at your monthly volume, saturation
  flag. Text/rich/JSON output; `--no-capacity` to skip.
- `--gpus VRAM1,VRAM2,...`: heterogeneous sharding with a coarse pipeline/
  imbalance efficiency factor (×0.85), mutually exclusive with `--multi-gpu`.
- Model set extended to 21 curated models (Llama 3.3 70B, Qwen 3 30B-A3B,
  Command R 35B, DeepSeek-R1-Distill-Qwen-14B, Phi-4-mini).
- GitHub issue templates + pull request template.

### Changed
- README: CI/license badges, capacity + heterogeneous docs, updated limitations.

## [0.3.0] — 2026-12-14

### Added
- Side-by-side comparison: `--vs VRAM,RAM` runs the fit engine on a second box
  and prints an honest capacity verdict (models-that-fit counts + biggest
  full-fit per side). Text, rich and JSON output.
- `lmfit serve`: tiny zero-dependency local web dashboard (stdlib http.server,
  localhost by default) — live fit table with VRAM budget bars + breakeven,
  works offline, one embedded HTML page.
- `tests/test_compare_serve.py`: compare engine + live HTTP server tests.

## [0.2.0] — 2026-12-14

### Added
- `--models FILE.toml`: load a custom model set from disk instead of the
  curated one (validated, clear errors, no traceback). See
  `examples/custom-models.toml`.
- `--context TOKENS`: the KV-cache/runtime budget now scales with context
  length (linear first-order model; the 0.6 GB floor is calibrated at ~8k
  tokens, so 32k context needs ~4x that).
- `--multi-gpu N`: model sharded inference across N identical cards — the VRAM
  budget becomes N × per-card, flagged in text/rich/JSON output.
- `FitResult.note` surfaced in every output mode (text, rich, JSON).
- PyPI trusted-publishing workflow (`.github/workflows/publish.yml`).

### Changed
- **Distribution renamed to `lmfit-cli`** (Python module `lmfit_cli`) to avoid
  colliding with the unrelated `lmfit` curve-fitting library on PyPI. The
  `lmfit` command and the repository name are unchanged.
- Project URLs now point at the real repository (`FrenchVictor/lmfit`).

## [0.1.0] — 2026-08-15

### Added
- Initial release: GPU/VRAM/RAM detection, biggest-model-that-fits verdict
  with per-quant sizing and tight/offload flags, self-host vs API breakeven
  with amortised hardware cost. Zero required dependencies.