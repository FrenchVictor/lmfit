"""Curated model database + the "what fits" engine.

Sizing model (kept simple and conservative):
    vram_gb ≈ params_b × bytes_per_param × ARCH_OVERHEAD + CONTEXT_FLOOR_GB
- ARCH_OVERHEAD (~7%) covers quant block padding, weights vs param count drift,
  and runtime state.
- The KV-cache/runtime budget scales with context length (`--context`); the
  0.6 GB floor is calibrated at ~8k tokens. It is intentionally coarse.

VRAM is the dominant cost, so we treat it as a first-order budget. A model that
"fits" at 21.0 GB on a 22 GB card is reported but flagged as tight.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

ARCH_OVERHEAD = 1.07
CONTEXT_FLOOR_GB = 0.6  # KV cache + runtime at a modest context (~8k tokens)

# Default context (tokens) used to scale the KV cache budget.
DEFAULT_CONTEXT_TOKENS = 8192

# Quant tiers, best quality first. bytes/param ≈ measured for the gguf family.
QUANTS = {
    "Q8_0": 1.05,
    "Q6_K": 0.82,
    "Q4_K_M": 0.57,
    "Q3_K_M": 0.42,
    "Q2_K": 0.31,
}
DEFAULT_QUANT = "Q4_K_M"

# Human labels per quant.
QUANT_LABEL = {
    "Q8_0": "near-lossless",
    "Q6_K": "high quality",
    "Q4_K_M": "sweet spot",
    "Q3_K_M": "compact",
    "Q2_K": "minimum",
}


@dataclass(frozen=True)
class Model:
    name: str
    params_b: float  # total parameters, billions (MoE: total, flagged)
    kind: str = "dense"  # "dense" | "moe"
    context: int = DEFAULT_CONTEXT_TOKENS
    family: str = ""
    note: str = ""


# Curated set of widely-used local models. Sizes are public spec numbers.
# Kept deliberately small and real; extend in `extra_models.toml` or via API.
MODELS: List[Model] = [
    Model("Llama 3.2 1B", 1.2, "dense", family="meta"),
    Model("Llama 3.2 3B", 3.2, "dense", family="meta"),
    Model("Phi-4 14B", 14.7, "dense", family="microsoft"),
    Model("Gemma 3 12B", 12.6, "dense", family="google"),
    Model("Mistral Small 3.2 24B", 24.0, "dense", family="mistral"),
    Model("Llama 3.1 8B", 8.03, "dense", family="meta"),
    Model("Llama 3.1 70B", 70.6, "dense", family="meta"),
    Model("Qwen 2.5 72B", 72.7, "dense", family="qwen"),
    Model("Qwen 3 32B", 32.8, "dense", family="qwen"),
    Model("GPT-OSS 20B", 21.0, "dense", family="openai"),
    Model("GPT-OSS 120B", 117.0, "moe", family="openai", note="MoE — ~5B active"),
    Model("DeepSeek-R1 70B", 67.1, "dense", family="deepseek"),
    Model("DeepSeek-R1 0528", 671.0, "moe", family="deepseek", note="MoE — 37B active"),
    Model("GLM-4.5-Air 106B", 106.0, "moe", family="zhipu", note="MoE — 12B active"),
    Model("Gemma 3 27B", 27.0, "dense", family="google"),
    Model("Llama 4 Scout 109B", 109.0, "moe", family="meta", note="MoE — 17B active"),
    Model("Command R 35B", 35.0, "dense", family="cohere"),
    Model("Llama 3.3 70B", 70.6, "dense", family="meta"),
    Model("Qwen 3 30B-A3B", 30.5, "moe", family="qwen", note="MoE — ~3B active"),
    Model("DeepSeek-R1-Distill-Qwen-14B", 14.8, "dense", family="deepseek"),
    Model("Phi-4-mini 3.8B", 3.8, "dense", family="microsoft"),
    # --- December 2026 refresh (sizes = public specs, cross-checked against
    #     published GGUF file sizes; see CHANGELOG for sources) ---
    Model("Qwen4-35B-A3B", 35.0, "moe", family="qwen",
          note="MoE — ~3B active; +20B n-gram & +2B MTP tables offloadable (lazy mode)"),
    Model("Qwen3.8-27B", 27.8, "dense", family="qwen",
          note="multimodal; 262K native context"),
    Model("MiniCPM5-15B-A2.5B", 15.0, "moe", family="openbmb",
          note="MoE — ~2.5B active"),
    Model("Flint 1.1", 39.8, "moe", family="recursive",
          note="MoE — ~2.5B active; coding agent"),
    Model("Bienenelfe-Mini", 11.9, "moe", family="aleph-alpha",
          note="MoE — ~0.65B active; research use only"),
    Model("DeepSeek-V4-Flash", 284.0, "moe", family="deepseek",
          note="MoE — 13B active"),
    Model("DeepSeek-V4-Pro", 1600.0, "moe", family="deepseek",
          note="MoE — 49B active; datacenter class"),
    Model("Gemma 4 12B", 11.95, "dense", family="google"),
    Model("Gemma 4 31B", 30.7, "dense", family="google"),
    Model("Gemma 4 26B A4B", 25.2, "moe", family="google",
          note="MoE — ~3.8B active"),
    Model("Mistral Large 3", 675.0, "moe", family="mistral",
          note="MoE — ~40B active"),
    Model("Muse Spark Open", 816.0, "moe", family="meta",
          note="MoE — 42B active"),
    Model("Llama 4 Maverick", 400.0, "moe", family="meta",
          note="MoE — 17B active"),
    Model("Qwen3-Next-80B-A3B", 80.0, "moe", family="qwen",
          note="MoE — ~3B active"),
    Model("Qwen3-Coder-480B-A35B", 480.0, "moe", family="qwen",
          note="MoE — 35B active"),
    # Conditional-memory architectures: the engine sizes the backbone (what must
    # sit in RAM/VRAM under default lazy/SSD mode); offloadable tables are flagged.
    Model("DeepSeek-V4.1-Flash", 552.0, "moe", family="deepseek",
          note="MoE — 8B prefill / 16B decode active; +196B Engram table SSD-offloadable"),
    Model("Qwen3.8-Flash-Next", 125.0, "moe", family="qwen",
          note="MoE — 6B active; +51B n-gram & ~4B MTP tables offloadable (SSD/mmap)"),
]

# Fast lookup by (loose) name.
_BY_NAME: Dict[str, Model] = {m.name.lower(): m for m in MODELS}


def kv_budget_gb(context_tokens: int = DEFAULT_CONTEXT_TOKENS) -> float:
    """First-order KV-cache/runtime budget, scaled by context length.

    CONTEXT_FLOOR_GB (0.6 GB) is calibrated at ~8k tokens; the cache grows
    roughly linearly with context, so 32k needs about 4x that. Deliberately
    coarse: long contexts or fat runtimes can still push past it (hence `tight`).
    """
    if context_tokens <= 0:
        return CONTEXT_FLOOR_GB
    return CONTEXT_FLOOR_GB * (context_tokens / DEFAULT_CONTEXT_TOKENS)


def vram_for_params(
    params_b: float,
    quant: str = DEFAULT_QUANT,
    context_tokens: int = DEFAULT_CONTEXT_TOKENS,
) -> float:
    """GB of VRAM needed for `params_b` billion parameters at a quant tier."""
    bpp = QUANTS.get(quant, QUANTS[DEFAULT_QUANT])
    return params_b * bpp * ARCH_OVERHEAD + kv_budget_gb(context_tokens)


def quant_order() -> List[str]:
    return list(QUANTS.keys())


@dataclass
class Fit:
    model: Model
    quant: str
    vram_gb: float
    fits_vram: bool
    fits_offload: bool = False
    tight: bool = False
    reason: str = ""


@dataclass
class FitResult:
    vram_gb: Optional[float]
    free_ram_gb: Optional[float]
    total_ram_gb: Optional[float]
    fits: List[Fit] = field(default_factory=list)
    best: Optional[Fit] = None
    skipped: List[str] = field(default_factory=list)
    note: str = ""

    def as_dict(self) -> dict:
        return {
            "vram_gb": self.vram_gb,
            "free_ram_gb": self.free_ram_gb,
            "total_ram_gb": self.total_ram_gb,
            "best": _fit_dict(self.best) if self.best else None,
            "fits": [_fit_dict(f) for f in self.fits],
            "skipped": self.skipped,
            "note": self.note,
        }


def _fit_dict(f: Fit) -> dict:
    return {
        "model": f.model.name,
        "params_b": f.model.params_b,
        "kind": f.model.kind,
        "quant": f.quant,
        "vram_gb": round(f.vram_gb, 2),
        "fits_vram": f.fits_vram,
        "fits_offload": f.fits_offload,
        "tight": f.tight,
        "reason": f.reason,
    }


def compute_fits(
    models: List[Model],
    vram_gb: Optional[float],
    free_ram_gb: Optional[float],
    total_ram_gb: Optional[float],
    context_tokens: int = DEFAULT_CONTEXT_TOKENS,
) -> FitResult:
    """For each model, find the best quant tier that fits (or would fit with
    CPU offload), and flag tight/edge cases.

    A model is:
      - FITS: best quant fits fully in VRAM.
      - OFFLOAD: weights don't fit in VRAM but there is RAM headroom to spill
        (marked, slower).
      - SKIP: can't fit either way.
    """
    res = FitResult(vram_gb=vram_gb, free_ram_gb=free_ram_gb, total_ram_gb=total_ram_gb)
    if not vram_gb:
        res.skipped = [m.name for m in models]
        return res

    for m in sorted(models, key=lambda x: -x.params_b):
        # Pick the best (highest-quality) quant that fits fully in VRAM.
        chosen: Optional[Fit] = None
        for q in quant_order():
            v = vram_for_params(m.params_b, q, context_tokens)
            if v <= vram_gb:
                tight = v > vram_gb * 0.92  # within 8% of the ceiling
                chosen = Fit(
                    model=m, quant=q, vram_gb=v, fits_vram=True, tight=tight,
                    reason=(
                        "near VRAM ceiling — keep context short"
                        if tight
                        else "fits with headroom"
                    ),
                )
                break
        if chosen:
            res.fits.append(chosen)
            continue

        # No full-fit tier. Would CPU offload rescue it?
        # Overflow = min quant VRAM - available VRAM. Need RAM for the spill.
        min_vram = vram_for_params(m.params_b, quant_order()[-1], context_tokens)
        overflow_gb = max(0.0, min_vram - vram_gb)
        if free_ram_gb is not None and free_ram_gb >= overflow_gb + 4.0:
            res.fits.append(
                Fit(
                    model=m, quant=quant_order()[-1], vram_gb=min_vram,
                    fits_vram=False, fits_offload=True,
                    reason=f"needs CPU offload (~{overflow_gb:.0f} GB to RAM) — slower",
                )
            )
        else:
            res.skipped.append(f"{m.name} ({m.params_b:g}B)")

    # Rank: full-fit first (largest params first), then offload fits.
    res.fits.sort(key=lambda f: (not f.fits_vram, -f.model.params_b))
    if res.fits:
        # best = largest that fully fits; else largest offload.
        full = [f for f in res.fits if f.fits_vram]
        res.best = (full or res.fits)[0]
    return res


def _toml_loads(text: str) -> dict:
    """Parse TOML with stdlib tomllib (3.11+) or the tomli backport."""
    try:
        import tomllib
    except ModuleNotFoundError:
        try:
            import tomli as tomllib  # type: ignore[no-redef]
        except ModuleNotFoundError:
            raise SystemExit(
                "lmfit: reading .toml files needs Python 3.11+ or "
                "`pip install lmfit-cli[toml]`."
            )
    return tomllib.loads(text)


def load_models_toml(path: str) -> List[Model]:
    """Load a custom model set from a TOML file.

    Format — one [[model]] table per entry:

        [[model]]
        name = "Acme 8B"
        params_b = 8.0
        kind = "dense"      # or "moe"
        family = "acme"     # optional
        note = "..."        # optional

    Exits with a clear message on malformed input (never a traceback).
    """
    try:
        with open(path, encoding="utf-8") as fh:
            data = _toml_loads(fh.read())
    except OSError as exc:
        raise SystemExit(f"lmfit: cannot read {path}: {exc}")
    entries = data.get("model", [])
    if not isinstance(entries, list) or not entries:
        raise SystemExit(f"lmfit: {path} has no [[model]] entries")
    models: List[Model] = []
    for i, e in enumerate(entries):
        name = str(e.get("name", "")).strip()
        if not name:
            raise SystemExit(f"lmfit: {path} entry #{i + 1}: missing 'name'")
        try:
            params_b = float(e["params_b"])
        except (KeyError, TypeError, ValueError):
            raise SystemExit(
                f"lmfit: {path} '{name}': 'params_b' must be a number"
            )
        if params_b <= 0:
            raise SystemExit(f"lmfit: {path} '{name}': 'params_b' must be > 0")
        kind = str(e.get("kind", "dense")).lower()
        if kind not in ("dense", "moe"):
            raise SystemExit(
                f"lmfit: {path} '{name}': kind must be 'dense' or 'moe'"
            )
        models.append(Model(
            name=name,
            params_b=params_b,
            kind=kind,
            context=int(e.get("context", DEFAULT_CONTEXT_TOKENS)),
            family=str(e.get("family", "")),
            note=str(e.get("note", "")),
        ))
    return models
