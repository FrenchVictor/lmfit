"""Side-by-side hardware comparison: which box fits more, and by how much?

The "buy which GPU?" question, answered with the same honest engine as the
single-machine verdict. No new math — just two `compute_fits` runs and a
capacity comparison that says what it means.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from .models import (
    DEFAULT_CONTEXT_TOKENS,
    MODELS,
    FitResult,
    Model,
    compute_fits,
)


@dataclass
class Side:
    label: str
    vram_gb: Optional[float]
    free_ram_gb: Optional[float]
    total_ram_gb: Optional[float]
    fitres: FitResult

    @property
    def best(self):
        return self.fitres.best

    @property
    def n_full_fits(self) -> int:
        return len([f for f in self.fitres.fits if f.fits_vram])


@dataclass
class CompareResult:
    a: Side
    b: Side
    context_tokens: int = DEFAULT_CONTEXT_TOKENS

    @property
    def verdict(self) -> str:
        """Honest one-liner: who fits more, and by how much."""
        a, b = self.a, self.b
        if not a.vram_gb and not b.vram_gb:
            return "no VRAM info on either side — pass explicit values"
        best_a = a.best if (a.best and a.best.fits_vram) else None
        best_b = b.best if (b.best and b.best.fits_vram) else None
        key_a = (a.n_full_fits, best_a.model.params_b if best_a else 0.0)
        key_b = (b.n_full_fits, best_b.model.params_b if best_b else 0.0)
        if key_a == key_b:
            return "dead heat — same capacity class on both boxes"
        win, lose = (a, b) if key_a > key_b else (b, a)
        wbest = win.best
        biggest = ""
        if wbest and wbest.fits_vram:
            biggest = f", biggest full-fit {wbest.model.name} @ {wbest.quant}"
        return (
            f"{win.label} wins on capacity: "
            f"{max(key_a[0], key_b[0])} models fit fully vs "
            f"{min(key_a[0], key_b[0])}{biggest}"
        )

    def as_dict(self) -> dict:
        return {
            "context_tokens": self.context_tokens,
            "verdict": self.verdict,
            "a": _side_dict(self.a),
            "b": _side_dict(self.b),
        }


def _side_dict(s: Side) -> dict:
    return {
        "label": s.label,
        "vram_gb": s.vram_gb,
        "free_ram_gb": s.free_ram_gb,
        "n_full_fits": s.n_full_fits,
        "fit": s.fitres.as_dict(),
    }


def compare_configs(
    label_a: str,
    vram_a: Optional[float],
    ram_a: Optional[float],
    total_a: Optional[float],
    label_b: str,
    vram_b: Optional[float],
    ram_b: Optional[float],
    total_b: Optional[float],
    models: Optional[List[Model]] = None,
    context_tokens: int = DEFAULT_CONTEXT_TOKENS,
) -> CompareResult:
    """Run the fit engine on two hardware configs and compare capacity."""
    models = MODELS if models is None else models
    fa = compute_fits(models, vram_a, ram_a, total_a, context_tokens=context_tokens)
    fb = compute_fits(models, vram_b, ram_b, total_b, context_tokens=context_tokens)
    return CompareResult(
        a=Side(label_a, vram_a, ram_a, total_a, fa),
        b=Side(label_b, vram_b, ram_b, total_b, fb),
        context_tokens=context_tokens,
    )