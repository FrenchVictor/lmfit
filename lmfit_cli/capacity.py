"""Capacity: can the box keep up with your request volume?

Breakeven answers "is it cheaper?". Capacity answers "can it even serve that
much?" — a second, independent verdict.

Model (first-order and deliberately coarse, like the rest of lmfit):
  time/req ≈ out_tok / tps + in_tok / (tps × PREFILL_SPEEDUP)
  capacity req/month = seconds_in_month / time_per_req
  utilization %      = requests × time_per_req / seconds_in_month

`tokens_per_second` is treated as the sustained AGGREGATE decode rate of the
box under load (what llama.cpp/vLLM report), not per-stream. Prefill runs
faster than decode; PREFILL_SPEEDUP is a coarse constant, not a measurement.
Batching schedulers change the shape of this curve — we flag saturation, we
don't model schedulers.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional

PREFILL_SPEEDUP = 8.0  # prefill tokens/sec ≈ 8× decode tokens/sec (coarse)
SECONDS_PER_MONTH = 30.44 * 24 * 3600  # average month


@dataclass
class Capacity:
    seconds_per_request: float
    tps: float
    avg_input_tokens: int
    avg_output_tokens: int
    req_per_day: float
    req_per_month_capacity: float
    monthly_requests: Optional[int]   # None => capacity only, no utilization
    utilization_pct: Optional[float]  # None if no volume given

    @property
    def saturated(self) -> bool:
        return self.utilization_pct is not None and self.utilization_pct > 100.0

    def as_dict(self) -> dict:
        d = asdict(self)
        for k in ("seconds_per_request", "req_per_day",
                  "req_per_month_capacity", "utilization_pct"):
            if d.get(k) is not None:
                d[k] = round(float(d[k]), 2)
        d["saturated"] = self.saturated
        return d


def capacity(
    tps: float,
    avg_input_tokens: int = 1000,
    avg_output_tokens: int = 500,
    monthly_requests: Optional[int] = None,
) -> Capacity:
    """Throughput verdict for a box generating at `tps` tokens/sec."""
    if tps <= 0:
        raise ValueError("tps must be > 0")
    decode_s = avg_output_tokens / tps
    prefill_s = avg_input_tokens / (tps * PREFILL_SPEEDUP)
    seconds_per_request = decode_s + prefill_s
    req_per_day = 86_400.0 / seconds_per_request
    cap_month = SECONDS_PER_MONTH / seconds_per_request
    util: Optional[float] = None
    if monthly_requests is not None:
        util = monthly_requests * seconds_per_request / SECONDS_PER_MONTH * 100.0
    return Capacity(
        seconds_per_request=seconds_per_request,
        tps=tps,
        avg_input_tokens=avg_input_tokens,
        avg_output_tokens=avg_output_tokens,
        req_per_day=req_per_day,
        req_per_month_capacity=cap_month,
        monthly_requests=monthly_requests,
        utilization_pct=util,
    )