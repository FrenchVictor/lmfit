"""Capacity model + heterogeneous sharding — pure stdlib, no hardware."""
import json

import pytest

from lmfit_cli.capacity import capacity
from lmfit_cli.cli import main


# ---- capacity model -----------------------------------------------------------

def test_capacity_seconds_per_request():
    c = capacity(tps=60.0, avg_input_tokens=1000, avg_output_tokens=500)
    # decode 500/60 ≈ 8.33 s + prefill 1000/(60×8) ≈ 2.08 s
    assert c.seconds_per_request == pytest.approx(10.42, abs=0.01)


def test_capacity_utilization_headroom():
    c = capacity(tps=60.0, monthly_requests=30_000)
    assert not c.saturated
    util = c.utilization_pct
    assert util is not None and 0 < util < 20


def test_capacity_saturation_flagged():
    c = capacity(tps=10.0, avg_input_tokens=4000, avg_output_tokens=2000,
                 monthly_requests=500_000)
    assert c.saturated
    util = c.utilization_pct
    assert util is not None and util > 100


def test_capacity_no_volume_gives_util_none():
    c = capacity(tps=60.0)
    assert c.utilization_pct is None and not c.saturated


def test_capacity_rejects_bad_tps():
    with pytest.raises(ValueError):
        capacity(tps=0)


def test_capacity_roundtrip_dict():
    d = capacity(tps=60.0, monthly_requests=30_000).as_dict()
    assert d["saturated"] is False
    assert "req_per_month_capacity" in d


# ---- heterogeneous sharding (CLI e2e) ------------------------------------------

def test_cli_gpus_heterogeneous_json(capsys):
    rc = main(["--gpus", "24,16", "--no-breakeven", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    # (24 + 16) × 0.85 = 34 GB effective budget
    assert payload["fit"]["vram_gb"] == pytest.approx(34.0)
    assert "heterogeneous" in payload["fit"]["note"]


def test_cli_gpus_conflicts_with_multi_gpu(capsys):
    with pytest.raises(SystemExit):
        main(["--gpus", "24,16", "--multi-gpu", "2"])


def test_cli_capacity_in_json(capsys):
    rc = main(["--vram", "24", "--no-breakeven", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["capacity"]["seconds_per_request"] > 0


def test_cli_no_capacity_flag(capsys):
    rc = main(["--vram", "24", "--no-breakeven", "--no-capacity", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["capacity"] is None