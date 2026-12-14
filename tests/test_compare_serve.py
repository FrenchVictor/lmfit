"""Compare engine + local dashboard server — still no network beyond localhost."""
import json
import threading
import urllib.error
import urllib.request

import pytest

from lmfit_cli.compare import compare_configs
from lmfit_cli.server import build_payload, make_server


# ---- compare ------------------------------------------------------------------

def test_compare_bigger_box_wins():
    cmp = compare_configs("24GB", 24.0, 32, 32, "16GB", 16.0, 32, 32)
    # Same count of full-fits at these sizes (quants compress a lot); the real
    # difference is the biggest model each box can run fully.
    assert cmp.a.n_full_fits >= cmp.b.n_full_fits
    assert cmp.a.best.model.params_b > cmp.b.best.model.params_b
    assert "24GB" in cmp.verdict and "wins" in cmp.verdict


def test_compare_equal_is_dead_heat():
    cmp = compare_configs("X", 24.0, 32, 32, "Y", 24.0, 32, 32)
    assert "dead heat" in cmp.verdict


def test_compare_no_vram_anywhere():
    cmp = compare_configs("A", None, 8, 16, "B", None, 8, 16)
    assert "no VRAM info" in cmp.verdict


def test_compare_as_dict_shape():
    cmp = compare_configs("24GB", 24.0, 32, 32, "16GB", 16.0, 32, 32)
    d = cmp.as_dict()
    assert set(d) == {"context_tokens", "verdict", "a", "b"}
    assert d["a"]["fit"]["best"]["params_b"] > d["b"]["fit"]["best"]["params_b"]


# ---- server payload builder ---------------------------------------------------

def test_build_payload_explicit_vram():
    p = build_payload({"vram": ["24"], "no_breakeven": ["1"]})
    assert p["fit"]["vram_gb"] == pytest.approx(24.0)
    assert p["breakeven"] is None
    assert p["multi_gpu"] == 1


def test_build_payload_multi_gpu_and_context():
    p = build_payload({"vram": ["24"], "multi_gpu": ["2"],
                       "context": ["32768"], "no_breakeven": ["1"]})
    assert p["fit"]["vram_gb"] == pytest.approx(48.0)
    assert p["context_tokens"] == 32768
    assert "sharded" in p["fit"]["note"]


def test_build_payload_bad_number_raises():
    with pytest.raises(ValueError):
        build_payload({"vram": ["abc"]})


# ---- live server (localhost only) ----------------------------------------------

@pytest.fixture()
def live_server():
    httpd = make_server(port=0)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{port}"
    httpd.shutdown()
    httpd.server_close()


def test_server_page_and_api(live_server):
    with urllib.request.urlopen(live_server + "/", timeout=5) as r:
        html = r.read().decode("utf-8")
    assert "lmfit" in html.lower()
    assert "<form" in html

    with urllib.request.urlopen(
        live_server + "/api/fit?vram=24&no_breakeven=1", timeout=5
    ) as r:
        data = json.loads(r.read().decode("utf-8"))
    assert data["fit"]["vram_gb"] == pytest.approx(24.0)
    assert data["breakeven"] is None


def test_server_api_bad_input_400(live_server):
    try:
        urllib.request.urlopen(
            live_server + "/api/fit?vram=abc", timeout=5)
        assert False, "expected HTTP 400"
    except urllib.error.HTTPError as e:
        assert e.code == 400
        body = json.loads(e.read().decode("utf-8"))
        assert "error" in body


def test_server_api_404(live_server):
    try:
        urllib.request.urlopen(live_server + "/nope", timeout=5)
        assert False, "expected HTTP 404"
    except urllib.error.HTTPError as e:
        assert e.code == 404