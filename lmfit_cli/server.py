"""lmfit serve — a tiny local web dashboard for the fit engine.

Zero dependencies (stdlib http.server only), binds localhost by default, no
network calls anywhere. The page is one embedded HTML string on purpose: the
dashboard must work offline, exactly like the CLI.
"""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from . import __version__
from .hardware import detect
from .models import DEFAULT_CONTEXT_TOKENS, MODELS, compute_fits
from .pricing import ApiCostParams, LocalCostParams, breakeven


def build_payload(query: dict) -> dict:
    """Build the fit+breakeven payload from raw query-string params.

    Every param is optional (defaults mirror the CLI). Raises ValueError on
    malformed input; the HTTP handler turns that into a clean 400 JSON error.
    """

    def num(key, cast=float, default=None):
        raw = query.get(key, [None])[0]
        if raw is None or raw == "":
            return default
        try:
            return cast(raw)
        except ValueError:
            raise ValueError(f"invalid number for '{key}': {raw!r}")

    hw = detect()
    vram = num("vram", float, hw.primary_vram_gb)
    free_ram = num("ram", float, hw.free_ram_gb)
    total_ram = num("total_ram", float, hw.total_ram_gb)
    context = num("context", int, DEFAULT_CONTEXT_TOKENS) or DEFAULT_CONTEXT_TOKENS
    n_gpus = max(1, int(num("multi_gpu", int, 1)))
    vram_total = (vram * n_gpus) if vram else None

    fitres = compute_fits(
        MODELS, vram_total, free_ram, total_ram, context_tokens=context
    )
    note = ""
    if n_gpus > 1 and vram:
        note = (
            f"VRAM sharded across {n_gpus} GPUs "
            f"({vram:g} GB each -> {vram_total:.0f} GB total budget)"
        )

    be = None
    if not num("no_breakeven", int, 0):
        local = LocalCostParams(
            hardware_cost=num("hw_cost", float, 3500.0),
            lifespan_months=int(num("lifespan", int, 36)),
            watts=num("watts", float, 350.0),
            electricity_rate=num("rate", float, 0.30),
            tokens_per_second=num("tps", float, 60.0),
        )
        api = ApiCostParams(
            input_price=num("in_price", float, 3.0),
            output_price=num("out_price", float, 15.0),
            avg_input_tokens=int(num("in_tokens", int, 1000)),
            avg_output_tokens=int(num("out_tokens", int, 500)),
        )
        be = breakeven(local, api, monthly_requests=int(num("requests", int, 30_000)))

    return {
        "version": __version__,
        "hardware": {
            "gpus": [
                {"name": g.name, "vram_gb": g.vram_gb, "kind": g.kind}
                for g in hw.gpus
            ],
            "total_ram_gb": total_ram,
            "free_ram_gb": free_ram,
            "os": hw.os,
            "arch": hw.arch,
        },
        "fit": {**fitres.as_dict(), "note": note},
        "context_tokens": context,
        "multi_gpu": n_gpus,
        "breakeven": be.as_dict() if be else None,
    }


PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>lmfit dashboard</title>
<style>
  :root { --bg:#0d1117; --card:#161b22; --border:#30363d; --fg:#e6edf3;
          --dim:#8b949e; --accent:#39c5cf; --ok:#3fb950; --warn:#d29922; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--fg);
         font:14px/1.5 ui-monospace,'Cascadia Code',Consolas,monospace; }
  .wrap { max-width:980px; margin:0 auto; padding:24px 16px 64px; }
  h1 { font-size:20px; margin:0 0 4px; } h1 span.logo { color:var(--accent); }
  .sub { color:var(--dim); margin-bottom:20px; }
  form { display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr));
         gap:10px; background:var(--card); border:1px solid var(--border);
         border-radius:8px; padding:14px; }
  label { display:block; color:var(--dim); font-size:12px; margin-bottom:3px; }
  input { width:100%; background:var(--bg); color:var(--fg);
          border:1px solid var(--border); border-radius:6px; padding:6px 8px;
          font:inherit; }
  button { grid-column:1/-1; background:var(--accent); color:#04262a; border:0;
           border-radius:6px; padding:9px; font:inherit; font-weight:700;
           cursor:pointer; }
  .verdict { margin:18px 0; padding:12px 14px; border:1px solid var(--accent);
             border-radius:8px; background:var(--card); }
  table { width:100%; border-collapse:collapse; background:var(--card);
          border:1px solid var(--border); }
  th,td { padding:7px 10px; text-align:left; border-bottom:1px solid var(--border);
          white-space:nowrap; }
  th { color:var(--dim); font-size:12px; text-transform:uppercase; }
  td.bar { width:32%; } td.bar i { display:block; height:9px;
          background:var(--accent); border-radius:4px; min-width:2px; }
  .ok{color:var(--ok);} .warn{color:var(--warn);} .dim{color:var(--dim);}
  h2 { font-size:15px; margin:26px 0 8px; color:var(--accent); }
  #err { color:#f85149; margin:10px 0; white-space:pre-wrap; }
</style>
</head>
<body><div class="wrap">
<h1><span class="logo">lmfit</span> dashboard <span class="dim" id="ver"></span></h1>
<div class="sub">Biggest local LLM that fits + self-host breakeven. Empty fields = auto-detect this machine.</div>
<form id="f">
  <div><label>VRAM (GB)</label><input name="vram" placeholder="auto"></div>
  <div><label>Free RAM (GB)</label><input name="ram" placeholder="auto"></div>
  <div><label>Context (tokens)</label><input name="context" placeholder="8192"></div>
  <div><label>GPUs (N identical)</label><input name="multi_gpu" placeholder="1"></div>
  <div><label>Requests / month</label><input name="requests" placeholder="30000"></div>
  <div><label>HW cost ($)</label><input name="hw_cost" placeholder="3500"></div>
  <div><label>$ / 1M in tokens</label><input name="in_price" placeholder="3"></div>
  <div><label>$ / 1M out tokens</label><input name="out_price" placeholder="15"></div>
  <button type="submit">Run verdict</button>
</form>
<div id="err"></div>
<div id="out"></div>
</div>
<script>
const f=document.getElementById('f'), out=document.getElementById('out'),
      err=document.getElementById('err');
function esc(s){return String(s).replace(/[&<>"]/g,
  c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));}
async function run(){
  err.textContent=''; out.innerHTML='<p class="dim">running…</p>';
  const q=new URLSearchParams();
  for(const [k,v] of new FormData(f)) if(String(v).trim()!=='') q.set(k,String(v).trim());
  try{
    const r=await fetch('/api/fit?'+q); const d=await r.json();
    if(!r.ok){ err.textContent=d.error||('HTTP '+r.status); out.innerHTML=''; return; }
    render(d);
  }catch(e){ err.textContent='request failed: '+e; out.innerHTML=''; }
}
function render(d){
  document.getElementById('ver').textContent='v'+d.version;
  const fit=d.fit, vram=fit.vram_gb||0; let h='';
  if(fit.note) h+='<p class="dim">'+esc(fit.note)+'</p>';
  if(fit.best&&fit.best.fits_vram){
    const b=fit.best;
    h+='<div class="verdict">Biggest full-fit: <b>'+esc(b.model)+'</b> @ '+esc(b.quant)+
       ' (~'+b.vram_gb+' GB of '+vram+' GB)'+(b.tight?' — <span class="warn">tight</span>':'')+'</div>';
  } else {
    h+='<div class="verdict warn">Nothing in the model set fits fully.</div>';
  }
  h+='<h2>What fits</h2><table><tr><th></th><th>Model</th><th>Params</th>'+
     '<th>Quant</th><th>VRAM</th><th class="dim">Budget used</th><th>Note</th></tr>';
  for(const m of fit.fits){
    const pct=vram?Math.min(100,m.vram_gb/vram*100):0;
    h+='<tr><td class="'+(m.fits_vram?'ok':'warn')+'">'+(m.fits_vram?'OK':'OFF')+'</td>'+
       '<td>'+esc(m.model)+'</td><td>'+m.params_b+'B'+(m.kind==='moe'?' MoE':'')+'</td>'+
       '<td>'+esc(m.quant)+'</td><td>'+m.vram_gb+' GB</td>'+
       '<td class="bar"><i style="width:'+pct.toFixed(1)+'%"></i></td>'+
       '<td class="dim">'+esc(m.reason)+'</td></tr>';
  }
  h+='</table>';
  const be=d.breakeven;
  if(be){
    h+='<h2>Breakeven — self-host vs API</h2><div class="verdict">At '+
       be.monthly_requests.toLocaleString()+' req/month: API $'+be.api_month_cost.toFixed(2)+
       ' vs local $'+be.local_month_cost.toFixed(2)+' → <b>'+
       (be.local_cheaper?'LOCAL wins by $'+be.savings_month.toFixed(2)+'/mo'
                        :'API wins by $'+Math.abs(be.savings_month).toFixed(2)+'/mo')+'</b><br>'+
       '<span class="dim">breakeven ≈ '+
       (be.breakeven_req_per_month?Math.round(be.breakeven_req_per_month).toLocaleString()+' req/month'
                                  :'never — local never cheaper at any volume')+'</span></div>';
  }
  out.innerHTML=h;
}
f.addEventListener('submit',e=>{e.preventDefault();run();});
run();
</script>
</body>
</html>
"""


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self._send(PAGE.encode("utf-8"), "text/html; charset=utf-8")
        elif parsed.path == "/api/fit":
            try:
                payload = build_payload(parse_qs(parsed.query))
            except ValueError as exc:
                self._send_json({"error": str(exc)}, status=400)
                return
            self._send_json(payload)
        else:
            self._send_json({"error": "not found"}, status=404)

    def _send(self, body: bytes, ctype: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, obj: dict, status: int = 200) -> None:
        body = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def make_server(host: str = "127.0.0.1", port: int = 0) -> ThreadingHTTPServer:
    """Build the dashboard server (port 0 = ephemeral, for tests)."""
    return ThreadingHTTPServer((host, port), _Handler)


def serve(host: str = "127.0.0.1", port: int = 8347) -> None:
    httpd = make_server(host, port)
    actual_port = httpd.server_address[1]
    print(f"lmfit dashboard → http://{host}:{actual_port}   (Ctrl+C to stop)")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()