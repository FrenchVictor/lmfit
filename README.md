# lmfit

[![CI](https://github.com/FrenchVictor/lmfit/actions/workflows/ci.yml/badge.svg)](https://github.com/FrenchVictor/lmfit/actions/workflows/ci.yml)
[![Python 3.10–3.13](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue)](https://github.com/FrenchVictor/lmfit/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**Find the biggest local LLM that fits your hardware — and the breakeven where self-hosting beats the API.**

`lmfit` answers three questions in one command:

1. **What fits** — detect your GPU / VRAM / RAM and tell you the *biggest*
   model in a curated set that actually runs, at the best quant that fits,
   flagging the edge cases ("tight", "needs CPU offload — slower").
2. **Breakeven** — the number nobody prints: *how many requests per month do
   you need before self-hosting beats the API?* It amortises your hardware and
   counts the electricity, so you get an honest verdict, not fanboi math.
3. **Capacity** — can the box actually *keep up*? Sequential throughput at your
   token sizes, utilization at your monthly volume, and a saturation flag when
   the answer is no.

Zero required dependencies (pure Python stdlib). Optional extras: `rich` for a
prettier terminal UI, `psutil` for better RAM detection on Linux/macOS.

```bash
pip install lmfit-cli          # or: pip install "lmfit-cli[rich]"
lmfit                          # auto-detect this machine
lmfit --vram 12 --requests 50000
lmfit serve                    # tiny local web dashboard
```

## What it does

### Detects your hardware

- **NVIDIA** via `nvidia-smi` (works on Windows/Linux/macOS, no drivers needed beyond the GPU driver)
- **AMD / Intel** via `rocm-smi` / sysfs on Linux
- **Apple Silicon** unified memory as a fallback VRAM estimate
- System RAM via `psutil` if installed, else a stdlib ctypes call on Windows

### Recommends models that fit

A curated set of ~38 popular local LLMs through December 2026 (Llama 3.x/4,
Qwen 3/3.8/4, DeepSeek-R1/V4, Gemma 3/4, Mistral Large 3, GPT-OSS, Muse Spark
Open…), each tagged dense or MoE with its parameter count — sizes cross-checked
against published GGUF file sizes. For your VRAM it picks the **best quantization that fits** per
model (Q8_0 → Q2_K), then ranks models by size and prints the biggest one that
runs entirely in VRAM — plus which ones need CPU offload (and how slow that is).

### Computes the breakeven

Self-hosting has a fixed cost (hardware amortised + electricity) and a near-zero
marginal cost. The API charges per token forever. `lmfit` solves for the monthly
request volume where they cross, then tells you who wins at *your* volume:

```text
BREAKEVEN  (self-host vs API)
  API per request   : $0.0105
  Local per request : $0.0007  (fixed $97.22/mo amortised)
  Breakeven         : ~9,950 req/month (~332/day)
  At 30,000 req/month:
      API   : $315.00
      Local : $119.10
      => LOCAL WINS by $195.90/month
```

### Capacity — can the box keep up?

Breakeven says self-hosting is cheaper. Capacity says whether the box can
actually *serve* that volume:

```text
CAPACITY  (can the box keep up?)
  Time per request : ~10.4 s (decode 500 tok @ 60/s + prefill)
  Sequential cap   : ~8,294 req/day (~252,457/month)
  At 30,000 req/month: ~12% utilization — headroom for bursts/batching
```

If your volume exceeds what the box can generate in a month, it says
**SATURATED** instead of pretending. `--no-capacity` skips the section.

### Compare two boxes

Planning an upgrade? Put two machines side by side and get a capacity verdict:

```bash
lmfit --vram 24 --vs 16,32        # this box (24 GB) vs a 16 GB / 32 GB RAM box
lmfit --gpus 24,16                # heterogeneous sharding (mixed cards)
```

The verdict is honest about what changes: how many models fit fully on each, and
the biggest full-fit on each. No fake scores — the same engine, run twice.

### Heterogeneous multi-GPU

Mixed cards? List them and lmfit budgets the sum with a coarse pipeline/
imbalance loss (×0.85 — bubbles are real):

```bash
lmfit --gpus 24,16              # "a 4090 + a 3060 12GB = ~34 GB effective?"
```

Mutually exclusive with `--multi-gpu` (which assumes identical cards).

### Local web dashboard

```bash
lmfit serve                     # http://127.0.0.1:8347
```

A single self-contained page (zero dependencies, works offline): VRAM budget bar,
what fits, breakeven and capacity live as you tweak the form. The same engine is
exposed as JSON at `/api/fit` for scripting. Binds to localhost by default —
`--host 0.0.0.0` if you really mean it.

### Machine-readable output

```bash
lmfit --json | jq '.best'
```

Every section (hardware, fits, breakeven, capacity, compare) is in the JSON for
CI pipelines and scripts.

## Usage

```text
lmfit [options]

  --vram GB            Target VRAM (default: auto-detect)
  --ram GB             Target free RAM (default: auto-detect)
  --requests N         Monthly request volume for breakeven (default: 30000)
  --in-price $/1M      API input price (default: 3.0)
  --out-price $/1M     API output price (default: 15.0)
  --in-tokens N        Avg input tokens/request (default: 1000)
  --out-tokens N       Avg output tokens/request (default: 500)
  --hw-cost $          Hardware cost to amortise (default: 3500; use 0 if owned)
  --lifespan months    Amortisation window (default: 36)
  --watts W            Sustained system power draw (default: 350)
  --rate $/kWh         Electricity rate (default: 0.30)
  --tps N              Sustained aggregate generation speed, tokens/sec (default: 60)
  --models FILE.toml   Custom model set instead of the curated one
  --context TOKENS     Context length for the KV budget (default: 8192)
  --multi-gpu N        Shard across N identical GPUs
  --gpus VRAM,...      Heterogeneous sharding, e.g. --gpus 24,16
  --vs VRAM,RAM        Compare against a second box
  --json               JSON output
  --max-results N      Max model rows printed (default: 12)
  --no-breakeven       Skip the breakeven section
  --no-capacity        Skip the capacity section
  -v, --verbose        List skipped models too
  --list-models        Show the curated set and exit
```

### Custom model sets

Point `--models` at a TOML file to fit *your* set instead of the curated one:

```toml
[[model]]
name = "My Fine-tune 32B"
params_b = 32.0
kind = "dense"          # or "moe"
family = "internal"
note = "fine-tuned on support tickets"
```

```bash
lmfit --models examples/custom-models.toml --vram 24
```

## How it works (the honest math)

### Sizing

- **Weights** ≈ `params_b × bytes_per_param(quant) × 1.07` — the 7% covers
  runtime buffers, CUDA context and non-quantised tensors.
- **KV cache budget** scales with `--context`: ~0.6 GB at 8k tokens, linear above.
- A model is a **full fit** if weights + KV ≤ VRAM − headroom (2 GB default).
- If it doesn't fit but RAM can hold the overflow, it's an **offload** verdict —
  flagged as slower, never hidden.

### Breakeven

```
local_fixed/mo = hardware/lifespan + watts × rate × hours_per_month / 1000
api_cost/req   = in_tokens×in_price/1M + out_tokens×out_price/1M
breakeven      = local_fixed / (api_cost − local_marginal)
```

### Capacity

```
time/req ≈ out_tok / tps + in_tok / (tps × 8)     # prefill ~8× faster, coarse
capacity req/month = seconds_in_month / time_per_req
utilization % = requests × time_per_req / seconds_in_month
```

`--tps` is the sustained **aggregate** decode rate of the box under load.
Batching schedulers (vLLM, llama.cpp server) change the shape of this curve —
we flag saturation rather than model them.

## Limitations (read this)

- Model sizes are **public specs**, not measured on your machine. Always verify
  against the model card / `llama.cpp` output before committing hardware.
- Quant byte-per-param ratios are approximations; real GGUF files vary.
- The breakeven is a **simple amortisation** — it ignores depreciation curves,
  idle time, and the value of your time. It's a directional tool, not a CFO.
- Capacity assumes steady aggregate `--tps`; bursty batching changes the curve
  (we flag saturation, we don't schedule).
- `--gpus` uses a coarse ×0.85 efficiency factor for mixed cards; real pipeline
  bubbles depend on layer splits and interconnect.

## Roadmap

Shipped in 0.5.1:

- [x] Conditional-memory models accounted for — DeepSeek-V4.1-Flash (Engram),
      Qwen3.8-Flash-Next (n-gram + MTP): backbone sized, tables flagged

Shipped in 0.5.0:

- [x] Model set refreshed to 36 curated models through December 2026
      (Qwen4, DeepSeek-V4, Gemma 4, Muse Spark Open, Flint 1.1…)

Shipped in 0.4.0:

- [x] Capacity verdict — "can the box keep up?" (throughput + utilization)
- [x] `--gpus VRAM,...` — heterogeneous sharding (coarse efficiency model)
- [x] Model set extended to 21 curated models
- [x] Issue templates + PR template

Shipped in 0.3.0:

- [x] Side-by-side compare (`--vs`) with an honest capacity verdict
- [x] Local web dashboard (`lmfit serve`, zero deps)
- [x] JSON output for every section (CI / scripting friendly)

Open (want to contribute? see CONTRIBUTING.md):

- [ ] Config file for saved defaults (`lmfit.toml`)
- [ ] Batch/CSV export for checking a fleet of boxes

## License

MIT — see [LICENSE](LICENSE).