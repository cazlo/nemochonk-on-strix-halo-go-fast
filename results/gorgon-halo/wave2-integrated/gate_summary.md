# Wave 2 Integrated (`wt-w2-integrated`, tag `nemochonk-w2-integrated`, HEAD `8e30e271c`) Clean Verification Suite — Gorgon Halo (`gfx1151`, LPDDR5X-8533)

All runs executed on 100% idle Gorgon Halo (`gpu_busy=0`, `kfd_procs=0`, `sclk=3000 MHz`, `mclk=1066 MHz`) with mandatory NemoChonk runtime flags (`-lm none --no-mmproj -ngl 99 -fa on --kv-unified --requant-trunk-q4k -b 2048 -ub 2048 --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.005 --reasoning-effort high`).

## 1. Tier 1 — Numerics & Async Gate (`wikitext-2`, 4 chunks, `c=512`, `--requant-trunk-q4k --kv-unified`)
- `HIP_LAUNCH_BLOCKING=0`: **`5.0970 ± 0.38867`** (`2.00s/pass`)
- `HIP_LAUNCH_BLOCKING=1`: **`5.0970 ± 0.38867`** (`2.19s/pass`)
- **`diff = 0.0000` (bit-exact PASS; matches Phase 0 `5.0972`)**

## 2. Tier 2 — `llama-bench` Prefill & Synthetic Decode (`-b 2048 -ub 2048 -fa 1 -ngl 99 -lm none --requant-trunk-q4k -r 3`)

| Benchmark | Phase 0 (`4a1463166`, `-ub 512`) | `v3-final` (`9c927e32e`, `rq4k=1`, `Q8_0`) | **`w2-integrated` (`8e30e271c`, `Q8_0` head)** | **`w2-integrated` (`Q6_K` head)** | Gain vs `v3-final` / Phase 0 |
|---|---:|---:|---:|---:|---:|
| **`pp4096`** | 849.41 | 1,317.56 | **1,383.95 ± 1.74** | **1,388.17 ± 2.69** | **+5.0% / +62.9%** (`+5.4% / +63.4%` Q6_K) |
| **`pp16384`** | 806.34 | 1,229.21 | **1,359.58 ± 0.45** | — | **+10.6% / +68.6%** (98.2% of `pp4096`!) |
| **`pp32768`** | 743.97 | 1,142.83 | **1,331.15 ± 1.66** | — | **+16.5% / +78.9%** (96.2% of `pp4096`!) |
| `tg256` (`HEAD_SCREEN=OFF`) | 31.76 | 47.90 (`Q8_0`) / 49.82 (`Q6_K`) | 49.57 ± 0.05 | 51.74 ± 0.05 | +3.5% / +56.1% (`Q8_0`) |
| `tg256` (`HEAD_SCREEN=ON`*) | 31.76 | 47.90 / 49.82 | 45.11 ± 0.07* | 46.93 ± 0.07* | *(synthetic token-0 artifact; real text is **+8.1%..+8.2%** below)* |

*\*Note: `llama-bench` synthetic `tg256` feeds token ID 0 repeatedly, producing un-peaked/uniform logits where Cauchy-Schwarz `head_screen` falls back to coarse+fine (`-9%`). On real text in `llama-server` below, `HEAD_SCREEN=ON` delivers **+8.1%..+8.2%** on lossless `Q8_0` head.*

## 3. Tier 3A — `-np 1` Agentic Session Replay (`probabilistic`, `0` GDP splits)

| Config | Head Quant | `code` Eval / Agg (Acc / Len) | `prose_thinking` Eval / Agg (Acc / Len) | `agentic_multiturn` Eval / Agg (Acc / Len) |
|---|---|---:|---:|---:|
| `AR` (`HEAD_SCREEN=OFF`) | `Q8_0` (lossless) | 46.61 / 44.99 | — | 46.22 / 42.15 |
| **`AR` (`HEAD_SCREEN=ON`, default)** | **`Q8_0` (lossless)** | **50.38 / 48.49 (+8.1%)** | — | **50.02 / 45.28 (+8.2%)** |
| **`d2t-48k-corpus-n2` (default)** | **`Q8_0` (lossless)** | **60.02 / 56.68** (45.3% / 1.91) | **60.93 / 58.29** (48.0% / 1.96) | **70.55 / 59.84** (**61.0% / 2.30**, **+122.1% vs Phase 0!**) |
| `d2t-48k-corpus-n2` (`GUMBEL=1`) | `Q6_K` | 58.79 / 55.61 (43.5% / 1.87) | 60.36 / 57.46 (46.2% / 1.93) | 68.59 / 58.82 (59.4% / 2.25) |
| `d2t-48k-corpus-n2` (`GUMBEL=0`) | `Q6_K` | 58.75 / 55.58 (43.5% / 1.87) | 60.35 / 57.44 (46.2% / 1.93) | 68.61 / 58.85 (59.4% / 2.25) |
| `d2t-48k-corpus-n3` (`fusion.cu:600`) | `Q6_K` | 54.17 / 51.29 (33.6% / 2.01) | 60.02 / 57.38 (42.0% / 2.25) | 66.77 / 55.66 (47.5% / 2.64) |

**Key Breakthrough**: With `nemochonk_head_screen` active on lossless `Q8_0` head, **`Q8_0` lossless beats `Q6_K` head across ALL 3 categories** (`70.55` vs `68.59` on `agentic_multiturn`, `60.93` vs `60.36` on `prose_thinking`, `60.02` vs `58.79` on `code`) because lossless `Q8_0` maintains higher draft acceptance (`61.0%` vs `59.4%`) while Cauchy-Schwarz screening removes the `Q8_0` LM-head bandwidth tax!

## 4. Tier 3B — Multi-Slot Continuous-Queue AR Scaling (`code`, `35s`, lossless `Q8_0` head, `rq4k=1`, `0` GDP splits)

| `-np` | Per-Slot Eval tok/s | Agg Decode tok/s | Agg Wall tok/s | vs `v3-final` Agg Wall | vs `v3-final` Agg Decode | GDP 1-Slot Splits |
|---:|---:|---:|---:|---:|---:|---:|
| **4** | **29.59** | **118.37** | **110.31** | **+6.1%** (vs `103.92`) | **+6.6%** (vs `111.0`) | **0** |
| **8** | **21.41** | **171.30** | **159.13** | **+13.1%** (vs `140.69`) | **+13.3%** (vs `151.2`) | **0** |
| **12** | **17.32** | **207.79** | **191.49** | **+7.4%** (vs `178.29`) | **+7.4%** (vs `193.4`) | **0** |
| **16** | **14.65** | **234.44** | **216.55** | **+8.1%** (vs `200.31`) | **+7.8%** (vs `217.4`) | **0** |

The `M <= 4` dispatch gate on `nemochonk_head_screen` (`d1cb2d8cb`) completely eliminated the `-np 8` regression (`133.00 -> 159.13 agg wall`, **+19.6%** recovery!) while preserving the full `+8.1%..+8.2%` win at `M=1..4`.

## 5. Tier 4 — Tool-Call Sanity (`[TOOL_CALLS]name[ARGS]{...}`)
- **PASS**: `get_weather({"city": "Tokyo"})`, `finish_reason: "tool_calls"`, `leaked_markers: false`.
