# Wave 2E Integrated (`wt-w2e-integrated`, tag `nemochonk-w2e-integrated`, HEAD `d8f7472e6`) Clean Verification Suite — Gorgon Halo (`gfx1151`, LPDDR5X-8533)

All runs executed on 100% idle Gorgon Halo (`gpu_busy=0`, `kfd_procs=0`, `sclk=3000 MHz`, `mclk=1066 MHz`) with mandatory NemoChonk runtime flags (`-lm none --no-mmproj -ngl 99 -fa on --kv-unified --requant-trunk-q4k --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.005 --reasoning-effort high`).

## 1. Tier 1 — Numerics & Async Gate (`wikitext-2`, 4 chunks, `c=512`, `--requant-trunk-q4k --kv-unified`)
- `HIP_LAUNCH_BLOCKING=0`: **`5.0989 ± 0.38878`** (`2.26s/pass`)
- `HIP_LAUNCH_BLOCKING=1`: **`5.0989 ± 0.38878`** (`2.49s/pass`)
- **`diff = 0.0000` (bit-exact PASS; within `+0.0017` of Phase 0 `5.0972`)**

## 2. Tier 2 — `llama-bench` Prefill & Decode (lossless `Q8_0` head, `-fa 1 -ngl 99 -lm none -r 3`)

| Benchmark | Phase 0 (`4a1463166`, `-ub 512`) | `v3-final` (`9c927e32e`, `-ub 2048`) | `w2-integrated` (`8e30e271c`) | `w2d-integrated` (`ce1a7e8c0`, `-ub 4096`) | **`w2e-integrated` (`d8f7472e6`, `-ub 2048`)** | **`w2e-integrated` (`d8f7472e6`, `-ub 4096`)** | Gain vs Phase 0 (`-ub 4096`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`pp4096` (`rq4k=1`)** | 849.41 | 1,317.56 | 1,383.95 | 1,859.77 | **1,936.72 ± 1.94** | **2,071.40 ± 3.26** | **+143.9% (2.44x)** |
| **`pp16384` (`rq4k=1`)** | 806.34 | 1,229.21 | 1,359.58 | 1,820.06 | **1,886.09 ± 0.85** | **2,038.10 ± 1.61** | **+152.8% (2.53x)** (`98.4%` of `pp4096`) |
| **`pp32768` (`rq4k=1`)** | 743.97 | 1,142.83 | 1,331.15 | 1,767.48 | **1,827.96 ± 0.50** | **1,977.78 ± 0.84** | **+165.8% (2.66x)** (`95.5%` of `pp4096`) |
| **`pp4096` (`rq4k=0`, FULL `Q8_0` trunk)** | 849.41 | 1,277.63 | — | 1,356.66 | — | **2,057.24 ± 2.87** | **+142.2% (2.42x, zero trunk requant!)** |
| **`tg256` (`HEAD_SCREEN=OFF`)** | 31.76 | 47.90 | 49.57 | 49.64 | **49.68 ± 0.02** | — | **+56.4%** (0 decode regression) |

### `rocprofv3 --kernel-trace` on `pp4096` (`-b 4096 -ub 4096 -r 1`, steady-state per-pass; total GPU time slashed `6,756 -> 4,710 ms`)
- **`f16_tile_product_256x128_kernel`**: `1,232.79 ms` (x592, **`616.4 ms/pass`** — **2.19x faster** than Wave 2D `1,347.1 ms/pass`!)
- **`mxfp4_regw_moe_kernel` (`W1` + `W2`)**: `400.73 + 373.62 = 774.35 ms` (**`387.2 ms/pass`** — slashed >65% from Wave 2!)
- **`hc_write_read_rms_norm_f32_kernel`**: `274.58 ms` (**`137.3 ms/pass`** — down `-39%` from `226.1 ms/pass`!)
- **`gated_delta_net_gdp3_prefill_hip_kernel<float, true>`**: `259.94 ms` (`130.0 ms/pass`)
- **`pack_x_f32_to_f16_panel_kernel`**: `209.11 ms` (`104.6 ms/pass`)
- **`ssm_conv_state`**: `170.28 ms` (`85.1 ms/pass`)
- **`gqa16_d256_fa_hip_kernel<8>`**: `153.00 ms` (`76.5 ms/pass`)
- **`l2_norm_f32`**: `126.80 ms` (`63.4 ms/pass`)
- **`quantize_mmq_q8_1`**: **`0 ms` (100% eliminated)**

## 3. Tier 3A — `-np 1` Agentic Session Replay (`d2t-48k-corpus-n2`, lossless `Q8_0` head, `probabilistic`, `0` GDP splits)

| Category | Eval tok/s | Agg Wall tok/s | Prefill tok/s | p95 TTFT | Draft Accept / Mean Len |
|---|---:|---:|---:|---:|---:|
| **`code`** | **64.46** | **58.74** | 224.8 | 929 ms | 44.0% / 1.88 |
| **`prose_thinking`** | **61.14** | **58.53** | 323.6 | 338 ms | 40.9% / 1.81 |
| **`agentic_multiturn`** | **71.50** | **59.71** | 479.5 | 555 ms | 51.3% / 2.15 |

*(71.50 eval tok/s on `agentic_multiturn` is a new all-time record — **+125.1% / 2.25x** over Phase 0 `31.76` with 100% lossless `Q8_0` LM head!)*

## 4. Tier 3B — Multi-Slot Continuous-Queue AR Scaling (`code`, `35s`, lossless `Q8_0` head, `rq4k=1`, `0` GDP splits)

| `-np` | Per-Slot Eval tok/s | Agg Decode tok/s | Agg Wall tok/s | vs `v3-final` (`9c927e32e`) | GDP 1-Slot Splits |
|---:|---:|---:|---:|---:|---:|
| **4** | **32.98** | **131.91** | **121.82** | **+17.2% wall / +18.8% decode** | **0** |
| **8** | **24.53** | **196.24** | **179.75** | **+27.8% wall / +29.8% decode** | **0** |
| **12** | **20.05** | **240.57** | **218.78** | **+22.7% wall / +24.4% decode** | **0** |
| **16** | **17.05** | **272.80** | **247.36** | **+23.5% wall / +25.5% decode** | **0** |

## 5. Tier 4 — Tool-Call Sanity (`[TOOL_CALLS]name[ARGS]{...}`)
- **PASS**: `get_weather({"city": "Tokyo"})`, `finish_reason: "tool_calls"`, `leaked_markers: false`.
