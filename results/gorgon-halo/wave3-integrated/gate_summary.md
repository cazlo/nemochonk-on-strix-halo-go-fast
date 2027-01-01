# Wave 3 Integrated (`wt-w3-integrated`, tag `nemochonk-w3-integrated`, HEAD `4bbc6a2cf`) Clean Verification Suite — Gorgon Halo (`gfx1151`, LPDDR5X-8533)

All runs executed on 100% idle Gorgon Halo (`gpu_busy=0`, `kfd_procs=0`, `sclk=3000 MHz`, `mclk=1066 MHz`) with mandatory NemoChonk runtime flags (`-lm none --no-mmproj -ngl 99 -fa on --kv-unified --requant-trunk-q4k --cache-prefill-panels --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.005 --reasoning-effort high`).

## 1. Tier 1 — Numerics & Async Gate (`wikitext-2`, 4 chunks, `c=512`, `--requant-trunk-q4k --kv-unified --cache-prefill-panels`)
- `HIP_LAUNCH_BLOCKING=0`: **`5.1042 ± 0.38992`** (`2.06s/pass`)
- `HIP_LAUNCH_BLOCKING=1`: **`5.1042 ± 0.38992`** (`2.37s/pass`)
- **`diff = 0.0000` (bit-exact PASS)**

## 2. Tier 2 — `llama-bench` Prefill & Decode (lossless `Q8_0` head, `-fa 1 -ngl 99 -lm none -r 3`)

| Benchmark | Phase 0 (`4a1463166`, `-ub 512`) | `v3-final` (`9c927e32e`) | `w2e-integrated` (`d8f7472e6`) | `w3-integrated` (`cpp=0`, 0 extra VRAM) | **`w3-integrated` (`cpp=1`, `-ub 2048`)** | **`w3-integrated` (`cpp=1`, `-ub 4096`)** | Gain vs Phase 0 (`-ub 4096, cpp=1`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`pp4096` (`rq4k=1`)** | 849.41 | 1,317.56 | 2,071.40 | 2,291.03 ± 7.02 | **2,226.38 ± 1.18** | **2,343.44 ± 4.19** | **+175.9% (2.76x)** |
| **`pp16384` (`rq4k=1`)** | 806.34 | 1,229.21 | 2,038.10 | 2,255.55 ± 0.62 | **2,164.67 ± 1.06** | **2,309.64 ± 1.11** | **+186.4% (2.86x)** (`98.6%` of `pp4096`) |
| **`pp32768` (`rq4k=1`)** | 743.97 | 1,142.83 | 1,977.78 | 2,181.69 ± 0.81 | **2,037.30 ± 16.14** | **2,233.45 ± 0.70** | **+200.2% (3.00x!)** (`95.3%` of `pp4096`) |
| **`pp4096` (`rq4k=0`, FULL `Q8_0` trunk)** | 849.41 | 1,277.63 | 2,057.24 | — | — | **2,342.88 ± 3.09** | **+175.8% (2.76x, zero trunk requant!)** |
| **`tg256` (`HEAD_SCREEN=OFF`)** | 31.76 | 47.90 | 49.68 | — | **49.96 ± 0.05** | — | **+57.3%** (+0.28 vs Wave 2E) |

### `rocprofv3 --kernel-trace` on `pp4096` (`-b 4096 -ub 4096 --cache-prefill-panels 1 -r 2`, steady-state **`1,739.5 ms/pass`** vs Wave 2E `2,027.0 ms/pass`)
- **`f16_tile_product_256x128_kernel`**: `618.97 ms/pass` (35.6%, x296/pass)
- **`mxfp4_regw_moe_kernel` (all `NA=3/2/1`, `W1`+`W2`)**: `507.89 ms/pass` (29.2%)
- **`hc_write_read_rms_norm<false,true>` + `hc_read_rms_norm<true,false,true>`**: `165.20 + 37.11 = 202.31 ms/pass` (101/101 HC calls emitting fused F16 `x_panel` directly!)
- **`ssm_conv_state_f4_qkv_l2norm`**: **`89.83 ms/pass`** (`l2_norm_f32 = 0.0 ms`, `cpy_scalar = 0.0 ms` — down from `179.6 ms/pass`!)
- **`gqa16_d256_fa_hip_kernel<8>`**: `76.64 ms/pass`
- **`gated_delta_net_gdp3_prefill_v2_hip_kernel`**: **`58.59 ms/pass`** (down from `130.0 ms/pass` — **2.22x faster!**)
- **`pack_x_f32_to_f16_panel_kernel`**: **`32.99 ms/pass`** (down from `104.55 ms/pass` — **-68.4%!**)
- **`dequant_q4_K` / `dequant_q8_0`**: **`0.0 ms/pass` steady-state** (1-time cache fill only)

## 3. Tier 3A — `-np 1` Agentic Session Replay (`d2t-48k-corpus-n2`, lossless `Q8_0` head, `probabilistic`, `--cache-prefill-panels`, `0` GDP splits)

| Category | Eval tok/s | Agg Wall tok/s | Prefill tok/s | p95 TTFT | Draft Accept / Mean Len |
|---|---:|---:|---:|---:|---:|
| **`code`** | **66.63** | **60.43** | 224.2 | 943 ms | 46.9% / 1.94 |
| **`prose_thinking`** | **64.34** | **61.46** | 326.9 | 335 ms | 44.5% / 1.89 |
| **`agentic_multiturn`** | **75.30** | **61.88** | 478.8 | 546 ms | 55.8% / 2.29 |

*(75.30 eval tok/s on `agentic_multiturn` is a new all-time record — **+137.1% / 2.37x** over Phase 0 `31.76` with 100% lossless `Q8_0` LM head!)*

## 4. Tier 3B — Multi-Slot Continuous-Queue Scaling (`35s`, `-b 4096 -ub 4096`, lossless `Q8_0` head, `rq4k=1`, `--cache-prefill-panels`, `0` GDP splits)

| `-np` | Config | Category | Per-Slot Eval tok/s | Agg Decode tok/s | Agg Wall tok/s | p95 TTFT | Draft Accept / Mean Len |
|---:|---|---|---:|---:|---:|---:|---:|
| **4** | **`d2t-48k-corpus-n2`** | **`code`** | **35.37** | **141.48** | **130.93** | 658.1 ms | 53.2% / 2.06 |
| **4** | **`d2t-48k-corpus-n2`** | **`agentic_multiturn`** | **35.60** | **142.38** | **128.97** | 957.2 ms | 57.6% / 2.15 |
| **8** | **`AR`** | **`code`** | **24.40** | **195.16** | **178.70** | 683.0 ms | — |
| **12** | **`AR`** | **`code`** | **19.91** | **238.93** | **217.55** | 935.6 ms | — |
| **16** | **`AR`** | **`code`** | **16.96** | **271.44** | **246.80** | 1,086.3 ms | — |

## 5. Tier 4 — Tool-Call Sanity (`[TOOL_CALLS]name[ARGS]{...}`)
- **PASS**: `get_weather({"city": "Tokyo"})`, `finish_reason: "tool_calls"`, `leaked_markers: false`.
