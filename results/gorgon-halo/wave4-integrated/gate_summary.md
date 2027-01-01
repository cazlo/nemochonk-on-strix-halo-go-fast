# Wave 4 Integrated (`wt-w4-integrated`, tag `nemochonk-w4-integrated`, HEAD `576ca14da`) Clean Verification Suite — Gorgon Halo (`gfx1151`, LPDDR5X-8533)

All runs executed on 100% idle Gorgon Halo (`gpu_busy=0`, `kfd_procs=0`, `sclk=3000 MHz`, `mclk=1066 MHz`) with mandatory NemoChonk runtime flags (`-lm none --no-mmproj -ngl 99 -fa on --kv-unified --requant-trunk-q4k --cache-prefill-panels --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.005 --reasoning-effort high`).

## 1. Tier 1 — Numerics & Async Gate (`wikitext-2`, 4 chunks, `c=512`, `--requant-trunk-q4k --kv-unified --cache-prefill-panels`)
- **Default 100% Lossless F16 `h_bucket`**: `HLB=0` **`5.0999 ± 0.38914`** vs `HLB=1` **`5.0999 ± 0.38914`** (**`diff = 0.0000` bit-exact**, `-0.0043` better than Wave 3 `5.1042`)
- **Opt-in `GGML_ENABLE_MOE_E4M4=1` (1B `h_bucket`, `-168 MB` scratch VRAM)**: `HLB=0` **`5.1035 ± 0.38807`** vs `HLB=1` **`5.1035 ± 0.38807`** (**`diff = 0.0000` bit-exact**)

## 2. Tier 2 — `llama-bench` Prefill & Decode (lossless `Q8_0` head, `-fa 1 -ngl 99 -lm none -r 3`)

| Benchmark | Phase 0 (`4a1463166`, `-ub 512`) | `w3-integrated` (`4bbc6a2cf`, `cpp=1`) | `w4-integrated` (`cpp=0`, 0 extra VRAM) | **`w4-integrated` (`cpp=1`, `-ub 2048`)** | **`w4-integrated` (`cpp=1`, `-ub 4096`)** | Gain vs Phase 0 (`-ub 4096, cpp=1`) |
|---|---:|---:|---:|---:|---:|---:|
| **`pp4096` (`rq4k=1`)** | 849.41 | 2,343.44 | 2,321.48 ± 4.98 | **2,257.43 ± 1.34** | **2,375.74 ± 3.18** | **+179.7% (2.80x)** |
| **`pp16384` (`rq4k=1`)** | 806.34 | 2,309.64 | 2,285.44 ± 1.29 | **2,189.59 ± 1.30** | **2,339.61 ± 1.34** | **+190.2% (2.90x)** (`98.5%` of `pp4096`) |
| **`pp32768` (`rq4k=1`)** | 743.97 | 2,233.45 | 2,210.05 ± 1.39 | **2,110.14 ± 5.17** | **2,258.61 ± 0.13** | **+203.6% (3.04x!)** (`95.1%` of `pp4096`) |
| **`pp4096` (`rq4k=0`, FULL `Q8_0` trunk)** | 849.41 | 2,342.88 | — | — | **2,373.11 ± 4.82** | **+179.4% (2.79x, zero trunk requant!)** |
| `pp4096` (`GGML_ENABLE_MOE_E4M4=1`, opt-in) | 849.41 | — | — | — | 2,342.80 ± 9.29 | +175.8% (`-168 MB` scratch VRAM) |
| **`tg256` (`HEAD_SCREEN=OFF`)** | 31.76 | 49.96 | — | **49.87 ± 0.06** | — | **+57.0%** (0 regression) |

### `rocprofv3 --kernel-trace` on `pp4096` (`-b 4096 -ub 4096 --cache-prefill-panels 1 -r 2`, steady-state **`1,720.3 ms/pass`** vs Wave 3 `1,739.5 ms/pass`)
- **`f16_tile_product_256x128_kernel`**: `621.97 ms/pass` (36.2%, x296/pass)
- **`mxfp4_regw_moe_kernel` total (`W1` + `W2`)**: **`488.75 ms/pass`** (`-19.1 ms/pass` vs Wave 3 `507.9 ms/pass`):
  * `W1` (`3-class NA=1/2/3 KC=128 DoubleBuf`): `198.03 + 40.05 + 19.59 = 257.67 ms/pass`
  * **`W2` (`NA=7 KC=64 DoubleBuf`, full + part)**: `138.05 + 93.03 = 231.08 ms/pass` (**`-19.5 ms/pass`** vs Wave 3 `250.6 ms/pass`!)
- **`hc_write_read_rms_norm<false,true>` + `hc_read_rms_norm<true,false,true>`**: `165.31 + 37.06 = 202.37 ms/pass`
- **`ssm_conv_state_f4_qkv_l2norm`**: `89.93 ms/pass` (`l2_norm=0 ms`, `cpy_scalar=0 ms`)
- **`gqa16_d256_fa_hip_kernel<8>`**: `76.50 ms/pass`
- **`gated_delta_net_gdp3_prefill_v2_hip_kernel`**: `58.62 ms/pass`
- **`pack_x_f32_to_f16_panel_kernel`**: `33.09 ms/pass` (`dequant_q4_K`/`q8_0 = 0.0 ms/pass`)

## 3. Tier 3A — `-np 1` Agentic Session Replay (`d2t-48k-corpus-n2`, lossless `Q8_0` head, `probabilistic`, `--cache-prefill-panels`, `0` GDP splits)

| Category | Eval tok/s | Agg Wall tok/s | Prefill tok/s | p95 TTFT | Draft Accept / Mean Len |
|---|---:|---:|---:|---:|---:|
| **`code`** | **66.22** | **60.22** | 230.4 | 931 ms | 46.2% / 1.92 |
| **`prose_thinking`** | **61.69** | **59.07** | 333.4 | 328 ms | 41.1% / 1.82 |
| **`agentic_multiturn`** | **73.87** | **63.22** | 487.5 | 539 ms | 56.8% / 2.21 |

*(63.22 agg wall tok/s on `agentic_multiturn` is a new all-time aggregate wall record!)*

## 4. Tier 3B — Multi-Slot Continuous-Queue Scaling (`35s`, `-b 4096 -ub 4096`, lossless `Q8_0` head, `rq4k=1`, `--cache-prefill-panels`, `0` GDP splits)

| `-np` | Config | Category | Per-Slot Eval tok/s | Agg Decode tok/s | Agg Wall tok/s | p95 TTFT | Draft Accept / Mean Len |
|---:|---|---|---:|---:|---:|---:|---:|
| **4** | **`d2t-48k-corpus-n2`** | **`code`** | **35.25** | **141.01** | **131.04** | **543.1 ms** | 53.8% / 2.07 |
| **4** | **`d2t-48k-corpus-n2`** | **`agentic_multiturn`** | **36.54** | **146.16** | **129.89** | **926.1 ms** | 58.3% / 2.17 |
| **8** | **`AR`** | **`code`** | **24.35** | **194.76** | **178.81** | **666.8 ms** | — |
| **12** | **`AR`** | **`code`** | **19.90** | **238.75** | **218.22** | **903.9 ms** | — |
| **16** | **`AR`** | **`code`** | **16.94** | **271.10** | **247.07** | **1,052.7 ms** | — |

## 5. Tier 4 — Tool-Call Sanity (`[TOOL_CALLS]name[ARGS]{...}`)
- **PASS**: `get_weather({"city": "Tokyo"})`, `finish_reason: "tool_calls"`, `leaked_markers: false`.
