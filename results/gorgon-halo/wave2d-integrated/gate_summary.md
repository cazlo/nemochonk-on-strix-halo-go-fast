# Wave 2D Integrated (`wt-w2d-integrated`, tag `nemochonk-w2d-integrated`, HEAD `b475d07cc`) Clean Verification Suite — Gorgon Halo (`gfx1151`, LPDDR5X-8533)

All runs executed on 100% idle Gorgon Halo (`gpu_busy=0`, `kfd_procs=0`, `sclk=3000 MHz`, `mclk=1066 MHz`) with mandatory NemoChonk runtime flags (`-lm none --no-mmproj -ngl 99 -fa on --kv-unified --requant-trunk-q4k --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.005 --reasoning-effort high`).

## 1. Tier 1 — Numerics & Async Gate (`wikitext-2`, 4 chunks, `c=512`, `--requant-trunk-q4k --kv-unified`)
- `HIP_LAUNCH_BLOCKING=0`: **`5.0920 ± 0.38820`** (`2.09s/pass`)
- `HIP_LAUNCH_BLOCKING=1`: **`5.0920 ± 0.38820`** (`2.39s/pass`)
- **`diff = 0.0000` (bit-exact PASS; `-0.0052` better than Phase 0 `5.0972`)**

## 2. Tier 2 — `llama-bench` Prefill & Decode (`rq4k=1`, lossless `Q8_0` head, `-fa 1 -ngl 99 -lm none -r 3`)

| Benchmark | Phase 0 (`4a1463166`, `-ub 512`) | `w2-integrated` (`8e30e271c`, `-ub 2048`) | **`w2d-integrated` (`-ub 2048`)** | **`w2d-integrated` (`-ub 4096`)** | Gain vs Wave 2 / Phase 0 (`-ub 4096`) |
|---|---:|---:|---:|---:|---:|
| **`pp4096`** | 849.41 | 1,383.95 | 1,624.63 ± 0.40 | **1,859.77 ± 3.57** | **+34.4% / +118.9% (2.19x)** |
| **`pp16384`** | 806.34 | 1,359.58 | 1,622.45 ± 0.94 | **1,820.06 ± 1.02** | **+33.9% / +125.7% (2.26x)** (`97.9%` of `pp4096`) |
| **`pp32768`** | 743.97 | 1,331.15 | 1,583.40 ± 0.77 | **1,767.48 ± 0.44** | **+32.8% / +137.6% (2.38x)** (`95.0%` of `pp4096`) |
| `tg256` (`HEAD_SCREEN=OFF`) | 31.76 | 49.57 | **49.64 ± 0.11** | — | **+0.1% / +56.3%** (0 regression) |
| `tg256` (`HEAD_SCREEN=ON`*) | 31.76 | 45.11* | 47.90 ± 0.09* | — | *(synthetic token-0; real text is +8.1%..+8.2%)* |

### `rocprofv3 --kernel-trace` on `pp4096` (`-b 4096 -ub 4096 -r 1`, 2 passes + 1-time load repack)
- **`dense_prefill_q4_K_wmma_kernel<8, 8>`**: `2,694.18 ms` (x416, `1,347 ms/pass`, **39.9%** of total / **~61%** of steady-state prefill — now the #1 remaining prefill bottleneck; also explains why `-ub 2048` scored `1,624.6` vs `w2d-moe-prefill` alone `1,694.2`)
- **`mxfp4_regw_moe_kernel` (`W1` + `W2`)**: `434.64 + 393.75 = 828.39 ms` (`414 ms/pass`, **slashed >62%** from Wave 2's `~1,100–1,786 ms/pass`!)
- **`gated_delta_net_gdp3_prefill_hip_kernel<float, true>`**: `260.14 ms` (`130 ms/pass`, 3.85%)
- **`hc_write_f32_kernel` + `hc_read_rms_norm_f32_kernel`**: `230.21 + 221.99 = 452.20 ms` (`226 ms/pass`, 6.70%)
- **`mul_mat_q<Q8_0>`**: `184.37 ms` (`92 ms/pass`, 2.73%)
- **`ssm_conv_state`**: `171.86 ms` (`86 ms/pass`, 2.54%)
- **`l2_norm_f32`**: `127.38 ms` (`64 ms/pass`, 1.89%)
- **`quantize_mmq_q8_1`**: **0 ms (100% eliminated from top 12)**

## 3. Tier 3A — `-np 1` Agentic Session Replay (`d2t-48k-corpus-n2`, lossless `Q8_0` head, `probabilistic`, `0` GDP splits)

| Category | Wave 2 (`8e30e271c`) Eval / Agg | **`w2d-integrated` (`b475d07cc`) Eval / Agg** | Draft Accept / Mean Len | p95 TTFT |
|---|---:|---:|---:|---:|
| **`code`** | 60.02 / 56.68 | **64.59 / 58.92 (+7.6% eval!)** | 44.3% / 1.89 | 933 ms |
| **`agentic_multiturn`** | 70.55 / 59.84 | **70.44 / 60.54 (+1.2% agg wall!)** | 50.8% / 2.10 | **511 ms** (-72 ms) |

## 4. Tier 3B — Multi-Slot Continuous-Queue AR Scaling (`code`, `35s`, lossless `Q8_0` head, `rq4k=1`, `0` GDP splits)

| `-np` | Per-Slot Eval tok/s | Agg Decode tok/s | Agg Wall tok/s | vs Wave 2 (`8e30e271c`) | vs `v3-final` (`9c927e32e`) |
|---:|---:|---:|---:|---:|---:|
| **4** | **33.02** | **132.08** | **122.49** | **+11.0% wall / +11.6% decode** | **+17.9% wall / +19.0% decode** |
| **8** | **24.53** | **196.26** | **180.53** | **+13.4% wall / +14.6% decode** | **+28.3% wall / +29.8% decode** |
| **12** | **20.03** | **240.36** | **220.23** | **+15.0% wall / +15.7% decode** | **+23.5% wall / +24.3% decode** |
| **16** | **17.02** | **272.30** | **248.30** | **+14.7% wall / +16.1% decode** | **+24.0% wall / +25.3% decode** |

## 5. Tier 4 — Tool-Call Sanity (`[TOOL_CALLS]name[ARGS]{...}`)
- **PASS**: `get_weather({"city": "Tokyo"})`, `finish_reason: "tool_calls"`, `leaked_markers: false`.

## 6. `GGML_DISABLE_DENSE_PREFILL_WMMA=1` vs `0` Clean A/B (`rq4k=1`, `-r 2`)

| Batch / Config | `DENSE_WMMA=OFF` (`mmq_q4k_wide`) | `DENSE_WMMA=ON` (`dense_prefill_q4_K_wmma`) | Delta (`ON` vs `OFF`) |
|---|---:|---:|---:|
| **`-b 4096 -ub 4096` `pp4096`** | 1,756.02 ± 1.45 | **1,859.77 ± 3.57** | **+103.8 (+5.9%)** |
| **`-b 4096 -ub 4096` `pp16384`** | 1,717.63 ± 0.29 | **1,820.06 ± 1.02** | **+102.4 (+6.0%)** |
| **`-b 4096 -ub 4096` `pp32768`** | 1,675.12 ± 0.59 | **1,767.48 ± 0.44** | **+92.4 (+5.5%)** |
| **`-b 2048 -ub 2048` `pp4096`** | **1,722.82 ± 1.19** | 1,624.63 ± 0.40 | -98.2 (-5.7%) |
| **`-b 2048 -ub 2048` `pp16384`** | **1,679.17 ± 0.07** | 1,622.45 ± 0.94 | -56.7 (-3.4%) |
| **`-b 2048 -ub 2048` `pp32768`** | **1,632.14 ± 2.28** | 1,583.40 ± 0.77 | -48.7 (-3.0%) |
| `-b 4096 -ub 4096` `DENSE_OFF + IU4=1` `pp4096` | 1,881.01 ± 3.09 *(lossy PPL 5.51)* | *(lossless ON is within 1.1% at PPL 5.0920!)* | — |

**Actionable Verdict**: `dense_prefill_q4_K_wmma` is a huge **+5.9%..+6.0%** lossless win at `-ub 4096` (`M=4096`, matching lossy `IU4` within 1.1%!), while `mmq_q4k_wide` wins by **+3.0%..+5.7%** at `-ub 2048` (`M=2048`). Gating `dense_prefill_q4_K_wmma` to `M >= 3072` gives best-of-both-worlds (`1,722.8` at `-ub 2048` and `1,859.8` at `-ub 4096`).
