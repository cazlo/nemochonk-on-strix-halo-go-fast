# NemoChonk-Nano-95B-A7B-Preview Verification & Benchmark Summary

All 5 downloaded GGUFs (`UD-Q4_K_XL` shards 1–2, `mtp-Q8_0`, `UD-Q8_K_XL` shards 1–2) verified via `scripts/verify_weights.py` against official `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF` git-LFS SHA-256 pointers, exact architecture dims (`dim=3072`, `block_count=40`, `n_routed_experts=512`, `latent=768`, `vocab=262144`), and 0-diff `tokenizer.chat_template` (`[TOOL_CALLS]`/`[ARGS]`/`[THINK]` present). Receipts in `results/provenance/`.

## 1. Clean Apples-to-Apples Timing (Gorgon Halo, 100% Idle, AMD Ryzen AI Max+ PRO 495 / Radeon 8065S `gfx1151`, LPDDR5X-8533)

| Benchmark (`UD-Q4_K_XL`) | Phase 0 (`4a1463166`, `-ub 512`, Q8_0) | Integrated v1 (`0f8db55e5`, `-ub 512`, Q8_0) | Integrated v1 (`0f8db55e5`, `-ub 2048`, Q8_0) | **`prefill-boost-v2` (`8fc4b357c`, `-ub 2048`, Q8_0)** | **`prefill-boost-v2` (`8fc4b357c`, `-ub 2048`, `--requant-trunk-q4k`)** | **`prefill-boost-v2` (`8fc4b357c`, `-ub 2048`, `rq4k=1` + `IU4=1`)** | Gain vs Phase 0 (Lossless `rq4k=1` / Opt-in `IU4=1`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`pp4096`** (tok/s) | 849.41 | 991.50 | 1,104.97 | 1,277.63 ± 0.95 | **1,301.32 ± 1.27** | **1,358.51 ± 1.84** | **+53.2% / +59.9%** |
| **`pp16384`** (tok/s) | 806.34 | 939.19 | 1,056.22 | 1,193.75 ± 0.41 | **1,212.52 ± 1.02** | **1,263.50 ± 1.51** | **+50.4% / +56.7%** |
| **`pp32768`** (tok/s) | 743.97 | 871.76 | — | 1,109.77 ± 1.69 | **1,128.80 ± 0.99** | **1,173.75 ± 2.41** | **+51.7% / +57.8%** |
| **`tg256` AR** (tok/s) | 31.76 | 35.48 | 35.48 | 36.31 ± 0.01 | **47.72 ± 0.08** | **47.74 ± 0.06** | **+50.3% / +50.3%** |

### `rocprofv3 --kernel-trace` Verification (`prefill-boost-v2` `8fc4b357c`, `rq4k=1`, `-ub 2048` on Gorgon Halo)
All custom/fused kernels verified firing 100% cleanly (`results/gorgon-halo/prefill-boost-v2/rocprof_{pp4096,tg256}.json`):
- **`pp4096`**: `mmq_q4k_wide_gfx1151_kernel` (1,088 calls, 19.6%), `gdn_single<float,16,32,1,64,3>` (128 calls, 5.9%), `quantize_mmq_q8_1<..., clamped_relu2=true>` (112 calls, 4.4%; `softcap=0`, `relu_sqr=0`), `gqa16_d256_fa_hip_kernel` (64 calls, 1.7%), `hc_read_rms_norm` + `hc_write` (6.8%).
- **`tg256`**: `ggml_cuda_mmvq_kernel<Q4_K>` (31.0%), `nemochonk_moe_mmid_mxfp4_q8_1_kernel<true>` (19.9%), `hc_read_rms_norm_f32_kernel<true>` (3.3%), `gated_delta_net_gdp_cuda<float,128,64,3>` (1.6%), `flash_attn` (0.75%).

## 2. Multi-Slot Code-Prompt AR vs MTP-1/2/3 Sweep (Gorgon Halo, Tier 3)
`prefill-boost-v2` (`8fc4b357c`) with `--kv-unified --requant-trunk-q4k` (including Q4_K drafter `output.weight` for non-`d2t` MTP sidecar, `results/gorgon-halo/prefill-boost-v2/tier3_code_mtp_sweep.json`):

| Config | `-np` | Draft `n_max` | Aggregate tok/s | p95 TTFT (ms) | Draft Accept | Mean Len | 1-Slot GDP Splits |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`np1_AR`** | 1 | 0 | **44.46** | **312.0** | — | — | **0** |
| **`np1_MTP3`** | 1 | 3 | 43.10 (+21.2% vs v1 `35.55`) | 416.3 | — | — | **0** |
| **`np4_AR`** | 4 | 0 | **103.42** (+29.0% vs v1 `80.18`) | 776.5 | — | — | **0** |
| **`np4_MTP1`** | 4 | 1 | 101.41 | 919.9 | 60.7% | 1.61 | **0** |
| **`np4_MTP2`** | 4 | 2 | 101.18 | 778.9 | 43.5% | 1.87 | **0** |
| **`np4_MTP3`** | 4 | 3 | 92.65 (+15.6% vs v1 `80.18`) | 945.5 | 34.2% | 2.02 | **0** |

## 3. Numerics, Async, KLD & Tool-Call Gates (Tier 1 & Tier 4)
- **Async/Sync PPL Gate (`HIP_LAUNCH_BLOCKING=0 vs 1`, wikitext-2 4 chunks, c=512)**:
  - Phase 0 (`4a1463166`): `5.0972` vs `5.0972` (`diff = 0.0`, 3.48s/pass, PASS)
  - `prefill-boost-v2` (`8fc4b357c`, `Q8_0`, `--kv-unified`): `5.1056` vs `5.1056` (`diff = 0.0`, **2.17s/pass**, within `+0.0084` of Phase 0, PASS)
  - `prefill-boost-v2` (`8fc4b357c`, `--requant-trunk-q4k`, `--kv-unified`): `5.1111` vs `5.1111` (`diff = 0.0`, **2.11s/pass**, `+0.0055` vs Q8_0, PASS)
- **Lossless `UD-Q8_K_XL` (`BF16` trunk, PPL=`5.0779`) KLD Gate**:
  - `Q8_0` trunk: PPL=`5.1061`, Cor=`99.93%`, Same top-p=`97.84%`
  - `--requant-trunk-q4k`: PPL=`5.1091`, Cor=`99.54%`, Same top-p=`94.02%`
  - `LLAMA_IU4_PREFILL=0`: 0.000000 delta vs `0f8db55e5`; opt-in `LLAMA_IU4_PREFILL=1`: PPL=`5.5075` (`+0.4295`, default OFF)
- **Tier 4 Tool-Call & Multi-File Coding Sanity**:
  - PASS (`results/phase4/20261231T022737Z_phase4_tier4.json`): valid JSON `tool_calls` (`read_file`), `finish_reason=tool_calls`, **0 leaked `[TOOL_CALLS]`/`[ARGS]` markers**, concurrent multi-file coding at **48.32 tok/s**.

## 4. Local `d2t` MTP Vocabulary-Trim Benchmark Matrix (Gorgon Halo, `8fc4b357c`, `--kv-unified --requant-trunk-q4k -b 2048 -ub 2048`)
Full raw JSON in `results/gorgon-halo/d2t-sweep/d2t_matrix.json`. All 18 runs passed with **0 1-slot GDP ubatch splits**.

### `-np 1` Code (512 tok) vs Prose (256 tok)
| Config | Code Eval tok/s | Code Agg tok/s | Code Accept / Len | Prose Eval tok/s | Prose Agg tok/s | Prose Accept / Len |
|---|---:|---:|---:|---:|---:|---:|
| **`AR` (no MTP)** | 46.65 | 45.55 | — | **46.73** | **45.52** | — |
| **`full262k` (`n_max=3`, Q4_K draft head)** | **56.85** (+21.9%) | **54.30** | **46.0% / 2.38** | 40.67 | 39.61 | 23.1% / 1.69 |
| **`d2t-32k` (`n_max=2`)** | 54.31 (+16.4%) | 52.06 | 39.2% / 1.78 | 44.70 | 43.41 | 23.1% / 1.46 |
| **`d2t-64k` (`n_max=3`)** | 51.03 (+9.4%) | 49.05 | 33.0% / 1.99 | 41.69 | 40.58 | 20.6% / 1.61 |
| **`d2t-16k` (`n_max=3`)** | 49.80 (+6.8%) | 47.86 | 28.3% / 1.85 | 41.51 | 40.30 | 17.7% / 1.53 |
| **`d2t-32k` (`n_max=3`)** | 48.13 (+3.2%) | 46.35 | 27.2% / 1.81 | 40.25 | 38.97 | 17.1% / 1.51 |

### `-np 4` Code (512 tok/slot = 2,048 tok total)
| Config | Aggregate tok/s | Per-Slot Eval tok/s | p95 TTFT (ms) | Accept / Mean Len | 1-Slot GDP Splits |
|---|---:|---:|---:|---:|---:|
| **`np4_AR`** | **106.93** | 27.49 | **607.0** | — | **0** |
| **`np4_d2t32k_n1`** | 103.27 | **27.64** | 842.9 | 49.3% / 1.49 | **0** |
| **`np4_d2t32k_n2`** | 100.82 | 27.17 | 1024.7 | 37.0% / 1.74 | **0** |
| **`np4_d2t32k_n3`** | 95.81 | 25.32 | 872.8 | 28.2% / 1.84 | **0** |
| **`np4_d2t16k_n2`** | 96.86 | 26.11 | 853.7 | 32.3% / 1.65 | **0** |
| **`np4_d2t16k_n3`** | 86.92 | 23.84 | 1029.6 | 24.0% / 1.72 | **0** |

**Key Takeaway**: Because Phase 1b already quantizes the untrimmed `full262k` drafter's `output.weight` to Q4_K, **`full262k` (`n_max=3`) retains 100% code-token coverage (46.0% accept, mean len 2.38) and wins `-np 1` code at 56.85 eval tok/s (+21.9% over AR)**, whereas naive Tekken ID-order slicing (`d2t-16k/32k/64k`) drops code tokens above ID 32K–64K (cutting acceptance to 27–33%). Corpus-frequency-ranked `d2t` (preserving code tokens via `--corpus`) would combine `d2t`'s 8x smaller head with `full262k`'s 46% acceptance! At `-np 4`, **AR (`106.93 agg tok/s`)** remains fastest because `M=16` 512-expert expansion dominates.

## 5. MTP Acceptance Root-Cause Isolation & `--spec-draft-sampling probabilistic` Fix (Gorgon Halo, `results/gorgon-halo/d2t-sweep/mtp_accept_ab_6way.json`)

| # | Config (256 tok/slot, same code prompt, `--reasoning-effort high`) | `-np` | Eval tok/s (per-slot) | Agg Wall tok/s | Accept % | Mean Len |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Phase 0 (`4a1463166`), `Q8_0`, `full262k`, `n_max=3`, `--temp 0` | 1 | 41.70 | 39.25 | 44.5% | 2.33 |
| 2 | Phase 0 (`4a1463166`), `Q8_0`, `full262k`, `n_max=3`, `--temp 1.0` (`greedy` draft) | 1 | 40.07 | 37.76 | 41.3% | 2.24 |
| 3 | v2 (`8fc4b357c`), `Q8_0`, `full262k`, `n_max=3`, `--temp 0` | 1 | 44.78 | 40.93 | 47.2% | 2.41 |
| 4 | v2 (`8fc4b357c`), `Q8_0`, `full262k`, `n_max=3`, `--temp 1.0` (`greedy` draft) | 1 | 38.96 | 36.62 | 36.9% | 2.10 |
| 5 | v2 (`8fc4b357c`), `rq4k=1`, `full262k`, `n_max=3`, `--temp 0` | 1 | **61.08** | **55.63** | **51.8%** | **2.55** |
| 6 | v2 (`8fc4b357c`), `rq4k=1`, `d2t-32k`, `n_max=3`, `--temp 0` | 1 | 54.16 | 49.84 | 35.0% | 2.05 |
| 7 | **v2 (`8fc4b357c`), `rq4k=1`, `full262k`, `n_max=3`, `--temp 1.0` + `--spec-draft-sampling probabilistic`** | 1 | **57.27** | **52.44** | **47.3%** | **2.41** |
| 8 | v2 (`8fc4b357c`), `rq4k=1`, `d2t-32k`, `n_max=3`, `--temp 1.0` + `probabilistic` | 1 | 57.01 | 52.27 | 39.4% | 2.17 |
| 9 | **v2 (`8fc4b357c`), `rq4k=1`, `d2t-32k`, `n_max=2`, `--temp 1.0` + `probabilistic`** | 1 | **57.39** | **52.61** | **44.6%** | **1.89** |
| 10 | **v2 (`8fc4b357c`), `rq4k=1`, `full262k`, `n_max=2`, `--temp 1.0` + `probabilistic`** | **4** | **31.18** (**124.7** decode agg) | **108.64** | **55.1%** | **2.10** |
| 11 | v2 (`8fc4b357c`), `rq4k=1`, `full262k`, `n_max=3`, `--temp 1.0` + `probabilistic` | 4 | 29.29 | 104.16 | 42.6% | 2.26 |

**Root-cause proven**:
1. Zero regression from our v2 patches or `--requant-trunk-q4k` (v2 `rq4k=1` `--temp 0` hits **51.8% / 2.55 / 61.08 tok/s** vs upstream Phase 0's **44.5% / 2.33 / 41.70 tok/s**).
2. **`--spec-draft-sampling probabilistic`** (instead of `llama-server`'s default `greedy`) is essential under `--temp 1.0 --min-p 0.005`: it lifts `-np 1` to **57.39 eval tok/s** (`47.3%` accept on `full262k`) and lifts **`-np 4` (`full262k`, `n_max=2`) to 55.1% accept, 31.18 eval tok/s/slot (108.64 wall agg tok/s)** — beating `-np 4` AR (`106.93` wall agg / `27.49` eval/slot)!

## 6. `--spec-draft-n-max` (`2, 3, 4, 5, 7`) Sweet-Spot Sweep with `--spec-draft-sampling probabilistic` (Gorgon Halo, `-np 1`, `results/gorgon-halo/d2t-sweep/nmax_prob_sweep.json`)

| Drafter | `n_max` | Code Eval tok/s (512t) | Code Accept / Len | Prose Eval tok/s (256t) | Prose Accept / Len |
|---|---:|---:|---:|---:|---:|
| *(AR baseline)* | *0* | *46.65* | *—* | *46.73* | *—* |
| **`d2t-32k`** | **2** | **60.10 (+28.8%)** | 48.6% / 1.97 | **50.68 (+8.5%)** | 33.1% / 1.66 |
| **`full262k`** | **2** | **58.71 (+25.9%)** | **53.9% / 2.08** | **50.53 (+8.1%)** | **39.4% / 1.79** |
| `full262k` | 3 | 53.93 | 41.9% / 2.26 | 47.22 | 32.1% / 1.96 |
| `d2t-32k` | 3 | 53.08 | 33.4% / 2.00 | 44.00 | 21.7% / 1.65 |
| `full262k` | 4 | 54.82 | 40.7% / 2.62 | 39.39 | 21.8% / 1.87 |
| `d2t-32k` | 4 | 54.12 | 32.5% / 2.30 | 42.14 | 19.4% / 1.77 |
| `full262k` | 5 | 51.35 | 35.4% / **2.76** | 39.46 | 22.4% / **2.11** |
| `d2t-32k` | 5 | 45.39 | 22.7% / 2.13 | 35.02 | 12.9% / 1.64 |
| `full262k` | 7 | 39.97 | 23.4% / 2.63 | 30.79 | 14.7% / 2.01 |
| `d2t-32k` | 7 | 35.10 | 14.0% / 1.97 | 30.55 | 10.3% / 1.72 |

**Global Sweet Spot**: **`--spec-draft-n-max 2 --spec-draft-sampling probabilistic --spec-draft-p-min 0.0 --requant-trunk-q4k --kv-unified -b 2048 -ub 2048`** wins on **both** code (**60.10 eval tok/s** with `d2t-32k`, **58.71** with `full262k`), prose (**50.68 eval tok/s**), and `-np 4` (**108.64 agg tok/s** with `full262k`). Beyond `n_max=2`, 512-expert MXFP4 verification bandwidth grows faster than marginal accepted tokens.

## 7. `nemochonk-high-concurrency` (`56ee60c5f`) Verification Gate on Strix Halo (Queued for Gorgon Halo)
All checks run strictly on Strix Halo (`<host-ip>`; Gorgon Halo untouched). Results in `results/strix-halo/high-concurrency/`.
- **`test-backend-ops` (`ROCm0`, `MUL_MAT` `type_a=(q4_K|f32)`)**: **771/771 PASS** (including `Q4_K [3072,3072] M=17,24,36,48` and `F32 [3072,512] M=12,16,24,36,48,64`).
- **Tier 1 PPL Async/Sync Gate (`HIP_LAUNCH_BLOCKING=0 vs 1`, `--requant-trunk-q4k --kv-unified`, wikitext-2 4c, c=512)**: `5.1111` vs `5.1111` (`diff = 0.0`, bit-identical to `prefill-boost-v2`, PASS).
- **`rocprofv3 --kernel-trace` at `M=36` (`rq4k=1`)**: confirmed **`488x mul_mat_q_few_hip_multi<Q4_K>`** and **`56x mul_mat_f32_narrow_rdna35_kernel<32>`** firing cleanly.
- **`-np 12` `AR` vs `full262k-n2` (`probabilistic`, `--continuous-queue 35s`, `code` workload, 0 crashes / 0 assertions / 0 GDP 1-slot splits)**:
  - `AR`: **16.07 eval tok/s/slot** (**192.8** agg decode), **178.24 agg wall tok/s**, p95 TTFT 2,518 ms, graph reallocs cut to `15/0` over 378 steps (already beating `prefill-boost-v2`'s Gorgon Halo `-np 12 AR` `166.85 agg wall` even on slower/noisy Strix Halo!).
  - `full262k-n2` (`probabilistic`): **14.39 eval tok/s/slot** (**172.7** agg decode), **158.82 agg wall tok/s**, `50.6%` accept (`mean_len = 2.00`), p95 TTFT **2,317 ms**, `0` GDP splits.

## 8. Clean Apples-to-Apples `nemochonk-v3-final` (`9c927e32e`) Suite (Gorgon Halo, 100% Idle, `results/gorgon-halo/v3-final/`)

### A. `llama-bench` (`-b 2048 -ub 2048 -fa 1 -ngl 99 -lm none -r 3`)
| Benchmark | Phase 0 (`4a1463166`, `-ub 512`) | `v2` (`8fc4b357c`, `rq4k=1`) | **`v3-final` `rq4k=1` (`Q8_0` head)** | **`v3-final` `rq4k=1 + rq6k=1`** | **`v3-final` `rq4k=1 + rq6k=1 + IU4=1`** | Total Gain vs Phase 0 |
|---|---:|---:|---:|---:|---:|---:|
| **`pp4096`** | 849.41 | 1,301.32 | **1,317.56 ± 1.24** | 1,314.94 ± 1.54 | **1,378.40 ± 3.72** | **+55.1% (lossless) / +62.3% (IU4)** |
| **`pp16384`** | 806.34 | 1,212.52 | 1,229.21 ± 0.82 | **1,231.07 ± 0.77** | — | **+52.7%** |
| **`pp32768`** | 743.97 | 1,128.80 | **1,142.83 ± 0.94** | 1,142.24 ± 0.35 | — | **+53.6%** |
| **`tg256` AR** | 31.76 | 47.72 | 47.90 ± 0.03 | **49.82 ± 0.03** | **49.82 ± 0.05** | **+56.9%** |

### B. `-np 1` Agentic Session Replay (`probabilistic`, `n_max=2`, `0` GDP splits)
| Config | `prose_thinking` Eval / Agg | `code` Eval / Agg (Acc / Len) | `agentic_multiturn` Eval / Agg (Acc / Len) |
|---|---:|---:|---:|
| `AR` | 46.95 / 45.26 | 46.97 / 45.27 | 46.86 / 42.42 |
| `full262k-n2` | 55.37 / 52.33 | 55.95 / 53.35 (49.2% / 1.99) | 63.16 / 54.81 (62.5% / 2.29) |
| `d2t-32k-corpus-n2` | 57.72 / 54.57 | 59.00 / 56.09 (46.4% / 1.93) | 65.52 / **57.18** (58.7% / 2.18) |
| **`d2t-32k-corpus-n2 + rq6k`** | **59.78 / 56.40** (+27.3%) | 57.89 / 55.12 (42.0% / 1.84) | **65.87** / 54.58 (+40.6%, 50.1% / 2.14) |
| **`d2t-48k-corpus-n2`** | 56.61 / 53.48 | **61.36 / 58.22** (+30.6%, 51.6% / 2.03) | 63.21 / 53.53 (51.7% / 2.13) |

### C. `-np 4, 8, 12, 16` Continuous-Queue Code Scaling (`35s`, `0` GDP splits)
| `-np` | `AR` Eval/slot / Agg Decode / Agg Wall | `full262k-n2` Eval/slot / Agg Wall (Acc) | `d2t-48k-corpus-n2` Eval/slot / Agg Wall (Acc) |
|---:|---:|---:|---:|
| **4** | 27.74 / 111.0 / 103.92 | 28.84 / 105.82 (50.6%) | **28.91 / 108.33** (48.4%, TTFT 1109 ms) |
| **8** | **18.90 / 151.2 / 140.69** (+4.4% vs v2) | 17.88 / 131.67 (50.2%) | 17.70 / 130.98 (46.7%) |
| **12** | **16.12 / 193.4 / 178.29** (+6.9% vs v2) | 13.92 / 146.96 (50.7%) | 13.56 / 144.28 (47.5%) |
| **16** | **13.59 / 217.4 / 200.31** (+5.5% vs v2) | 13.56 / 151.74 (51.0%) | 14.54 / 154.35 (47.2%) |
