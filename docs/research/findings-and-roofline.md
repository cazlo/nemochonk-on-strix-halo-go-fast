# Engineering Findings & Roofline Analysis: NemoChonk-Nano-95B-A7B on RDNA 3.5 (`gfx1151`)

This report summarizes the hardware roofline measurements, kernel engineering breakthroughs, root-cause investigations, and XDNA 2 NPU co-prefill experiments from our optimization of **Mistral NemoChonk-Nano-95B-A7B-Preview** (`UD-Q4_K_XL` + `mtp-Q8_0`) on AMD Strix Halo / Gorgon Halo (`gfx1151`).

---

## 1. Hardware Roofline & Memory-Bandwidth Accounting

Measured on idle Gorgon Halo (AMD Ryzen AI Max+ PRO 495 / Radeon 8065S `gfx1151`, 40 CUs, wave32, 3000 MHz peak sclk, 184 GiB LPDDR5X-8533 `mclk=1066 MHz x 8`, 256-bit bus = **~273 GB/s theoretical peak**, ~215–225 GB/s sustained):
- **DPM Clocks**: Zero throttling under `auto` DPM (`sclk=2961–2996 MHz`, `mclk=1066 MHz`, `fclk=2000 MHz`, `GPU busy=98–100%`).
- **Active Weight Footprint (`UD-Q4_K_XL`)**:
  - Stock `Q8_0` trunk + `MXFP4` experts (`M=1` AR, 10 unique experts/layer): **5.528 GB/tok** (roofline ~38.9 tok/s @ 215 GB/s; `llama-bench` hit **36.31 tok/s** = ~93% roofline).
  - **`--requant-trunk-q4k`** converts 272 eligible 2D trunk tensors (`3.255 GB -> 1.723 GB`, **-1.532 GB/tok**) on-load while keeping `MXFP4` experts (`47.92 GB`), `output.weight` (`0.856 GB`), `attn_output`, norms, routers, and indexer intact -> **3.996 GB/tok** (**47.90 tok/s** AR, **+50.8%** over Phase 0, `+0.0055` PPL).
  - **`--requant-trunk-q4k --requant-head-q6k`** additionally quantizes `output.weight` (`Q8_0 -> Q6_K`, `-0.20 GB/tok`) -> **49.82 tok/s AR** (**+56.9%** over Phase 0's 31.76 tok/s).
  - **Ubatch (`-ub`) Prefill Roofline**: Default `-ub 512` executes `4096 / 512 = 8` ubatches per `pp4096`, reloading all 512 `MXFP4` experts (`~48 GB`) 8 times (`384 GB` MoE reads). Switching to **`-b 2048 -ub 2048`** cuts MoE weight reloads by **4x**, immediately lifting `pp4096` by `+11.6%` and `pp16384` by `+19.5%`.

---

## 2. Progression Across Optimization Milestones (Gorgon Halo, `UD-Q4_K_XL`)

1. **Phase 0 (`4a1463166`, upstream `b13844`)**: `pp4096` 849.4 tok/s (`-ub 512`), `tg256` AR 31.76 tok/s, `flash_attn` 172.44 ms in `pp4096+tg64`.
2. **Phase 1–4 (`nemochonk-p4` `0f8db55e5`)**:
   - Rectangular `128x64` GDP state (2x smaller `n_embd_s()`), fused 3-step GDP decode (`101 VGPRs, 0 spills, 12 waves/SIMD`) + BF16 WMMA chunked WY prefill (`212 VGPRs, 0 spills, 7 waves/SIMD`).
   - Zero-spill `D=256` GQA16 WMMA Sparse-MQA FlashAttention (`178 VGPRs, 0 spills, 8 waves/SIMD`) -> **`56x` faster `flash_attn`** (`172.44 ms -> 3.06 ms`), plus 4x128 FP8/F16 Lightning Indexer and 3-pass LDS radix `top-2048`.
   - Register `v_perm_b32` MXFP4 LUT -> `sdot4`, 3-stream `hc_read+RMSNorm` & `hc_write` fusion, and dual-stream Shortcut MoE overlap (`GGML_CUDA_SHORTCUT_MOE_OVERLAP=1`, `+10.8%` on `tg256` alone).
3. **Prefill-Boost v1/v2 (`d5e7015d6` -> `8fc4b357c`)**:
   - Inline `v_perm_b32` MXFP4 LUT inside `mmq-load-tiles.cuh` (accelerating #1 prefill kernel `mul_mat_q<MXFP4>`), ported Glimmer 1.5 wide `BM=128xBN=64xBK=64` Q4_K WMMA prefill (`mmq-q4k-rdna3-5.cu`, 0 spills), `[blk_min, blk_max)` KV bounds & `R <= 4096` in `fattn-gqa16-d256`, 100% `HC_WRITE` fusion (`nemochonk.cpp` op ordering), fused prefill `clamped_relu2 + quantize_mmq_q8_1` (`softcap=0, relu_sqr=0`), coalesced `v_perm_b32` MMVQ routing for `f=4096` decode MoE (`+7.7 tok/s` vs strided custom kernel), and opt-in `LLAMA_IU4_PREFILL=1` (`Q8_0`/`Q4_K` FWHT-256 IU4 GEMM).
   - Lifted `pp4096` to **1,301.3 tok/s** (`+53.2%` lossless) / **1,358.5 tok/s** (`+59.9%` IU4) and `tg256` AR to **47.72 tok/s** (`+50.3%`).
4. **High-Concurrency & `v3-final` (PR #1, `bdede3001`)**:
   - Streaming sub-block `mul_mat_q_few_hip_multi<Q4_K, 2/3>` (`M=17..48`, 0 spills) bypassing the 2.19x stock `mul_mat_q<Q4_K>` cliff; coalesced `float4` `mul_mat_f32_narrow_rdna35_kernel<16/32>` (`F32 M=9..64`, 0 spills) bypassing the 3.6–4.6x `rocBLAS` SGEMM cliff on `ffn_gate_inp [3072, 512]`.
   - Parallel per-slot AR sampling & speculative verification across up to 16 CPU threads (reclaiming ~11 ms/round of GPU-idle stall), pruned post-verify MTP `process_verified()`, and `1024`-token NemoChonk KV pad buckets (4x fewer HIP graph invalidations).
   - Fused `hc_read_rms_norm_f32_kernel<true, true>` `Q8_1` scratch output + `--requant-head-q6k` -> **`pp4096` 1,317.6 / 1,378.4 tok/s**, **`tg256` AR 49.82 tok/s**, **`-np 16` AR 200.31 agg wall / 217.4 agg decode tok/s**.
5. **Wave 2 + Wave 2D + Wave 2E Integrated (PR #2, `nemochonk-w2e-integrated` @ `d8f7472e6`)**:
   - **Wave 2 (`8e30e271c`)**: ReLU2-sparse pair-plane W2 MoE + `M=1..16` grouped MoE + `Q4_K M=2..4` MMVQ fix + LoadOnce NT loads + exact Cauchy-Schwarz `Q4_G64` head screen (`M<=4`) + BF16 routers + load-time GDP QKV+BA concat + Coupled Philox4x32 Gumbel-Max sampling.
   - **Wave 2D (`ce1a7e8c0`)**: In-place W1 repack + 40+ TFLOPS F16 WMMA Reg-W MXFP4 MoE prefill (slashing MXFP4 MoE from `>1,100 ms` to **`387.2 ms/pass`**) + vectorized `ssm_conv_state_f4` / `gdp3_prefill_hip_kernel` / single-pass `ggml_l2_norm`.
   - **Wave 2E (`d8f7472e6`)**: Coalesced LDS-transpose `pack_x_f32_to_f16_panel_kernel` (`23 VGPRs, 0 spills`) + dequant-once-to-F16 (`Q4_K` & `Q8_0`, 0 persistent extra RAM) + bank-aware local-`panel_sync()` `f16_tile_product_256x128_kernel` (`232 VGPRs, 0 spills`, slashing dense prefill **2.19x** from `1,347.1 -> 616.4 ms/pass`, eliminating `quantize_mmq_q8_1` to `0 ms`), plus fused `HC_WRITE + 1x/2x HC_READ_RMS_NORM` (`226.1 -> 137.3 ms/pass`, `-39%`) and `-b 4096 -ub 4096` `fattn-gqa16-d256` fix.
   - **All-time Gorgon Halo records (`d8f7472e6`)**: **`pp4096` 2,071.40 tok/s** (**2.44x** Phase 0; **2,057.24** on full `Q8_0` trunk!), **`pp16384` 2,038.10** (**2.53x**), **`pp32768` 1,977.78** (**2.66x**), **`-np 1` `agentic_multiturn` 71.50 eval** (**2.25x** Phase 0, lossless `Q8_0` head), **`-np 8` AR 196.24 decode**, **`-np 16` AR 272.80 decode / 247.36 wall** (`diff = 0.0000` `HLB=0/1` PPL `5.0989`, `0` GDP splits).
6. **Wave 3 Integrated (PR #3, `nemochonk-w3-integrated` @ `4bbc6a2cf`)**:
   - **Persistent F16 `w_panel` Cache + Sibling `x_panel` Dedup (`--cache-prefill-panels`)**: Eliminates steady-state `dequant_q4_K` / `dequant_q8_0` (`0.0 ms/pass`) and wires `101/101` `hc_write_read_rms_norm` / `hc_read_rms_norm` calls to emit fused F16 `x_panel` directly (`pack_x` slashed **-68.4%** from `104.55 -> 32.99 ms/pass`).
   - **32/32 `SSM_CONV_QKV_L2NORM` Fusion + Dual-Issue RDNA 3.5 `gdp3_prefill_v2`**: Unified matcher hits all 32/32 layers (`63 VGPRs, 0 spills`, `89.83 ms/pass`, `l2_norm=0 ms`, `cpy_scalar=0 ms`, down from `179.6 ms/pass`), and half-head/WG `kStage=8` odd-distance VGPR-paired dual-issue `v_dual_fmac_f32` `gdp3_prefill_v2` (`196 VGPRs, 0 spills`) slashes GDP prefill **2.22x** (`130.0 -> 58.59 ms/pass`).
   - **New All-Time Gorgon Halo Records (`4bbc6a2cf`)**: **`pp4096` 2,343.44 tok/s** (**2.76x** Phase 0; **2,342.88** on full `Q8_0` trunk!), **`pp16384` 2,309.64** (**2.86x**), **`pp32768` 2,233.45** (**3.00x Phase 0!**), **`tg256` 49.96** (`+57.3%`), **`-np 1` `agentic_multiturn` 75.30 eval** (**2.37x** Phase 0!), **`-np 4` `code` 141.48 agg decode / 130.93 agg wall**, **`-np 16` AR 271.44 agg decode / 246.80 agg wall** (`diff = 0.0000` `HLB=0/1` PPL `5.1042`, `0` GDP splits).
7. **Wave 4 Integrated (PR #4, `nemochonk-w4-integrated` @ `576ca14da`)**:
   - **Winners (0 VGPR/SGPR spills, 0 ScratchSize)**:
     * **`W2 NA=7 KC=64 DoubleBuf`** (`213 VGPRs, 7 w/SIMD, 32.7 KB LDS`, 2 launches full/part, dead `s_wave_nz` removed) + 3-class `W1` SGPR `UniformBase` `load_a` + 3-inst hw `tanh` + parallel 256-thread longest-expert-first grouping (`1.61 ms/pass`) -> slashes `W2` by **`-19.5 ms/pass`** (`250.6 -> 231.08 ms/pass`), total MoE GEMM `488.75 ms/pass`.
     * **Vectorized `float4` `moe_weighted_reduction`** (`17.16 ms/pass`) + opt-in unsigned `E4M4` 1-byte `h_bucket` (`GGML_ENABLE_MOE_E4M4=1`, `-168 MB` scratch VRAM, `5.1035` PPL `diff=0.0`; default stays 100% lossless F16 `h_bucket` because `32-bit` `global_load_b32` at `NA=7, kEl=2` is both faster and lossless!).
     * **New All-Time Lossless Gorgon Halo Records (`576ca14da`)**: **`pp4096` 2,375.74 tok/s** (**2.80x** Phase 0; **2,373.11** on full `Q8_0` trunk), **`pp16384` 2,339.61** (**2.90x**), **`pp32768` 2,258.61** (**3.04x Phase 0!**), **`-np 1` `agentic_multiturn` 63.22 agg wall** (new all-time agg wall record), **`-np 4` `agentic_multiturn` 146.16 agg decode**, **`5.0999` PPL** (`HLB=0/1 diff = 0.0000`, `-0.0043` better than Wave 3).
   - **Controlled Negative Results**: See **Section 6** below for the complete table of all 7 Wave 4 MoE prefill negative experiments plus earlier Wave 1–3 ruled-out approaches.

---

## 3. MTP Speculative Decoding: `--spec-draft-sampling probabilistic` & Corpus-Ranked `d2t`

1. **`--spec-draft-sampling probabilistic` Discovery**:
   - Under NemoChonk's mandatory `--temp 1.0 --min-p 0.005`, `llama-server`'s default `greedy` draft sampling caused acceptance to collapse (`36.9%` on `full262k`) because greedy drafts mismatch temperature-1.0 target distributions.
   - Switching to **`--spec-draft-sampling probabilistic`** lifted acceptance by `+10` points (`47.3%–55.1%`) and made **`--spec-draft-n-max 2`** the global sweet spot across code, prose, and `-np 4` (beyond `n_max=2`, 512-expert MXFP4 verification bandwidth grows faster than marginal accepted tokens).
2. **Untrimmed `output.weight` & Corpus-Ranked `d2t-32k/48k`**:
   - Official `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` ships without a `d2t` tensor (`0.856 GB` `Q8_0` `output.weight` read 3x per MTP-3 step = `2.57 GB/step`).
   - Quantizing the drafter's `output.weight` to `Q4_K` saves `1.22 GB/step` with **0.0** target PPL impact.
   - Naive Tekken ID-order `d2t` slicing drops high-ID code tokens (cutting acceptance to `27–33%`), whereas **corpus-frequency-ranked `d2t-32k` / `d2t-48k`** retains code + thinking token coverage and hits **59.78–65.87 eval tok/s** (`+27%..+41%` over AR) at `-np 1` and **108.33 agg wall tok/s** at `-np 4` with **0** 1-slot GDP splits.

---

## 4. Dual-Stream Lifetime Hardening (`keep_until_join`) & High-Concurrency Roofline

- **Forensic Core-Dump Root Cause (`keep_until_join`)**: Under high-concurrency / dual-stream `GGML_CUDA_SHORTCUT_MOE_OVERLAP=1`, the `ggml_gallocr` memory planner could reuse input buffer memory (`n->src[s]` or its `view_src`) after the main stream finished its last consumer, even while the secondary stream's Shortcut MoE branch was still reading it asynchronously before `join_node`.
- **Fix**: Extending `keep_until_join` lifetime dependencies for every `n->src[s]` and `view_src` referenced by secondary-stream nodes eliminates the hazard completely (verified with 0 faults/crashes across all `v3-final` and `npu-offload` runs).
- **High-Concurrency `-np 8..16` Roofline**: At `-np 12..16`, AR decode (`M=12..16`) keeps `MXFP4` expert expansion manageable and scales cleanly to **200.31 agg wall / 217.4 agg decode tok/s** at `-np 16` (0 GDP splits). At `-np 12` MTP-2 (`M=36`), gating `nemochonk_moe_grouped_mxfp4_q8_1_kernel` so `M >= 16` stays on stock `mul_mat_q<MXFP4>` restores full `-np 12` MTP-2 throughput.

---

## 5. XDNA 2 NPU Co-Prefill (`wt-npu-offload` `e668aad94`) Findings

We built and cleanly A/B-tested XDNA 2 NPU co-prefill on Gorgon Halo (`/dev/accel/accel0`, XRT 2.25.0, `localhost/strix-vgpr:10.1`) using Glimmer's existing `down_256_iu4.xclbin` (`[M=256, K=19968, N=6656]`):
- **0 faults, 0 crashes** across all 9 Tier 1 PPL (`c=512` bit-identical `HLB=0 vs 1`; `c=2048` `+0.15%` PPL and faster `1.84s` vs `1.85s/pass`) and `llama-bench` runs.
- **Architectural Validation**: Restricting offload to NemoChonk's **28 Shortcut-MoE `ffn_down_shexp` blocks** (`LLAMA_NPU_TARGETS=ffn_down_shexp`) with deferred join at `join_node` hides **100% of all `28 x 4.33 ms = 121.2 ms/ubatch` of NPU execution** behind the concurrent `~20 ms/layer` 512-expert `MXFP4` Shortcut MoE branch — delivering a statistically significant net speedup at `pp16384` on both `Q4_K` (`1,229.79 -> 1,233.54 tok/s`, `+0.30%`, `>7σ`) and `IU4=1` (`1,285.50 -> 1,292.13 tok/s`, `+0.52%`) despite `10.6x` zero-padding in Glimmer's fixed-shape xclbin.
- **Path to `+9%..+13%` NPU Prefill Gain (`~1,500+ tok/s`)**: Keep `LLAMA_NPU_PREFILL=0` (default OFF) in production today; once `peano`/`mlir-aie` compiles native `[K=3072, N=4096]` + `[K=4096, N=3072]` AIE2P xclbins (`~0.41 ms` per `M=256` -> `~6.6 ms` for all `M=2048` rows, well under the `~20 ms` Shortcut MoE window), `wt-npu-offload`'s deferred-join runtime can offload **100% of all 28 Shared Experts (`ffn_up_shexp + ffn_down_shexp`)** for zero-stall `+9%..+13%` prefill throughput.

---

## 6. Controlled Negative Results & Ruled-Out Approaches (`gfx1151`)

Every experiment below was implemented cleanly, verified with `0` register spills (where applicable), benchmarked A/B on idle **Gorgon Halo**, and either discarded or strictly gated/default-OFF based on data:

### A. Wave 4 MoE Prefill Controlled Negative Results

| # | Approach Tested | Measured Result vs Winner | Root Cause | Disposition |
|---:|---|---|---|---|
| 1 | **Direct fused `W1 -> LDS -> W2`** (`TM=32` reg-acc & `1-WG-per-expert` `wg_y`) | `827.7 ms` (reg-acc) / `1,116.3 ms` (`wg_y`) vs **`488.8 ms`** 2-pass | `acc_w2` VGPR pressure (low occupancy) or `16×` global `wg_y` RMW exceeds 1× `h_bucket` W+R | Discarded |
| 2 | **Sparse `ReLU²` `W2` (`v_dot2_f32_f16`)** (`0` bank conflicts, `140 VGPRs, 10 w/SIMD`) | `332.1 ms/pass` on `pp4096` (`1.46×` slower); `137.4` vs `73.5 ms` on real `wiki.test.raw -c 2048` (`1.87×` slower) | `v_wmma_f32_16x16x16_f16` (`256` FLOPs/clk/SIMD) beats `v_dot2_f32_f16` (`64` FLOPs/clk/SIMD) even on real text sparsity | Discarded |
| 3 | **Fused `OUT_WEIGHTED_ATOMIC_F32` in `W2` epilogue** | `+28 ms/pass` slower than `OUT_SCATTER_F32` + `moe_weighted_reduction` | Uncoalesced global FP32 atomics serialize DRAM writes vs coalesced scatter + `float4` reduction (`17.16 ms`) | Discarded |
| 4 | **Single-class `W1 NA=5 / TM=80 / KC=64`** | `679.0 ms/pass` vs **`257.7 ms`** 3-class `W1` | `~45%` tile padding waste across skewed expert token counts vs `~8%` for 3-class `TM=16/32/48` | Discarded |
| 5 | **`W1` 1 KB LDS `PairTable` LUT** | `200.9` vs `195.5 ms` | Random-index LDS bank conflicts lose to register `v_perm_b32` `fp4_lookup` | Discarded |
| 6 | **`W1` `NA=7` (`KC=64`/`KC=128 SingleBuf`), `BN=512 KC=64`, `NA=4 KC=128 SingleBuf`** | `304–351 ms/pass` vs **`257.7 ms`** 3-class `NA=1/2/3 KC=128 DoubleBuf` | `NA=7` `h_bucket` write footprint (`36 MB > 32 MB` MALL) + `5.3×` more unit boundaries; SingleBuf stalls on global loads | Discarded |
| 7 | **Unsigned `E4M4` 1-byte `h_bucket` as default on `W2 NA=7 KC=64`** | `2,342.8` vs **`2,375.7 tok/s`** (`-32.9 tok/s`) | `16-bit` `global_load_u16` + 56 unpack VALUs/chunk at `NA=7, kEl=2` loses to `32-bit` `global_load_b32` F16 | Opt-in only (`GGML_ENABLE_MOE_E4M4=1`, `-168 MB` scratch VRAM) |

### B. Wave 1–3 Ruled-Out or Strictly Gated Approaches

| # | Approach Tested | Measured Result | Root Cause | Disposition |
|---:|---|---|---|---|
| 8 | **`LLAMA_IU4_PREFILL=1`** (W4A4 FWHT-256 IU4 GEMM) | `+0.4295` PPL (`5.5075` vs `5.0779` lossless) for `+4.6%` prefill on `v2` | 4-bit activation quantization hurts NemoChonk PPL; superseded by 100% lossless F16 `TileProduct` (`2,375.7 t/s`) | Default OFF (`LLAMA_IU4_PREFILL=0`) |
| 9 | **`hipBLAS` `HSS`/`BBS_BH` dense prefill GEMM** | Slower than custom `f16_tile_product_256x128_kernel` (`621.97 ms/pass`, `0` spills) | Generic library dispatch lacks NemoChonk fused `pack_x`/`clamped_relu2` & `8x8` L2 cluster swizzle | Superseded by `TileProduct` |
| 10 | **`nemochonk_head_screen` (`Q4_G64` Cauchy-Schwarz) at `M >= 5`** | Slower than INT8 WMMA `mmq-few` for `M >= 5` | Screening overhead outweighs pruning savings once batch `M >= 5` becomes compute-amortized | Gated strictly to `M <= 4` |
| 11 | **`nemochonk_moe_grouped_mxfp4_q8_1_kernel` at `M >= 17`** | Regressed `-np 12` MTP-2 (`M=36`) from `15.95` → `13.92` eval/slot | Scalar/grouped decode kernel loses to WMMA `mul_mat_q<MXFP4>` at `M=24..48` | Gated strictly to `M <= 16` |
| 12 | **`LLAMA_SPEC_CONF_EXIT`** (MTP confidence early-exit) | No net gain over `d2t-48k-corpus-n2` `probabilistic` `n_max=2` | Fixed `n_max=2` already sits at the 512-expert MXFP4 verification knee | Opt-in only |
| 13 | **Naive Tekken ID-order `d2t-32k/64k` vocab slicing** | Code acceptance collapsed from `46%` → `27–33%` | High-frequency code tokens live above Tekken ID `32K–64K` | Replaced by corpus-frequency-ranked `d2t-32k/48k` |
| 14 | **Default `greedy` MTP draft sampling under `--temp 1.0 --min-p 0.005`** | Acceptance dropped `~10` points (`36.9%` vs `47.3–55.1%`) | Greedy drafts mismatch `temp=1.0` target distribution | Always use `--spec-draft-sampling probabilistic` |
| 15 | **XDNA 2 NPU co-prefill with `10.6×` zero-padded `[19968, 6656]` xclbin** | `+0.30%..+0.52%` at `pp16384` (Shortcut-MoE only); `-1.46%` at `pp4096`; `-1.5%..-3.1%` on dense layers | `10.6×` AIE2P FLOPs wasted on zero-padding in Glimmer's fixed-shape xclbin | Default OFF until native `peano` xclbins are compiled |
