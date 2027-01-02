# NemoChonk-Flash-422B-A24B-Preview (`MXFP4`) 2-Node RPC Bring-Up on Gorgon Halo + Strix Halo (`gfx1151`)

Bring-up log, kernel compatibility audit, and optimization roadmap for running the official 4-bit [`ggml-org/NemoChonk-Flash-422B-A24B-Preview-GGUF`](https://huggingface.co/ggml-org/NemoChonk-Flash-422B-A24B-Preview-GGUF) (`MXFP4` + sidecar `mtp-MXFP4`) across **Gorgon Halo** (`184 GiB` LPDDR5X-8533, `gfx1151`) + **Strix Halo** (`128 GiB` LPDDR5X-8000, `gfx1151`) using our existing **Wave 4** (`nemochonk-w4-integrated`, 29 patches on top of `4a1463166`) build.

---

## 1. Zero-Recompile Incremental RPC Enablement (`GGML_RPC=ON`)

A full upstream `llama.cpp` rebuild is **not** required to enable multi-node RPC on an existing Wave 4 build:
- Because our build uses dynamic backend loading (`GGML_BACKEND_DL=ON`), toggling `-DGGML_RPC=ON` in the existing `w4-integrated/build` directory compiles only 4 C++ translation units (`ggml-rpc.cpp`, `log.cpp`, `transport.cpp`, `rpc-server.cpp`) and links `libggml-rpc.so` + `ggml-rpc-server` (~4 seconds total, **0 HIP kernel recompiles**).
- `llama-server`, `llama-cli`, and `llama-bench` automatically load `libggml-rpc.so` at runtime and expose `--rpc`.
- `ggml-rpc` serializes `ggml_op` and `op_params` generically (delegating `supports_op` to the remote backend), so all custom Wave 1–4 ops work over RPC as long as **both nodes run byte-identical `bin/` artifacts** (`libggml-hip.so`, `libggml-rpc.so`, `libggml-base.so`, `ggml-rpc-server`).

```bash
# Incremental RPC build inside ROCm 10.2 container on Gorgon Halo
cmake -B build -DGGML_RPC=ON
cmake --build build --config Release -j 16 \
  --target ggml-rpc-server ggml-rpc llama-server llama-cli llama-bench
```

### Verified 2-Node Topology (2.5GbE LAN, 0.28–0.45 ms RTT)

- **Strix Halo (`RPC0`, front of pipeline)**: `ggml-rpc-server -H 127.0.0.1 -p 50053 -c` inside ROCm 10.2 container (`128,000 MiB` total / `~124,352 MiB` free), with persistent tensor cache (`-c`) mounted on local NVMe.
- **Gorgon Halo (`ROCm0`, back of pipeline + controller)**: Connects over a restricted, tunnel-only SSH port forward (`restrict,port-forwarding,permitopen="127.0.0.1:50053",command="/bin/false"`), keeping `token_embd`, `output.weight` (`262,144` vocab), and the `MTP-3` sidecar local on Gorgon Halo (`-dev RPC0,ROCm0`).
- **Combined GPU-accessible pool** (without rebooting Gorgon Halo from its `160 GiB` GTT + `4 GiB` VRAM = `164 GiB` limit):
  - `ROCm0`: `163,840 MiB` (`163,835 MiB` free)
  - `RPC0`: `128,000 MiB` (`124,352 MiB` free)
  - **Total**: `~281.4 GiB` free across both `gfx1151` APUs — comfortably fits `226.11 GiB` total weights (`217.32 GiB` `MXFP4` main + `8.79 GiB` `MTP-3` sidecar) + KV/GDP/scratch using `-ts 34,66` (or `-ts 26,74` if Gorgon Halo's `ttm.pages_limit` is raised to `186 GiB`).

---

## 2. Wave 4 Kernel Compatibility Audit for Flash-422B Dimensions

Flash-422B scales the Nano-95B architecture as follows:
- `d_model`: `3,072` -> **`5,632`** (`44 x 128` / `22 x 256`)
- `d_latent`: `768` -> **`1,536`** (`12 x 128` / `6 x 256`)
- `d_ff` (expert intermediate): `4,096` -> **`7,168`** (`28 x 256`)
- `n_routed_experts`: `512` (top-10) + `1` shared expert (unchanged)
- `DSA` sparse attention: `16` -> **`32` query heads x 256** (`32:1` GQA), `4` -> **`8` indexer heads**, `2,048` selected keys
- `GDP-3` recurrent mixers: `24` -> **`40` heads** (`S_k=128, S_v=64`, 3 Householder steps unchanged)
- Depth: `40` -> **`52` GGUF trunk blocks** (`blk.0..blk.51`, `36` MoE + `16` non-MoE) + standalone `mtp-NemoChonk-Flash-422B-A24B-Preview-MXFP4.gguf` (`blk.52`, `9.44 GB`)

Audit of all custom Wave 1–4 `gfx1151` kernels in `nemochonk-w4-integrated`:

| Kernel / Optimization | Flash-422B Status | Guard / Details | Follow-Up Unlock Opportunity |
|---|---|---|---|
| **Wave 4 `mxfp4_regw_moe_kernel` (`W1` + `W2`)** | **Fires out-of-the-box** | Requires `K % 32 == 0`; `1536` and `7168` are clean multiples | Verify tile efficiency at `K=1536, d_ff=7168` via `rocprofv3` |
| **Wave 2E/3 `f16_tile_product_256x128_kernel`** | **Fires out-of-the-box** | Requires `K % 128 == 0`, `M >= 256`, `N >= 64`; `5632` and `1536` match cleanly | Check `--cache-prefill-panels` memory cost at 422B scale |
| **Wave 3 `gated_delta_net_gdp3_prefill_v2_hip_kernel`** | **Fires out-of-the-box** | Checks `S_k == 128 && S_v == 64 && n_tokens == 3 * n_tokens_q`; `H=40` is dynamic | None needed |
| **Wave 3 `ssm_conv_state_f4_qkv_l2norm`** | **Fires out-of-the-box** | Dynamic channel count | None needed |
| **Wave 2E `HC_WRITE + 1x/2x HC_READ_RMS_NORM` + fused `x_panel`** | **Safely falls back** | `fusion.cu` guards `ne[0] <= 4096` (`HC_READ_MAX_REG = 16`, `256*16 = 4096 < 5632`) | **Target #1**: Raise `HC_READ_MAX_REG` to `24` (`256*24 = 6144 >= 5632`) and relax `fusion.cu` guard to `<= 6144` (verify 0 VGPR spills) |
| **Phase 2 `fattn-gqa16-d256`** | **Safely falls back** | `GQA_RATIO == 16` (`32:1` GQA on 422B falls back to standard FA) | **Target #2**: Add `GQA_RATIO == 32` dispatch (2x16-head wavegroups or `GQA=32` template) |
| **Phase 2 `nemochonk_indexer` (`LIGHTNING_INDEXER`)** | **Safely falls back** | Guards `q->ne[1] == 4` (422B has `8` indexer heads) | **Target #3**: Generalize indexer kernel for `q->ne[1] == 8` |
| **Wave 2 `nemochonk_head_screen`** | **Safely falls back** | Guards `HEAD_K == 3072` (422B has `5632`) | **Target #4**: Parameterize `HEAD_K` if AR decode head is hot |

---

## 3. Supply-Chain Provenance (`ggml-org/NemoChonk-Flash-422B-A24B-Preview-GGUF`)

Official HF LFS targets (verified via `scripts/verify_weights.py --variant flash-422b`):

| File | Size (Bytes) | Expected SHA-256 |
|---|---:|---|
| `NemoChonk-Flash-422B-A24B-Preview-MXFP4-00001-of-00003.gguf` | `98,845,376,256` | `b99aee8b758e19103b687a1f8404d747ce7c7a60214745b8b0235cc3b8cbc4e9` |
| `NemoChonk-Flash-422B-A24B-Preview-MXFP4-00002-of-00003.gguf` | `98,826,193,664` | `7e22b353c5f738161ba0a637bef88ecda761139e3ab076f176ceeb63828cbed6` |
| `NemoChonk-Flash-422B-A24B-Preview-MXFP4-00003-of-00003.gguf` | `35,673,117,280` | `b26ae2e422fd06e88257489a2d2ae50cda6ad30cd44469837f7098b9dd18e8b8` |
| `mtp-NemoChonk-Flash-422B-A24B-Preview-MXFP4.gguf` | `9,437,354,304` | `93dcf84e61e6549af0ecdb3f218a8ad85c6e13410ad28ffb0d6078e63e4ebf02` |

All 4 files passed byte-exact SHA-256 verification and `verify_weights.py --variant flash-422b`:
- Main GGUF (`block_count=52`, `blk.0..blk.51`, `1,348` tensors): `72` `MXFP4` MoE expert tensors (`36` MoE blocks × up/down), `Q8_0` trunk/embeddings/output, `chat_template` `4,959` chars (`TOOL_CALLS`, `ARGS`, `THINK` all present).
- Standalone MTP sidecar (`blk.52`, `28` tensors): `2` `MXFP4` MoE expert tensors, `Q8_0` `embed_output` (`262,144` vocab).

---

## 4. First Bring-Up Measurements (`w4-integrated` + `GGML_RPC=ON`, 2.5GbE SSH Tunnel)

### Important `b13844` CLI Notes Discovered During Bring-Up
- `--no-mmap` was replaced by **`-lm none`** (`--load-mode none`) in upstream `b13844`.
- The RPC server target in `b13844` is **`ggml-rpc-server`** (not `rpc-server`).
- Use **`-devd ROCm0 -ngld 99`** alongside `-dev RPC0,ROCm0 -ts 36,64` so the standalone `9.44 GB` MTP sidecar stays 100% local on Gorgon Halo (`ROCm0`) with zero RPC hops during speculative drafting.

### Load Times & Memory Footprint (`-dev RPC0,ROCm0 -ts 36,64 -c 32768 -np 1 -ctxcp 4 --kv-unified`)

| Configuration | Load Time | Strix Halo (`RPC0`, 128 GiB) | Gorgon Halo (`ROCm0`, 160 GiB GTT + 4 GiB VRAM) |
|---|---:|---|---|
| **Cold AR load** (first run, populates `-c` NVMe cache) | **435s** (7m15s) | `79.9 GiB` GTT + `0.5 GiB` VRAM (`78 GB` cached on NVMe, `34 GiB` RAM avail) | `142.1 GiB` GTT + `1.3 GiB` VRAM (`~20.5 GiB` GPU headroom, `36 GiB` RAM avail) |
| **Warm MTP-3 load** (reuses `-c` cache + `9.44 GB` MTP on `ROCm0`) | **159s** (2m39s) | Same `78 GB` NVMe cache reused (0 network weight transfer) | `149.9 GiB` GTT + `1.3 GiB` VRAM (`~12.6 GiB` GPU headroom) |

### Smoke Test & Baseline Throughput (`-ub 512`, lossless `MXFP4` + `Q8_0` trunk, 2.5GbE SSH)

| Mode | Prompt (`tok`) | Prefill (`tok/s`) | Decode (`tok/s`) | Draft Accept / Mean Len | Notes |
|---|---:|---:|---:|---|---|
| **AR baseline** (first-request cold JIT) | 38 | 5.76 *(cold JIT)* | **10.01** (`512` tok) | — | Lossless `Q8_0` trunk, `99.9 ms/tok` |
| **AR baseline** (warmed up) | 872 | **138.57** (`6.29s`) | **10.04** (`121` tok) | — | `99.6 ms/tok` decode, `7.22 ms/tok` prefill |
| **MTP-3** (`--spec-draft-n-max 3`, `probabilistic`, full 262K vocab — reasoning) | 38 | 5.25 *(cold JIT)* | **11.54** (`1,024` tok) | **40.4%** (`560/1386`) / **2.21 tok/step** | `+15.0%` vs AR (`86.6 ms/tok`) |
| **MTP-3** (`--spec-draft-n-max 3`, `probabilistic`, full 262K vocab — Rust code) | 29 | 9.92 | **15.76** (`176` tok) | **66.1%** (`117/177`) / **2.98 tok/step** | `+57.0%` vs AR (`63.4 ms/tok`), `FINISH: stop` |

---

## 5. Wave 4.5 Flash-422B Kernel Unlocks (`patches/0030-*`) & Serialized A/B Results

### 5.1 Four Kernel Unlocks + Upstream `lightning-indexer.cu` Bug Fix

All four guarded kernels were unlocked for Flash-422B dimensions in [`patches/0030-hip-gfx1151-Flash-422B-HC-5632-GQA32-Indexer-8H-HeadSc.patch`](../../patches/0030-hip-gfx1151-Flash-422B-HC-5632-GQA32-Indexer-8H-HeadSc.patch) (13 files under `ggml/src/ggml-cuda/` including Wave 4.6):

1. **HC Residual (`hc_residual.cu`, `hc_residual.cuh`, `fusion.cu`)**: Added 3 compile-time register tiers (`MAX_REG=16` for `<=4096`, `24` for `4097..6144` covering `d_model=5632`, `32` for `6145..8192`) and relaxed `fusion.cu` from `<=4096` to `<=8192`, unlocking fused `HC_WRITE + 1x/2x HC_READ_RMS_NORM` + direct F16 `x_panel` emission with zero Nano-95B regression.
2. **FlashAttention GQA-32 (`fattn-gqa16-d256.cu`)**: Generalized `match_impl` and both dense/sparse kernels to tile any `16×k` GQA ratio (including Flash-422B's `32:1` GQA) across `grid.y`, reusing the exact zero-spill 16-head WMMA inner loop.
3. **Lightning Indexer 8-Head (`nemochonk_indexer.cu`, `nemochonk_indexer.cuh`, `lightning-indexer.cu`)**:
   - **Critical upstream `b13844` bug discovered**: `ggml_cuda_lightning_indexer_supported` in `lightning-indexer.cu` only allowed `neq1 in {64, 32, 16, 4}` and rejected `neq1 == 8`, silently forcing all 12 of Flash-422B's DSA indexer layers back to CPU!
   - Added `N_HEADS=8` support to both `nemochonk_indexer` (using `HEADS_PER_PASS=4` to keep LDS at `25,088 B <= 32 KB`) and `lightning-indexer.cu`.
4. **Head Screen 5632 (`nemochonk_head_screen.cuh`)**: Templated all 7 `Q4_G64` Cauchy-Schwarz screening kernels on `HEAD_K` (`3072` and `5632`, `88` groups/row) with `(src_type, head_k, device)` cache validation.

### 5.2 Compiler Resource Verification (`-DGGML_HIP_EXPORT_METRICS=ON`, `gfx1151`)

**Total non-zero VGPR/SGPR spills across the entire build: `0`.**

| Kernel (`gfx1151`, Wave32) | VGPRs | SGPRs | VGPR/SGPR Spills | LDS (Bytes) | Occupancy (waves/SIMD) |
|---|---:|---:|---:|---:|---:|
| `hc_write_read_rms_norm_f32_kernel<*, MAX_REG=24>` (`5632`) | 58–79 | 42–53 | **0 / 0** | 32–64 | 16 |
| `hc_write_read_rms_norm_f32_kernel<*, MAX_REG=32>` (`6145..8192`) | 68–100 | 42–53 | **0 / 0** | 32–64 | 12–16 |
| `hc_read_rms_norm_f32_kernel<*, MAX_REG=24>` (`5632`) | 46–47 | 22–25 | **0 / 0** | 32–64 | 16 |
| `gqa16_d256_fa_hip_kernel<4/8>` (`GQA=32:1` tiled) | 178 | 65 | **0 / 0** | 25,088 / 33,280 | 8 |
| `nemochonk_indexer_tile_kernel<*, 8>` (`F8_E4M3` & `F16`) | 76 | 54 | **0 / 0** | 25,088 | 10 |
| `nemochonk_indexer_decode_kernel<*, 8>` (`F8_E4M3` & `F16`) | 41–47 | 54 | **0 / 0** | 128 | 16 |
| `head_screen_*<5632>` (pack / coarse / wmma / seed / rescore) | 8–96 | 12–24 | **0 / 0** | 0–2,048 | 16 |

Op-level gate (`test-backend-ops -b ROCm0 -o HC_READ_RMS_NORM,HC_WRITE,LIGHTNING_INDEXER,FLASH_ATTN_EXT`): **5,118 / 5,119 PASS** (100% pass across all `hsk=256`, `LIGHTNING_INDEXER`, `HC_READ_RMS_NORM`, and `HC_WRITE` cases; single failure is an unrelated upstream `hsk=128, bf16, large_values=1` test).

### 5.3 Trimmed 422B MTP Draft Vocab (`d2t`)

Using `scripts/trim_mtp_d2t.py` with corpus-ranked Tekken IDs on `mtp-NemoChonk-Flash-422B-A24B-Preview-MXFP4.gguf` (verified via `scripts/verify_weights.py --variant flash-422b --mode mtp`):
- Untrimmed `262,144` vocab: `9,000.2 MiB` total (`output.weight` = `1,496.0 MiB`)
- **`mtp-422b-d2t-48k.gguf`**: `7,778.3 MiB` total (`output.weight` = **`273.9 MiB`**, **5.46× smaller head**)
- **`mtp-422b-d2t-32k.gguf`**: `7,686.9 MiB` total (`output.weight` = **`182.6 MiB`**, **8.19× smaller head**)

### 5.4 Serialized 5-Config A/B Benchmark Suite (`w4-422b-opt`, Gorgon Halo + Strix Halo over 2.5GbE SSH)

Standardized 3-prompt suite (`-dev RPC0,ROCm0 -devd ROCm0 -ts 36,64 -lm none -fa on -ctk q8_0 -ctv q8_0 -c 32768 -b 2048 -ub 512 -np 1 -ctxcp 4 --kv-unified`):
- `P1`: Warmed-up `933`-tok prefill + `16`-tok summary decode
- `P2`: `512`-tok Rust SPSC ring-buffer reasoning (`reasoning_effort: low`)
- `P3`: `256`-tok direct Rust code generation (`reasoning_effort: low`)

| Config | `P1` Prefill (`933` tok) | `P2` Decode (`512` tok) | `P3` Decode (`256` tok) | `P1` Decode (`16` tok) | Draft Accept (`P1` / `P2` / `P3`) | Gain vs Initial `10.04` AR |
|---|---:|---:|---:|---:|---|---|
| Initial `w4-integrated` AR (`Q8_0` trunk) | 138.57 *(872 tok)* | 10.01–10.04 | — | — | — | baseline (`1.00×`) |
| **`A_ar_q8`** (`w4-422b-opt` Wave 4.5 unlocks; `gqa16_d256` inactive under `q8_0` KV) | 142.51 | 10.54 | 10.55 | 10.41 | — | **+5.1%** (pure kernel unlock) |
| **`B_ar_q4k`** (`w4-422b-opt` + `--requant-trunk-q4k`) | **158.21** | 14.43 | 14.52 | 14.24 | — | **+44.6%** pure AR decode, **+14.2%** prefill |
| **`C1_mtp3_d2t48k_q4k`** (MTP `n=3`, `d2t-48k`, `q4k`) | 137.97 | 15.23 | 13.13 | **20.41** | 76.9% / 41.2% / 30.7% | +51.7% (`P2`), **2.03×** (`P1`) |
| **`C2_mtp2_d2t48k_q4k`** (MTP `n=2`, `d2t-48k`, `q4k`) | 131.06 | **16.83** | **15.39** | 18.04 | **81.8% / 50.0% / 41.1%** | **+67.6%** (`P2`), **+53.3%** (`P3`) |
| **`C3_mtp2_d2t32k_q4k`** (MTP `n=2`, `d2t-32k`, `q4k`) | 135.76 | 15.63 | 14.96 | **20.44** | 75.0% / 44.5% / 38.1% | +55.7% (`P2`), **2.04×** (`P1`) |

### Key Takeaways & Next Steps
1. **`--requant-trunk-q4k` is the single largest pure-AR win (+37.6% decode, +11.0% prefill)** on Flash-422B (`10.55 -> 14.52 tok/s` AR, `142.5 -> 158.2 tok/s` prefill).
2. **`C2_mtp2_d2t48k_q4k` (`--spec-draft-n-max 2` + `d2t-48k`) is the best overall serving config**: beats `n-max 3` (`C1`) on both reasoning (`16.83` vs `15.23`) and code (`15.39` vs `13.13`), and beats `d2t-32k` (`C3`) by preserving ~5% higher acceptance (`50.0%` vs `44.5%`).

---

## 6. `rocprofv3 --kernel-trace` Profile (`w4-422b-opt`, `--requant-trunk-q4k 1`, `-b 2048 -ub 512`)

Measured via `llama-bench -p 512,2048 -n 64 -r 1 -dev RPC0/ROCm0 -ts 36/64 -sm layer -ngl 999 -lm none -fa 1 -ctk q8_0 -ctv q8_0 --requant-trunk-q4k 1 -b 2048 -ub 512` under `rocprofv3 --kernel-trace` (2.5GbE SSH tunnel):

- **`pp512`**: **`283.32 tok/s`**
- **`pp2048`**: **`450.86 tok/s`**
- **`tg64`**: **`13.31 tok/s`** (`14.52 tok/s` without `rocprofv3` tracing overhead)

### 6.1 Gorgon Halo (`ROCm0`) Kernel-Family Breakdown

#### Prefill (`pp2048` — `5,305.0 ms` GPU kernel sum across overlapping streams, `3,738.9 ms` wall)

| Kernel | GPU Time (ms) | Share | Calls | Avg (µs/call) | Status / Finding |
|---|---:|---:|---:|---:|---|
| `void mul_mat_q<` (generic MMQ) | **2,470.59** | **46.6%** | 184 | 13,427.1 | **#1 bottleneck**: `mxfp4_regw_moe_kernel` had **0 calls**! |
| `f16_tile_product_256x128_kernel` | 1,113.76 | 21.0% | 924 | 1,205.4 | Firing cleanly |
| `dequant_q4_K_to_f16_panel_kernel` | 406.67 | 7.7% | 668 | 608.8 | Eliminated by `--cache-prefill-panels` |
| `k_bin_bcast` / `quantize_mmq_q8_1` / `Cijk` | 423.02 | 8.0% | 1,080 | — | Supporting ops / rocBLAS |
| `flash_attn_ext_f16<256,256>` | 83.34 | 1.6% | 28 | 2,976.4 | `gqa16_d256` had `0` calls (`-ctk q8_0 -ctv q8_0` KV) |
| `gated_delta_net_gdp3_prefill_v2` | 74.23 | 1.4% | 100 | 742.3 | Firing cleanly |
| `ssm_conv_state_f4_qkv_l2norm` | 58.61 | 1.1% | 100 | 586.1 | Firing cleanly |

#### Decode (`tg64` — `4,978.5 ms` wall = `76.6 ms/tok`; Gorgon Halo GPU `4,105.7 ms` = `63.2 ms/tok` [82.5%], Strix Halo + 2.5GbE SSH wait `872.8 ms` = `13.4 ms/tok` [17.5%])

| Kernel | GPU Time (ms) | Share | Calls | Avg (µs/call) | Status / Finding |
|---|---:|---:|---:|---:|---|
| `ggml_cuda_mmvq_kernel` | 1,495.27 | 36.4% | 15,015 | 99.6 | `23.0 ms/tok` |
| `nemochonk_moe` (`MXFP4` decode) | 1,259.06 | 30.7% | 8,255 | 152.5 | `19.4 ms/tok` |
| `head_screen_rescore_kernel<5632>` | **432.89** | **10.5%** | 65 | **6,659.9** | **#2 bottleneck**: rescoring too many survivors! |
| `mul_mat_vec_f<bf16>` | 370.90 | 9.0% | 1,495 | 248.1 | `5.7 ms/tok` |
| `head_screen_coarse_m1_to_4<1,5632>` | **210.32** | **5.1%** | 65 | **3,235.7** | Combined head screen = **`9.90 ms/tok`** (> raw `Q8_0` `~5.75 ms`!) |

### 6.2 Three Root-Cause Discoveries Targeted for Wave 4.6

1. **`mxfp4_regw_moe_kernel` had `0` calls (46.6% of prefill)**: `nemochonk_mxfp4_layout.cuh` hardcodes `w2->ne[0] != W2_K || w2->ne[1] != W2_N` (Nano-95B's `W2 [4096, 768, 512]`), rejecting Flash-422B's `K=1536, d_ff=7168`. This blocked both Wave 4 `mxfp4_regw_moe_kernel` prefill and `nemochonk_moe_w2_sparse_pairs` decode.
2. **`nemochonk_head_screen<5632>` regressed `llama-bench` `tg64` (`9.90 ms/tok` vs `~5.75 ms/tok` raw `Q8_0`)**: Root-cause audit confirmed `nemochonk_head_screen<5632>` is mathematically bug-free (`coarse` hits `242 GB/s`), but `llama-bench` feeds random token IDs (flat logits), and Flash-422B's `output.weight` has 30% smaller logit std (`1.27` vs `1.82` on Nano-95B) at the same `CS_bound` (`~9.9`), making `CS_bound / logit_std` 38% looser (`7.80×` vs `5.66×`).
3. **`hc_write_read_rms_norm` and `hc_write_f32` had `0` calls**: Two compounding causes discovered — (a) `fusion.cu` required `convert_scratch == nullptr` even for `ne[1] > MMVQ_MAX_BATCH_SIZE`, and (b) one `HC_WRITE` weight tensor on Flash-422B is **`BF16`**, which `ggml_cuda_match_hc_write` rejected, dropping all 57 sites into `mul_mat_small_k<bf16>` + `k_bin_bcast` (`~213 ms` excl in `pp2048`).

---

## 7. Wave 4.6 Fixes, Stale HIP-Graph RCA, & Final Results

### 7.1 Wave 4.6 Changes (Included in `patches/0030-*`, 13 Files Under `ggml/src/ggml-cuda/`)
1. **Runtime `(K, N)` MXFP4 W1/W2 In-Place Repack (`nemochonk_mxfp4_layout.cuh`, `nemochonk_moe_prefill_wmma.cu`, `nemochonk_moe.cu`)**: Generalized W1 (`K < N`, `1536×7168`) and W2 (`K > N`, `7168×1536`) layouts, raised `NEMOCHONK_MOE_MAX_F_INTER` to `8192`, unlocking both Wave 4 `mxfp4_regw_moe_kernel` prefill and ReLU²-sparse pair-plane W2 decode.
2. **BF16 `HC_WRITE` + `HC_WRITE_READ` Fusion (`fusion.cu`, `hc_residual.cu`)**: Added `BF16` weight support to `hc_write` / `hc_write_read_rms_norm` / `hc_read_rms_norm` and allowed non-null `convert_scratch` when `ne[1] > MMVQ_MAX_BATCH_SIZE`.
3. **Un-shadowed `nemochonk_moe_grouped_mxfp4` (`mm.cu`)**: Routed `M=2..16` MXFP4 `MUL_MAT_ID` (MTP-2/3 verify) to `grouped_mxfp4` before `mmvq`.
4. **Persistent-RPC & HIP-Graph Safety (`nemochonk_mxfp4_layout.cuh`, `ggml-cuda.cu`)**:
   - Added `forget_w1_range()` / `forget_w2_range()` in `ggml_backend_cuda_buffer_free_buffer` and `buffer_clear` so persistent `ggml-rpc-server` processes never retain stale pointer entries across client reconnects.
   - **Stale HIP-graph RCA**: When a `< 64`-token warmup captured a raw-`W1` `mmvq` HIP graph in `ctx_dft`'s `gf_res_prev[1]` and a subsequent `>= 64`-token prompt repacked `W1` in-place via `gf_res_prev[0]`, `ctx_dft` replayed the stale `mmvq` graph over chunk-major repacked `W1`, collapsing draft acceptance to `0.0%`. Fixed with a global atomic `nemochonk_mxfp4_layout::layout_epoch()` synced at the top of `ggml_backend_cuda_graph_compute()` to cleanly invalidate captured HIP graphs on any layout transition.

Op-level gate (`test-backend-ops -b ROCm0 -o MUL_MAT_ID,HC_READ_RMS_NORM,HC_WRITE,NEMOCHONK_MOE_FUSED`): **1,830 / 1,830 PASS**, **0 VGPR spills** (`0 B` scratch across every kernel).

### 7.2 `rocprofv3` Before vs After (`llama-bench`, `--requant-trunk-q4k 1`, `-b 2048 -ub 512`, 2.5GbE SSH)

| Metric / Kernel | Wave 4.5 (`v1`) | **Wave 4.6 (`v2`)** | Delta |
|---|---:|---:|---|
| **`pp512`** | 283.32 t/s | **324.32 t/s** | **+14.5%** |
| **`pp2048`** | 450.86 t/s | **488.03 t/s** | **+8.2%** (Gorgon Halo GPU time/512-tok chunk: `1,326 -> 704 ms`) |
| **`tg64`** (under tracing) | 13.31 t/s | **14.03 t/s** | **+5.4%** |
| `void mul_mat_q<` (generic MoE prefill) | `2,470.6 ms` (46.6%) | **`0 calls (0.00 ms)`** | **100% eliminated** |
| `mxfp4_regw_moe_kernel` (`W1` + `W2`) | `0 calls` | **`920 calls`** | **Firing 100%** (~2.3× faster MoE prefill) |
| `mul_mat_small_k` (`BF16`/`F32` HC write) | `182.8 ms` | **`0 calls (0.00 ms)`** | **100% eliminated** |
| `hc_write_read_rms_norm` / `hc_write_f32` | `0 / 0 calls` | **`570 / 3,705 calls`** | **Firing 100%** |
| `w2_sparse_pairs` (ReLU²-sparse W2 decode) | `0 calls` (`376.8 ms` dense) | **`1,495 calls` (`200.0 ms`)** | **1.88× faster W2 decode** |
| `grouped_mxfp4` | `0 calls` | **`1,495 calls`** | **Firing 100%** |

### 7.3 Final Real-Scenario A/B Results (`LLAMA_CACHE_PREFILL_PANELS=1 RESERVE_GB=2`, 2.5GbE SSH)

| Config | `P1` Decode (`16` tok) | `P2` Reasoning (`512` tok) | `P3` Rust Code (`256` tok) | Draft Accept (`P1`/`P2`/`P3`) | Gain vs Initial `10.04` AR |
|---|---:|---:|---:|---|---|
| Initial `w4-integrated` AR (`Q8_0` trunk) | — | 10.01–10.04 | — | — | baseline (`1.00×`) |
| Wave 4.5 `C2_mtp2_d2t48k_q4k` | 18.04 | 16.83 | 15.39 | 81.8% / 50.0% / 41.1% | +67.6% (`P2`), +53.3% (`P3`) |
| **Wave 4.6 `B_ar_q4k`** (AR + `q4k`) | 14.58 | **14.77** | **14.87** | — | **+48.1%** pure AR |
| **Wave 4.6 `C2_mtp2_d2t48k_q4k` (`head_screen` ON)** | **23.42** | **19.20** | **18.51** | 81.8% / 46.1% / 43.4% | **+91.2%** (`P2`), **+84.4%** (`P3`) |
| **Wave 4.6 `C2_mtp2_d2t48k_q4k` (`head_screen` OFF)** ⭐ | 23.03 | **19.99** | **18.22** | 81.8% / 52.3% / 43.8% | **+99.1%** (`P2`), **+81.5%** (`P3`), **`-749 MiB` GTT** |

*(Note: `P1` prefill wall time in fresh-server runs includes the one-time lazy in-place W1 repack on chunk 1; steady-state `pp2048` runs at **488.0 tok/s** even under `rocprofv3` tracing. Disabling `head_screen` via `GGML_CUDA_DISABLE_HEAD_SCREEN=1` is recommended on Flash-422B: it saves `749 MiB` of proxy GTT and trims total `P2+P3` wall time from `49.5s -> 46.5s`.)*

---

## 8. Prefill Roofline, `-ub 512` vs `2048`, Pipeline Parallelism, & `f16` KV Sweeps

Clean `llama-bench` sweeps (no `rocprofv3` tracing overhead, `LLAMA_CACHE_PREFILL_PANELS=1 RESERVE_GB=2` on both nodes, `GGML_CUDA_DISABLE_HEAD_SCREEN=1`, `--requant-trunk-q4k 1`, `-dev RPC0/ROCm0 -ts 36/64 -sm layer -lm none -fa 1 -b 2048 -r 2`):

| Configuration | `pp2048` (`t/s`) | `pp4096` (`t/s`) | `tg64` (`t/s`) | Key Takeaway |
|---|---:|---:|---:|---|
| `-ub 512`, `q8_0` KV, Strix Halo DPM `auto` | 499.87 ± 0.74 | — | 14.68 ± 0.03 | Panel cache + no tracing lifts `pp2048` to `500 t/s` |
| `-ub 2048`, `q8_0` KV, Strix Halo DPM `auto` | 451.06 ± 1.52 | — | 14.59 ± 0.01 | **-9.8% regression** — 4× larger prefill scratch crowds out panel cache & `32 MB` MALL |
| `-ub 512`, `q8_0` KV, Strix Halo DPM `high` (`2900 MHz`) | 504.09 ± 1.02 | 388.11 ± 0.27 | 14.81 ± 0.03 | Confirms inter-chunk gap is synchronous 2.5GbE SSH copy, not Strix Halo compute |
| **`-ub 512`, `f16` KV, Strix Halo DPM `high`** ⭐ | **504.88 ± 1.40** | **390.47 ± 1.13** | **14.87 ± 0.01** | Strictly faster + lossless KV for only `+192 MiB` at 32K context (`32:1` GQA, 12 layers) |

### Key Architectural Findings
1. **Compute-normalized prefill roofline**: Flash-422B (`24.1B` active params) requires **`3.44×` more FLOPs/token** than Nano-95B (`7B` active params), placing Nano-95B's `2,376 t/s` efficiency at a `~690–750 t/s` single-GPU-equivalent ceiling on Flash-422B. `504.9 t/s` over 2.5GbE SSH already reaches **~70–73%** of that ceiling.
2. **Micro-batch pipeline parallelism (`cparams.pipeline_parallel`) is already active over `ggml-rpc`**: `ggml-rpc` in `b13844` advertises `.async = true` and `.events = true`, and `rocprofv3` inter-chunk timestamps confirm Strix Halo's chunk `k+1` compute overlaps behind Gorgon Halo's `~705 ms` chunk `k`. The remaining **`~161 ms` inter-chunk gap** (`149.5–175.8 ms` in trace) is the synchronous `34.6 MB` FP32 3-stream activation transfer (`3 × 5,632 × 512 × 4 B`) over 2.5GbE SSH (`~215 MB/s`) because `ggml_backend_rpc_interface.cpy_tensor_async` is `NULL`.
3. **Recommended production serving flags**:
   - `-dev RPC0,ROCm0 -devd ROCm0 -ts 36,64 -sm layer -ngl 999 -ngld 99 -fit off -lm none`
   - `-fa on -ctk f16 -ctv f16 -c 32768 -b 2048 -ub 512 -np 1 -ctxcp 4 --kv-unified --requant-trunk-q4k`
   - `-md mtp-422b-d2t-48k.gguf --spec-type draft-mtp --spec-draft-sampling probabilistic --spec-draft-n-max 2 --spec-draft-p-min 0.0`
   - Environment (both nodes): `LLAMA_CACHE_PREFILL_PANELS=1 LLAMA_CACHE_PREFILL_PANELS_RESERVE_GB=2 GGML_CUDA_DISABLE_HEAD_SCREEN=1` + `power_dpm_force_performance_level=high`.

---

## 9. Direct 40 Gbps Thunderbolt 4 / USB4 Interconnect Results

Replacing the 2.5GbE SSH tunnel (`~215 MB/s`, `~161 ms` synchronous inter-chunk transfer) with a direct point-to-point 40 Gbps USB4 / Thunderbolt 4 cable (`thunderbolt-net`, `20.0 Gb/s × 2 lanes` PHY, `mtu 65520`, direct TCP over `<tb4-rpc-ip>:50053` with zero LAN exposure and zero SSH encryption overhead):
- **Measured raw TCP throughput (`thunderbolt-net`)**: **`19.55–19.66 Gbps` (`~2,445–2,457 MB/s`)** unidirectional (`~0.50 ms` RTT) — **11.4× faster** than 2.5GbE SSH, cutting the `34.6 MB` inter-chunk activation copy from `~161 ms` down to **`~14 ms`**.

### 9.1 `llama-bench` Apples-to-Apples (2.5GbE SSH vs. Direct Thunderbolt 4)

Identical flags on both runs: `LLAMA_CACHE_PREFILL_PANELS=1 LLAMA_CACHE_PREFILL_PANELS_RESERVE_GB=2 GGML_CUDA_DISABLE_HEAD_SCREEN=1`, `--requant-trunk-q4k 1`, `-dev RPC0/ROCm0 -ts 36/64 -sm layer -lm none -fa 1 -ctk f16 -ctv f16 -b 2048 -ub 512 -r 2`, both APUs at `power_dpm_force_performance_level=high`:

| Test | 2.5GbE SSH Tunnel | **Direct Thunderbolt 4 (`mtu 65520`)** | Delta |
|---|---:|---:|---:|
| **`pp2048`** | `504.88 ± 1.40 t/s` | **`576.98 ± 0.40 t/s`** | **+72.10 t/s (+14.3%)** |
| **`pp4096`** | `390.47 ± 1.13 t/s` | **`431.20 ± 0.22 t/s`** | **+40.73 t/s (+10.4%)** |
| **`tg64`** (pure AR) | `14.87 ± 0.01 t/s` | **`14.96 ± 0.00 t/s`** | **+0.09 t/s (+0.6%)** |

The `pp2048` jump (`504.9 -> 577.0 t/s`, saving `~507 ms` across the 4 × 512-token chunks) matches the Section 8 roofline prediction (`~161 ms -> ~14 ms` per inter-chunk copy) within `< 0.1 t/s`, reaching **~80–83% of the single-GPU compute-normalized ceiling (`690–750 t/s`)** across two APUs.

### 9.2 Live `llama-server` (`C2_mtp2_d2t48k_q4k`, `head_screen` OFF, Panel Cache ON)

- **Warmup & short-prompt prefill** (`w46-tb4-hs-off` vs. `w46-final-hs-off` over 2.5GbE SSH):
  - Warmup wall: `7,382 ms` → **`1,272 ms`** (**5.8× faster**)
  - `P2` prefill (`85` tok): `30.03 t/s` → **`85.68 t/s`** (**2.85× faster**)
  - `P3` prefill (`102` tok): `27.58 t/s` → **`92.64 t/s`** (**3.36× faster**)
- **Steady-state long prefill & agentic replay** (`-ctk f16 -ctv f16`, `mtu 65520`, both APUs DPM `high`, warm load `178s`):
  - **`4,037`-token steady-state prefill**: **`413.73 t/s`** (`9.76s` total)
  - **`code_0`** (`81` prompt / `384` gen): **`80.82 t/s`** prefill, **`20.50 t/s`** MTP-2 decode (`48.78 ms/tok`)
  - **`agent_0` turn 1** (`213` prompt / `62` gen): **`150.54 t/s`** prefill, **`23.35 t/s`** MTP-2 decode (`42.83 ms/tok`)
  - **`agent_0` turn 2** (`245` prompt / `320` gen): **`132.37 t/s`** prefill, **`19.32 t/s`** MTP-2 decode (`51.76 ms/tok`)
- **Decode takeaway**: Under pipeline parallelism (`-sm layer`), decode only transfers `~67 KB/step` across the single pipeline boundary, so decode remains memory-bandwidth-bound (`14.96 t/s` AR, `19.3–23.4 t/s` MTP-2). Unlocking higher decode throughput across two asymmetric APUs requires asymmetric TP/EP (Section 10).

---

## 10. Shortcut-Overlapped Asymmetric MoE-TP=2 + Split LM Head & Pipelined Async RPC (`patches/0031-*`)

Naive full-model TP=2 (`-sm tensor`) over `0.50 ms` Thunderbolt 4 TCP loses to PP=2 because `88–124` synchronous `GDP-3`/`DSA`/`shared_expert` AllReduces burn `29–53 ms/tok`. Instead, NemoChonk's **Shortcut-MoE** architecture computes `shortcut = hc_moe_read(streams)` *before* `GDP-3`/`DSA`, and the entire routed MoE depends only on `shortcut`:

- **Asymmetric Placement** (`LLAMA_MOE_RPC_SPLIT=0.55`, `LLAMA_HEAD_RPC_SPLIT=0.48`, 256-aligned `d_ff` so both slices stay 100% eligible for Wave 4.6 W1/W2 repacking):
  - **Strix Halo (`RPC0`)**: `55%` of routed MoE (`d_ff = 3840` of `7168`) + `48%` of `output.weight` (`~114 GiB` / `124.5 GiB`, zero KV/GDP/MTP).
  - **Gorgon Halo (`ROCm0`)**: `45%` of routed MoE (`d_ff = 3328`) + `100%` of trunk/GDP/DSA/shared + `52%` of `output.weight` + `100%` MTP-48k + KV (`~110 GiB` / `163.8 GiB`, `~53 GiB` headroom).
- **Graph Ordering & Pipelined Async RPC** (`patches/0031-rpc-nemochonk-Shortcut-Overlapped-Asymmetric-MoE-TP2.patch`):
  - Hoists `moe_remote` on `RPC0` before `build_gdp`/`build_mqa` so `RPC0` + full TB4 RTT execute **concurrently** with `ROCm0`'s `GDP-3`/`DSA` + `shared_expert` + local `45%` MoE.
  - Adds event-gated `ggml_backend_rpc_cpy_tensor_async` (`ROCm0 -> RPC0`), pipelined `ggml_backend_sched_prefetch_rpc_outputs` (`RPC0 -> ROCm0` `GET_TENSOR` issued *during* `ROCm0` Split C into pinned `ROCm_Host` staging buffers), single-packet TCP burst coalescing (all 5 RPC commands/layer in one packet inside `mtu 65520`), busy-spin `rpc_dispatcher`, `SO_BUSY_POLL`, and server-side `backends_dirty` sync skipping.
  - Guards `gqa16_d256` sparse-gather to `n_q_groups == 1` so `GQA=32` Flash-422B runs cleanly past `L > 4096` with `-ctk f16 -ctv f16`.

### 10.1 Flash-422B `llama-bench` Progression (`-ctk f16 -ctv f16 -ub 512`, DPM `high`)

| Test | 2.5GbE SSH (PP=2) | TB4 `mtu 65520` (PP=2) | TB4 MoE-TP=2 (pre-async) | **TB4 MoE-TP=2 Async (`patch 0031`)** ⭐ | Gain vs PP=2 TB4 | Gain vs 2.5GbE |
|---|---:|---:|---:|---:|---:|---:|
| **`pp2048`** | `504.88 ± 1.40` | `576.98 ± 0.40` | `501.01 ± 34.44` | **`616.68 ± 29.87 t/s`** *(warm `~647`)* | **+6.9% (+12.1% warm)** | **+22.1%** |
| **`pp4096`** | `390.47 ± 1.13` | `431.20 ± 0.22` | `520.46 ± 0.87` | **`581.32 ± 34.85 t/s`** *(warm `~616`)* | **+34.8% (+42.9% warm)** | **+48.9%** |
| **`tg64` (AR)** | `14.87 ± 0.01` | `14.96 ± 0.00` | `13.74 ± 0.04` | **`16.72 ± 0.01 t/s`** (`59.8 ms/tok`) | **+11.8% (`-7.0 ms/tok`)** | **+12.4%** |

### 10.2 Flash-422B Live `llama-server` (`C2_mtp2_d2t48k_q4k`, `-c 49152`) & OpenCode `17.5k → 38.4k` Replay

- **Rust SPSC code sanity (`256` tok)**: **`28.01 t/s`** (`35.70 ms/tok`), **`64.7%`** MTP-2 draft acceptance (`mean len 2.29`), 100% coherent output.
- **Full 5-turn OpenCode long-context replay** (`bench/replay/sessions_opencode.json`, `opencode_kernel_rpc_audit`, `98.9–99.4%` KV prefix cache reuse):

| Turn | Total Context | Fresh Prefill (`tok`) | KV Prefix Kept | PP=2 TB4 Prefill | **MoE-TP=2 Async Prefill** | PP=2 TB4 MTP-2 Decode | **MoE-TP=2 Async MTP-2 Decode** | Draft Accept / Len |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **T0** (cold + repack) | `17,763` | `17,561` | — | `336.4 t/s` | **367.5 t/s** | `20.22 t/s` | **26.42 t/s (+30.7%)** | `66.1%` / `2.32` |
| **T1** | `28,658` | `10,839` | `98.9%` | `318.0 t/s` | **410.0 t/s (+28.9%)** | `20.10 t/s` | **25.32 t/s (+26.0%)** | `62.9%` / `2.26` |
| **T2** | `30,651` | `2,090` | `99.1%` | `280.2 t/s` | **383.6 t/s (+36.9%)** | `19.56 t/s` | **23.02 t/s (+17.7%)** | `53.0%` / `2.06` |
| **T3** | `33,980` | `3,274` | `99.4%` | *(>32K)* | **368.9 t/s** | *(>32K)* | **23.57 t/s** | `54.6%` / `2.09` |
| **T4** (`1,321` gen) | **`38,429`** | `3,361` | `99.3%` | *(>32K)* | **381.4 t/s** | *(>32K)* | **24.41 t/s** | `59.1%` / `2.18` |

### 10.3 2-Node Sharded Nano-95B (`UD-Q4_K_XL`, `LLAMA_MOE_RPC_SPLIT=0.50`, `LLAMA_HEAD_RPC_SPLIT=0.48`)

| Test (`-b 4096 -ub 4096`) | Single-Box Gorgon Halo (`w4-integrated`) | 2-Node MoE-TP=2 (pre-async) | **2-Node MoE-TP=2 Async (`patch 0031`)** | Delta vs Single-Box |
|---|---:|---:|---:|---:|
| **`pp4096`** | `2,375.74 ± 3.18 t/s` | `1,868.14 ± 4.32 t/s` | **`2,545.87 ± 2.50 t/s`** | **+7.2% (+170 t/s!)** |
| **`pp16384`** | `2,339.61 ± 1.34 t/s` | `1,822.30 ± 24.87 t/s` | **`2,359.17 ± 51.05 t/s`** *(warm `~2,410`)* | **+0.8% (+3.0% warm)** |
| **`tg256` (AR)** | **`49.87 ± 0.06 t/s`** | `33.02 ± 0.04 t/s` | `48.40 ± 0.04 t/s` | `-2.9%` *(+46.6% vs pre-async)* |

---

## 11. Live OpenCode End-to-End Agentic Benchmark (Single-HTML Three.js Tetris)

To validate real-world multi-turn agentic behavior (KV prefix cache reuse, MTP speculative decoding stability, long code generation, and output quality), the same OpenCode prompt — `"create a single html + 3js (and no other dependencies) version of the game tetris"` — was run end-to-end across four sessions on the same Gorgon Halo + Strix Halo hardware:

1. **NemoChonk Flash-422B Take 1** (`w4-moe-tp2-async`, TB4 MoE-TP=2 + MTP-2, `-c 1048576 -np 2 --kv-unified`, **pre-patch `0032`**)
2. **NemoChonk Flash-422B Take 2** (identical config, **post-patch `0032`** clamping `n_past` to `ctx_dft` `pos_max + 1`)
3. **NemoChonk Nano-95B Take 1** (solo Gorgon Halo + MTP-2, `-c 524288 -np 2 --kv-unified`, **post-patch `0032`**)
4. **Muse Glimmer 1.5 30B Take 1** (solo Gorgon Halo, `next-all-v2` DFlash2, `-c 524288 -np 4 --no-kv-unified` — reference smaller coding model)

### 11.1 Throughput, Context Usage & KV Prefix Cache Reuse

| Run | Wall Time | Turns | Start → Peak Context Used | Configured Max Ctx (Server / Per-Agent) | Total Gen (`tok`) | Avg Decode TPS | Peak Decode TPS *(server)* | KV Cache Hit Rate *(cache read / total prompt)* |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| **Flash-422B Take 1** *(pre-`0032`)* | `36m 42s` | 13 | `11,667 → 44,518` | `1M` pool / `512K` × 2 | `29,036` | `25.0 t/s` | **`29.4–32.1 t/s`** | `5.3%` *(23.9K / 455.7K)* |
| **Flash-422B Take 2** *(post-`0032`)* ⭐ | **`22m 21s`** | 15 | `11,667 → 44,467` | `1M` pool / `512K` × 2 | `30,377` | `25.8 t/s` | **`29.1 t/s`** *(241-tok turn)* | **`91.5%`** *(479.2K / 523.6K)* |
| **Nano-95B Take 1** *(solo, post-`0032`)* | **`6m 17s`** | 10 | `11,664 → 36,927` | `512K` pool / `256K` × 2 | `24,666` | **`71.3 t/s`** | **`88.9 t/s`** *(3s; 77.4 turn)* | **`87.7%`** *(264.3K / 301.4K)* |
| **Glimmer 1.5 30B Take 1** *(solo, DFlash2)* | **`5m 58s`** | 12 | `12,814 → 31,707` | `512K` pool / `128K` × 4 | `17,511` | `58.7 t/s` | **`127.9 t/s`** *(52-tok; 75.1 on 11.2K)* | **`94.7%`** *(266.5K / 281.4K)* |

- **Impact of `patches/0032-*` (`n_past` clamp for MTP prefix reuse)**: On Flash-422B Take 1, `ctx_dft` lagging 1–3 tokens behind `ctx_tgt` triggered `decode() failed: failed to process speculative batch` and forced full prompt re-prefills (`431,725` uncached prompt tokens, `5.3%` cache hit rate). With `patch 0032` on Take 2, cumulative cache reads jumped from `23,928` → **`479,197`** (**`91.5%`** hit rate, only `44,427` uncached prompt tokens), cutting end-to-end wall time by **39.1%** (`36m42s` → `22m21s`) despite generating `+1,341` more tokens across 2 additional turns.
- **Why Glimmer 30B averaged `58.7 t/s` despite `127.9 t/s` peaks**: Server-side telemetry confirmed zero throttling (`94.0–96.6 ms/step` flat across `13k → 31.7k` ctx). Harmonic time-weighting between low-acceptance reasoning (`61.1%` of decode time, `7,018` tok @ `38.3 t/s`, draft `mean_len` 3.38–4.06) and high-acceptance code generation (`38.9%` of decode time, `10,493` tok @ `90.0 t/s`, peaking `116–128 t/s`) accounts for the `58.4–58.7 t/s` session average.

### 11.2 Output Quality & Code Review Synthesis

All four runs produced single-file HTML + Three.js implementations with zero extra dependencies and clean GPU resource sharing (no geometry/material leaks), evaluated via independent per-file reviews plus a side-by-side comparative audit:

| Rank | Run | Individual / Comparative Score | Playability & Key Findings |
|---:|---|---:|---|
| **#1** | **Flash-422B Take 1** | **8.8 / 8.6** | Best overall playable game: Three.js `r170`, full-bleed 3D with reflective floor, glowing frame, `prefers-reduced-motion` board sway, only build with procedural **Web Audio SFX + mute**, proper `I` spawn, 14/16 exact SRS kicks (minor copy-paste typo in `KICKS.I['30']`). |
| **#2** | **Flash-422B Take 2** | **7.5 / 8.5** | Best Three.js scene-graph architecture (`settledGroup` / `activeGroup` / `ghostGroup` avoids full-board rebuilds), **16/16 textbook-exact SRS kicks**, `ResizeObserver` FOV framing. Held back from #1 by no audio and a `Space`-while-paused restart bug. |
| **#3** | **Nano-95B Take 1** | **7.0 / 7.6** | **Best speed/quality value** (`6m17s`, 3.6× faster than 422B): zero game-breaking bugs, clean responsive HUD, `localStorage` high score. Minor quirks: Three.js `r128` double-gamma washed-out colors (`sRGBEncoding` without `.convertSRGBToLinear()`), generic 6-offset kicks, `rotate()` resets drop timer. |
| **#4** | **Glimmer 1.5 30B Take 1** | **4.0 / 5.2** | Visually ambitious (starfield, glass walls, 3D Next/Hold previews, lerped motion, `lockedMeshes` map), but shipped with a **fatal line-clear gravity bug** (`finishClear()` deletes cleared rows without shifting upper rows downward, leaving blocks floating) and inverted CW/CCW rotation polarity. |

**Takeaway**: **Nano-95B** (`6m17s`, `71.3 t/s` avg / `88.9 t/s` peak, `36.9K` ctx) hits the daily-driver sweet spot for fast, working single-shot builds, while **Flash-422B** (`22m21s`, `25.8 t/s`, `44.5K` ctx) delivers noticeably stronger engineering rigor, modern Three.js `r170` APIs, accurate SRS mechanics, and polish.

### 11.3 Discrete GPU Context: RTX 5090 (32 GiB) + Ryzen 9 9950X3D (64 GiB DDR5) via Basalt `v0.11.0`

For cross-architecture context against the unified-memory Gorgon/Strix Halo results above, the same verbatim OpenCode Tetris prompt (plus a detailed Guideline-Tetris specification prompt) was benchmarked on a discrete **NVIDIA GeForce RTX 5090 (`sm_120`, 32 GiB GDDR7, 450 W power cap) + Ryzen 9 9950X3D (16c, 64 GiB DDR5 @ 73.6 GB/s read, PCIe 5.0 x16)** running an offline-built **Basalt `v0.11.0`** (`14a54d7` + PR `#4180` `mistral5` `sdsa_sampled` `__syncthreads` fix; CUDA 13.5, `max-context=262144`):

- **`muse-glimmer-1.5`**: `meta-models/Muse-Glimmer-1.5-30B-NVFP4` + `Muse-Glimmer-1.5-30B-NVFP4-assistant` (DFlash2 `spec=16`, `kv=nvfp4`, 17.98 GiB pack, 100% resident in VRAM, ~400 W wall draw).
- **`nemochonk-nano-95b`**: `mistralai/NemoChonk-Nano-95B-A7B-Preview` (MXFP4 + 3-tok MTP `spec=4`, `kv=int8`, 55.15 GiB pack, ~198–206/512 experts/layer in VRAM + CPU DDR5 expert pool, ~700 W wall draw).

#### Live OpenCode Tetris Runs & 5-Agent Review (Shitty vs. Detailed Guideline Prompt)

| Run | Prompt | Active Wall | Turns / Tools | Peak Ctx | Think / Code Tok | Think / Code TPS | Server TG TPS | Spec `acc%` / `dl` | 5-Agent Score *(Blind / Comp)* | Est. Energy *(400W / 700W @ \$0.11/kWh)* |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|
| **`glimmer-shitty`** | Verbatim | `31.5 s` | 9 / 8 | `24,145` | `2.1K / 10.0K` | `216.1 / 585.5` | **`459.2 t/s`** | `39.6%` / `6.85` | `4.2 / 5.5` *(4.85)* | `3.5 Wh` (\$0.0004) |
| **`nemochonk-shitty`** | Verbatim | `2m 17s` | 20 / 21 | `54,396` | `17.4K / 12.3K` | `247.1 / 370.2` | **`287.4 t/s`** | `68.0%` / `2.16` | `6.4 / 6.2` *(6.30)* | `26.7 Wh` (\$0.0029) |
| **`glimmer-good`** | Guideline spec | `2m 02s` | 23 / 23 | `41,041` | `6.5K / 16.7K` | `228.0 / 495.0` | **`410.5 t/s`** | `36.8%` / `6.40` | `7.4 / 7.2` *(7.30)* | `13.6 Wh` (\$0.0015) |
| **`nemochonk-good`** ⭐ | Guideline spec | `5m 40s`* | 50 / 59 | `126,864` | `46.0K / 35.2K` | `243.4 / 329.6` | **`276.7 t/s`** | `64.8%` / `2.12` | **`8.6 / 8.6`** *(8.60)* | `66.2 Wh` (\$0.0073) |

*\*`nemochonk-good` autonomously launched headless Chrome to visually inspect 3 rendered screenshots via vision (all 4 runs achieved `95–99.9%` KV prefix cache reuse with `0.05–0.2s` turn TTFT even at `125K` ctx).*

- **Quality alignment with Halo tests**: The exact same qualitative pattern holds — under the underspecified prompt, Glimmer 30B shipped critical breakage (`z=16.5` cropped camera, vanished locked pieces, GPU geometry leak; `4.85/10`), while Nano-95B shipped a clean runnable baseline (`6.30/10`, minor ghost-piece off-by-one). With a full Guideline spec, Nano-95B jumped to **`8.60/10`** (textbook SRS JLSTZ/I kicks, Proper + Mini T-Spin with `(±1,±2)` promotion, beveled `ExtrudeGeometry` blocks, flash + particle clear) vs. Glimmer's `7.30/10`.

#### Cold Prompt Processing Sweep (`0%` KV Cache, `1K → 128K`)

| Target Context | `muse-glimmer-1.5` (NVFP4) | `nemochonk-nano-95b` (MXFP4) |
|---|---:|---:|
| **`1K`** (~1.3–1.4K tok) | **`14,810 t/s`** (`0.1 s`) | `2,533 t/s` (`0.5 s`) |
| **`4K`** (~5.0–5.2K tok) | **`13,459 t/s`** (`0.4 s`) | `8,206 t/s` (`0.6 s`) |
| **`16K`** (~19.6–20.5K tok) | `11,512 t/s` (`1.7 s`) | **`13,301 t/s`** (`1.5 s`) |
| **`32K`** (~39.1–41.0K tok) | `10,124 t/s` (`3.9 s`) | **`15,951 t/s`** (`2.6 s`) |
| **`64K`** (~78.0–82.0K tok) | `8,230 t/s` (`9.5 s`) | **`15,782 t/s`** (`5.2 s`) |
| **`128K`** (~155.8–163.9K tok) | `5,955 t/s` (`26.2 s`) | **`14,624 t/s`** (`11.2 s`) |

#### Nano-95B Multi-Slot Concurrency (`c=1, 4, 8`) & Tuning on RTX 5090 + 64 GiB DDR5

To measure aggregate throughput and diagnose the off-card MoE bottleneck on a 32 GiB VRAM / 64 GiB DDR5 host, Nano-95B was swept across `c=1, 4, 8` unique Tetris prompts (`max_tokens=1536`, zero prefix collapse) and a full unthrottled 8× Tetris batch (`max_tokens=8192`, `65,536` total output tokens):

| Config / Workload | `c=1` | `c=4` *(agg / slot)* | `c=8` *(agg / slot)* | Experts in VRAM | VRAM `hit%` | GPU W (avg) | Host RSS / Free |
|---|---:|---:|---:|---:|---:|---:|---|
| **Baseline** (`kv=int8`, `ctx=262K`, `spec=4`, `vram-res=1024`, vision on) — `1536` tok | **`232.0 t/s`** | `334.9` / `89.8` | `382.7` / `49.0` (`1.65×`) | `~198 / 512` | `82.9%` | `257 W` | `38.0 / 18.0 GiB` |
| **Tuned-Max** (`kv=fp8`, `ctx=64K`, `spec=0`, `vram-res=256`, no vision) — `1536` tok | `206.5 t/s` | **`372.1`** / `93.0` | **`506.2`** / `63.3` (`2.45×`, **+32.3%**) | **`231 / 512`** | **`89.0%`** | `308 W` | `30.6 / 25.6 GiB` |
| **Full 8× Tetris (`8192` tok × 8) — Baseline** | — | — | `421.5 t/s` (`55.3/slot`, `155.5 s`) | `~198 / 512` | `81.9%` | `270 W` | `38.0 / 18.0 GiB` |
| **Full 8× Tetris (`8192` tok × 8) — Tuned-Max** ⭐ | — | — | **`543.5 t/s`** (**+29.0%**, `67.95/slot`, `120.6 s`) | **`231 / 512`** | **`89.5%`** | `328 W` | `30.6 / 25.6 GiB` |

- **Bottleneck & tuning lessons**: Under baseline `c=8`, the RTX 5090 is under-utilized (`257–270 W`, `26.8%` VRAM mem util, `pcie=0.0%`) because throughput is gated by **host DDR5 read bandwidth (`73.6 GB/s`)** servicing the ~17–18% off-card MoE misses. Reclaiming VRAM for additional resident experts (`spec=0` alone `+15.6%` at `c=8` since the 16-row decode window caps MTP to ~1 draft/slot while MTP occupies ~1.3 GiB VRAM; `no-vision + vram-res=256` `+13.8%` at `c=8` and fastest `c=1` at `244.9 t/s`; `ctx=64K + kv=fp8` `+10.5%`) lifts `hit%` from `81.9% → 89.5%` and pushes aggregate throughput to **`543.5 t/s`**. Pinning `pool-workers=8` retains `99.6%` of `pool=15` throughput while dropping host CPU utilization from `52.5% → 30.5%` (useful for staying comfortably below a 900 W UPS ceiling).
- **Halo vs. RTX 5090 positioning**: On models that fit or mostly fit in 32 GiB VRAM + 64 GiB DDR5 (**Nano-95B**, **Glimmer 30B**), the RTX 5090 delivers **~4.0× higher `c=1` decode** (`287` vs. `71 t/s`), **~4.6–6.5× higher long-context prefill** (`11–16K` vs. `2.4K t/s`), and **`543.5 t/s`** `c=8` batch throughput (at ~700 W peak wall draw). **Gorgon Halo + Strix Halo** (`184 + 128 GiB` unified memory) fills the complementary tier: running **Flash-422B** (`~224 GiB` weights) locally at `25–28 t/s` MTP-2 and `617 t/s` prefill at a fraction of discrete-GPU + HEDT wall power.
