# NemoChonk on Strix Halo (`gfx1151`) Patch Series

- **Upstream Base**: `ggml-org/llama.cpp` `master` @ `4a1463166` (tag `b13844`)
- **Integrated Phase 1–4**: `0f8db55e5` (tag `nemochonk-p4`)
- **Prefill-Boost v2**: `8fc4b357c` (tag `nemochonk-prefill-boost-v2`)
- **High-Concurrency**: `56ee60c5f` (tag `nemochonk-high-concurrency`)
- **v3-final (PR #1)**: `bdede3001` (tag `nemochonk-v3-final`)
- **Wave 2E Integrated (PR #2)**: `d8f7472e6` (tag `nemochonk-w2e-integrated`)
- **Wave 3 Integrated (PR #3)**: `4bbc6a2cf` (tag `nemochonk-w3-integrated`)
- **Wave 4 Integrated (PR #4)**: `w4-integrated` @ `576ca14da` (tag `nemochonk-w4-integrated`)
- **Flash-422B RPC & Kernel Unlocks (Latest, PR #5)**: `patches/0030-*` (on top of `w4-integrated`)
- **Target Architecture**: AMD RDNA 3.5 (`-DGGML_HIP=ON -DGPU_TARGETS=gfx1151`)

## Patch Manifest (30 Patches)

| # | Milestone | Tag | Commit | Diffstat | Patch File | Summary |
|---|---|---|---|---|---|---|
| 0001 | Phase 1 | — | `74ccebfb5` | 5 files, +70/-2 | `0001-hip-graph-use_counts-RDNA3.5-bf16-groups-mmq-few-Q8_.patch` | HIP graph node `use_counts` fix, RDNA 3.5 17..32-col F16/BF16 `mmf` groups, `mmq-few` Q8_0/MXFP4 ranges, disable RDNA WMMA FA `stream-k` by default (`GGML_HIP_FA_STREAM_K=1` opt-in) |
| 0002 | Phase 1 | — | `0c824aee8` | 1 file, +32/-4 | `0002-models-support-d2t-draft-vocabulary-trim-for-NemoCho.patch` | Support `d2t` draft-vocabulary trim for NemoChonk MTP (PR #35744) |
| 0003 | Phase 1 | — | `976603594` | 8 files, +151/-0 | `0003-llama-add-requant-trunk-q4k-startup-on-load-trunk-re.patch` | Startup on-load trunk re-quantizer (`--requant-trunk-q4k`): converts eligible 2D trunk weights to `Q4_K` while preserving `MXFP4` experts, embeddings, `output.weight`, `attn_output`, norms, routers, and indexer |
| 0004 | Phase 1 | `nemochonk-p1` | `c0b0cb50f` | 11 files, +187/-23 | `0004-server-llama-equalize-multi-slot-MTP-drafts-batch-sh.patch` | Multi-slot MTP draft-length equalization on recurrent/hybrid models, shared backend top-k batching, and `hybrid-rs-move` retry |
| 0005 | Phase 2 | `nemochonk-p2` | `d2db7c2fa` | 13 files, +637/-209 | `0005-hip-Phase-2-fused-3-step-128x64-GDP-decode-and-BF16-.patch` | Rectangular `128x64` GDP state (halving `n_embd_s()`), fused 3-step `128x64` GDP decode kernel (`VGPRs=101`, 0 spills, 12 waves/SIMD), and BF16 WMMA chunked WY prefill (`VGPRs=212`, 0 spills, 7 waves/SIMD, `H=24`, `n_tokens>=48`) |
| 0006 | Phase 3 | `nemochonk-p3` | `90735992e` | 12 files, +1927/-0 | `0006-hip-gfx1151-zero-spill-D-256-GQA16-WMMA-sparse-MQA-F.patch` | Zero-spill `D=256` GQA16 WMMA Sparse-MQA FlashAttention (`VGPRs=178`, 0 spills, 8 waves/SIMD, dense/sparse mask skip + indirect `kv_rows`), 4x128 FP8/F16 Lightning Indexer, and single-kernel 3-pass LDS radix `top-2048` |
| 0007 | Phase 4 | — | `b6b18ebbb` | 10 files, +1482/-4 | `0007-hip-Phase-4-NemoChonk-MXFP4-MoE-v_perm_b32-LUT-3-str.patch` | Register `v_perm_b32` MXFP4 LUT -> `sdot4`, 8-wave32/block latent-768 MXFP4 MoE + 7-op fused `w1 -> clamped_relu2(16*tanh(x/16)) -> LDS Q8_1 -> w2`, 3-stream `hc_read+RMSNorm` & `hc_write` fusion, and dual-stream Shortcut MoE overlap (`GGML_CUDA_SHORTCUT_MOE_OVERLAP=1`) |
| 0008 | Phase 4 fix | — | `2739d655b` | 1 file, +1/-1 | `0008-nemochonk-use-ggml_cont_4d-for-non-contiguous-value-.patch` | Use `ggml_cont_4d` for non-contiguous `value` view in `build_gdp` |
| 0009 | Phase 4 fix | `nemochonk-p4` | `0f8db55e5` | 1 file, +23/-1 | `0009-hip-prevent-ggml_cuda_try_fuse-from-crossing-concurr.patch` | Prevent `ggml_cuda_try_fuse` from crossing `concurrent_event->join_node` / stream boundary during Shortcut MoE overlap |
| 0010 | Prefill-Boost v1 | `nemochonk-prefill-boost` | `d5e7015d6` | 10 files, +1780/-17 | `0010-hip-gfx1151-prefill-boost-MXFP4-v_perm_b32-MMQ-Q4_K-.patch` | Inline `v_perm_b32` MXFP4 LUT in `mmq-load-tiles.cuh`, wide `BM=128xBN=64xBK=64` Q4_K WMMA prefill (`mmq-q4k-rdna3-5.cu`), `[blk_min, blk_max)` KV bounds in GQA16-D256, and opt-in `LLAMA_IU4_PREFILL=1` (default `0`) FWHT-256 `v_wmma_i32_16x16x16_iu4` Q8_0/Q4_K prefill GEMM |
| 0011 | Prefill-Boost v2 | — | `88ec8537d` | 13 files, +301/-13 | `0011-nemochonk-fuse-f-4096-MoE-HC_WRITE-prefill-clamped_r.patch` | Enable 100% `HC_WRITE` fusion (`nemochonk.cpp`), fuse prefill `clamped_relu2 + quantize_mmq_q8_1` (`softcap=0`, `relu_sqr=0`), bump `fattn-gqa16-d256` `max_R` to `4096` (`-ub 2048` 100% firing), and fuse `f=4096` MoE activation |
| 0012 | Prefill-Boost v2 | — | `4f706b6fd` | 2 files, +42/-2 | `0012-llama-bench-wire-requant-trunk-q4k-in-llama-bench-an.patch` | Wire `--requant-trunk-q4k` into `llama-bench` and allow Q4_K `output.weight` on non-`d2t` MTP sidecars (saving `1.22 GB/step` on MTP-3 with 0 target PPL impact) |
| 0013 | Prefill-Boost v2 | — | `bdf783ab4` | 1 file, +74/-62 | `0013-nemochonk-all-CU-2-kernel-fused-MoE-decode-up-act-Q8.patch` | Refactor fused MoE decode into all-CU 2-kernel path (`up+act+Q8_1 -> down`) |
| 0014 | Prefill-Boost v2 | `nemochonk-prefill-boost-v2` | `8fc4b357c` | 1 file, +4/-2 | `0014-nemochonk-route-f-4096-decode-MoE-through-coalesced-.patch` | Route `f > 512` (`f=4096`) decode MoE through coalesced `v_perm_b32` MMVQ + fused `clamped_relu2_f32` (+7.7 tok/s vs strided custom kernel) |
| 0015 | High-Concurrency | — | `18ef0edbe` | 5 files, +325/-4 | `0015-hip-gfx1151-extend-mmq-few-Q4_K-to-M-48-and-add-narr.patch` | Streaming sub-block `mul_mat_q_few_hip_multi<Q4_K, 2/3>` for `M = 17..48` (`VGPRs=95/111, 0 spills, 16/12 waves/SIMD`) + coalesced `float4` `mul_mat_f32_narrow_rdna35_kernel<16/32>` for `F32` narrow `M = 9..64` (`ffn_gate_inp [3072,512]`, `VGPRs=92/110, 0 spills, 16/12 waves/SIMD`) |
| 0016 | High-Concurrency | `nemochonk-high-concurrency` | `56ee60c5f` | 4 files, +341/-31 | `0016-server-llama-parallel-per-slot-sampling-verify-prune.patch` | Parallel per-slot AR sampling & speculative verify across up to 16 CPU threads, pruned post-verify MTP `process_verified()`, and `1024`-token NemoChonk KV pad buckets (`LLAMA_KV_PAD_BUCKET`, 4x fewer HIP graph invalidations) |
| 0017 | v3-final | `nemochonk-v3-kernels` | `14bea805b` | 6 files, +282/-12 | `0017-hip-gfx1151-grouped-small-M-MXFP4-MUL_MAT_ID-M-9.64-.patch` | Grouped small-M MXFP4 `MUL_MAT_ID` + fused `hc_read_rms_norm_f32_kernel<true, true>` `Q8_1` scratch output |
| 0018 | v3-final | — | `9c927e32e` | 9 files, +70/-8 | `0018-llama-bench-add-opt-in-requant-head-q6k-on-load-Q6_K.patch` | Opt-in `--requant-head-q6k` on-load `Q6_K` LM head re-quantizer (`+1.9 tok/s` AR decode -> `49.8 tok/s`) |
| 0019 | v3-final | `nemochonk-v3-final` | `bdede3001` | 2 files, +20/-4 | `0019-hip-gfx1151-keep_until_join-dual-stream-src-lifetime.patch` | Defensive `keep_until_join` dual-stream `src`/`view_src` lifetime hardening in `ggml_cuda_optimize_shortcut_moe_overlap` + gate grouped MXFP4 to `M <= 16` (restoring `M = 24..48` `-np 12` MTP-2 to `159.7 agg wall / 176.3 agg decode tok/s`) |
| 0020 | Wave 2 | `nemochonk-w2-integrated` | `8e30e271c` | 22 files, +4191/-170 | `0020-hip-spec-gfx1151-Wave-2-integrated-ReLU2-sparse-pair.patch` | ReLU2-sparse pair-plane W2 MoE, `M=1..16` grouped MoE, `Q4_K` `M=2..4` MMVQ fix, LoadOnce NT loads, exact Cauchy-Schwarz `Q4_G64` head screen (`M<=4`), BF16 routers, load-time GDP QKV+BA concat, `rs_replay !keep` skip, GQA16 sparse-gather, Coupled Philox4x32 Gumbel-Max sampling |
| 0021 | Wave 2D | `nemochonk-w2d-integrated` | `ce1a7e8c0` | 10 files, +1703/-394 | `0021-hip-gfx1151-Wave-2D-integrated-in-place-W1-repack-40.patch` | In-place W1 repack + 40+ TFLOPS F16 WMMA Reg-W MXFP4 MoE prefill (`414 ms/pass`), F16 Reg-W dense `Q4_K` prefill (`M>=3072`), `float4` HC residual, vectorized `ssm_conv_state_f4`, aligned `gdp3_prefill_hip_kernel`, single-pass `ggml_l2_norm` |
| 0022 | Wave 2E | — | `91cfb5c0b` | 1 file, +355/-457 | `0022-hip-gfx1151-Wave-2E-TileProduct-coalesced-LDS-transp.patch` | Coalesced LDS-transpose `pack_x_f32_to_f16_panel_kernel` (`23 VGPRs, 0 spills`), dequant-once-to-F16 (`Q4_K` & `Q8_0`, 0 persistent extra RAM), bank-aware local-`panel_sync()` `f16_tile_product_256x128_kernel` (`232 VGPRs, 0 spills`, `616.4 ms/pass`, **2.19x** faster than Wave 2D) |
| 0023 | Wave 2E | `nemochonk-w2e-integrated` | `d8f7472e6` | 7 files, +622/-22 | `0023-hip-gfx1151-Wave-2E-glue-fusions-fused-HC_WRITE-1x-2.patch` | Fused `HC_WRITE + 1x/2x HC_READ_RMS_NORM` (`M >= 17`, `-39%` HC GPU time), fused `SSM_CONV_HIST_QKV_L2NORM`, and `-b 4096 -ub 4096` `fattn-gqa16-d256.cu` fix |
| 0024 | Wave 3 | — | `c7bc3ee29` | 3 files, +515/-23 | `0024-ggml-hip-Wave-3-persistent-F16-w_panel-cache-sibling.patch` | Persistent F16 `w_panel` cache (`--cache-prefill-panels`, `0.0 ms/pass` steady-state dequant) + sibling `x_panel` deduplication & prepack hook |
| 0025 | Wave 3 | — | `c02316368` | 6 files, +430/-26 | `0025-hip-w3-hc-panel-wire-cache-prefill-panels-CLI-fused-.patch` | Wire `--cache-prefill-panels` CLI (`llama-server`, `llama-bench`, `llama-cli`, `llama-perplexity`) + fused `hc_write_read_rms_norm -> F16 x_panel` |
| 0026 | Wave 3 | — | `8f8e8fd73` | 3 files, +583/-128 | `0026-ggml-hip-Wave-3-SSM_CONV_QKV_L2NORM-32-32-fusion-dua.patch` | Fix `SSM_CONV_QKV_L2NORM` matcher to hit 32/32 layers (`63 VGPRs, 0 spills`, `l2_norm=0 ms`, `cpy_scalar=0 ms`) + dual-issue RDNA 3.5 `gated_delta_net_gdp3_prefill_v2_hip_kernel` (`196 VGPRs, 0 spills`, **2.22x** faster) |
| 0027 | Wave 3 | `nemochonk-w3-integrated` | `4bbc6a2cf` | 1 file, +29/-8 | `0027-ggml-hip-wire-hc_residual-fused-x_panel-registration.patch` | Wire `hc_residual` fused `x_panel` registration into `nemochonk_dense_prefill` + fix host-pass `RDNA3_5` guard (`101/101` HC calls emitting fused F16 `x_panel`, `-68.4%` `pack_x` time) |
| 0028 | Wave 4 | — | `c467c89f0` | 1 file, +547/-190 | `0028-ggml-hip-Wave-4-Track-2-NA-7-KC-64-DoubleBuf-W2-para.patch` | `W2 NA=7 KC=64 DoubleBuf` (`213 VGPRs, 0 spills, 7 w/SIMD`, `-19.5 ms/pass`), 3-class `W1` SGPR `UniformBase` `load_a` + 3-inst hw `tanh`, dead `s_wave_nz` removal, parallel 256-thread longest-expert-first grouping |
| 0029 | Wave 4 | `nemochonk-w4-integrated` | `576ca14da` | 2 files, +134/-30 | `0029-ggml-hip-vec4-moe_weighted_reduction-opt-in-unsigned.patch` | Vectorized `float4` `moe_weighted_reduction` + opt-in unsigned `E4M4` 1-byte `h_bucket` (`GGML_ENABLE_MOE_E4M4=1`, `-168 MB` scratch VRAM; default stays 100% lossless F16) |
| 0030 | Flash-422B | `nemochonk-w4-422b-opt` | `9024c51` | 13 files, +999/-528 | `0030-hip-gfx1151-Flash-422B-HC-5632-GQA32-Indexer-8H-HeadSc.patch` | Generalize Wave 1–4 `gfx1151` kernels for Flash-422B (`d_model=5632` HC residual + BF16 `HC_WRITE`/`HC_WRITE_READ`, `GQA=32:1` FlashAttn, 8-head Lightning Indexer + upstream `neq1==8` CPU-fallback fix, `HEAD_K=5632` Head Screen + `forget_head_screen_range`, runtime `(K,N)` MXFP4 W1/W2 in-place repack + ReLU²-sparse W2 decode, un-shadowed `grouped_mxfp4` for `M=2..16`, persistent-RPC `forget_w1/w2_range`, & `layout_epoch` HIP-graph invalidation; 0 VGPR spills) |
| 0031 | Flash-422B / MoE-TP=2 | `nemochonk-w4-moe-tp2-async` | `patch-0031` | 11 files, +1,060/-185 | `0031-rpc-nemochonk-Shortcut-Overlapped-Asymmetric-MoE-TP2.patch` | Shortcut-Overlapped Asymmetric MoE-TP=2 (`LLAMA_MOE_RPC_SPLIT`) + Split LM Head (`LLAMA_HEAD_RPC_SPLIT`), pipelined async `ROCm0 <-> RPC0` pinned-staging copies + output prefetch, single-packet TCP burst coalescing, busy-spin dispatcher, `SO_BUSY_POLL`, server-side `backends_dirty` sync skip, & `GQA=32` `L>4096` dense-FA guard (`616.7 t/s pp2048`, `581.3 t/s pp4096`, `16.72 t/s AR`, `24.4–28.0 t/s MTP-2` up to `38.4K` context) |
| 0032 | Server / MTP | `nemochonk-w4-moe-tp2-async` | `patch-0032` | 1 file, +19/-0 | `0032-server-clamp-n_past-to-ctx_dft-pos_max-for-mtp-prefix-reuse.patch` | Clamp `n_past` to `ctx_dft` `pos_max + 1` before `slot.prompt.get_reuse()` so speculative/MTP turns ending on EOS never leave a KV position gap (`Y > X + 1`) causing `failed to process speculative batch` on `f_keep == 1.0` prefix reuse |

## Applying the Series

Verified with sequential `git am` on a clean `4a1463166` checkout (`PATCH_SERIES_30_GIT_AM_CHECK=OK`, `0030` `GIT_AM_TREE_IDENTICAL_OK` on top of `576ca14da`).

```bash
git clone https://github.com/ggml-org/llama.cpp.git llama.cpp
cd llama.cpp
git checkout 4a1463166
git am /path/to/nemochonk-on-strix-halo-go-fast/patches/*.patch
```

To apply up to a specific milestone:
- **Phase 1 (`nemochonk-p1`, `c0b0cb50f`)**: `git am patches/000[1-4]-*.patch`
- **Phase 2 (`nemochonk-p2`, `d2db7c2fa`)**: `git am patches/000[1-5]-*.patch`
- **Phase 3 (`nemochonk-p3`, `90735992e`)**: `git am patches/000[1-6]-*.patch`
- **Integrated Phase 1–4 (`nemochonk-p4`, `0f8db55e5`)**: `git am patches/000[1-9]-*.patch`
- **Prefill-Boost v2 (`nemochonk-prefill-boost-v2`, `8fc4b357c`)**: `git am patches/000[1-9]-*.patch patches/001[0-4]-*.patch`
- **High-Concurrency (`nemochonk-high-concurrency`, `56ee60c5f`)**: `git am patches/000[1-9]-*.patch patches/001[0-6]-*.patch`
- **`v3-final` (PR #1, `bdede3001`)**: `git am patches/000[1-9]-*.patch patches/001[0-9]-*.patch`
- **Wave 2E Integrated (PR #2, `d8f7472e6`)**: `git am patches/000[1-9]-*.patch patches/001[0-9]-*.patch patches/002[0-3]-*.patch`
- **Wave 3 Integrated (PR #3, `4bbc6a2cf`)**: `git am patches/000[1-9]-*.patch patches/001[0-9]-*.patch patches/002[0-7]-*.patch`
- **Wave 4 Integrated Stack (PR #4, `576ca14da`)**: `git am patches/000[1-9]-*.patch patches/001[0-9]-*.patch patches/002[0-9]-*.patch`
- **Full Stack + Flash-422B Unlocks (PR #5, `nemochonk-w4-422b-opt`)**: `git am patches/*.patch`
