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
  - **Total**: `~281.4 GiB` free across both `gfx1151` APUs — comfortably fits `226.11 GiB` `MXFP4` + `MTP-3` + KV/GDP/scratch using `-ts 34,66` (or `-ts 26,74` if Gorgon Halo's `ttm.pages_limit` is raised to `186 GiB`).

---

## 2. Wave 4 Kernel Compatibility Audit for Flash-422B Dimensions

Flash-422B scales the Nano-95B architecture as follows:
- `d_model`: `3,072` -> **`5,632`** (`44 x 128` / `22 x 256`)
- `d_latent`: `768` -> **`1,536`** (`12 x 128` / `6 x 256`)
- `d_ff` (expert intermediate): `4,096` -> **`7,168`** (`28 x 256`)
- `n_routed_experts`: `512` (top-10) + `1` shared expert (unchanged)
- `DSA` sparse attention: `16` -> **`32` query heads x 256** (`32:1` GQA), `4` -> **`8` indexer heads**, `2,048` selected keys
- `GDP-3` recurrent mixers: `24` -> **`40` heads** (`S_k=128, S_v=64`, 3 Householder steps unchanged)
- Depth: `44` -> **`56` trunk blocks** + standalone `mtp-NemoChonk-Flash-422B-A24B-Preview-MXFP4.gguf` (`9.44 GB`)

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

## 5. Bottleneck Diagnosis & Next Optimization Steps

Look at the MTP-3 scaling gap: **`2.21×` mean tokens/step** only yielded **`1.15×` wall decode speedup** (`10.04 -> 11.54 tok/s`). Four concrete, high-leverage levers explain why and form our immediate optimization roadmap on this branch:

1. **Trim MTP-3 Draft Vocabulary (`d2t`) + Test `--spec-draft-n-max 2`**:
   - The standalone `mtp-NemoChonk-Flash-422B-A24B-Preview-MXFP4.gguf` carries the full `262,144 × 5,632` `Q8_0` `lm_head` (`~1.57 GB` read per draft step × 3 = `~4.7 GB` + 3× MoE passes). Trimming it with `scripts/trim_mtp_d2t.py` to 32k–48k corpus tokens cuts MTP head bandwidth by **5–8×**!
2. **Test `--requant-trunk-q4k` on Flash-422B**:
   - Currently all 52 trunk layers run at `Q8_0` (2× the memory traffic of `Q4_K` per decode/verify step). Enabling `--requant-trunk-q4k` also saves substantial GTT on both nodes.
3. **Unlock the 4 Guarded Wave 1–4 Kernels for Flash-422B Dimensions**:
   - `HC_READ_MAX_REG`: `16 -> 24` (`6,144 >= 5,632`) to re-enable fused `HC_WRITE + 1x/2x HC_READ_RMS_NORM` + direct F16 `x_panel` emission.
   - `fattn-gqa16-d256`: add `GQA=32` support (`32:1` GQA on 422B).
   - `nemochonk_indexer`: generalize `q->ne[1] == 4` to support `8` indexer heads.
   - `nemochonk_head_screen`: parameterize `HEAD_K` (`5,632`) for fast AR/MTP `262K` head screening.
4. **Raw 2.5GbE TCP (firewall-scoped) / Future Thunderbolt 4 Cutover**:
   - Benchmark SSH tunnel overhead vs direct LAN TCP (with firewall restricted to peer IP) and raise `-ub 512 -> 2048` once on Thunderbolt 4.
