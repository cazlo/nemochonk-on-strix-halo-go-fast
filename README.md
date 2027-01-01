# nemochonk-on-strix-halo-go-fast

Custom HIP/ROCm kernel and runtime patch stack for running **Mistral NemoChonk-Nano-95B-A7B-Preview** fast on AMD Strix Halo / Gorgon Halo (**RDNA 3.5 / `gfx1151`**, 40 CUs, wave32, unified GTT memory).

Built on top of upstream `ggml-org/llama.cpp` `master` @ `4a1463166` (`b13844`) through **`nemochonk-w4-integrated` (`576ca14da`)**.

- **Patch Series (30 patches, `git am` verified)**: [`patches/SERIES.md`](patches/SERIES.md)
- **Agent Guide & Conventions**: [`AGENTS.md`](AGENTS.md)
- **Research & Engineering Docs**: [`docs/research/nemochonk-95b-gfx1151-handoff-spec.md`](docs/research/nemochonk-95b-gfx1151-handoff-spec.md) | [`docs/research/findings-and-roofline.md`](docs/research/findings-and-roofline.md) | [`docs/research/flash-422b-rpc-bringup.md`](docs/research/flash-422b-rpc-bringup.md)
- **Full Verification Receipts**: [`results/SUMMARY.md`](results/SUMMARY.md)

---

## Clean Apples-to-Apples Benchmarks (Gorgon Halo, 100% Idle, `gfx1151`)

Measured on idle **Gorgon Halo** (AMD Ryzen AI Max+ PRO 495 / Radeon 8065S `gfx1151`, 3000 MHz peak sclk, LPDDR5X-8533 ~273 GB/s peak, ROCm 10.2.0) with provenance-verified `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF` (`UD-Q4_K_XL` + `mtp-Q8_0`):

### 1. `llama-bench` Prefill & AR Decode (Lossless `Q8_0` Head & Default Lossless F16 `h_bucket`, `-fa 1 -ngl 99 -lm none -r 3`)

| Benchmark (`UD-Q4_K_XL`) | Phase 0 (`4a1463166`, `-ub 512`) | PR #1 `v3-final` (`9c927e32e`) | PR #2 Wave 2E (`d8f7472e6`) | PR #3 Wave 3 (`4bbc6a2cf`, `cpp=1`) | Wave 4 (`cpp=0`, 0 extra VRAM) | **Wave 4 (`cpp=1`, `-ub 2048`)** | **Wave 4 (`cpp=1`, `-ub 4096`)** | Gain vs Phase 0 (`-ub 4096, cpp=1`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`pp4096` (`rq4k=1`)** | 849.41 | 1,317.56 | 2,071.40 | 2,343.44 | 2,321.48 ± 4.98 | **2,257.43 ± 1.34** | **2,375.74 ± 3.18** | **+179.7% (2.80×)** |
| **`pp16384` (`rq4k=1`)** | 806.34 | 1,229.21 | 2,038.10 | 2,309.64 | 2,285.44 ± 1.29 | **2,189.59 ± 1.30** | **2,339.61 ± 1.34** | **+190.2% (2.90×)** |
| **`pp32768` (`rq4k=1`)** | 743.97 | 1,142.83 | 1,977.78 | 2,233.45 | 2,210.05 ± 1.39 | **2,110.14 ± 5.17** | **2,258.61 ± 0.13** | **+203.6% (3.04×!)** |
| **`pp4096` (`rq4k=0`, FULL `Q8_0` trunk)** | 849.41 | 1,277.63 | 2,057.24 | 2,342.88 | — | — | **2,373.11 ± 4.82** | **+179.4% (2.79×)** |
| `pp4096` (`GGML_ENABLE_MOE_E4M4=1`, opt-in) | 849.41 | — | — | — | — | — | 2,342.80 ± 9.29 | +175.8% (`-168 MB` scratch) |
| **`tg256` AR (`rq4k=1`, lossless `Q8_0` head)** | 31.76 | 47.90 | 49.68 | 49.96 | — | **49.87 ± 0.06** | — | **+57.0%** |

### 2. `rocprofv3 --kernel-trace` Breakdown (`pp4096`, `-b 4096 -ub 4096`, `--cache-prefill-panels 1`, Steady-State Per-Pass)

Steady-state per-pass GPU time cut to **`1,720.3 ms/pass`** (down from `1,739.5 ms/pass` in Wave 3 and `2,027.0 ms/pass` in Wave 2E):
- **`f16_tile_product_256x128_kernel`**: `621.97 ms/pass` (36.2%, 296 calls/pass)
- **`mxfp4_regw_moe_kernel` total (`W1` + `W2`)**: **`488.75 ms/pass`** (`-19.1 ms/pass` vs Wave 3):
  - `W1` (`3-class NA=1/2/3 KC=128 DoubleBuf`): `257.67 ms/pass`
  - **`W2` (`NA=7 KC=64 DoubleBuf`, full + part)**: **`231.08 ms/pass`** (**`-19.5 ms/pass`** vs Wave 3 `250.6 ms/pass`!)
- **`hc_write_read_rms_norm<false,true>` + `hc_read_rms_norm<true,false,true>`**: `202.37 ms/pass` (**101/101** HC calls emitting fused F16 `x_panel` directly)
- **`ssm_conv_state_f4_qkv_l2norm`**: `89.93 ms/pass` (`l2_norm=0.0 ms`, `cpy_scalar=0.0 ms`)
- **`gqa16_d256_fa_hip_kernel<8>`**: `76.50 ms/pass`
- **`gated_delta_net_gdp3_prefill_v2_hip_kernel`**: `58.62 ms/pass` (**2.22× faster** than Wave 2E)
- **`pack_x_f32_to_f16_panel_kernel`**: `33.09 ms/pass` (`dequant_q4_K`/`q8_0 = 0.0 ms/pass`)

### 3. `-np 1` Agentic Session Replay (Gorgon Halo, Wave 4 `576ca14da`, Lossless `Q8_0` Head)

Config: `d2t-48k-corpus-n2`, `--requant-trunk-q4k --kv-unified --cache-prefill-panels --spec-draft-sampling probabilistic --spec-draft-n-max 2`, **0** 1-slot GDP splits:

| Category | Eval tok/s | Agg Wall tok/s | Prefill tok/s | p95 TTFT | Draft Accept / Mean Len |
|---|---:|---:|---:|---:|---:|
| **`code`** | **66.22** | **60.22** | 230.4 | 931 ms | 46.2% / 1.92 |
| **`prose_thinking`** | **61.69** | **59.07** | 333.4 | 328 ms | 41.1% / 1.82 |
| **`agentic_multiturn`** | **73.87** | **63.22** *(all-time agg wall record!)* | 487.5 | 539 ms | 56.8% / 2.21 |

### 4. `-np 4, 8, 12, 16` Multi-Slot Continuous-Queue Scaling (Gorgon Halo, Wave 4 `576ca14da`, `35s`, `0` GDP Splits)

| `-np` | Recommended Config | Workload | Per-Slot Eval tok/s | Agg Decode tok/s | Agg Wall tok/s | p95 TTFT | Draft Accept / Mean Len |
|---:|---|---|---:|---:|---:|---:|---:|
| **4** | **`d2t-48k-corpus-n2`** (`probabilistic`) | `code` | **35.25** | **141.01** | **131.04** | **543.1 ms** | 53.8% / 2.07 |
| **4** | **`d2t-48k-corpus-n2`** (`probabilistic`) | `agentic_multiturn` | **36.54** | **146.16** | **129.89** | **926.1 ms** | 58.3% / 2.17 |
| **8** | **`AR`** | `code` | **24.35** | **194.76** | **178.81** | **666.8 ms** | — |
| **12** | **`AR`** | `code` | **19.90** | **238.75** | **218.22** | **903.9 ms** | — |
| **16** | **`AR`** | `code` | **16.94** | **271.10** | **247.07** | **1,052.7 ms** | — |

> **Concurrency Crossover Guidance**: Use **`d2t-48k-corpus-n2` (`--spec-draft-sampling probabilistic --spec-draft-n-max 2`) for `-np 1..4`** (`61.7–73.9 eval` at `-np 1`, `141.0–146.2 agg decode / 129.9–131.0 agg wall` at `-np 4`), and **pure `AR` for `-np >= 8`** (`194.8` at `-np 8`, `238.8` at `-np 12`, `271.1 agg decode / 247.1 agg wall` at `-np 16`).

### 5. Strix Halo Snapshot, XDNA 2 NPU A/B, & Controlled Negative Results

- **Strix Halo (`gfx1151`, shared/noisy)**: `56ee60c5f` verified **771/771** `MUL_MAT` ops PASS, `5.1111` PPL (`HLB=0 vs 1` `diff = 0.0`), `-np 12 AR` **178.24 agg wall / 192.8 agg decode tok/s** and `full262k-n2` **158.82 agg wall / 172.7 agg decode tok/s** (`0` GDP splits).
- **XDNA 2 NPU Co-Prefill (Gorgon Halo, `/dev/accel/accel0`, XRT 2.25.0)**: **0 faults, 0 crashes** across all 9 runs; restricting offload to the 28 Shortcut-MoE `ffn_down_shexp` layers hides 100% of `121.2 ms/ubatch` NPU latency (`+0.30%..+0.52%` at `pp16384` even with a `10.6×` zero-padded xclbin).
- **Controlled Negative Results & Ruled-Out Approaches (15 documented experiments)**: All 7 Wave 4 MoE prefill negative experiments (direct fused `W1->LDS->W2` `827–1,116 ms`, sparse `ReLU²` `W2` `v_dot2_f32_f16` `1.46×–1.87×` slower even on real `wiki.test.raw`, `OUT_WEIGHTED_ATOMIC_F32` `+28 ms/pass`, single-class `TM=80` `679 ms`, `W1` LDS `PairTable` LUT `200.9 vs 195.5 ms`, `W1 NA=7`/`BN=512`/`NA=4 SingleBuf` `304–351 ms`, and default `E4M4` on `W2 NA=7` `-32.9 t/s`) plus 8 Wave 1–3 ruled-out/gated approaches (`LLAMA_IU4_PREFILL=1`, `hipBLAS` dense prefill, `nemochonk_head_screen` at `M>=5`, grouped MXFP4 at `M>=17`, `LLAMA_SPEC_CONF_EXIT`, naive ID-order `d2t-32k`, `greedy` MTP drafting, and zero-padded NPU xclbins) are tabulated with exact measurements and root causes in [`docs/research/findings-and-roofline.md#6-controlled-negative-results--ruled-out-approaches-gfx1151`](docs/research/findings-and-roofline.md#6-controlled-negative-results--ruled-out-approaches-gfx1151).

---

## Verification Gates (Tier 1 & Tier 4)

- **Tier 1 PPL Async/Sync Gate (`wikitext-2`, 4 chunks, `c=512`, `--requant-trunk-q4k --kv-unified --cache-prefill-panels`)**:
  - Default 100% lossless F16 `h_bucket`: `HLB=0` **`5.0999 ± 0.38914`** vs `HLB=1` **`5.0999 ± 0.38914`** (**`diff = 0.0000` bit-exact**, `-0.0043` better than Wave 3 `5.1042`).
  - Opt-in `GGML_ENABLE_MOE_E4M4=1`: `HLB=0/1` **`5.1035 ± 0.38807`** (**`diff = 0.0000` bit-exact**, saves `-168 MB` scratch VRAM).
- **Op-Level Unit Tests (`test-backend-ops`, `gfx1151`, 0 VGPR/SGPR spills across all custom kernels)**: `MUL_MAT` (`q4_K` & `q8_0`), `MUL_MAT_ID`, `GATED_DELTA_NET`, `SSM_CONV`, `L2_NORM`, `LIGHTNING_INDEXER`, `TOP_K`, `HC_READ_RMS_NORM`, `HC_WRITE`, `NEMOCHONK_MOE_FUSED`, and `FLASH_ATTN_EXT` (`hsk=256`) — **100% PASS**.
- **Tier 4 Tool-Call Streaming (`[TOOL_CALLS]name[ARGS]{...}`)**: **PASS** (`get_weather({"city": "Tokyo"})`, `finish_reason: "tool_calls"`, `0` leaked markers).

---

## Supply-Chain Provenance Policy

**ONLY** load weights from trusted first-party / verified repositories:
- `mistralai/NemoChonk-Nano-95B-A7B-Preview`
- `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF`
- `ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF`

Verify SHA-256 against official git-LFS pointers, exact architecture dims (`dim=3072`, `n_routed_experts=512`, `latent=768`, `vocab_size=262144`), and plain-text `tokenizer.chat_template` before loading:

```bash
python3 scripts/verify_weights.py \
  --repo unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF \
  --lfs-pointer /path/to/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf.lfs \
  --dump-template results/provenance/chat_template.txt \
  --json-out results/provenance/ud_q4_k_xl_shard1.json \
  /path/to/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf
```

---

## Build & Runtime Instructions (`gfx1151`)

Always compile with `-DGGML_HIP=ON -DGPU_TARGETS=gfx1151` (**never** `gfx11-generic`):

```bash
git clone https://github.com/ggml-org/llama.cpp.git llama.cpp
cd llama.cpp
git checkout 4a1463166
git am /path/to/nemochonk-on-strix-halo-go-fast/patches/*.patch

cmake -S . -B build -G Ninja \
  -DGGML_HIP=ON \
  -DGPU_TARGETS=gfx1151 \
  -DGGML_HIP_EXPORT_METRICS=ON \
  -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_TESTS=ON \
  -DLLAMA_BUILD_TOOLS=ON \
  -DLLAMA_BUILD_SERVER=ON

cmake --build build --config Release -j 12 \
  --target llama-server llama-cli llama-perplexity llama-bench test-backend-ops
```

### Recommended Runtime Commands

Add `--cache-prefill-panels` on systems with GTT headroom (e.g., 128–192 GB APUs) to cache dequantized F16 prefill weight panels (`0.0 ms/pass` steady-state dequant, `+54 t/s` on `pp4096`); omit it for zero extra VRAM (`2,321 t/s pp4096`):

```bash
# Single/4-slot sweet spot (61.7–73.9 eval / 63.2 agg @ -np 1, 141.0–146.2 agg decode @ -np 4, 2,376 t/s pp4096):
./build/bin/llama-server \
  -m /path/to/UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
  -md /path/to/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf \
  --no-mmap --no-mmproj -ngl 99 -fa on -b 4096 -ub 4096 \
  --min-p 0.005 --temp 1.0 --top-p 1.0 --top-k 0 --reasoning-effort high \
  --requant-trunk-q4k --kv-unified --cache-prefill-panels -np 4 \
  --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-sampling probabilistic --spec-draft-p-min 0.0

# High-concurrency AR (-np 8: 194.8 decode; -np 12: 238.8 decode; -np 16: 271.1 decode / 247.1 wall):
./build/bin/llama-server \
  -m /path/to/UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
  --no-mmap --no-mmproj -ngl 99 -fa on -b 4096 -ub 4096 \
  --min-p 0.005 --temp 1.0 --top-p 1.0 --top-k 0 --reasoning-effort high \
  --requant-trunk-q4k --kv-unified --cache-prefill-panels -np 16
```
