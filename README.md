# nemochonk-on-strix-halo-go-fast

Custom HIP/ROCm kernel and runtime patch stack for running **Mistral NemoChonk-Nano-95B-A7B-Preview** fast on AMD Strix Halo / Gorgon Halo (**RDNA 3.5 / `gfx1151`**, 40 CUs, wave32, unified GTT memory).

Built on top of upstream `ggml-org/llama.cpp` `master` @ `4a1463166` (`b13844`) through **`nemochonk-w3-integrated` (`4bbc6a2cf`)**.

- **Patch Series (27 patches, `git am` verified)**: [`patches/SERIES.md`](patches/SERIES.md)
- **Agent Guide & Conventions**: [`AGENTS.md`](AGENTS.md)
- **Research & Engineering Docs**: [`docs/research/nemochonk-95b-gfx1151-handoff-spec.md`](docs/research/nemochonk-95b-gfx1151-handoff-spec.md) | [`docs/research/findings-and-roofline.md`](docs/research/findings-and-roofline.md)
- **Full Verification Receipts**: [`results/SUMMARY.md`](results/SUMMARY.md)

---

## Clean Apples-to-Apples Benchmarks (Gorgon Halo, 100% Idle, `gfx1151`)

Measured on idle **Gorgon Halo** (AMD Ryzen AI Max+ PRO 495 / Radeon 8065S `gfx1151`, 3000 MHz peak sclk, LPDDR5X-8533 ~273 GB/s peak, ROCm 10.2.0) with provenance-verified `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF` (`UD-Q4_K_XL` + `mtp-Q8_0`):

### 1. `llama-bench` Prefill & AR Decode (Lossless `Q8_0` Head, `-fa 1 -ngl 99 -lm none -r 3`)

| Benchmark (`UD-Q4_K_XL`) | Phase 0 (`4a1463166`, `-ub 512`) | PR #1 `v3-final` (`9c927e32e`) | PR #2 Wave 2E (`d8f7472e6`, `-ub 4096`) | Wave 3 (`cpp=0`, 0 extra VRAM) | **Wave 3 (`cpp=1`, `-ub 2048`)** | **Wave 3 (`cpp=1`, `-ub 4096`)** | Gain vs Phase 0 (`-ub 4096, cpp=1`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`pp4096` (`rq4k=1`)** | 849.41 | 1,317.56 | 2,071.40 | 2,291.03 ± 7.02 | **2,226.38 ± 1.18** | **2,343.44 ± 4.19** | **+175.9% (2.76×)** |
| **`pp16384` (`rq4k=1`)** | 806.34 | 1,229.21 | 2,038.10 | 2,255.55 ± 0.62 | **2,164.67 ± 1.06** | **2,309.64 ± 1.11** | **+186.4% (2.86×)** |
| **`pp32768` (`rq4k=1`)** | 743.97 | 1,142.83 | 1,977.78 | 2,181.69 ± 0.81 | **2,037.30 ± 16.14** | **2,233.45 ± 0.70** | **+200.2% (3.00×!)** |
| **`pp4096` (`rq4k=0`, FULL `Q8_0` trunk)** | 849.41 | 1,277.63 | 2,057.24 | — | — | **2,342.88 ± 3.09** | **+175.8% (2.76×)** |
| **`tg256` AR (`rq4k=1`, lossless `Q8_0` head)** | 31.76 | 47.90 | 49.68 | — | **49.96 ± 0.05** | — | **+57.3%** |

### 2. `rocprofv3 --kernel-trace` Breakdown (`pp4096`, `-b 4096 -ub 4096`, `--cache-prefill-panels 1`, Steady-State Per-Pass)

Steady-state per-pass GPU time slashed from `2,027.0 ms/pass` (Wave 2E) → **`1,739.5 ms/pass`** (Wave 3):
- **`f16_tile_product_256x128_kernel`**: `618.97 ms/pass` (35.6%, 296 calls/pass)
- **`mxfp4_regw_moe_kernel` (`W1` + `W2`)**: `507.89 ms/pass` (29.2%)
- **`hc_write_read_rms_norm<false,true>` + `hc_read_rms_norm<true,false,true>`**: `202.31 ms/pass` (**101/101** HC calls emitting fused F16 `x_panel` directly!)
- **`ssm_conv_state_f4_qkv_l2norm`**: **`89.83 ms/pass`** (`l2_norm_f32 = 0.0 ms`, `cpy_scalar = 0.0 ms` — down from `179.6 ms/pass`!)
- **`gqa16_d256_fa_hip_kernel<8>`**: `76.64 ms/pass`
- **`gated_delta_net_gdp3_prefill_v2_hip_kernel`**: **`58.59 ms/pass`** (**2.22× faster** than Wave 2E `130.0 ms/pass`!)
- **`pack_x_f32_to_f16_panel_kernel`**: **`32.99 ms/pass`** (**-68.4%** vs Wave 2E `104.55 ms/pass`!)
- **`dequant_q4_K` / `dequant_q8_0`**: **`0.0 ms/pass`** steady-state (1-time `--cache-prefill-panels` fill)

### 3. `-np 1` Agentic Session Replay (Gorgon Halo, Wave 3 `4bbc6a2cf`, Lossless `Q8_0` Head)

Config: `d2t-48k-corpus-n2`, `--requant-trunk-q4k --kv-unified --cache-prefill-panels --spec-draft-sampling probabilistic --spec-draft-n-max 2`, **0** 1-slot GDP splits:

| Category | Eval tok/s | Agg Wall tok/s | Prefill tok/s | p95 TTFT | Draft Accept / Mean Len |
|---|---:|---:|---:|---:|---:|
| **`code`** | **66.63** | **60.43** | 224.2 | 943 ms | 46.9% / 1.94 |
| **`prose_thinking`** | **64.34** | **61.46** | 326.9 | 335 ms | 44.5% / 1.89 |
| **`agentic_multiturn`** | **75.30** (**2.37×** Phase 0) | **61.88** | 478.8 | 546 ms | 55.8% / 2.29 |

### 4. `-np 4, 8, 12, 16` Multi-Slot Continuous-Queue Scaling (Gorgon Halo, Wave 3 `4bbc6a2cf`, `35s`, `0` GDP Splits)

| `-np` | Recommended Config | Workload | Per-Slot Eval tok/s | Agg Decode tok/s | Agg Wall tok/s | p95 TTFT | Draft Accept / Mean Len |
|---:|---|---|---:|---:|---:|---:|---:|
| **4** | **`d2t-48k-corpus-n2`** (`probabilistic`) | `code` | **35.37** | **141.48** | **130.93** | 658.1 ms | 53.2% / 2.06 |
| **4** | **`d2t-48k-corpus-n2`** (`probabilistic`) | `agentic_multiturn` | **35.60** | **142.38** | **128.97** | 957.2 ms | 57.6% / 2.15 |
| **8** | **`AR`** | `code` | **24.40** | **195.16** | **178.70** | 683.0 ms | — |
| **12** | **`AR`** | `code` | **19.91** | **238.93** | **217.55** | 935.6 ms | — |
| **16** | **`AR`** | `code` | **16.96** | **271.44** | **246.80** | 1,086.3 ms | — |

> **Concurrency Crossover Guidance**: Use **`d2t-48k-corpus-n2` (`--spec-draft-sampling probabilistic --spec-draft-n-max 2`) for `-np 1..4`** (`64.3–75.3 eval` at `-np 1`, `141.5–142.4 agg decode / 129.0–130.9 agg wall` at `-np 4`), and **pure `AR` for `-np >= 8`** (`195.2` at `-np 8`, `238.9` at `-np 12`, `271.4 agg decode / 246.8 agg wall` at `-np 16`).

### 5. Strix Halo Snapshot & XDNA 2 NPU Co-Prefill A/B

- **Strix Halo (`gfx1151`, shared/noisy)**: `56ee60c5f` verified **771/771** `MUL_MAT` ops PASS, `5.1111` PPL (`HLB=0 vs 1` `diff = 0.0`), `-np 12 AR` **178.24 agg wall / 192.8 agg decode tok/s** and `full262k-n2` **158.82 agg wall / 172.7 agg decode tok/s** (`0` GDP splits).
- **XDNA 2 NPU Co-Prefill (Gorgon Halo, `/dev/accel/accel0`, XRT 2.25.0)**: **0 faults, 0 crashes** across all 9 runs; restricting offload to the 28 Shortcut-MoE `ffn_down_shexp` layers hides 100% of `121.2 ms/ubatch` NPU latency (`+0.30%..+0.52%` at `pp16384` even with a `10.6×` zero-padded xclbin). See [`docs/research/findings-and-roofline.md`](docs/research/findings-and-roofline.md) for the native `peano` xclbin roadmap.

---

## Verification Gates (Tier 1 & Tier 4)

- **Tier 1 PPL Async/Sync Gate (`wikitext-2`, 4 chunks, `c=512`, `--requant-trunk-q4k --kv-unified --cache-prefill-panels`)**: `HIP_LAUNCH_BLOCKING=0` **`5.1042 ± 0.38992`** vs `HIP_LAUNCH_BLOCKING=1` **`5.1042 ± 0.38992`** (**`diff = 0.0000` bit-exact**).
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

Add `--cache-prefill-panels` on systems with GTT headroom (e.g., 128–192 GB APUs) to cache dequantized F16 prefill weight panels (`0.0 ms/pass` steady-state dequant, `+52 t/s` on `pp4096`); omit it for zero extra VRAM (`2,291 t/s pp4096`):

```bash
# Single/4-slot sweet spot (64.3–75.3 eval @ -np 1, 141.5–142.4 agg decode @ -np 4, 2,343 t/s pp4096):
./build/bin/llama-server \
  -m /path/to/UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
  -md /path/to/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf \
  --no-mmap --no-mmproj -ngl 99 -fa on -b 4096 -ub 4096 \
  --min-p 0.005 --temp 1.0 --top-p 1.0 --top-k 0 --reasoning-effort high \
  --requant-trunk-q4k --kv-unified --cache-prefill-panels -np 4 \
  --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-sampling probabilistic --spec-draft-p-min 0.0

# High-concurrency AR (-np 8: 195.2 decode; -np 12: 238.9 decode; -np 16: 271.4 decode / 246.8 wall):
./build/bin/llama-server \
  -m /path/to/UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
  --no-mmap --no-mmproj -ngl 99 -fa on -b 4096 -ub 4096 \
  --min-p 0.005 --temp 1.0 --top-p 1.0 --top-k 0 --reasoning-effort high \
  --requant-trunk-q4k --kv-unified --cache-prefill-panels -np 16
```
