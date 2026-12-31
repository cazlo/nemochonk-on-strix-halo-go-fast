# nemochonk-on-strix-halo-go-fast

Custom HIP/ROCm kernel and runtime patch stack for running **Mistral NemoChonk-Nano-95B-A7B-Preview** fast on AMD Strix Halo / Gorgon Halo (**RDNA 3.5 / `gfx1151`**, 40 CUs, wave32, unified GTT memory).

Built on top of upstream `ggml-org/llama.cpp` `master` @ `4a1463166` (`b13844`) through **`nemochonk-w2e-integrated` (`d8f7472e6`)**.

- **Patch Series (23 patches, `git am` verified)**: [`patches/SERIES.md`](patches/SERIES.md)
- **Agent Guide & Conventions**: [`AGENTS.md`](AGENTS.md)
- **Research & Engineering Docs**: [`docs/research/nemochonk-95b-gfx1151-handoff-spec.md`](docs/research/nemochonk-95b-gfx1151-handoff-spec.md) | [`docs/research/findings-and-roofline.md`](docs/research/findings-and-roofline.md)
- **Full Verification Receipts**: [`results/SUMMARY.md`](results/SUMMARY.md)

---

## Clean Apples-to-Apples Benchmarks (Gorgon Halo, 100% Idle, `gfx1151`)

Measured on idle **Gorgon Halo** (AMD Ryzen AI Max+ PRO 495 / Radeon 8065S `gfx1151`, 3000 MHz peak sclk, LPDDR5X-8533 ~273 GB/s peak, ROCm 10.2.0) with provenance-verified `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF` (`UD-Q4_K_XL` + `mtp-Q8_0`):

### 1. `llama-bench` Prefill & AR Decode (Lossless `Q8_0` Head, `-fa 1 -ngl 99 -lm none -r 3`)

| Benchmark (`UD-Q4_K_XL`) | Phase 0 (`4a1463166`, `-ub 512`) | PR #1 `v3-final` (`9c927e32e`, `-ub 2048`) | Wave 2 (`8e30e271c`) | Wave 2D (`ce1a7e8c0`, `-ub 4096`) | **Wave 2E (`d8f7472e6`, `-ub 2048`)** | **Wave 2E (`d8f7472e6`, `-ub 4096`)** | Gain vs Phase 0 (`-ub 4096`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`pp4096` (`rq4k=1`)** | 849.41 | 1,317.56 | 1,383.95 | 1,859.77 | **1,936.72 ± 1.94** | **2,071.40 ± 3.26** | **+143.9% (2.44×)** |
| **`pp16384` (`rq4k=1`)** | 806.34 | 1,229.21 | 1,359.58 | 1,820.06 | **1,886.09 ± 0.85** | **2,038.10 ± 1.61** | **+152.8% (2.53×)** |
| **`pp32768` (`rq4k=1`)** | 743.97 | 1,142.83 | 1,331.15 | 1,767.48 | **1,827.96 ± 0.50** | **1,977.78 ± 0.84** | **+165.8% (2.66×)** |
| **`pp4096` (`rq4k=0`, FULL `Q8_0` trunk)** | 849.41 | 1,277.63 | — | 1,356.66 | — | **2,057.24 ± 2.87** | **+142.2% (2.42×)** |
| **`tg256` AR (`rq4k=1`, lossless `Q8_0` head)** | 31.76 | 47.90 | 49.57 | 49.64 | **49.68 ± 0.02** | — | **+56.4%** |

### 2. `rocprofv3 --kernel-trace` Breakdown (`pp4096`, `-b 4096 -ub 4096`, Steady-State Per-Pass)

Total GPU time slashed from `6,756 ms` (Wave 2) → **`4,710 ms`** (Wave 2E):
- **`f16_tile_product_256x128_kernel`**: **`616.4 ms/pass`** (**2.19× faster** than Wave 2D `1,347.1 ms/pass`; `232 VGPRs, 0 spills`)
- **`mxfp4_regw_moe_kernel` (`W1` + `W2`)**: **`387.2 ms/pass`** (>65% cut from Wave 2)
- **`hc_write_read_rms_norm_f32_kernel`**: **`137.3 ms/pass`** (-39% vs `226.1 ms/pass`)
- **`gdp3_prefill`**: `130.0 ms` | **`pack_x`**: `104.6 ms` | **`ssm_conv`**: `85.1 ms` | **`gqa16_d256_fa`**: `76.5 ms` | **`l2_norm`**: `63.4 ms` | **`quantize_mmq_q8_1`**: **`0 ms`** (100% eliminated)

### 3. `-np 1` Agentic Session Replay (Gorgon Halo, Wave 2E `d8f7472e6`, Lossless `Q8_0` Head)

Config: `d2t-48k-corpus-n2`, `--requant-trunk-q4k --kv-unified --spec-draft-sampling probabilistic --spec-draft-n-max 2`, **0** 1-slot GDP splits:

| Category | Eval tok/s | Agg Wall tok/s | Prefill tok/s | p95 TTFT | Draft Accept / Mean Len |
|---|---:|---:|---:|---:|---:|
| **`code`** | **64.46** | **58.74** | 224.8 | 929 ms | 44.0% / 1.88 |
| **`prose_thinking`** | **61.14** | **58.53** | 323.6 | 338 ms | 40.9% / 1.81 |
| **`agentic_multiturn`** | **71.50** (**2.25×** Phase 0) | **59.71** | 479.5 | 555 ms | 51.3% / 2.15 |

### 4. `-np 4, 8, 12, 16` Multi-Slot Continuous-Queue Scaling: AR vs MTP-2 (Gorgon Halo, Wave 2E `d8f7472e6`, `35s`, `0` GDP Splits)

| `-np` | Workload | `AR` (Eval / Agg Decode / Agg Wall) | `d2t-48k-corpus-n2` (`probabilistic`, Eval / Agg Decode / Agg Wall, Acc / Len) | `full262k-n2` (`probabilistic`, Eval / Agg Decode / Agg Wall) | Winner |
|---:|---|---:|---:|---:|---|
| **4** | `code` | 32.98 / 131.91 / 121.82 | **34.65 / 138.61 / 127.84** (52.0% / 2.04) | 33.69 / 134.77 / 124.81 | **`d2t-48k-corpus-n2`** (+5.1% dec / +4.9% wall) |
| **4** | `agentic_multiturn` | — | **36.48 / 145.92 / 131.15** (60.4% / 2.21) | 35.04 / 140.16 / 126.96 | **`d2t-48k-corpus-n2`** (+10.6% dec vs AR) |
| **8** | `code` | **24.53 / 196.24 / 179.75** | 21.05 / 168.42 / 155.93 (51.5% / 2.02) | 20.79 / 166.32 / 153.25 | **`AR`** (+16.5% dec / +15.3% wall) |
| **12** | `code` | **20.05 / 240.57 / 218.78** | 17.19 / 206.22 / 177.68 (52.3% / 2.03) | — | **`AR`** (+16.7% dec / +23.1% wall) |
| **16** | `code` | **17.05 / 272.80 / 247.36** | — | — | **`AR`** (+23.5% wall vs PR #1) |

> **Concurrency Crossover Guidance**: Use **`d2t-48k-corpus-n2` (`--spec-draft-sampling probabilistic --spec-draft-n-max 2`) for `-np 1..4`** (`M_verify <= 12` stays in the `W1`-repacked grouped MoE path: `61.1–71.5 eval` at `-np 1`, `138.6–145.9 agg decode / 127.8–131.2 agg wall` at `-np 4`), and **pure `AR` for `-np >= 8`** (`196.2` at `-np 8`, `240.6` at `-np 12`, `272.8 agg decode / 247.4 agg wall` at `-np 16`).

### 5. Strix Halo Snapshot & XDNA 2 NPU Co-Prefill A/B

- **Strix Halo (`gfx1151`, shared/noisy)**: `56ee60c5f` verified **771/771** `MUL_MAT` ops PASS, `5.1111` PPL (`HLB=0 vs 1` `diff = 0.0`), `-np 12 AR` **178.24 agg wall / 192.8 agg decode tok/s** and `full262k-n2` **158.82 agg wall / 172.7 agg decode tok/s** (`0` GDP splits).
- **XDNA 2 NPU Co-Prefill (Gorgon Halo, `/dev/accel/accel0`, XRT 2.25.0)**: **0 faults, 0 crashes** across all 9 runs; restricting offload to the 28 Shortcut-MoE `ffn_down_shexp` layers hides 100% of `121.2 ms/ubatch` NPU latency (`+0.30%..+0.52%` at `pp16384` even with a `10.6×` zero-padded xclbin). See [`docs/research/findings-and-roofline.md`](docs/research/findings-and-roofline.md) for the native `peano` xclbin roadmap.

---

## Verification Gates (Tier 1 & Tier 4)

- **Tier 1 PPL Async/Sync Gate (`wikitext-2`, 4 chunks, `c=512`, `--requant-trunk-q4k --kv-unified`)**: `HIP_LAUNCH_BLOCKING=0` **`5.0989 ± 0.38878`** vs `HIP_LAUNCH_BLOCKING=1` **`5.0989 ± 0.38878`** (**`diff = 0.0000` bit-exact**, within `+0.0017` of Phase 0 `5.0972`).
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

```bash
# Single/4-slot sweet spot (61–71.5 eval tok/s @ -np 1, 2,071 tok/s prefill):
./build/bin/llama-server \
  -m /path/to/UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
  -md /path/to/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf \
  --no-mmap --no-mmproj -ngl 99 -fa on -b 4096 -ub 4096 \
  --min-p 0.005 --temp 1.0 --top-p 1.0 --top-k 0 --reasoning-effort high \
  --requant-trunk-q4k --kv-unified -np 4 \
  --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-sampling probabilistic --spec-draft-p-min 0.0

# High-concurrency AR (-np 8: 196.2 decode; -np 12: 240.6 decode; -np 16: 272.8 decode / 247.4 wall):
./build/bin/llama-server \
  -m /path/to/UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
  --no-mmap --no-mmproj -ngl 99 -fa on -b 4096 -ub 4096 \
  --min-p 0.005 --temp 1.0 --top-p 1.0 --top-k 0 --reasoning-effort high \
  --requant-trunk-q4k --kv-unified -np 16
```
