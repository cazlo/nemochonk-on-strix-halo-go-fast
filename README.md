# nemochonk-on-strix-halo-go-fast

Custom HIP/ROCm kernel and runtime patch stack for running **Mistral NemoChonk-Nano-95B-A7B-Preview** fast on AMD Strix Halo / Gorgon Halo (**RDNA 3.5 / `gfx1151`**, 40 CUs, wave32, unified GTT memory).

Built on top of upstream `ggml-org/llama.cpp` `master` @ `4a1463166` (`b13844`) through **`nemochonk-v3-final` (`bdede3001`)**.

- **Patch Series (19 patches, `git am` verified)**: [`patches/SERIES.md`](patches/SERIES.md)
- **Agent Guide & Conventions**: [`AGENTS.md`](AGENTS.md)
- **Research & Engineering Docs**: [`docs/research/nemochonk-95b-gfx1151-handoff-spec.md`](docs/research/nemochonk-95b-gfx1151-handoff-spec.md) | [`docs/research/findings-and-roofline.md`](docs/research/findings-and-roofline.md)
- **Full Verification Receipts**: [`results/SUMMARY.md`](results/SUMMARY.md)

---

## Clean Apples-to-Apples Benchmarks (Gorgon Halo, 100% Idle, `gfx1151`)

Measured on idle Gorgon Halo (AMD Ryzen AI Max+ PRO 495 / Radeon 8065S `gfx1151`, 3000 MHz peak sclk, LPDDR5X-8533 ~273 GB/s peak, ROCm 10.2.0) with provenance-verified `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF` (`UD-Q4_K_XL` + `mtp-Q8_0`):

### 1. `llama-bench` Prefill & AR Decode (`-b 2048 -ub 2048 -fa 1 -ngl 99 -lm none`)

| Benchmark (`UD-Q4_K_XL`) | Phase 0 (`4a1463166`, `-ub 512`) | `v2` (`8fc4b357c`, `rq4k=1`) | **`v3-final` `rq4k=1` (`Q8_0` head)** | **`v3-final` `rq4k=1 + rq6k=1`** | **`v3-final` `+ IU4=1` (opt-in)** | Total Gain vs Phase 0 |
|---|---:|---:|---:|---:|---:|---:|
| **`pp4096`** (tok/s) | 849.41 | 1,301.32 | **1,317.56** *(bdede3001: 1,314.8)* | **1,320.52 ± 2.09** | **1,378.40 ± 3.72** | **+55.5% (lossless) / +62.3% (IU4)** |
| **`pp16384`** (tok/s) | 806.34 | 1,212.52 | 1,229.21 ± 0.82 | **1,231.07 ± 0.77** | — | **+52.7%** |
| **`pp32768`** (tok/s) | 743.97 | 1,128.80 | **1,142.83 ± 0.94** | 1,142.24 ± 0.35 | — | **+53.6%** |
| **`tg256` AR** (tok/s) | 31.76 | 47.72 | 47.90 ± 0.03 | **49.82 ± 0.03** *(bdede3001: 49.79)* | **49.82 ± 0.05** | **+56.9%** |

### 2. `-np 1` Agentic Session Replay (Gorgon Halo, `--spec-draft-sampling probabilistic --spec-draft-n-max 2`, `0` GDP splits)

| Config (`--requant-trunk-q4k --kv-unified`) | `prose_thinking` Eval / Agg | `code` Eval / Agg (Acc / Len) | `agentic_multiturn` Eval / Agg (Acc / Len) |
|---|---:|---:|---:|
| `AR` (no MTP) | 46.95 / 45.26 | 46.97 / 45.27 | 46.86 / 42.42 |
| `full262k-n2` | 55.37 / 52.33 | 55.95 / 53.35 (49.2% / 1.99) | 63.16 / 54.81 (62.5% / 2.29) |
| `d2t-32k-corpus-n2` | 57.72 / 54.57 | 59.00 / 56.09 (46.4% / 1.93) | 65.52 / **57.18** (58.7% / 2.18) |
| **`d2t-32k-corpus-n2 + rq6k`** | **59.78 / 56.40** (+27.3%) | 57.89 / 55.12 (42.0% / 1.84) | **65.87** / 54.58 (+40.6%, 50.1% / 2.14) |
| **`d2t-48k-corpus-n2`** | 56.61 / 53.48 | **61.36 / 58.22** (+30.6%, 51.6% / 2.03) | 63.21 / 53.53 (51.7% / 2.13) |

### 3. `-np 4, 8, 12, 16` Continuous-Queue Code Scaling (Gorgon Halo, 35s, `0` GDP splits)

| `-np` | `AR` Eval/slot / Agg Decode / Agg Wall | `full262k-n2` (`probabilistic`) Eval/slot / Agg Wall (Acc) | `d2t-48k-corpus-n2` (`probabilistic`) Eval/slot / Agg Wall (Acc) |
|---:|---:|---:|---:|
| **4** | 27.74 / 111.0 / 103.92 | 28.84 / 105.82 (50.6%) | **28.91 / 108.33** (48.4%, TTFT 1109 ms) |
| **8** | **18.90 / 151.2 / 140.69** | 17.88 / 131.67 (50.2%) | 17.70 / 130.98 (46.7%) |
| **12** | **16.12 / 193.4 / 178.29** | **14.69 / 159.68** (`bdede3001`, **176.3** agg decode, 51.1%) | 13.56 / 144.28 (`9c927e32e`) |
| **16** | **13.59 / 217.4 / 200.31** | 13.56 / 151.74 (`9c927e32e`) | 14.54 / 154.35 (`9c927e32e`) |

### 4. Strix Halo Noisy-Host Snapshot & XDNA 2 NPU Co-Prefill A/B

- **Strix Halo (Strix Halo, shared MicroK8s/Jellyfin)**: `56ee60c5f` verified **771/771** `MUL_MAT` ops PASS, `5.1111` PPL (`HLB=0 vs 1` `diff = 0.0`), `-np 12 AR` **178.24 agg wall / 192.8 agg decode tok/s** and `full262k-n2` **158.82 agg wall / 172.7 agg decode tok/s** (`0` GDP splits).
- **XDNA 2 NPU Co-Prefill (`wt-npu-offload` `e668aad94`, Gorgon Halo, `/dev/accel/accel0`, XRT 2.25.0)**: **0 faults, 0 crashes** across all 9 Tier 1 PPL (`c=512` `HLB=0==1` bit-identical, `c=2048` `+0.15%` PPL) and `llama-bench` runs. Restricting offload to NemoChonk's 28 Shortcut-MoE `ffn_down_shexp` layers hides 100% of `28 × 4.33 ms = 121.2 ms/ubatch` behind the concurrent 512-expert `MXFP4` Shortcut MoE branch, achieving a statistically significant net speedup at `pp16384` on both `Q4_K` (`1,229.79 -> 1,233.54 tok/s`, `+0.30%`, `>7σ`) and `IU4=1` (`1,285.50 -> 1,292.13 tok/s`, `+0.52%`) even with Glimmer's `10.6x` zero-padded xclbin. See [`docs/research/findings-and-roofline.md`](docs/research/findings-and-roofline.md) for the native `peano` xclbin roadmap (`+9%..+13%` projected).

---

## Verification Gates (Tier 1 & Tier 4)

- **Op-Level Unit Tests (`test-backend-ops`, `gfx1151`, 0 VGPR/SGPR spills on all custom kernels)**: `MUL_MAT` **4081/4081**, `MUL_MAT_ID` **1804/1804** (`17/17` NemoChonk MXFP4 `M=1..64` on `bdede3001`), `GATED_DELTA_NET` **114/114**, `LIGHTNING_INDEXER` **317/317**, `TOP_K` **536/536**, `HC_READ_RMS_NORM` **6/6**, `HC_WRITE` **3/3**, `NEMOCHONK_MOE_FUSED` **5/5**, `FLASH_ATTN_EXT` (`hsk=256`) **281/281** PASS.
- **Async/Sync PPL Gate (`HIP_LAUNCH_BLOCKING=0 vs 1`, wikitext-2 4 chunks, c=512)**: `Q8_0` `5.1056` vs `5.1056` (`diff = 0.0`, 2.17s/pass vs Phase 0's 3.48s/pass); `--requant-trunk-q4k` `5.1111` vs `5.1111` (`diff = 0.0`, 2.11s/pass, `+0.0055` vs Q8_0).
- **Lossless `UD-Q8_K_XL` (`BF16` trunk, PPL=`5.0779`) KLD Gate**: `Q8_0` trunk Cor=`99.93%`, `--requant-trunk-q4k` Cor=`99.54%`, `LLAMA_IU4_PREFILL=0` **0.000000 delta**, opt-in `LLAMA_IU4_PREFILL=1` PPL=`5.5075` (`+0.4295`, default OFF).
- **Tier 4 Tool-Call & Multi-File Coding**: PASS — valid JSON `tool_calls`, `finish_reason=tool_calls`, **0 leaked `[TOOL_CALLS]`/`[ARGS]` markers** under concurrent streaming, **48.32 tok/s** multi-file coding with `--reasoning-effort high`.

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
# Single/4-slot sweet spot (59.8–65.9 eval tok/s @ -np 1, 108.3 agg wall tok/s @ -np 4):
./build/bin/llama-server \
  -m /path/to/UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
  -md /path/to/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf \
  --no-mmap --no-mmproj -ngl 99 -fa on -b 2048 -ub 2048 \
  --min-p 0.005 --temp 1.0 --top-p 1.0 --top-k 0 --reasoning-effort high \
  --requant-trunk-q4k --kv-unified -np 4 \
  --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-sampling probabilistic --spec-draft-p-min 0.0

# High-concurrency AR (-np 12: 178.3 agg wall / 193.4 decode; -np 16: 200.3 agg wall / 217.4 decode):
./build/bin/llama-server \
  -m /path/to/UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
  --no-mmap --no-mmproj -ngl 99 -fa on -b 2048 -ub 2048 \
  --min-p 0.005 --temp 1.0 --top-p 1.0 --top-k 0 --reasoning-effort high \
  --requant-trunk-q4k --requant-head-q6k --kv-unified -np 16
```
