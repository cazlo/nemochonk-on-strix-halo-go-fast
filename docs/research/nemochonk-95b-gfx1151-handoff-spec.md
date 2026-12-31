# Agent Handoff Specification: NemoChonk-Nano-95B-A7B RDNA 3.5 (`gfx1151`) Optimization in `llama.cpp`

**Date:** December 30, 2026  
**Target Model:** [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (Mistral 5 Nano Preview — `95.2B` total / `6.7B` active backbone; `98.5B` incl. built-in 3-depth MTP)  
**Target Hardware:** AMD RDNA 3.5 (`gfx1151`) — **Gorgon Halo** (Ryzen AI Max+ PRO 495, Radeon 8065S 40 CUs, `192 GB` LPDDR5X-8533 @ `~273.1 GB/s`) and **Strix Halo / `Strix Halo`** (Ryzen AI Max+ 395, Radeon 8060S 40 CUs, `128 GB` LPDDR5X-8000 / `~126 GB` GPU-accessible GTT @ `256.0 GB/s`)  
**Base Patch Stack:** [`cazlo/muse-glimmer-strix-halo-go-faster`](https://github.com/cazlo/muse-glimmer-strix-halo-go-faster) + [`halo-box/strix-llama.cpp#394`](https://github.com/halo-box/strix-llama.cpp/issues/394) (`PR #395` few-row INT8-WMMA `4..32` cols, `PR #396` exact `Q8_0` batch grouping) rebased forward onto [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) `master` (post-`PR #35025`)

---

## 1. Mission Objective & Non-Negotiable Supply-Chain Rules

Bring up, optimize, and benchmark `NemoChonk-Nano-95B-A7B-Preview` inside our local `llama.cpp` / `llama-server` (`lemonade-sdk`) stack on `gfx1151`, beating existing community Strix Halo benchmarks across single-agent prefill/decode and 4-agent concurrent OpenCode workloads.

### Strict Model & Code Provenance Policy (Mandatory)
1. **Trusted Weight Sources ONLY:**
   - First-party official checkpoint: [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (`params.json`, `tekken.json`, 4× `consolidated-*.safetensors` = `63.3 GB`).
   - Trusted GGUF distribution: [unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF](https://www.google.com/search?q=https%3A%2F%2Fhuggingface.co%2Funsloth%2FNemoChonk-Nano-95B-A7B-Preview-GGUF) (`UD-Q4_K_XL` `53.38 GB`, `UD-Q8_K_XL` `58.02 GB` lossless reference, `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` `3.53 GB`, `mtp/` BF16 `5.11 GB`, `mmproj-BF16.gguf` `3.38 GB`) or [ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF](https://www.google.com/search?q=https%3A%2F%2Fhuggingface.co%2Fggml-org%2FNemoChonk-Nano-95B-A7B-Preview-GGUF).
2. **Zero Third-Party Individual HF Checkpoints:**
   - **NEVER** download, load, or link weights, EXL3 sidecars, or speculative drafters from individual community Hugging Face accounts (e.g., `sh0wie`, `jaedynch`, `Nu0p`, `ox-ox`, `kingjones777`, `vwdubb`).
   - *Threat model:* Per *Malicious Thoughts: Compiling Malware into Language Models without Training* ([`arXiv:2612.26854`](https://www.alphaxiv.org/abs/2612.26854)), finite-state transducers compiled directly into extra/widened tensor dimensions can force Turn-1 malicious `<think>` plans that hijack agentic coding harnesses (`OpenCode` / `Orca`) with zero custom loader code while passing standard benchmarks.
3. **Mandatory Pre-Load Verification Checks:**
   - Verify SHA-256 digests of every downloaded shard against upstream git-lfs pointers.
   - Assert exact architectural dimensions before execution: `dim = 3072`, `72` Megatron sublayers (`44` trunk blocks + `1` MTP block), `n_routed_experts = 512`, `latent = 768`, `vocab_size = 262144`. Reject any file with extra layers or widened hidden dimensions.
   - Extract and diff `tokenizer.chat_template` as plain text (via `gguf-py`) before serving to tool-enabled agents.
   - Use **only** Mistral's built-in first-party MTP head (`mistralai` / `unsloth`) for speculative decoding — no third-party external drafter checkpoints.

---

## 2. Competitive Landscape & Target Performance Bars (`gfx1151`)

All external benchmarks below were measured on 128 GB Strix Halo (`Ryzen AI Max+ 395`, Radeon 8060S `gfx1151`, `256 GB/s` peak LPDDR5X). Gorgon Halo (`Ryzen AI Max+ PRO 495`, Radeon 8065S `gfx1151`, `192 GB` LPDDR5X-8533 @ `~273.1 GB/s`) provides `+6.7%` memory bandwidth and `+66 GB` memory headroom.

| Engine / Build | Repo & License | Weights Format | Single-Stream Prefill | 1-Stream AR Decode | 1-Stream MTP Decode | Concurrent Multi-Agent | Key Limitation to Exploit |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Gufo Ext (`HF #38`)** | [`lucasmcoleman/nemochonk-gufo-extension`](https://github.com/lucasmcoleman/nemochonk-gufo-extension) (MIT, C++23/HIP) | Raw Mistral safetensors (`8-bit` trunk default; opt-in `NEMOCHONK_DENSE4=1`) | `1,250–1,313 tok/s` (4K–12K); `1,027 tok/s` (243K) | `34.4–35.4 tok/s` (`8b`); `45.1–46.2 tok/s` (`DENSE4`) | `50–62 tok/s` (`8b` MTP-2/3); `62.9–72.0` (`DENSE4` MTP-3) | **None** (`--sessions 1` only) | Single-request only; unoptimized 2,048-chunk prefill (`~1.25k tok/s`). |
| **Gufo Core `v0.45.0`** | [`gufo-org/gufo`](https://gufo.blog/docs/0.45.0/models/nemochonk-nano) (MIT) | Unsloth `UD-Q4_K_XL` + `mtp-Q8_0.gguf` | `2,260–2,270 tok/s` (9K–28K) | `36 tok/s` (code) | `62 tok/s` (code) | Disables MTP when `>2` requests decode concurrently | Drops back to `Q8_0` trunk (`5.46 GB/tok`) and loses MTP at 4 agents. |
| **Gufo Core / AMD Loom** | [`gufo.blog` Loom bench](https://gufo.blog/benchmarks/nemochonk-nano-95b-a7b-preview) (MIT, ROCm 10.1) | Unsloth `UD-Q4_K_XL` (`.loom` compiled kernels) | `2,853 tok/s` (4K); `2,094` (262K); `1,235` (1M) | `42.86 tok/s` (4K); `30.72 tok/s` (1M) | **Off** (`--speculative off` in Loom pkg) | `144.86 tok/s` (4u AR); `221.19 tok/s` (8u AR) | No MTP wired up (`~36.2 tok/s/user` at 4 users). |
| **Crucible (`HF #74` → `v0.63.0`)** | [`jaedync/crucible-strix-halo`](https://github.com/jaedync/crucible-strix-halo) (Apache-2.0, Rust + C++20/HIP, ROCm 10.2) | `#74` (`v0.46.8`): stock Q4–Q8 trunk + MXFP4. `v0.63.0`: 4–6b EXL3 trunk + MXFP4 | `2,140 tok/s` (`#74`) → **`3,472 tok/s`** (`v0.63` 16K cold) | `52.4 tok/s` (stock) / `53.1 tok/s` (EXL3) | `66.8` (`#74`) → `81.7` (stock `spec=3`) / `84.9–91.6` (EXL3) | `274.6` (stock `R=8`) / `285.6 tok/s` (EXL3 `R=8`) | Custom non-GGUF plugin engine; `v0.58.2` 8-stream sampled drops to `191.1 tok/s`. |
| **Patched `llama.cpp` Target** | Local branch on `ggml-org/llama.cpp` `master` (MIT, HIP `gfx1151`) | Unsloth `UD-Q4_K_XL` / `UD-Q8_K_XL` + local mixed `Q4_K`/`Q8_0` trunk + native `MXFP4` | **Phase 2–3:** `2,800–3,500+ tok/s` (4K–16K) | **Phase 4:** `38–40` (`Q8_0`) / `52–60 tok/s` (`Q4_K` trunk) | **Phase 1:** `58–68` → **Phase 4:** `75–92+ tok/s` (code) | **Phase 4:** `180–240+ tok/s` (`4` OpenCode slots w/ MTP-3) | Full supply-chain control in `llama-server` / `Lemonade` + `M=16` INT8-WMMA sweet spot. |

*Permissive-OSS kernel references allowed for clean-room C++/HIP inspection:* [`jaedync/crucible-strix-halo`](https://github.com/jaedync/crucible-strix-halo) (Apache-2.0), [`lucasmcoleman/nemochonk-gufo-extension`](https://github.com/lucasmcoleman/nemochonk-gufo-extension) (MIT), [`stew675/llama-cpp-rdna-boosts`](https://github.com/stew675/llama-cpp-rdna-boosts) (MIT — specifically its BF16 WMMA chunked Gated DeltaNet prefill kernel and `scripts/tune-gpu.sh` DPM clock-pinning logic), [`sixvolts/llama-halo-hybrid`](https://github.com/sixvolts/llama-halo-hybrid) (MIT), and [`eauchs/llama.cpp`](https://github.com/eauchs/llama.cpp) (`ea376968d`, MIT).

---

## 3. Verified Model Architecture & Memory Accounting

In NVIDIA NeMo AutoModel (`NemoChonkForCausalLM`), the model subclasses `Nemotron4ForConditionalGeneration` (`nemotron_shortcut` decoder + `Nemotron4MultiHeadIndexer`) and ships in Mistral's native checkpoint layout (`params.json` + `tekken.json` `n4-v6`, `vocab_size = 262,144` untied, `dim = 3,072`, no HF `config.json`).

### 3.1 Hybrid Sublayer Schedule (`72` Sublayers → `44` Trunk Blocks)
`params.json` defines `hybrid_layer_pattern` (length `72`), where each `E` (Shortcut MoE) merges into the preceding mixer (`M` or `*`) under the mixer's sublayer index:

```text
M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-
```

- **12 Standalone GDP Mixers (`M`)**
- **4 Dense MLPs (`-`)** at sublayers `1, 3, 69, 71` (`3072 → 12288 → 3072`, `75.50M` params each)
- **20 GDP + Shortcut MoE Blocks (`ME`)**
- **8 Sparse NoPE-MQA + Shortcut MoE Blocks (`*E`)** at sublayers `5, 12, 21, 30, 39, 48, 57, 64`
- **Total Mixers / MoEs in Trunk:** `32` GDP mixers (`12 + 20`), `8` Sparse MQA blocks, `28` Latent Shortcut MoE blocks (`20 + 8`), `4` Dense MLPs.

### 3.2 Operator-Level Mechanics & Tensor Shapes
1. **3-Stream Wide Residual (`num_residuals = 3`):**
   - Hidden state is carried across all 72 sublayers as `[batch, seq, 3 * 3072] = [B, T, 9216]`.
   - Every sublayer has static FP32 3-element vectors `read_logit[3]`, `write_logit[3]`, and `retention_logit[3]`.
   - **Read:** `x_in = sum_i sigmoid(read_logit[i]) * stream[i]` (`[B, T, 3072]`, accumulated in FP32).
   - **Write:** `stream[i] = stream[i] * retention[i] + branch_out * write[i]`.
   - Final `wide_residual_readout.read_logit[3]` collapses `[B, T, 9216] → [B, T, 3072]` before final RMSNorm and untied FP32-logits `lm_head` (`unemb_logits_in_fp32: true`).

2. **Parallel Shortcut MoE (`shortcut_moe_pos1: true`) & 768-Dim Latent Clamped ReLU²:**
   - **No SwiGLU gate projection anywhere:** All dense, shared, and routed FFNs are bias-free **2-matrix MLPs (`w1` / `w2`)** using soft-clamped squared ReLU (`ffn_type: "squared_relu"`, `squared_relu_tanh_clamp_scale: 16.0`, `tanh` evaluated in FP32):
     `clamped_relu2(x) = (ReLU(16.0f * tanhf(x / 16.0f)))^2`
   - **Pre-mixer shortcut:** In `Nemotron4ShortcutMoEBlock`, the router (`Nemotron4LogitBiasGate`, selects `top-10` of `512` by `logits + router_biases`, weights by normalized `sigmoid(logits) * 3.16`) and all **512 routed experts** consume a normed read of the wide residual from **before** the current block's GDP/MQA mixer. They have **zero data dependency** on the mixer and can execute concurrently on a secondary HIP stream!
   - **768-dim latent bottleneck:**
     1. Shared `routed_expert_down_proj`: `3072 → 768`
     2. Selected `top-10` routed experts (native `MXFP4`): `w1` (`768 → 4096`) → `clamped_relu2 * prob` → `w2` (`4096 → 768`), summed in FP32 (`6.291M` params / `3.342 MB` per expert)
     3. Shared `routed_expert_norm` (RMSNorm) → `routed_expert_up_proj`: `768 → 3072`
   - **Post-mixer shared expert:** 1 shared expert (`3072 → 4096 → 3072`, `25.17M` params) reads the wide residual **after** the mixer writes its update; its output sums with the routed latent up-projection before `moe_residual_connection` writes back.

3. **GDP (Gated DeltaProduct) Linear-Attention Mixer (`32` blocks):**
   - `24` heads, rectangular state **`S ∈ R^{128 × 64}`** (`qk_head_dim = 128`, `v_head_dim = 64`), `num_householder = 3`.
   - Projections: `wq` (`3072 → 3072`), `wk` (`3072 → 9216 = 3×24×128`), `wv` (`3072 → 4608 = 3×24×64`), `w_beta` (`3072 → 72 = 3×24`), `w_decay` (`3072 → 24`, softplus + `A_log`, `dt_bias`), `wo_gate` (`3072 → 1536`, Mamba2 gate + `o_norm`), `wo` (`1536 → 3072`), plus depthwise `conv1d` (`kernel_size = 4`) on `q`, `k`, `v`.
   - State transition per token: scalar forget decay applies **only on Householder step `j = 0`**, followed by `3` sequential generalized Householder delta reflections `(I - beta_{i,j} k_{i,j} k_{i,j}^T) S + beta_{i,j} k_{i,j} v_{i,j}^T` (`j = 0, 1, 2`), reading `o = q_i^T S` after `j = 2`.
   - Total recurrent state across all 32 GDP layers: **`24.0 MiB` (FP32)** or **`12.0 MiB` (BF16)** (+ `99 KiB/layer` BF16 `conv1d` ring buffer).

4. **Sparse NoPE-MQA + 4-Head Lightning Indexer (`8` blocks):**
   - Main MQA: `n_heads = 16`, `n_kv_heads = 1` (`16:1` ratio), `head_dim = 256`, **NoPE** (`rope_head_dim = 0`).
   - `Nemotron4MultiHeadIndexer`: `index_num_heads = 4`, `index_head_dim = 128`, `index_topk = 2048`. Projections: `wq_b` (`3072 → 512`), `wk` (`3072 → 128` + `k_norm` w/ bias → `1` shared FP8 key head), `weights_proj` (`3072 → 4` FP32 head weights).
   - Score: `score(q, k) = (1 / sqrt(128 * 4)) * sum_{h=1..4} w_h * ReLU(q_h · k)` in FP32. For `seq_len <= 2048`, runs dense causal MQA; for `seq_len > 2048`, selects top-2,048 causal keys shared across all 16 Q heads.
   - Cache footprint across all 8 layers: **`9.0 KiB/token`** (`8.0 KiB` FP16 KV + `1.0 KiB` FP8 indexer K) or **`5.25 KiB/token`** (`Q8_0` KV + FP8 indexer K).

5. **Built-In Multi-Token Prediction (MTP, `blk.40` / sidecar) & Vision:**
   - 1 block (`Sparse MQA + Shortcut Latent MoE + mtp_norm_e/h + mtp_linear`, `~3.30B` params, `~3.22B` in 512 `MXFP4` experts) chained autoregressively across **3 prediction depths** against the shared `lm_head`. Observed mean acceptance length: `~2.0x` prose, `~2.3–2.6x` general, **`~2.9–3.0x` code**.
   - 30-layer Pixtral vision tower (`~1.67B` params / `3.38 GB` BF16) is omitted via `--no-mmproj` for text/code serving.

### 3.3 Parameter, Active Traffic, & Context Memory Tables

| Component | Total Params | Active Params / Tok | Native HF Precision (`63.3 GB`) | `UD-Q4_K_XL` (`Q8_0` Trunk) Active Read | Hybrid `Q4_K` Trunk (`Q8_0` `o_proj`/`head`) Active Read |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `token_embd` (`262,144 × 3,072`) | `0.805B` | Lookup only | BF16 (`1.61 GB`) | Negligible (1 row) | Negligible (1 row) |
| `output` / `lm_head` (untied) | `0.805B` | `0.805B` | BF16 (`1.61 GB`) | `0.856 GB` (`Q8_0`) | `0.856 GB` (`Q8_0`) |
| `32×` GDP Mixers | `1.975B` | `1.975B` | BF16 (`3.95 GB`) | `2.098 GB` (`Q8_0`) | `~1.111 GB` (`Q4_K`) |
| `8×` MQA + 4-Head Indexer | `0.230B` | `0.230B` | BF16 + UE8M0 FP8 scale | `0.244 GB` (`Q8_0`) | `~0.165 GB` (`Q8_0` `o_proj`/idx + `Q4_K` `qkv`) |
| `4×` Dense MLPs (`3072 ↔ 12288`) | `0.302B` | `0.302B` | BF16 + UE8M0 FP8 scale | `0.321 GB` (`Q8_0`) | `~0.170 GB` (`Q4_K`) |
| `28×` MoE Shared + Latent + Router | `0.881B` | `0.881B` | BF16 + FP32 router bias | `0.936 GB` (`Q8_0`) | `~0.496 GB` (`Q4_K` + F32 router) |
| **Non-Expert Trunk Subtotal** | **`4.998B`** | **`4.192B` (`70.4%`)** | **`~10.1 GB` (+ `3.4 GB` vision)** | **`4.454 GB/tok` (`81.6%`)** | **`~2.798 GB/tok` (`73.6%`)** |
| `28×` Routed Experts (`512`, `top-10`) | `90.194B` | `1.762B` (`29.6%`) | **Native `MXFP4` (`47.92 GB`)** | **`0.936 GB/tok`** | **`0.936 GB/tok`** |
| State R/W (GDP) + Sparse-2048 KV | — | — | — | `0.067 GB/tok` | `0.067 GB/tok` |
| **Total Backbone (`excl. MTP`)** | **`95.192B`** | **`5.954B` multiplied** | **`58.02 GB` (`+5.11 GB` MTP)** | **`5.46 GB/tok`** | **`~3.80 GB/tok` (`-30.4%`)** |

| Context Window | KV + FP8 Indexer (FP16 KV) | KV + FP8 Indexer (`Q8_0` KV) | Total GPU Footprint (`UD-Q4_K_XL` + `mtp-Q8_0` = `56.9 GB`) | Headroom on Strix Halo (`~126 GB` GTT) | Headroom on Gorgon Halo (`192 GB`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **32K (`32,768`)** | `0.28 GiB` | `0.16 GiB` | `~57.8 GB` (incl. scratch + GDP) | `~68 GB` free | `~134 GB` free |
| **128K (`131,072`)** | `1.12 GiB` | `0.66 GiB` | `~58.7 GB` | `~67 GB` free | `~133 GB` free |
| **256K (`262,144`)** | `2.25 GiB` | `1.31 GiB` | `~59.9 GB` | `~66 GB` free | `~132 GB` free |
| **1M (`1,048,576`)** | `9.00 GiB` | `5.25 GiB` | `~66.6 GB` (FP16 KV) / `~62.9 GB` (`Q8_0` KV) | **`~59 GB` free** | **`~125 GB` free** |

---

## 4. RDNA 3.5 (`gfx1151`) Hardware Mapping & Existing Patch Synergy

### 4.1 Why Native `MXFP4` Maps Losslessly onto RDNA 3.5 INT8 Instructions
RDNA 3.5 has **no hardware FP4 or FP8 WMMA** (`59.4 TFLOPS` FP16/BF16/INT8 WMMA). However, OCP `MXFP4` (`E2M1` nibbles `0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6` with shared power-of-2 `E8M0` scale per `32` weights, `17 B / 32 weights = 4.25 bpw`) multiplied by `2` yields **exact signed small integers** already defined in `ggml/src/ggml-common.h`:
`kvalues_fp4[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12}` (`QK_MXFP4 == QK8_0 == 32`).  
Against `Q8_1` activations, `MXFP4` dot products execute **losslessly in INT8** via `__builtin_amdgcn_sdot4` (`dp4a`) or `v_wmma_i32_16x16x16_iu8`, multiplying the `E8M0` FP32 power-of-2 scale by `0.5f` to cancel the `2×`.

### 4.2 Where Our Existing `muse-glimmer` & `strix-llama.cpp` (`#395`/`#396`) Patches Hit vs. Miss
- **Massive Hit on Dense Trunk (`70.4%` of active params / `74–82%` of active bytes):**
  - Under **3-depth MTP verification (`M = 4` tokens/step)** or **4 concurrent OpenCode agents (`M = 4` AR, `M = 16` with MTP-3)**, every single trunk projection (`4.19B` params) runs at **`M = 4..16` columns**.
  - This lands directly inside **`PR #395`** (`few-row INT8-WMMA for 4..32 cols` + `permlanex16` load-ahead + `2cg` cache-paired `17..32` cols), **`PR #396`** (exact `Q8_0` batch grouping up to 16 cols), and our uniform/in-place `Q4_K` HIP kernels! At 4 agents × 4 MTP tokens (`M = 16`), every trunk GEMM fills an exact `16 × 16 × 16` RDNA 3.5 WMMA tile.
- **Complete Miss on Routed `MXFP4` Experts (`29.6%` of active params):**
  - Across `512` experts (`top-10`), `M = 4` scatters 40 selections across `512 * (1 - (1 - 10/512)^4) = 38.8` unique experts/layer (`~1.03` cols/expert, reading `3.64 GB` across 28 layers), and `M = 16` scatters across `138.6` unique experts/layer (`~1.15` cols/expert).
  - Every active routed expert remains at **`M = 1..2` (GEMV)**, where `mmvq.cu` intercepts `mul_mat_id` before `mmq.cu` with a suboptimal `workgroup = (32, 1, 1)` (1 wave32/block) geometry that starves 40 CUs on `[768, 4096]` (`K = 768` = only `24` blocks of 32!).

---

## 5. Clean-Provenance Weight & Trunk Quantization Workflows

Never run a naive `llama-quantize ... Q4_K_M` without preserving `MXFP4` expert types (which double-quantizes already-4-bit `MXFP4` experts) or protecting `attn_output` (`o_proj`) and `output.weight` (`lm_head`) (dropping those two to naive 4-bit degrades PPL by `>50%`, per `nemochonk-gufo-extension` ablations).

### Option A: Startup On-Load Trunk Re-Quantizer (`--requant-trunk-q4k`, Recommended During Kernel Dev)
- Because `~48 GB` of `MXFP4` experts pass through untouched, the target trunk weights (`GDP`, `MQA q/k/v`, `4 dense MLPs`, `28 shared experts`, `28 latent down/up`) total only **`~3.28B` params (`~6.56 GB` in `UD-Q8_K_XL` BF16, or `~3.48 GB` in `UD-Q4_K_XL` `Q8_0`)**.
- Quantizing `6.5 GB` to `Q4_K` across 16 Zen 5 AVX-512 cores takes **`~0.5–0.8 seconds` at startup**, avoiding duplicate 50 GB files on disk and preserving upstream Unsloth SHA-256 verification.
- *Implementation hook (~75 LoC in `src/llama-model.cpp` / `src/llama-model-loader.cpp`):* Because `llama.cpp` allocates `ggml_backend_buffer` sizes from tensor types during `create_tensor` *before* reading tensor data, override matching trunk tensor `ggml_type`s to `GGML_TYPE_Q4_K` in `create_tensor` (exempting `ffn_.*_exps`, `token_embd`, `output.weight`, `attn_output`, norms, routers, and indexer weights) and run `ggml_quantize_chunk` inside the `--no-mmap` stream-read loop before `ggml_backend_tensor_set`.

### Option B: Local AOT `llama-quantize` (With Optional Local `llama-imatrix` for Final Production Bake)
- Either convert raw `mistralai/NemoChonk-Nano-95B-A7B-Preview` locally (`python3 convert_hf_to_gguf.py --mistral-format --outtype bf16 ...`) or merge Unsloth's 2-shard lossless `UD-Q8_K_XL` locally (`./build/bin/llama-gguf-split --merge ...`).
- Without `--imatrix`, AOT `llama-quantize` finishes in **~20–30 seconds** (sequential NVMe `memcpy` of `48 GB` `MXFP4` experts + `6.5 GB` CPU quant). With a locally generated `--imatrix` (~15 min once on a local code corpus), 4-bit KLD on `3072 ↔ 768` latent projections tightens further:
  ```bash
  ./build/bin/llama-quantize \
    --imatrix ./local-code-imatrix.gguf \
    --tensor-type "ffn_.*_exps=mxfp4" \
    --tensor-type "token_embd\.weight=Q8_0" \
    --tensor-type "output\.weight=Q8_0" \
    --tensor-type "attn_output\.weight=Q8_0" \
    ./merged-UD-Q8_K_XL.gguf \
    ./cazlab-nemochonk-95b-q4k-trunk-mxfp4.gguf Q4_K_M
  ```

---

## 6. Phased Implementation Plan (`ggml-org/llama.cpp` `master` Base)

**Architecture Decision — Rebase Forward onto `ggml-org/llama.cpp` `master`:**  
Do **not** backport NemoChonk onto `halo-box/strix-llama.cpp`'s mid-November base. Upstream `master` already contains `src/models/nemochonk.cpp` (`PR #35025`), active `PR #35744` (`d2t` MTP draft-vocab trim, cutting redundant `262,144 × 3,072` `lm_head` reads during 3-step drafting), and `PR #36099` (`t_layer_inp` draft fix), tightly coupled to `llama-memory-recurrent` and `server-context.cpp`. Cherry-picking our isolated `ggml-cuda/` and `tools/server/` patches forward onto `master` is vastly cleaner.

### Phase 0: Clean Baseline, Clock Pinning, & Eliminating `HIP_LAUNCH_BLOCKING=1`
- **Files / Flags:** CMake build (`-DGGML_HIP=ON -DGPU_TARGETS=gfx1151` — **never** `gfx11-generic`, which compiles RDNA3 device tables against RDNA3.5 host tables in `mmvq.cu` and causes `nwarps` NaNs `#25620`/`#34242`), `eauchs/llama.cpp` (`ea376968d` in-place recurrent GDP rollback on draft rejection), `PR #35744` (`d2t` MTP vocab trim).
- **Tasks:**
  1. Pin `amdgpu` DPM clocks (`manual` / known `sclk` via `tune-gpu.sh` logic; `auto` DPM loses up to `19%` on bursty decode) and enforce `--no-mmap` (`mmap` triggers ROCm `gfx1151` async queue stalls/corruption).
  2. Bisect and eliminate the `gfx1151` `HIP_LAUNCH_BLOCKING=1` batched async corruption bug (`#27579` / `#30884`): test `use_stream_k = false` on RDNA `MMA_F16` FlashAttention and `GGML_CUDA_GRAPHS=0` via `test-backend-ops` + `llama-perplexity` until `HIP_LAUNCH_BLOCKING=0` matches `=1` within `±0.01` PPL. (Stock `master` with `MTP` currently regresses to `~39 tok/s` when checkpoint-restore + synchronous launch blocking fire!)
  3. Capture baseline `rocprofv3 --kernel-trace` on `UD-Q4_K_XL` + `mtp-Q8_0.gguf` (AR vs. MTP-3).
- **Gate:** Clean `HIP_LAUNCH_BLOCKING=0` PPL/KLD; baseline **`~35–42 tok/s` AR** and **`~48–55 tok/s` MTP-3** (with `eauchs` rollback + `#35744`).

### Phase 1: Cherry-Pick `PR #395`/`#396`, Hybrid `Q4_K` Trunk, & Multi-Slot MTP Batching
- **Files:** `ggml/src/ggml-cuda/mmq.cuh`, `mmvq.cu`, `src/llama-model.cpp` (optional `--requant-trunk-q4k`), `src/llama-memory-recurrent.cpp`, `src/llama-kv-cache.cpp`, `tools/server/server-context.cpp`.
- **Tasks:**
  1. Cherry-pick `PR #395` (`4..32`-col few-row INT8-WMMA + `permlanex16` + `2cg`), `PR #396` (exact `Q8_0` batch grouping up to 16 cols), `muse-glimmer` uniform `Q4_K` HIP kernels, and `strix-llama.cpp` RDNA 3.5 MMQ / split-J `Q8_0` tiles.
  2. Enable the mixed `Q4_K` trunk (`Q8_0` `attn_output`/`output` + native `MXFP4` experts), dropping single-token active traffic from `5.46 GB/tok` → `~3.80 GB/tok`.
  3. Fix multi-slot MTP batching in `server-context.cpp`: enforce equalized draft token counts per slot (`--spec-p-min 0.0`) so GDP recurrent layers never split multi-slot batches into 1-slot ubatches; fix the `ggml_lightning_indexer` assertion under `--kv-unified`; verify Mistral's unclosed `[TOOL_CALLS]name[ARGS]{...}` tool parser under multi-slot streaming.
- **Gate:** Beat HF `#38` (`>62 tok/s` 1-agent MTP-3, **`~58–68 tok/s`** target) with stable `4-slot` concurrent MTP batching (`M = 16` hitting INT8-WMMA trunk tiles).

### Phase 2: Fused 3-Step `128×64` GDP Decode + BF16 WMMA Chunked WY Prefill (`32/44` Blocks)
- **Files:** `ggml/src/ggml-cuda/gated_delta_net.cu`, `ggml/src/ggml-cuda/ggml-cuda.cu`, `src/models/nemochonk.cpp`.
- **Tasks:**
  1. **Decode Kernel:** Replace `#35025`'s `T → 3T` expansion and `V: 64 → 128` zero-padding workaround (which burns **2× state bandwidth & compute** and hits `#20436` strided column loads) with a native row-major `128 × 64` wave32 HIP kernel (`1 head per wave32`, `24` heads/layer). Hold `S[128, 64]` (`16 KB` BF16 in `128` packed VGPRs/lane, or `32 KB` FP32 in LDS) on-chip across all `3` Householder steps (`j = 0, 1, 2`), applying softplus decay on `j = 0` and reading `q^T S` on `j = 2` in **1 launch** (cutting GDP state traffic from `100.7 MB/tok` → `25.2–50.3 MB/tok`).
  2. **Prefill Kernel:** Port and extend `stew675/llama-cpp-rdna-boosts`'s MIT BF16 WMMA chunked Gated DeltaNet WY-representation prefill kernel to NemoChonk's 3-step `128 × 64` GDP recurrence.
- **Gate:** Cold 4K–16K prefill jumps to **`2,400–3,100+ tok/s`** (crushing `#38`'s `1.25k` and `#74`'s `2,140`); decode gains **`+4–6 tok/s`**.

### Phase 3: Zero-Spill `D = 256` `GQA16` WMMA Sparse-MQA + GPU FP8 Indexer (`8/44` Blocks)
- **Files:** `ggml/src/ggml-cuda/fattn-mma-f16.cuh`, `fattn.cu`, new `ggml/src/ggml-cuda/nemochonk_indexer.cu`.
- **Tasks:**
  1. Bypass `fattn-mma-f16.cuh`'s `DKQ > 128` `NO_DEVICE_CODE` guard on `AMD_WMMA_AVAILABLE` (`#26220`) by extending our `muse-glimmer` wave32 **`GQA16`** HIP FlashAttention kernel (`16 Q : 1 KV` NoPE-MQA maps 1-to-1 onto a `16`-row WMMA `Q` tile sharing 1 KV head!). Split `D = 256` across two `128`-dim register passes to stay `<= 192` VGPRs with **0 register spills** (`use_stream_k = false`).
  2. Implement a fused GPU FP8 `sdot4` 4-head (`4 × 128`) Lightning Indexer + per-query top-2048 gather kernel so `seq_len > 2048` prefill and MTP verify tiles read only the `2,048` selected keys (`2.0 MB/layer`) instead of walking `6×` wasted sparse KV tiles.
- **Gate:** Prefill reaches **`3,000–3,500+ tok/s`** at 4K–16K and stays **`>2,000 tok/s`** at 128K; 128K needle-in-a-haystack passes `100%`.

### Phase 4: Multi-Wave Latent-768 `MXFP4 × Q8_1` MoE, HC Stream Fusion, & 2-Stream Overlap
- **Files:** `ggml/src/ggml-cuda/mmvq.cu`, `vecdotq.cuh`, new `ggml/src/ggml-cuda/hc_residual.cu`, `src/models/nemochonk.cpp`.
- **Tasks:**
  1. **Latent-768 `MXFP4` MoE Kernel:** Replace `mmvq.cu`'s 1-wave32/block `mul_mat_id` path with a multi-wave (`4–8` wave32s/block) `gfx1151` grouped `MXFP4 × Q8_1` kernel (`v_perm_b32` `kvalues_fp4` LUT → `__builtin_amdgcn_sdot4` + `permlanex16` reduction) tailored to `K = 768` (`24` blocks of 32), fusing `w1 → clamped_relu2(16*tanh(x/16)) → LDS Q8_1 → w2` across the `top-10` active experts in a single launch.
  2. **3-Stream Residual Fusion:** Fuse all 72 `hc_read` + RMSNorm (+ `Q8_1` quant) and `hc_write` `[B, T, 9216]` sites (`#35325` saved `>1 ms/tok` / `+12%` decode on TP2 3090s and removes `144+` HIP launches/tok).
  3. **Dual-Stream Shortcut Overlap:** Dispatch the independent pre-mixer **Shortcut MoE** (`down_proj 3072→768` + `top-10 MXFP4` + `up_proj 768→3072`) on a secondary HIP stream overlapped with the block's GDP or Sparse-MQA kernel, synchronizing via lightweight `hipEventRecord`/`hipStreamWaitEvent` right before the post-mixer shared expert + `hc_write`.
- **Gate:** Gorgon Halo reaches **`52–60 tok/s` AR**, **`75–92+ tok/s` 1-agent MTP-3 code**, and **`180–240+ tok/s` across 4 concurrent OpenCode agents**.

---

## 7. Benchmark Harness & Required Runtime Configuration

### Mandatory Server & Sampling Flags
NemoChonk requires `min_p = 0.005` on **every** API request (omitting `min_p`, lowering `top_p` to `0.95`, or running `reasoning_effort = "max"` causes multi-hour `<think>` loops on hyper-literal coding prompts; `thinking` cannot be turned off, only set to `low`, `high`, or `max`):

```bash
./build/bin/llama-server \
  -m ./UD-Q4_K_XL-00001-of-00002.gguf \
  -md ./mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf \
  --spec-type draft-mtp --spec-draft-n-max 3 --spec-p-min 0.0 \
  --no-mmproj --no-mmap -ngl 99 -fa on -np 4 -c 262144 --jinja \
  --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.005 --reasoning-effort high \
  --port 8080
```
*(Note: Keep `--kv-unified` OFF during Phase 0 until the Phase 1 `ggml_lightning_indexer` multi-slot fix is applied. Stock `NemoChonk` has a `97.7–100%` refusal rate on offensive cyber benchmarks `StrongREJECT`/`AgentHarm`, so benchmark on software engineering / systems coding tasks rather than exploit-generation tasks.)*

### 4-Tier Phase Validation Matrix (`ggml-org/llama.cpp` `master` vs. Patched Branch)
Run at the end of every phase on both `Strix Halo` (Strix Halo) and Gorgon Halo with pinned DPM clocks:

| Tier | Command / Harness | Metrics Logged | Hard Pass Criterion |
| :--- | :--- | :--- | :--- |
| **1. Numerics & Async Gate** | `llama-perplexity` + `--kl-divergence` (50K Wiki+Code corpus), `HIP_LAUNCH_BLOCKING=0` vs `1` + 128K needle test | PPL, mean & p99.9 KLD, 128K exact key recall | `BLOCKING=0` within `±0.01` PPL of `=1`; hybrid `Q4_K` trunk `< 0.005` mean KLD vs lossless `UD-Q8_K_XL` |
| **2. `rocprofv3` Roofline** | Cold prefill (`cache_prompt: false`) at `4K, 16K, 32K, 128K` + `tg256` (`T=0` & sampled), AR vs `MTP-3` | Prefill `tok/s`, Decode `tok/s`, MTP accept length, `% GPU time` by kernel family | Monotonic speedup per phase; `>80%` effective LPDDR5X BW efficiency by Phase 4 |
| **3. Multi-Slot Contention** | Concurrent `llama-server` load at `-np 1, 2, 4, 8` (64K context/slot, mixed prefill + decode) | Per-slot `tok/s`, aggregate `tok/s`, p95 TTFT stall, ubatch split count | `0` 1-slot GDP ubatch splits; `4-slot` aggregate `> 180–220 tok/s` |
| **4. 4-Agent OpenCode Race** | 4 concurrent OpenCode coding agents (`reasoning_effort="high"`, `max_tokens=16384`, 4 multi-file repo tasks) | Wall-clock completion minutes, total tokens, tool-call pass rate, peak GTT (`GiB`) | `4/4` tasks pass tests, `0` unclosed `[TOOL_CALLS]` parser errors, `>= 1.6–2.0×` faster wall-clock than stock `master` |
