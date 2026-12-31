# Wave 2A/2B Prefill (`wt-w2-prefill` @ `e300396e6`) 4-Toggle A/B Gate — Gorgon Halo (`gfx1151`, LPDDR5X-8533)

- **Tier 1 PPL Gate (`wikitext-2`, 4 chunks, `c=512`, `--requant-trunk-q4k --kv-unified`)**:
  - `HIP_LAUNCH_BLOCKING=0`: **`5.1012 ± 0.38904`** (2.35s/pass)
  - `HIP_LAUNCH_BLOCKING=1`: **`5.1012 ± 0.38904`** (2.61s/pass)
  - **`diff = 0.0000`** (PASS)

- **Clean Zero-Overlap 4-Toggle `llama-bench` A/B (`-b 2048 -ub 2048 --requant-trunk-q4k 1 -fa 1 -ngl 99 -lm none -r 2`)**:

| Toggle Combo | `DISABLE_GDP` | `DISABLE_MOE` | `pp4096` (tok/s) | `pp16384` (tok/s) | Delta vs `v3-final` (`1,316.3` / `1,227.1`) |
|---|---:|---:|---:|---:|---:|
| **1. `BOTH_OFF`** *(Sparse-Gather `GQA16` FA alone)* | 1 | 1 | **1,319.96 ± 5.65** | **1,298.53 ± 0.17** | +0.3% / **+5.82% (+71.4 tok/s)** |
| **2. `GDP_ONLY`** *(FA + Sequential GDP ring scan)* | 0 | 1 | **1,319.44 ± 3.03** | **1,296.87 ± 1.16** | +0.2% / **+5.69%** (neutral vs `BOTH_OFF` under MoE overlap) |
| **3. `MOE_ONLY`** *(FA + F16 WMMA MoE)* | 1 | 0 | 1,317.96 ± 2.17 | 1,271.84 ± 5.43 | +0.1% / +3.65% (**-26.7 tok/s** vs `BOTH_OFF`) |
| **4. `BOTH_ON`** *(default)* | 0 | 0 | 1,303.18 ± 2.01 | 1,266.60 ± 2.14 | -1.0% / +3.22% (**-31.9 tok/s** vs `BOTH_OFF`) |

**Key Findings**:
1. **Sparse-gather `GQA16` FA** is a huge, unqualified win: **`1,298.53 tok/s` at `pp16384`** (+5.82% vs `v3-final`, 98.4% of `pp4096` speed!).
2. **Sequential GDP ring scan** is currently neutral on wall time because `branch_main` GDP is already overlapped with the slower `branch_moe` Shortcut MoE stream (it will pay off once `branch_moe` gets faster).
3. **`nemochonk_moe_prefill_wmma` (`e300396e6`)** currently regresses `-16.8` to `-31.9 tok/s` vs stock `mul_mat_q<MXFP4,48>` (`BOTH_OFF`) and needs further optimization before shipping enabled by default.
4. `llama-server` was not built in `w2-prefill/build/bin`, so `-np 8` AR `GQA16 NW=4` check is deferred until `llama-server` is built / Wave 2 integration.
