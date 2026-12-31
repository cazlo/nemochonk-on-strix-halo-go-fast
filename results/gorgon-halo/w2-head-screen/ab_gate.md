# Wave 2C #2 — Exact Screened `output.weight` (`wt-w2-head-screen` @ `33e10f730`) Clean A/B Gate — Gorgon Halo (`gfx1151`, Lossless `Q8_0` Head)

| Config (`--requant-trunk-q4k --kv-unified -b 2048 -ub 2048`, `Q8_0` head, `0` GDP splits) | `OFF` (`DISABLE=1`) Eval / Agg | **`ON` (`DISABLE=0`) Eval / Agg** | Delta |
|---|---:|---:|---:|
| **`-np 1` AR `code`** (`M=1`) | 45.60 / 44.08 | **49.32 / 47.55** | **+8.2% eval / +7.9% agg** |
| **`-np 1` AR `agentic_multiturn`** (`M=1`) | 45.33 / 41.16 | **48.98 / 44.09** | **+8.1% eval / +7.1% agg** |
| **`-np 1` `d2t-48k-corpus-n2` `code`** (`M=3`) | 55.49 / 52.56 (43.3% / 1.87) | **58.83 / 55.66** (45.6% / 1.92) | **+6.0% eval / +5.9% agg** |
| **`-np 1` `d2t-48k-corpus-n2` `agentic_multiturn`** (`M=3`) | 62.09 / 53.39 (55.0% / 2.15) | **66.77 / 57.08** (59.6% / 2.24) | **+7.5% eval / +6.9% agg** |
| **`-np 8` AR `code` (continuous-queue 35s)** (`M=8`) | **19.29 / 143.29** | 17.76 / 133.00 | **-7.9% eval / -7.2% agg** |

**Actionable Verdict**:
- **`M = 1..4`** (`head_screen_coarse_m1_to_4_kernel`): **+6.0% to +8.2% win** on lossless `Q8_0` head with 256/256 exact greedy parity.
- **`M >= 5`** (`head_screen_coarse_wmma_kernel`): regresses `-7.2%` at `-np 8` vs `mmq-few` Q8_0 (which already runs at 227 GB/s for `M=5..16`). **Gate `nemochonk_head_screen` dispatch to `M <= 4`** to keep 100% of the `+6–8%` single-stream AR/MTP gain with zero multi-slot regression!
