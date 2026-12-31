# Wave 2D MoE Prefill Gate (`wt-w2d-moe-prefill` @ `03b455c8f`) — Gorgon Halo (`gfx1151`)

- **Tier 1 PPL (`wikitext-2`, 4c, `c=512`, `--requant-trunk-q4k --kv-unified`)**: `HLB=0` **`5.1126 ± 0.39042`** vs `HLB=1` **`5.1126 ± 0.39042`** (`diff = 0.0000` bit-exact).
- **Clean `llama-bench` (`rq4k=1`, lossless `Q8_0` head, `-fa 1 -ngl 99 -lm none -r 2`)**:

| Benchmark | `w2-integrated` (`8e30e271c`, `-ub 2048`) | **`w2d-moe-prefill` (`-ub 2048`)** | **`w2d-moe-prefill` (`-ub 4096`)** | Gain vs `w2-integrated` / Phase 0 |
|---|---:|---:|---:|---:|
| **`pp4096`** | 1,383.95 | **1,694.21 ± 1.80** (+22.4%) | **1,721.07 ± 3.81** (+24.4%) | **+24.4% / +102.6%** |
| **`pp16384`** | 1,359.58 | **1,652.41 ± 0.63** (+21.5%) | **1,686.82 ± 2.35** (+24.1%) | **+24.1% / +109.2%** |
| **`pp32768`** | 1,331.15 | **1,607.54 ± 0.25** (+20.8%) | **1,641.82 ± 9.77** (+23.3%) | **+23.3% / +120.7%** |
| **`tg256` (`HS=OFF`)** | 49.57 | **49.61 ± 0.10** | — | **0 regression** |

- **Verdict**: **PASS** (0 faults across all `-ub 4096` passes, bit-exact PPL, zero decode regression, >2.0x Phase 0 prefill!).
