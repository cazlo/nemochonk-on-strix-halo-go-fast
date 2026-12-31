# Wave 2E Prefill Glue Gate (`wt-w2e-glue` @ `aa6e23d1d`) — Gorgon Halo (`gfx1151`, 100% Idle)

- **Tier 1 PPL (`wikitext-2`, 4c, `c=512`, `--requant-trunk-q4k --kv-unified`)**: `HLB=0` **`5.1047 ± 0.38904`** vs `HLB=1` **`5.1047 ± 0.38904`** (`diff = 0.0000` bit-exact).
- **Clean `llama-bench` (`rq4k=1`, lossless `Q8_0` head, `-fa 1 -ngl 99 -lm none -r 2`)**:

| Benchmark | `w2d-integrated` (`ce1a7e8c0`) | **`w2e-glue` (`aa6e23d1d`)** | Gain vs Wave 2D / Phase 0 |
|---|---:|---:|---:|
| **`-ub 4096` `pp4096`** | 1,859.77 | **1,897.90 ± 9.05** | **+38.1 (+2.0%) / 2.23x Phase 0** |
| **`-ub 4096` `pp16384`** | 1,820.06 | **1,869.91 ± 3.72** | **+49.9 (+2.7%) / 2.32x Phase 0** (`98.5%` of `pp4096`) |
| **`-ub 4096` `pp32768`** | 1,767.48 | **1,822.17 ± 1.14** | **+54.7 (+3.1%) / 2.45x Phase 0** (`96.0%` of `pp4096`) |
| **`-ub 2048` `pp4096`** | 1,722.82 | **1,745.09 ± 0.39** | **+22.3 (+1.3%)** |
| **`-ub 2048` `pp16384`** | 1,679.17 | **1,698.75 ± 0.65** | **+19.6 (+1.2%)** |
| **`-ub 2048` `pp32768`** | 1,632.14 | **1,658.58 ± 0.76** | **+26.4 (+1.6%)** |
| **`tg256` (`HS=OFF`)** | 49.64 | **49.59 ± 0.03** | **0 regression** |

- **Verdict**: **PASS** (0 faults across all `-ub 4096` passes, bit-exact PPL, zero decode regression, clean `+38..+55 tok/s` across `-ub 4096`!).
