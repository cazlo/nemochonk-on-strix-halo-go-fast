# Wave 2E Dense Prefill `TileProduct` Gate (`wt-w2e-tileproduct` @ `91cfb5c0b`) — Gorgon Halo (`gfx1151`, 100% Idle)

- **Tier 1 PPL (`wikitext-2`, 4c, `c=512`, `--requant-trunk-q4k --kv-unified`)**: `HLB=0` **`5.0989 ± 0.38878`** vs `HLB=1` **`5.0989 ± 0.38878`** (`diff = 0.0000` bit-exact).
- **Clean `llama-bench` (`-fa 1 -ngl 99 -lm none -r 2`, lossless `Q8_0` head)**:

| Benchmark | `w2d-integrated` (`ce1a7e8c0`) | **`w2e-tileproduct` (`91cfb5c0b`)** | Gain vs Wave 2D / Phase 0 |
|---|---:|---:|---:|
| **`-ub 4096` `pp4096` (`rq4k=1`)** | 1,859.77 | **2,021.57 ± 3.94** | **+161.8 (+8.7%) / 2.38x Phase 0** |
| **`-ub 4096` `pp16384` (`rq4k=1`)** | 1,820.06 | **1,980.08 ± 1.37** | **+160.0 (+8.8%) / 2.46x Phase 0** (`97.9%` of `pp4096`) |
| **`-ub 4096` `pp32768` (`rq4k=1`)** | 1,767.48 | **1,923.58 ± 1.03** | **+156.1 (+8.8%) / 2.59x Phase 0** (`95.2%` of `pp4096`) |
| **`-ub 4096` `pp4096` (`rq4k=0`, FULL `Q8_0` trunk)** | 1,356.66 | **2,006.78 ± 3.01** | **+650.1 (+47.9%)** |
| **`-ub 2048` `pp4096` (`rq4k=1`)** | 1,722.82 | **1,915.54 ± 1.82** | **+192.7 (+11.2%)** |

- **Verdict**: **PASS** (bit-exact PPL, >2,000 tok/s on both `Q4_K` and full `Q8_0` trunk!).
