# Wave 3 Panel Cache Gate (`wt-w3-panel-cache` @ `c7bc3ee29`) — Gorgon Halo (`gfx1151`, 100% Idle)

- **Tier 1 PPL (`wikitext-2`, 4c, `c=512`, `--requant-trunk-q4k --kv-unified`, `LLAMA_CACHE_PREFILL_PANELS=1`)**: `HLB=0` **`5.0989 ± 0.38878`** vs `HLB=1` **`5.0989 ± 0.38878`** (`diff = 0.0000` bit-exact).
- **Clean `llama-bench` (`rq4k=1`, lossless `Q8_0` head, `-fa 1 -ngl 99 -lm none -r 2`)**:

| Benchmark | `w2e-integrated` (`d8f7472e6`) | `w3-panel-cache` (`CACHE=0`, x-dedup) | **`w3-panel-cache` (`CACHE=1`)** | Gain vs Wave 2E / Phase 0 |
|---|---:|---:|---:|---:|
| **`-ub 4096` `pp4096`** | 2,071.40 | 2,098.70 ± 7.69 | **2,142.92 ± 6.52** | **+71.5 (+3.5%) / 2.52x Phase 0** |
| **`-ub 4096` `pp16384`** | 2,038.10 | 2,069.51 ± 0.22 | **2,110.40 ± 1.57** | **+72.3 (+3.5%) / 2.62x Phase 0** |
| **`-ub 4096` `pp32768`** | 1,977.78 | 2,007.23 ± 1.18 | **2,047.09 ± 0.43** | **+69.3 (+3.5%) / 2.75x Phase 0** |
| **`-ub 2048` `pp4096`** | 1,936.72 | — | **2,046.81 ± 1.48** | **+110.1 (+5.7%)** |
| **`-ub 2048` `pp16384`** | 1,886.09 | — | **1,992.49 ± 1.44** | **+106.4 (+5.6%)** |
| **`-ub 2048` `pp32768`** | 1,827.96 | — | **1,928.89 ± 1.18** | **+100.9 (+5.5%)** |
| **`tg256` (`HS=OFF`)** | 49.68 | — | **49.65 ± 0.08** | **0 regression** |

- **Verdict**: **PASS**.
