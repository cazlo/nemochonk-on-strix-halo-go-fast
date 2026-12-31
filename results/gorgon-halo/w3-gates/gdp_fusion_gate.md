# Wave 3 GDP Fusion Gate (`wt-w3-gdp-fusion` @ `8f8e8fd73`) — Gorgon Halo (`gfx1151`)

- **Tier 1 PPL (`wikitext-2`, 4c, `c=512`, `--requant-trunk-q4k --kv-unified`)**: `HLB=0` **`5.1035 ± 0.38946`** vs `HLB=1` **`5.1035 ± 0.38946`** (`diff = 0.0000` bit-exact).
- **Clean `llama-bench` (`rq4k=1`, lossless `Q8_0` head, `-fa 1 -ngl 99 -lm none -r 2`)**:

| Benchmark | `w2e-integrated` (`d8f7472e6`) | **`w3-gdp-fusion` (`8f8e8fd73`)** | Gain vs Wave 2E / Phase 0 |
|---|---:|---:|---:|
| **`-ub 4096` `pp4096`** | 2,071.40 | **2,249.12 ± 4.19** | **+177.7 (+8.6%) / 2.65x Phase 0** |
| **`-ub 4096` `pp16384`** | 2,038.10 | **2,214.02 ± 0.52** | **+175.9 (+8.6%) / 2.75x Phase 0** (`98.4%` of `pp4096`) |
| **`-ub 4096` `pp32768`** | 1,977.78 | **2,138.27** *(clean sample)* | **+160.5 (+8.1%) / 2.87x Phase 0** |
| **`-ub 2048` `pp4096`** | 1,936.72 | **2,094.89 ± 0.97** | **+158.2 (+8.2%)** |
| **`tg256` (`HS=OFF`)** | 49.68 | **49.89 ± 0.05** | **+0.21 (+0.4%, 0 regression)** |

- **Verdict**: **PASS**.
