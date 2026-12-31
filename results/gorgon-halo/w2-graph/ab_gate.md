# Wave 2A Graph / Loader (`wt-w2-graph` @ `7faab4aef`) Clean A/B Gate — Gorgon Halo (`gfx1151`, LPDDR5X-8533)

- **Tier 1 PPL Gate (`wikitext-2`, 4 chunks, `c=512`, `--requant-trunk-q4k --kv-unified`)**:
  - `HIP_LAUNCH_BLOCKING=0`: **`5.0992 ± 0.38830`** (1.96s/pass)
  - `HIP_LAUNCH_BLOCKING=1`: **`5.0992 ± 0.38830`** (2.15s/pass)
  - **`diff = 0.0000`** (PASS)

- **Clean Zero-Overlap `llama-bench` A/B (`-b 2048 -ub 2048 --requant-trunk-q4k 1 -fa 1 -ngl 99 -lm none -r 3`, `Q8_0` LM head)**:

| Benchmark | `OFF` (`LLAMA_ROUTER_BF16=0 LLAMA_GDP_CONCAT=0`) | **`ON` (`7faab4aef` default)** | Gain vs `OFF` | Gain vs Phase 0 (`4a1463166`) |
|---|---:|---:|---:|---:|
| **`pp4096`** | 1,316.33 ± 1.37 | **1,423.66 ± 5.50** | **+8.15%** | **+67.6%** |
| **`pp16384`** | 1,227.11 ± 0.48 | **1,324.31 ± 1.75** | **+7.92%** | **+64.2%** |
| **`pp32768`** | 1,142.44 ± 0.27 | **1,210.17 ± 13.28** | **+5.93%** | **+62.7%** |
| **`tg256` AR** | 47.87 ± 0.06 | **50.61 ± 0.06** | **+5.72%** | **+59.4%** |
