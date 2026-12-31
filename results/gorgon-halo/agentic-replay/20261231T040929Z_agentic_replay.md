# NemoChonk Agentic Session Replay Benchmark

- **Timestamp (UTC)**: `20261231T040929Z`
- **Host**: Gorgon Halo
- **Model**: `NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf` (`--requant-trunk-q4k --kv-unified -b 2048 -ub 2048`)
- **Sampling**: `--temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.005 --reasoning-effort high`

## Per-Category Comparison (`prose_thinking` vs `code` vs `agentic_multiturn`)

| Config | `-np` | Category | Eval tok/s (per-slot) | Agg Wall tok/s | Prefill tok/s | p95 TTFT (ms) | Draft Accept | Mean Len | Think / Content / Tool chunks | GDP 1-slot splits |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|---:|
| `AR` | 1 | `prose_thinking` | **46.80** | **45.18** | 295.3 | 377 | — | — | 766 / 0 / 0 | 0 |
| `AR` | 1 | `code` | **46.83** | **45.38** | 344.9 | 326 | — | — | 766 / 0 / 0 | 0 |
| `AR` | 1 | `agentic_multiturn` | **46.71** | **42.88** | 477.2 | 539 | — | — | 772 / 0 / 35 | 0 |
| `full262k-n3` | 1 | `prose_thinking` | **44.39** | **42.49** | 246.2 | 562 | 28.5% | 1.85 | 766 / 0 / 0 | 0 |
| `full262k-n3` | 1 | `code` | **48.59** | **46.86** | 319.5 | 377 | 34.1% | 2.02 | 766 / 0 / 0 | 0 |
| `full262k-n3` | 1 | `agentic_multiturn` | **55.76** | **47.37** | 456.0 | 597 | 40.8% | 2.37 | 719 / 25 / 35 | 0 |
| `d2t-32k-n2` | 1 | `prose_thinking` | **54.62** | **51.69** | 248.3 | 548 | 39.3% | 1.79 | 766 / 0 / 0 | 0 |
| `d2t-32k-n2` | 1 | `code` | **53.42** | **51.31** | 323.5 | 360 | 36.8% | 1.74 | 766 / 0 / 0 | 0 |
| `d2t-32k-n2` | 1 | `agentic_multiturn` | **60.21** | **51.63** | 458.4 | 583 | 46.1% | 2.00 | 712 / 23 / 35 | 0 |
| `AR` | 4 | `prose_thinking` | **27.72** | **104.88** | 106.9 | 854 | — | — | 1532 / 0 / 0 | 0 |
| `AR` | 4 | `code` | **27.69** | **103.01** | 115.4 | 1116 | — | — | 1530 / 0 / 0 | 0 |
| `AR` | 4 | `agentic_multiturn` | **25.10** | **87.49** | 209.2 | 1270 | — | — | 1404 / 0 / 54 | 0 |
| `full262k-n3` | 4 | `prose_thinking` | **25.39** | **88.29** | 81.8 | 1412 | 31.6% | 1.95 | 1532 / 0 / 0 | 0 |
| `full262k-n3` | 4 | `code` | **26.16** | **96.10** | 103.0 | 1195 | 34.8% | 2.03 | 1531 / 0 / 0 | 0 |
| `full262k-n3` | 4 | `agentic_multiturn` | **27.14** | **81.68** | 194.8 | 1332 | 38.0% | 2.43 | 1395 / 23 / 54 | 0 |
| `d2t-32k-n2` | 4 | `prose_thinking` | **27.00** | **93.84** | 74.5 | 1232 | 35.7% | 1.72 | 1532 / 0 / 0 | 0 |
| `d2t-32k-n2` | 4 | `code` | **27.00** | **95.52** | 104.7 | 1176 | 36.5% | 1.74 | 1532 / 0 / 0 | 0 |
| `d2t-32k-n2` | 4 | `agentic_multiturn` | **26.19** | **84.04** | 198.2 | 1325 | 40.5% | 1.92 | 1410 / 12 / 54 | 0 |
