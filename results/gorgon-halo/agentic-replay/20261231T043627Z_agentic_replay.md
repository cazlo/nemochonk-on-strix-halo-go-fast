# NemoChonk Agentic Session Replay Benchmark

- **Timestamp (UTC)**: `20261231T043627Z`
- **Host**: Gorgon Halo
- **Model**: `NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf` (`--requant-trunk-q4k --kv-unified -b 2048 -ub 2048`)
- **Sampling**: `--temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.005 --reasoning-effort high` | MTP draft sampling: `--spec-draft-sampling probabilistic`

## Per-Category Comparison (`prose_thinking` vs `code` vs `agentic_multiturn`)

| Config | `-np` | Category | Eval tok/s (per-slot) | Agg Wall tok/s | Prefill tok/s | p95 TTFT (ms) | Draft Accept | Mean Len | Think / Content / Tool chunks | GDP 1-slot splits |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|---:|
| `AR` | 1 | `prose_thinking` | **46.75** | **45.12** | 295.1 | 379 | — | — | 766 / 0 / 0 | 0 |
| `AR` | 1 | `code` | **46.80** | **45.34** | 342.7 | 328 | — | — | 766 / 0 / 0 | 0 |
| `AR` | 1 | `agentic_multiturn` | **46.64** | **42.83** | 476.4 | 536 | — | — | 772 / 0 / 35 | 0 |
| `d2t-32k-n2` | 1 | `prose_thinking` | **55.67** | **52.74** | 248.4 | 550 | 41.3% | 1.82 | 765 / 0 / 0 | 0 |
| `d2t-32k-n2` | 1 | `code` | **53.76** | **51.68** | 324.3 | 363 | 37.7% | 1.75 | 766 / 0 / 0 | 0 |
| `d2t-32k-n2` | 1 | `agentic_multiturn` | **62.81** | **53.76** | 454.5 | 583 | 49.5% | 2.08 | 781 / 0 / 35 | 0 |
| `full262k-n2` | 1 | `prose_thinking` | **54.20** | **51.43** | 248.5 | 545 | 46.3% | 1.93 | 766 / 0 / 0 | 0 |
| `full262k-n2` | 1 | `code` | **55.71** | **53.44** | 322.5 | 366 | 48.4% | 1.97 | 766 / 0 / 0 | 0 |
| `full262k-n2` | 1 | `agentic_multiturn` | **63.74** | **54.83** | 454.6 | 585 | 62.2% | 2.34 | 709 / 0 / 35 | 0 |
| `AR` | 4 | `prose_thinking` | **27.70** | **104.92** | 107.7 | 847 | — | — | 1532 / 0 / 0 | 0 |
| `AR` | 4 | `code` | **27.70** | **102.99** | 115.3 | 1123 | — | — | 1532 / 0 / 0 | 0 |
| `AR` | 4 | `agentic_multiturn` | **25.06** | **87.36** | 208.8 | 1291 | — | — | 1401 / 0 / 54 | 0 |
| `d2t-32k-n2` | 4 | `prose_thinking` | **27.96** | **100.12** | 89.7 | 1335 | 41.3% | 1.83 | 1532 / 0 / 0 | 0 |
| `d2t-32k-n2` | 4 | `code` | **27.95** | **100.44** | 104.6 | 1169 | 39.8% | 1.80 | 1532 / 0 / 0 | 0 |
| `d2t-32k-n2` | 4 | `agentic_multiturn` | **29.80** | **91.24** | 183.6 | 1317 | 49.9% | 2.08 | 1464 / 0 / 54 | 0 |
| `full262k-n2` | 4 | `prose_thinking` | **28.67** | **103.05** | 88.7 | 1339 | 47.6% | 1.95 | 1532 / 0 / 0 | 0 |
| `full262k-n2` | 4 | `code` | **31.16** | **113.24** | 104.3 | 1168 | 56.2% | 2.12 | 1532 / 0 / 0 | 0 |
| `full262k-n2` | 4 | `agentic_multiturn` | **29.30** | **95.19** | 178.1 | 1290 | 56.2% | 2.21 | 1563 / 19 / 54 | 0 |
