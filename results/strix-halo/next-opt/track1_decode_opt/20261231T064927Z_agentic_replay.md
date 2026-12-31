# NemoChonk Agentic Session Replay Benchmark

- **Timestamp (UTC)**: `20261231T064927Z`
- **Host**: Strix Halo
- **Model**: `NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf` (`--requant-trunk-q4k --kv-unified -b 2048 -ub 2048`)
- **Sampling**: `--temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.005 --reasoning-effort high` | MTP draft sampling: `--spec-draft-sampling probabilistic`

## Per-Category Comparison (`prose_thinking` vs `code` vs `agentic_multiturn`)

| Config | `-np` | Category | Eval tok/s (per-slot) | Agg Wall tok/s | Prefill tok/s | p95 TTFT (ms) | Draft Accept | Mean Len | Think / Content / Tool chunks | GDP 1-slot splits |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|---:|
| `full262k-n2` | 1 | `prose_thinking` | **50.95** | **47.51** | 205.7 | 786 | 48.2% | 1.98 | 766 / 0 / 0 | 0 |
| `full262k-n2` | 1 | `code` | **50.94** | **49.01** | 300.4 | 398 | 47.9% | 1.96 | 766 / 0 / 0 | 0 |
| `full262k-n2` | 1 | `agentic_multiturn` | **58.91** | **50.08** | 349.5 | 844 | 62.8% | 2.30 | 774 / 0 / 35 | 0 |
| `d2t-32k-corpus-n2` | 1 | `prose_thinking` | **52.67** | **49.35** | 212.3 | 825 | 45.3% | 1.91 | 766 / 0 / 0 | 0 |
| `d2t-32k-corpus-n2` | 1 | `code` | **50.98** | **48.97** | 295.8 | 391 | 39.5% | 1.78 | 766 / 0 / 0 | 0 |
| `d2t-32k-corpus-n2` | 1 | `agentic_multiturn` | **62.13** | **52.69** | 383.4 | 695 | 59.6% | 2.25 | 721 / 23 / 35 | 0 |
| `d2t-48k-corpus-n2` | 1 | `prose_thinking` | **53.14** | **49.01** | 203.7 | 1013 | 42.0% | 1.84 | 766 / 0 / 0 | 0 |
| `d2t-48k-corpus-n2` | 1 | `code` | **53.78** | **51.36** | 275.2 | 473 | 41.8% | 1.83 | 766 / 0 / 0 | 0 |
| `d2t-48k-corpus-n2` | 1 | `agentic_multiturn` | **43.30** | **30.00** | 366.4 | 810 | 61.5% | 2.28 | 716 / 24 / 35 | 0 |
| `full262k-n2` | 4 | `prose_thinking` | **29.28** | **101.61** | 71.3 | 1673 | 48.6% | 1.97 | 1532 / 0 / 0 | 0 |
| `full262k-n2` | 4 | `code` | **30.05** | **107.79** | 93.5 | 1198 | 50.3% | 2.00 | 1530 / 0 / 0 | 0 |
| `full262k-n2` | 4 | `agentic_multiturn` | **29.53** | **94.45** | 195.6 | 1262 | 57.5% | 2.29 | 1461 / 0 / 54 | 0 |
| `d2t-32k-corpus-n2` | 4 | `prose_thinking` | **25.68** | **90.62** | 52.8 | 1701 | 47.2% | 1.94 | 1532 / 0 / 0 | 0 |
| `d2t-32k-corpus-n2` | 4 | `code` | **12.48** | **46.40** | 97.7 | 1184 | 49.6% | 2.00 | 1531 / 0 / 0 | 0 |
| `d2t-32k-corpus-n2` | 4 | `agentic_multiturn` | **16.17** | **36.92** | 69.5 | 9951 | 56.3% | 2.19 | 1449 / 25 / 54 | 0 |
| `d2t-48k-corpus-n2` | 4 | `prose_thinking` | **20.19** | **45.36** | 6.2 | 13971 | 50.7% | 2.02 | 1532 / 0 / 0 | 0 |
| `d2t-48k-corpus-n2` | 4 | `code` | **27.36** | **87.30** | 39.3 | 3349 | 49.0% | 1.98 | 1532 / 0 / 0 | 0 |
| `d2t-48k-corpus-n2` | 4 | `agentic_multiturn` | **31.14** | **101.09** | 184.9 | 1209 | 58.3% | 2.25 | 1488 / 0 / 54 | 0 |
