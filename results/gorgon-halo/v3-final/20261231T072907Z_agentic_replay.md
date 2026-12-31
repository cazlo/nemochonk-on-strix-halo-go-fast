# NemoChonk Agentic Session Replay Benchmark

- **Timestamp (UTC)**: `20261231T072907Z`
- **Host**: Gorgon Halo
- **Model**: `NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf` (`--requant-trunk-q4k --kv-unified -b 2048 -ub 2048`)
- **Sampling**: `--temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.005 --reasoning-effort high` | MTP draft sampling: `--spec-draft-sampling probabilistic`

## Per-Category Comparison (`prose_thinking` vs `code` vs `agentic_multiturn`)

| Config | `-np` | Category | Eval tok/s (per-slot) | Agg Wall tok/s | Prefill tok/s | p95 TTFT (ms) | Draft Accept | Mean Len | Think / Content / Tool chunks | GDP 1-slot splits |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|---:|
| `AR` | 1 | `prose_thinking` | **46.95** | **45.26** | 279.3 | 359 | — | — | 765 / 0 / 0 | 0 |
| `AR` | 1 | `code` | **46.97** | **45.27** | 292.7 | 376 | — | — | 766 / 0 / 0 | 0 |
| `AR` | 1 | `agentic_multiturn` | **46.86** | **42.42** | 433.4 | 575 | — | — | 717 / 0 / 35 | 0 |
| `full262k-n2` | 1 | `prose_thinking` | **55.37** | **52.33** | 235.2 | 504 | 48.0% | 1.97 | 766 / 0 / 0 | 0 |
| `full262k-n2` | 1 | `code` | **55.95** | **53.35** | 278.3 | 414 | 49.2% | 1.99 | 765 / 0 / 0 | 0 |
| `full262k-n2` | 1 | `agentic_multiturn` | **63.16** | **54.81** | 413.6 | 622 | 62.5% | 2.29 | 777 / 0 / 35 | 0 |
| `d2t-32k-corpus-n2` | 1 | `prose_thinking` | **57.72** | **54.57** | 235.3 | 502 | 44.4% | 1.89 | 766 / 0 / 0 | 0 |
| `d2t-32k-corpus-n2` | 1 | `code` | **59.00** | **56.09** | 278.2 | 412 | 46.4% | 1.93 | 765 / 0 / 0 | 0 |
| `d2t-32k-corpus-n2` | 1 | `agentic_multiturn` | **65.52** | **57.18** | 418.5 | 645 | 58.7% | 2.18 | 768 / 22 / 35 | 0 |
| `d2t-48k-corpus-n2` | 1 | `prose_thinking` | **56.61** | **53.48** | 235.7 | 502 | 43.9% | 1.88 | 766 / 0 / 0 | 0 |
| `d2t-48k-corpus-n2` | 1 | `code` | **61.36** | **58.22** | 278.2 | 412 | 51.6% | 2.03 | 765 / 0 / 0 | 0 |
| `d2t-48k-corpus-n2` | 1 | `agentic_multiturn` | **63.21** | **53.53** | 425.2 | 622 | 51.7% | 2.13 | 735 / 28 / 35 | 0 |
