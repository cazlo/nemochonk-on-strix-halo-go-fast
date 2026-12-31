# NemoChonk Agentic Session Replay Benchmark

- **Timestamp (UTC)**: `20261231T101801Z`
- **Host**: `gorgon-halo`
- **Model**: `NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf` (`--requant-trunk-q4k --kv-unified -b 2048 -ub 2048`)
- **Sampling**: `--temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.005 --reasoning-effort high` | MTP draft sampling: `--spec-draft-sampling probabilistic`

## Per-Category Comparison (`prose_thinking` vs `code` vs `agentic_multiturn`)

| Config | `-np` | Category | Eval tok/s (per-slot) | Agg Wall tok/s | Prefill tok/s | p95 TTFT (ms) | Draft Accept | Mean Len | Think / Content / Tool chunks | GDP 1-slot splits |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|---:|
| `AR` | 1 | `code` | **47.25** | **45.62** | 304.3 | 351 | — | — | 765 / 0 / 0 | 0 |
| `AR` | 1 | `agentic_multiturn` | **46.99** | **42.51** | 435.2 | 581 | — | — | 719 / 25 / 35 | 0 |
| `d2t-32k-corpus-n2-rq6k` | 1 | `code` | **57.23** | **54.13** | 254.7 | 476 | 42.9% | 1.86 | 765 / 0 / 0 | 0 |
| `d2t-32k-corpus-n2-rq6k` | 1 | `agentic_multiturn` | **67.31** | **57.25** | 411.7 | 621 | 61.1% | 2.27 | 714 / 0 / 35 | 0 |
| `d2t-48k-corpus-n2-rq6k` | 1 | `code` | **60.72** | **57.34** | 252.8 | 483 | 50.9% | 2.02 | 766 / 0 / 0 | 0 |
| `d2t-48k-corpus-n2-rq6k` | 1 | `agentic_multiturn` | **67.94** | **58.18** | 409.2 | 624 | 64.3% | 2.31 | 751 / 0 / 35 | 0 |
