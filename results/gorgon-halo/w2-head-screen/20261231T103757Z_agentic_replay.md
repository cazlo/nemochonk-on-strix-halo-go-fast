# NemoChonk Agentic Session Replay Benchmark

- **Timestamp (UTC)**: `20261231T103757Z`
- **Host**: `gorgon-halo`
- **Model**: `NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf` (`--requant-trunk-q4k --kv-unified -b 2048 -ub 2048`)
- **Sampling**: `--temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.005 --reasoning-effort high` | MTP draft sampling: `--spec-draft-sampling probabilistic`

## Per-Category Comparison (`prose_thinking` vs `code` vs `agentic_multiturn`)

| Config | `-np` | Category | Eval tok/s (per-slot) | Agg Wall tok/s | Prefill tok/s | p95 TTFT (ms) | Draft Accept | Mean Len | Think / Content / Tool chunks | GDP 1-slot splits |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|---:|
| `AR` | 1 | `code` | **49.32** | **47.55** | 305.1 | 350 | — | — | 765 / 0 / 0 | 0 |
| `AR` | 1 | `agentic_multiturn` | **48.98** | **44.09** | 430.6 | 579 | — | — | 716 / 0 / 35 | 0 |
| `d2t-48k-corpus-n2` | 1 | `code` | **58.83** | **55.66** | 252.5 | 480 | 45.6% | 1.92 | 766 / 0 / 0 | 0 |
| `d2t-48k-corpus-n2` | 1 | `agentic_multiturn` | **66.77** | **57.08** | 411.7 | 621 | 59.6% | 2.24 | 728 / 0 / 35 | 0 |
