# NemoChonk Agentic Session Replay Benchmark

- **Timestamp (UTC)**: `20261231T103525Z`
- **Host**: `gorgon-halo`
- **Model**: `NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf` (`--requant-trunk-q4k --kv-unified -b 2048 -ub 2048`)
- **Sampling**: `--temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.005 --reasoning-effort high` | MTP draft sampling: `--spec-draft-sampling probabilistic`

## Per-Category Comparison (`prose_thinking` vs `code` vs `agentic_multiturn`)

| Config | `-np` | Category | Eval tok/s (per-slot) | Agg Wall tok/s | Prefill tok/s | p95 TTFT (ms) | Draft Accept | Mean Len | Think / Content / Tool chunks | GDP 1-slot splits |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|---:|
| `AR` | 1 | `code` | **45.60** | **44.08** | 303.0 | 351 | — | — | 765 / 0 / 0 | 0 |
| `AR` | 1 | `agentic_multiturn` | **45.33** | **41.16** | 433.6 | 587 | — | — | 718 / 25 / 35 | 0 |
| `d2t-48k-corpus-n2` | 1 | `code` | **55.49** | **52.56** | 253.2 | 478 | 43.3% | 1.87 | 766 / 0 / 0 | 0 |
| `d2t-48k-corpus-n2` | 1 | `agentic_multiturn` | **62.09** | **53.39** | 414.5 | 626 | 55.0% | 2.15 | 758 / 17 / 35 | 0 |
