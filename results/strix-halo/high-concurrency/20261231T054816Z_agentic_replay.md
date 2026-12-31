# NemoChonk Agentic Session Replay Benchmark

- **Timestamp (UTC)**: `20261231T054816Z`
- **Host**: Strix Halo
- **Model**: `NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf` (`--requant-trunk-q4k --kv-unified -b 2048 -ub 2048`)
- **Sampling**: `--temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.005 --reasoning-effort high` | MTP draft sampling: `--spec-draft-sampling probabilistic`

## Per-Category Comparison (`prose_thinking` vs `code` vs `agentic_multiturn`)

| Config | `-np` | Category | Eval tok/s (per-slot) | Agg Wall tok/s | Prefill tok/s | p95 TTFT (ms) | Draft Accept | Mean Len | Think / Content / Tool chunks | GDP 1-slot splits |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|---:|
| `AR` | 1 | `code` | **44.35** | **42.87** | 299.0 | 378 | — | — | 766 / 0 / 0 | 0 |
| `full262k-n2` | 1 | `code` | **54.40** | **51.12** | 240.5 | 668 | 49.5% | 2.00 | 767 / 0 / 0 | 0 |
| `AR` | 4 | `code` | **26.89** | **100.68** | 90.8 | 1189 | — | — | 3061 / 0 / 0 | 0 |
| `full262k-n2` | 4 | `code` | **28.76** | **106.05** | 124.4 | 1473 | 50.6% | 2.01 | 4595 / 0 / 0 | 0 |
| `AR` | 8 | `code` | **18.07** | **135.42** | 70.6 | 1723 | — | — | 6125 / 0 / 0 | 0 |
| `full262k-n2` | 8 | `code` | **18.46** | **132.89** | 74.1 | 2365 | 51.0% | 2.02 | 6122 / 0 / 0 | 0 |
