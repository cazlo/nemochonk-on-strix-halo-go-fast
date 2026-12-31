# NemoChonk Agentic Session Replay Benchmark

- **Timestamp (UTC)**: `20261231T065723Z`
- **Host**: Strix Halo
- **Model**: `NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf` (`--requant-trunk-q4k --kv-unified -b 2048 -ub 2048`)
- **Sampling**: `--temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.005 --reasoning-effort high` | MTP draft sampling: `--spec-draft-sampling probabilistic`

## Per-Category Comparison (`prose_thinking` vs `code` vs `agentic_multiturn`)

| Config | `-np` | Category | Eval tok/s (per-slot) | Agg Wall tok/s | Prefill tok/s | p95 TTFT (ms) | Draft Accept | Mean Len | Think / Content / Tool chunks | GDP 1-slot splits |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|---:|
| `AR` | 8 | `code` | **17.99** | **133.34** | 58.5 | 1932 | — | — | 6123 / 0 / 0 | 0 |
| `full262k-n2` | 8 | `code` | **17.32** | **125.11** | 74.2 | 2259 | 51.6% | 2.03 | 6124 / 0 / 0 | 0 |
| `AR` | 12 | `code` | **15.39** | **169.72** | 49.8 | 2470 | — | — | 9187 / 0 / 0 | 0 |
| `full262k-n2` | 12 | `code` | **15.77** | **128.90** | 46.2 | 3111 | 50.2% | 2.00 | 4978 / 0 / 0 | 0 |
