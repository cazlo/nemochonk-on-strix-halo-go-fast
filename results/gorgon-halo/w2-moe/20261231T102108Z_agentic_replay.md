# NemoChonk Agentic Session Replay Benchmark

- **Timestamp (UTC)**: `20261231T102108Z`
- **Host**: `gorgon-halo`
- **Model**: `NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf` (`--requant-trunk-q4k --kv-unified -b 2048 -ub 2048`)
- **Sampling**: `--temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.005 --reasoning-effort high` | MTP draft sampling: `--spec-draft-sampling probabilistic`

## Per-Category Comparison (`prose_thinking` vs `code` vs `agentic_multiturn`)

| Config | `-np` | Category | Eval tok/s (per-slot) | Agg Wall tok/s | Prefill tok/s | p95 TTFT (ms) | Draft Accept | Mean Len | Think / Content / Tool chunks | GDP 1-slot splits |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|---:|
| `AR` | 4 | `code` | **27.08** | **101.61** | 106.0 | 1272 | — | — | 4592 / 0 / 0 | 0 |
| `AR` | 8 | `code` | **19.34** | **143.58** | 67.5 | 1874 | — | — | 6124 / 0 / 0 | 0 |
| `AR` | 12 | `code` | **15.44** | **171.34** | 53.4 | 2478 | — | — | 9182 / 0 / 0 | 0 |
