# NemoChonk Agentic Session Replay Benchmark

- **Timestamp (UTC)**: `20261231T053319Z`
- **Host**: Strix Halo
- **Model**: `NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf` (`--requant-trunk-q4k --kv-unified -b 2048 -ub 2048`)
- **Sampling**: `--temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.005 --reasoning-effort high` | MTP draft sampling: `--spec-draft-sampling probabilistic`

## Per-Category Comparison (`prose_thinking` vs `code` vs `agentic_multiturn`)

| Config | `-np` | Category | Eval tok/s (per-slot) | Agg Wall tok/s | Prefill tok/s | p95 TTFT (ms) | Draft Accept | Mean Len | Think / Content / Tool chunks | GDP 1-slot splits |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|---:|
| `AR` | 12 | `code` | **16.07** | **178.24** | 58.5 | 2518 | — | — | 9188 / 0 / 0 | 0 |
| `full262k-n2` | 12 | `code` | **14.39** | **158.82** | 70.8 | 2317 | 50.6% | 2.00 | 9188 / 0 / 0 | 0 |
