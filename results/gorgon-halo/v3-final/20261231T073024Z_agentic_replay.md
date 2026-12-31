# NemoChonk Agentic Session Replay Benchmark

- **Timestamp (UTC)**: `20261231T073024Z`
- **Host**: Gorgon Halo
- **Model**: `NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf` (`--requant-trunk-q4k --kv-unified -b 2048 -ub 2048`)
- **Sampling**: `--temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.005 --reasoning-effort high` | MTP draft sampling: `--spec-draft-sampling probabilistic`

## Per-Category Comparison (`prose_thinking` vs `code` vs `agentic_multiturn`)

| Config | `-np` | Category | Eval tok/s (per-slot) | Agg Wall tok/s | Prefill tok/s | p95 TTFT (ms) | Draft Accept | Mean Len | Think / Content / Tool chunks | GDP 1-slot splits |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|---:|
| `d2t-32k-corpus-n2-rq6k` | 1 | `prose_thinking` | **59.78** | **56.40** | 236.1 | 500 | 45.4% | 1.91 | 766 / 0 / 0 | 0 |
| `d2t-32k-corpus-n2-rq6k` | 1 | `code` | **57.89** | **55.12** | 279.4 | 408 | 42.0% | 1.84 | 765 / 0 / 0 | 0 |
| `d2t-32k-corpus-n2-rq6k` | 1 | `agentic_multiturn` | **65.87** | **54.58** | 416.6 | 617 | 50.1% | 2.14 | 765 / 0 / 35 | 0 |
