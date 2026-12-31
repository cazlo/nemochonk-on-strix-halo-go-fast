# NemoChonk Agentic Session Replay Benchmark

- **Timestamp (UTC)**: `20261231T074345Z`
- **Host**: Gorgon Halo
- **Model**: `NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf` (`--requant-trunk-q4k --kv-unified -b 2048 -ub 2048`)
- **Sampling**: `--temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.005 --reasoning-effort high` | MTP draft sampling: `--spec-draft-sampling probabilistic`

## Per-Category Comparison (`prose_thinking` vs `code` vs `agentic_multiturn`)

| Config | `-np` | Category | Eval tok/s (per-slot) | Agg Wall tok/s | Prefill tok/s | p95 TTFT (ms) | Draft Accept | Mean Len | Think / Content / Tool chunks | GDP 1-slot splits |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|---:|
| `AR` | 4 | `code` | **27.74** | **103.92** | 106.4 | 1264 | — | — | 4590 / 0 / 0 | 0 |
| `full262k-n2` | 4 | `code` | **28.84** | **105.82** | 133.4 | 1276 | 50.6% | 2.01 | 4587 / 0 / 0 | 0 |
| `d2t-48k-corpus-n2` | 4 | `code` | **28.91** | **108.33** | 130.2 | 1109 | 48.4% | 1.97 | 4592 / 0 / 0 | 0 |
| `AR` | 8 | `code` | **18.90** | **140.69** | 65.9 | 1817 | — | — | 6120 / 0 / 0 | 0 |
| `full262k-n2` | 8 | `code` | **17.88** | **131.67** | 84.0 | 2058 | 50.2% | 2.00 | 6125 / 0 / 0 | 0 |
| `d2t-48k-corpus-n2` | 8 | `code` | **17.70** | **130.98** | 78.5 | 2121 | 46.7% | 1.93 | 6123 / 0 / 0 | 0 |
| `AR` | 12 | `code` | **16.12** | **178.29** | 54.0 | 2395 | — | — | 9187 / 0 / 0 | 0 |
| `full262k-n2` | 12 | `code` | **13.92** | **146.96** | 56.1 | 2722 | 50.7% | 2.01 | 8802 / 0 / 0 | 0 |
| `d2t-48k-corpus-n2` | 12 | `code` | **13.56** | **144.28** | 63.9 | 2750 | 47.5% | 1.95 | 8798 / 0 / 0 | 0 |
| `AR` | 16 | `code` | **13.59** | **200.31** | 45.1 | 3013 | — | — | 12245 / 0 / 0 | 0 |
| `full262k-n2` | 16 | `code` | **13.56** | **151.74** | 48.1 | 2826 | 51.0% | 2.01 | 8418 / 0 / 0 | 0 |
| `d2t-48k-corpus-n2` | 16 | `code` | **14.54** | **154.35** | 43.1 | 2796 | 47.2% | 1.94 | 7658 / 0 / 0 | 0 |
