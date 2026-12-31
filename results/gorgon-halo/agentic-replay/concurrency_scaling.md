# NemoChonk Concurrency Scaling Sweep (Gorgon Halo, `8fc4b357c`, `code` workload)

- **Flags**: `--requant-trunk-q4k --kv-unified --load-mode none --no-mmproj -ngl 99 -fa on -b 2048 -ub 2048`
- **Sampling**: `--temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.005 --reasoning-effort high`
- **MTP**: `full262k-n2` (`mtp-Q8_0.gguf` with Q4_K drafter head, `--spec-draft-n-max 2 --spec-draft-sampling probabilistic --spec-draft-p-min 0.0`)

| Config | `-np` | Eval tok/s (per-slot) | Agg Decode tok/s | Agg Wall tok/s | p95 TTFT (ms) | Draft Accept | Mean Len | GDP 1-slot splits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `AR` | 4 | **27.56** | **110.2** | **103.28** | 1036 | — | — | 0 |
| `AR` | 6 | **21.69** | **130.1** | **122.04** | 1279 | — | — | 0 |
| `AR` | 8 | **18.03** | **144.2** | **134.81** | 1645 | — | — | 0 |
| `AR` | 12 | **14.83** | **178.0** | **166.85** | 1876 | — | — | 0 |
| `AR` | 16 | **12.71** | **203.4** | **189.88** | 2299 | — | — | 0 |
| `full262k-n2` | 4 | **29.80** | **119.2** | **108.47** | 1121 | 49.3% | 1.98 | 0 |
| `full262k-n2` | 6 | **23.64** | **141.8** | **125.35** | 1569 | 51.4% | 2.02 | 0 |
| `full262k-n2` | 8 | **20.48** | **163.8** | **147.24** | 1765 | 54.1% | 2.08 | 0 |
| `full262k-n2` | 12 | **15.95** | **191.4** | **167.28** | 2139 | 50.9% | 2.02 | 0 |
