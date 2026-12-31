# Strix Halo Current-State Performance Snapshot (`nemochonk-high-concurrency` @ `56ee60c5f`)

- **Host**: Strix Halo (`<host-ip>`, Radeon 8060S `gfx1151`, 128 GiB GTT, LPDDR5X-8000, `sclk` max 2900 MHz, DPM `auto`)
- **Noise / Telemetry Context**: Pre-run `loadavg_1m=0.29`, `gpu_busy=0%`, `kfd_procs=0`; post-run `loadavg_1m=2.70`, `gpu_busy=14%`, `kfd_procs=0` (unusually quiet window on shared host, zero competing KFD compute jobs).
- **Model**: `NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL` (+ `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf`)
- **Build**: `strix-halo:~/nemochonk-work/high-concurrency/build/bin` (`56ee60c5f`)

## 1. `llama-bench` (`-b 2048 -ub 2048 -fa 1 -ngl 99 -lm none -r 3`)

| Benchmark | Phase 0 on Strix Halo (`4a1463166`, `-ub 512`, `Q8_0`) | `56ee60c5f` `Q8_0` (`rq4k=0`) | **`56ee60c5f` `--requant-trunk-q4k` (`rq4k=1`)** | Gain vs Phase 0 (Strix Halo) |
|---|---:|---:|---:|---:|
| **`pp4096`** | 831.2 | 1,203.45 ± 4.99 | **1,216.79 ± 1.93** | **+46.4%** |
| **`pp16384`** | 750.9 | 1,147.77 ± 1.14 | **1,150.83 ± 1.32** | **+53.3%** |
| **`tg256` AR** | 30.43 | 35.16 ± 0.01 | **45.95 ± 0.05** | **+51.0%** |

## 2. Continuous-Queue Agentic Code Replay (`--requant-trunk-q4k --kv-unified -b 2048 -ub 2048`, `--temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.005 --reasoning-effort high`, `--spec-draft-sampling probabilistic`, `0` GDP 1-slot splits)

| Config | `-np` | Per-Slot Eval tok/s | Agg Decode tok/s | Agg Wall tok/s | p95 TTFT (ms) | Draft Accept / Mean Len |
|---|---:|---:|---:|---:|---:|---:|
| `AR` | 1 | 44.35 | 44.4 | 42.87 | 378 | — |
| **`full262k-n2` (prob)** | **1** | **54.40 (+22.7%)** | **54.4** | **51.12 (+19.2%)** | 668 | 49.5% / 2.00 |
| `AR` | 4 | 26.89 | 107.6 | 100.68 | 1,189 | — |
| **`full262k-n2` (prob)** | **4** | **28.76 (+7.0%)** | **115.0** | **106.05 (+5.3%)** | 1,473 | 50.6% / 2.01 |
| **`AR`** | **8** | 18.07 | 144.6 | **135.42** | 1,723 | — |
| `full262k-n2` (prob) | 8 | **18.46 (+2.2%)** | **147.7** | 132.89 | 2,365 | 51.0% / 2.02 |
| **`AR`** *(from #109)* | **12** | **16.07** | **192.8** | **178.24** | 2,518 | — |
| `full262k-n2` (prob) *(from #109)* | 12 | 14.39 | 172.7 | 158.82 | 2,317 | 50.6% / 2.00 |
