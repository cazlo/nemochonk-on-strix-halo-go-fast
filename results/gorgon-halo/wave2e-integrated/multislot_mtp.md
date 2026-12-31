# Wave 2E Integrated (`nemochonk-w2e-integrated` @ `d8f7472e6`) Multi-Slot AR vs MTP-2 Sweep — Gorgon Halo (`gfx1151`, 100% Idle)

Continuous-queue 35s sweep (`--requant-trunk-q4k --kv-unified --load-mode none --no-mmproj -ngl 99 -fa on -b 4096 -ub 4096`, lossless `Q8_0` head, `--temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.005 --reasoning-effort high`, `--spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-p-min 0.0 --spec-draft-sampling probabilistic`). **0 1-slot GDP ubatch splits across all runs.**

| `-np` | Config | Category | Per-Slot Eval tok/s | Agg Decode tok/s | Agg Wall tok/s | Draft Accept / Mean Len | p95 TTFT | vs Same-`-np` AR |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| **4** | `AR` (baseline) | `code` | 32.98 | 131.91 | 121.82 | — | — | — |
| **4** | **`d2t-48k-corpus-n2`** | **`code`** | **34.65** | **138.61** | **127.84** | 52.0% / 2.04 | **558.7 ms** | **+5.1% dec / +4.9% wall** |
| **4** | **`d2t-48k-corpus-n2`** | **`agentic_multiturn`** | **36.48** | **145.92** | **131.15** | 60.4% / 2.21 | 997.0 ms | **+10.6% dec / +7.7% wall** |
| **4** | `full262k-n2` | `code` | 33.69 | 134.77 | 124.81 | 53.4% / 2.07 | 562.2 ms | +2.2% dec / +2.5% wall |
| **4** | `full262k-n2` | `agentic_multiturn` | 35.04 | 140.16 | 126.96 | 60.8% / 2.22 | 1002.5 ms | +6.3% dec / +4.2% wall |
| **8** | **`AR` (winner)** | **`code`** | **24.53** | **196.24** | **179.75** | — | — | — |
| **8** | `d2t-48k-corpus-n2` | `code` | 21.05 | 168.42 | 155.93 | 51.5% / 2.02 | 807.9 ms | -14.2% dec / -13.3% wall *(+19.1% vs `v3-final` MTP)* |
| **8** | `full262k-n2` | `code` | 20.79 | 166.32 | 153.25 | 51.8% / 2.03 | 807.8 ms | -15.2% dec / -14.7% wall |
| **12** | **`AR` (winner)** | **`code`** | **20.05** | **240.57** | **218.78** | — | — | — |
| **12** | `d2t-48k-corpus-n2` | `code` | 17.19 | 206.22 | 177.68 | 52.3% / 2.03 | 1120.7 ms | -14.3% dec / -18.8% wall *(+23.1% vs `v3-final` MTP)* |

## Production Crossover Takeaway
- **`-np 1..4`**: **`d2t-48k-corpus-n2` (`probabilistic`)** wins decisively (`71.50 eval` at `-np 1`, **`145.92 agg decode / 131.15 agg wall`** at `-np 4 agentic_multiturn`, **`138.61 / 127.84`** at `-np 4 code`), keeping verify batch `M = 4 * 3 = 12 <= 16` inside the fast `W1`-repacked grouped MoE path while beating `full262k-n2` by +2.4%..+3.3%.
- **`-np >= 8`**: **Pure `AR`** wins by +14%..+19% (`196.24` at `-np 8`, `240.57` at `-np 12`, `272.80 agg decode / 247.36 agg wall` at `-np 16`) because `M = 24..36` MTP verify touches more unique experts out of 512 per step than AR `M = 8..12`.
