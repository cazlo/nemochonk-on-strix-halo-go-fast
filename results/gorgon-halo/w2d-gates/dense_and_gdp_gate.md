# Wave 2D Individual Worktree Gates (`wt-w2d-dense-prefill` & `wt-w2d-gdp-epilogue`) — Gorgon Halo (`gfx1151`, 100% Idle)

Baseline: `wt-w2-integrated` (`8e30e271c`), `-b 2048 -ub 2048 -fa 1 -ngl 99 -lm none --requant-trunk-q4k` (`pp4096=1,383.95`, `pp16384=1,359.58`, `pp32768=1,331.15`, `tg256 HS=OFF=49.57`, PPL=`5.0970`).

| Worktree / Commit | PPL (`HLB=0/1`, `diff`) | `pp4096` (`rq4k=1`) | `pp16384` (`rq4k=1`) | `pp32768` (`rq4k=1`) | `tg256` (`HS=OFF`) | Verdict |
|---|---|---:|---:|---:|---:|---|
| Baseline (`8e30e271c`) | `5.0970` (`0.0`) | 1,383.95 | 1,359.58 | 1,331.15 | 49.57 | — |
| **`wt-w2d-gdp-epilogue` (`88a9597e1`)** | **`5.0979` (`0.0`)** | **1,392.78 ± 3.35** (+8.8) | **1,370.35 ± 1.05** (+10.8) | **1,339.44 ± 0.38** (+8.3) | 49.53 ± 0.10 | **PASS** |
| **`wt-w2d-dense-prefill` (`560507e5e`)** | **`5.0936` (`0.0`)** | 1,383.85 ± 0.81 | **1,383.08 ± 0.66** (+23.5) | **1,346.81 ± 0.65** (+15.7) | **49.69 ± 0.06** (+0.12) | **CONDITIONAL PASS*** |

*\*Note on `wt-w2d-dense-prefill` (`rq4k=0`, `Q8_0` trunk `pp4096`): `GGML_DISABLE_DENSE_PREFILL_WMMA=1` (OFF) = `1,356.66 ± 1.46` vs `0` (ON) = `1,327.60 ± 0.36` (**-29.1 tok/s / -2.14% regression** on `Q8_0` trunk). `Q4_K` trunk + vectorized `HC` is a clear win (`pp16384` hits **99.94% of `pp4096`**); recommend gating `Q8_0` path off (or tuning) if `rq4k=0` is used.*
