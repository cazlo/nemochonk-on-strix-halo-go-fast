# Wave 2A/2B MoE & Trunk (`wt-w2-moe` @ `fbbf88b21`) Clean Gate — Gorgon Halo (`gfx1151`, LPDDR5X-8533)

- **Tier 1 PPL (`wikitext-2`, 4c, `c=512`, `--requant-trunk-q4k --kv-unified`)**: `HLB=0` **`5.0921`** vs `HLB=1` **`5.0921`** (`diff = 0.0`, `-0.0190` better than `5.1111` baseline).

## 1. `llama-bench` (`-b 2048 -ub 2048 --requant-trunk-q4k 1 -r 3`)
| Config | `pp4096` (tok/s) | `pp16384` (tok/s) | `tg256` AR (tok/s) | Gain vs `v3-final` (`tg256`) |
|---|---:|---:|---:|---:|
| `rq4k=1, rq6k=0` (`Q8_0` head) | 1,243.70 ± 1.71 | 1,160.09 ± 0.35 | **48.49 ± 0.04** | +1.23% (vs `47.90`) |
| **`rq4k=1, rq6k=1` (`Q6_K` head)** | **1,341.76 ± 1.04** | **1,306.11 ± 0.51** | **52.58 ± 0.06** | **+5.54% (vs `49.82`, +65.6% vs Phase 0!)** |

## 2. `-np 1` Agentic Replay (`probabilistic`, `n_max=2`, `rq6k=1`, `0` GDP splits)
| Config | `code` Eval / Agg (Acc / Len) | `agentic_multiturn` Eval / Agg (Acc / Len) |
|---|---:|---:|
| `AR` | 47.25 / 45.62 | 46.99 / 42.51 |
| `d2t-32k-corpus-n2-rq6k` | 57.23 / 54.13 (42.9% / 1.86) | 67.31 / 57.25 (61.1% / 2.27) |
| **`d2t-48k-corpus-n2-rq6k`** | **60.72 / 57.34** (50.9% / 2.02) | **67.94 / 58.18** (**64.3% / 2.31**, +44.6% vs AR!) |

## 3. `-np 4, 8, 12` Continuous-Queue `AR` (`code`, `35s`, `0` GDP splits)
| `-np` | Per-Slot Eval tok/s | Agg Decode tok/s | Agg Wall tok/s | Delta vs `v3-final` |
|---:|---:|---:|---:|---:|
| 4 | 27.08 | 108.3 | 101.61 | -2.2% (vs `103.92`) |
| **8** | **19.34** | **154.7** | **143.58** | **+2.1% wall / +2.3% decode** (vs `140.69` / `151.2`) |
| 12 | 15.44 | 185.3 | 171.34 | -3.9% (vs `178.29`) |
