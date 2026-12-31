# AGENTS.md — NemoChonk on Strix Halo (`gfx1151`)

Guide for AI agents working in `nemochonk-on-strix-halo-go-fast`.

## Repository Layout

- [README.md](README.md): Overview, verified Gorgon Halo & Strix Halo benchmark tables, and build/runtime quickstart.
- [patches/](patches/): Clean `git format-patch` series exported from upstream `ggml-org/llama.cpp` `master` @ `4a1463166` (`b13844`) through `nemochonk-v3-final`, plus [patches/SERIES.md](patches/SERIES.md).
- [docs/research/](docs/research/): Original architecture/optimization handoff spec ([nemochonk-95b-gfx1151-handoff-spec.md](docs/research/nemochonk-95b-gfx1151-handoff-spec.md)) and engineering findings/roofline report ([findings-and-roofline.md](docs/research/findings-and-roofline.md)).
- [scripts/](scripts/): Supply-chain provenance verifier ([scripts/verify_weights.py](scripts/verify_weights.py)) and corpus-ranked `d2t` MTP vocabulary trimmer.
- [bench/](bench/): 4-tier validation harness ([bench/bench_phase.py](bench/bench_phase.py)), sysfs noise telemetry ([bench/telemetry.py](bench/telemetry.py)), `rocprofv3` kernel-family parser ([bench/parse_rocprof.py](bench/parse_rocprof.py)), and continuous-queue multi-slot replay harness (`bench/replay/run_replay.py`).
- [results/](results/): Provenance receipts (`results/provenance/`), Gorgon Halo clean timing logs (`results/gorgon-halo/`), Strix Halo noisy-host verification logs (`results/strix-halo/`), and rolled-up summary ([results/SUMMARY.md](results/SUMMARY.md)).

## Target Hardware

| Host | APU / GPU | Memory | Role |
|---|---|---|---|
| **Gorgon Halo** | AMD Ryzen AI Max+ PRO 495 / Radeon 8065S (`gfx1151`, 40 CUs, wave32, 3000 MHz peak sclk, XDNA 2 NPU) | 184 GiB LPDDR5X-8533 (~273 GB/s theoretical, 96 GiB GPU-accessible) | Dedicated clean apples-to-apples timing & `rocprofv3` profiling |
| **Strix Halo** | AMD Strix Halo / Radeon 8060S (`gfx1151`, 40 CUs, wave32, 2900 MHz peak sclk) | 128 GiB LPDDR5X-8000 (125 GiB GTT + 512 MiB VRAM) | Shared/noisy development, compilation, `test-backend-ops`, and Tier 1/3/4 functional gates |

- Both hosts build/run inside rootless `podman` using `localhost/llama-hip-build:e5037f89c946` (ROCm 10.2.0, `HIPCXX=/opt/rocm/core-10.2/lib/llvm/bin/clang++`, HIP 7.17.26434, `rocprofv3` at `/opt/rocm/core-10.2/bin/rocprofv3`).
- Coordinate GPU usage so only **one** benchmark or `rocprofv3` trace runs at a time on Gorgon Halo.

## Hard Build & Runtime Rules

1. **HIP Target**: ALWAYS compile with `-DGGML_HIP=ON -DGPU_TARGETS=gfx1151` (**NEVER** `gfx11-generic`). Enable `-DGGML_HIP_EXPORT_METRICS=ON` to verify `VGPRs Spill: 0` and `SGPRs Spill: 0` on all custom kernels.
2. **No mmap**: ALWAYS run with `--no-mmap` on unified-memory Strix/Gorgon Halo APUs.
3. **Mandatory NemoChonk Runtime Flags**:
   ```bash
   --no-mmap --no-mmproj -ngl 99 -fa on -b 2048 -ub 2048 \
     --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.005 --reasoning-effort high
   ```
   - For MTP speculative decoding, ALWAYS include `--spec-type draft-mtp --spec-draft-sampling probabilistic --spec-draft-n-max 2 --spec-draft-p-min 0.0` (server default `greedy` draft sampling drops acceptance by ~10 points under `--temp 1.0`).
   - Use `--requant-trunk-q4k` (+ optional `--requant-head-q6k` for AR decode) and `--kv-unified` on Phase 1+. Keep `--kv-unified` **OFF** on Phase 0 (`4a1463166`).
   - Keep `LLAMA_IU4_PREFILL=0` (default) for lossless accuracy; `LLAMA_IU4_PREFILL=1` is opt-in only (`+4.6%` prefill at `+0.43` PPL).

## Supply-Chain Provenance Policy

**ONLY** download or load weights from trusted first-party / verified repositories:
- `mistralai/NemoChonk-Nano-95B-A7B-Preview`
- `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF`
- `ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF`

Before loading any GGUF or MTP drafter, run [scripts/verify_weights.py](scripts/verify_weights.py) to assert git-LFS SHA-256 + byte size, exact architecture dimensions (`dim=3072`, `block_count=40` + `blk.40` MTP, `n_routed_experts=512`, `latent=768`, `vocab_size=262144`), and plain-text `tokenizer.chat_template` integrity (`[TOOL_CALLS]`, `[ARGS]`, `[THINK]`):

```bash
python3 scripts/verify_weights.py \
  --repo unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF \
  --lfs-pointer /path/to/model.gguf.lfs \
  --dump-template results/provenance/chat_template.txt \
  --json-out results/provenance/provenance.json \
  /path/to/model.gguf
```

## Public Repo Hygiene

This is a **public** repository. NEVER commit:
- Private homelab hostnames, internal DNS names, or RFC 1918 LAN IPs — always refer to hardware by its **hardware class name** (**Gorgon Halo** for Ryzen AI Max+ PRO 495 / Radeon 8065S `gfx1151`, **Strix Halo** for Ryzen AI Max+ 395 / Radeon 8060S `gfx1151`).
- Personal home directory paths or private NAS mount points — always use generic placeholders (`$WORK_DIR`, `$MODEL_DIR`, `$DATASET_DIR`, `<host>`).
- Model weights (`.gguf`), compiled binaries, or temporary scratch logs.

## Isolated Worktree & Patch Workflow

- Keep upstream `llama.cpp` development in an isolated clone outside this repo (e.g., `$LLAMA_CPP_WORK/llama.cpp` tracking `ggml-org/llama.cpp` `master` @ `4a1463166`), using dedicated git worktrees (`wt-phase0`, `wt-phase1`, `wt-integrated`, `wt-prefill-boost`, etc.) for each phase/experiment.
- Never commit `.gguf` files, build directories, or temporary logs into this repository.
- After modifying `llama.cpp` commits, re-export [patches/](patches/) via `git format-patch 4a1463166..<tag>`, verify sequential `git am` tree-identity on a clean detached `4a1463166` worktree, and update [patches/SERIES.md](patches/SERIES.md).

## Standard Verification & Benchmark Commands

```bash
# 1. Op-level unit tests (inside ROCm 10.2 container)
./test-backend-ops test -b ROCm0 -o MUL_MAT,MUL_MAT_ID,GATED_DELTA_NET,FLASH_ATTN_EXT,LIGHTNING_INDEXER,TOP_K,HC_READ_RMS_NORM,HC_WRITE,NEMOCHONK_MOE_FUSED

# 2. Tier 1 async/sync PPL gate (must match within <= 0.01 PPL)
python3 bench/bench_phase.py --ssh-host <gorgon-halo-host> --phase v3-final --tier 1 \
  --bin-dir $WORK_DIR/v3-final/build/bin \
  --model $WORK_DIR/models/UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
  --ppl-file $WORK_DIR/datasets/wikitext-2-raw/wiki.test.raw

# 3. Tier 2 clean llama-bench + rocprofv3 kernel-family breakdown
python3 bench/bench_phase.py --ssh-host <gorgon-halo-host> --phase v3-final --tier 2 --repeats 3 --run-rocprof \
  --bin-dir $WORK_DIR/v3-final/build/bin \
  --model $WORK_DIR/models/UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf

# 4. Tier 3 continuous-queue multi-slot replay (-np 1, 4, 8, 12, 16)
python3 bench/replay/run_replay.py --ssh-host <gorgon-halo-host> \
  --bin-dir $WORK_DIR/v3-final/build/bin \
  --model $WORK_DIR/models/UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
  --np 12 --continuous-queue --queue-seconds 35 \
  --extra-args "--requant-trunk-q4k --kv-unified -b 2048 -ub 2048"
```
