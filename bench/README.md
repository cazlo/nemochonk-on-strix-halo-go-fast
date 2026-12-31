# NemoChonk Verification & Benchmark Harness

Tools in this repository for supply-chain provenance enforcement and 4-tier validation on Strix Halo (RDNA 3.5 / `gfx1151`), structured so results in `results/<phase>/` are ready for clean apples-to-apples re-runs once Gorgon Halo opens up.

## 1. Supply-Chain Provenance Verification

Before loading any NemoChonk GGUF (or standalone MTP drafter), verify its repo allowlist, git-LFS SHA-256 + byte size, exact architecture dimensions (`dim=3072`, `44 trunk + 1 MTP / 72 sublayers`, `n_routed_experts=512`, `latent=768`, `vocab_size=262144`), and plain-text `tokenizer.chat_template`:

```bash
python3 scripts/verify_weights.py \
  --repo unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF \
  --lfs-pointer /path/to/model.gguf.pointer \
  --dump-template results/phase0/chat_template.txt \
  --json-out results/phase0/provenance.json \
  $MODEL_DIR/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL.gguf
```

## 2. Live Noise Telemetry Check

```bash
python3 bench/telemetry.py --ssh-host <strix-halo-host>
```

## 3. 4-Tier Validation Matrix (`bench/bench_phase.py`)

Mandatory runtime flags enforced automatically:
`--no-mmap --no-mmproj -ngl 99 -fa on --min-p 0.005 --temp 1.0 --top-p 1.0 --top-k 0 --reasoning-effort high`
(`--kv-unified` is forced OFF in `phase0` and opt-in for `phase1+`).

Examples:

```bash
# Tier 1: test-backend-ops + HIP_LAUNCH_BLOCKING=0 vs 1 PPL gate (+ optional KLD & 128K needle)
python3 bench/bench_phase.py \
  --phase phase0 --tier 1 \
  --bin-dir $WORK_DIR/phase0/build/bin \
  --model $MODEL_DIR/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL.gguf \
  --ppl-file $DATASET_DIR/wikitext-2-raw/wiki.test.raw

# Tier 2: Cold prefill (4K,16K,32K,128K) + tg256 AR/MTP-3 + rocprofv3 kernel-family breakdown
python3 bench/bench_phase.py \
  --phase phase0 --tier 2 --repeats 3 --run-rocprof \
  --bin-dir $WORK_DIR/phase0/build/bin \
  --model $MODEL_DIR/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL.gguf

# Tier 3 & 4: Multi-slot contention (-np 1,2,4) & [TOOL_CALLS]name[ARGS]{...} streaming sanity
python3 bench/bench_phase.py \
  --phase phase1 --tier 3 --kv-unified \
  --bin-dir $WORK_DIR/phase1/build/bin \
  --model $MODEL_DIR/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL.gguf
```
