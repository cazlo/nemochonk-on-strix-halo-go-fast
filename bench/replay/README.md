# NemoChonk Agentic Session Replay Benchmark

Replays realistic multi-turn and single-turn agentic workloads against `llama-server` with mandatory NemoChonk sampling (`--temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.005 --reasoning-effort high`, `--kv-unified --requant-trunk-q4k --load-mode none --no-mmproj -ngl 99 -fa on -b 2048 -ub 2048`).

## Categories (`sessions.json`)
- **`prose_thinking`**: Deep systems/architecture reasoning prompts emitting `[THINK]...[/THINK]` + prose content.
- **`code`**: Self-contained Python/C++20/HIP implementation prompts.
- **`agentic_multiturn`**: 2-turn tool-calling coding sessions (`[TOOL_CALLS]name[ARGS]{...}` -> tool result -> code fix) exercising KV prefix cache reuse across turns.

## Usage (inside ROCm podman container on Gorgon Halo)
```bash
python3 /replay/run_replay.py \
  --bin-dir /b \
  --model /m/UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
  --draft /m/mtp-d2t-32k.gguf \
  --draft-label mtp-d2t-32k \
  --n-max 3 \
  --np-list 1,4 \
  --out-dir /out
```
