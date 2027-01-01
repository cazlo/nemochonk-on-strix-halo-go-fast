# NemoChonk Agentic Session Replay Benchmark

Replays realistic multi-turn and single-turn agentic workloads against `llama-server` with mandatory NemoChonk sampling (`--temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.005 --reasoning-effort high`, `--kv-unified --requant-trunk-q4k --load-mode none --no-mmproj -ngl 99 -fa on -b 2048 -ub 2048`).

## Categories

### Default Corpus (`sessions.json`)
- **`prose_thinking`**: Deep systems/architecture reasoning prompts emitting `[THINK]...[/THINK]` + prose content.
- **`code`**: Self-contained Python/C++20/HIP implementation prompts.
- **`agentic_multiturn`**: 2-turn tool-calling coding sessions (`[TOOL_CALLS]name[ARGS]{...}` -> tool result -> code fix) exercising KV prefix cache reuse across turns.

### OpenCode Long-Context Corpus (`sessions_opencode.json`)
- **`opencode_long`**: Two 5-turn OpenCode-style agentic coding sessions (`opencode_kernel_rpc_audit` and `opencode_provenance_replay_review`) with a realistic static system prefix (`AGENTS.md`, `README.md`, `patches/SERIES.md`, repository file tree, and 14 OpenAI tool schemas) starting at ~12k–17k tokens on Turn 0 cold prefill and growing to ~24k–26k tokens across 5 tool-calling turns.
- Generated deterministically and exclusively from tracked repository files via `build_opencode_corpus.py`:
  ```bash
  python3 bench/replay/build_opencode_corpus.py
  ```

## Harness Notes (`run_replay.py`)
- **KV prefix cache preservation**: Multi-turn sessions pass the same `system` prompt and full `tools` schema list on *every* turn (instead of dropping `tools` after Turn 0) so the token-0 prefix remains identical across turns and `llama-server` records real KV prefix cache hits (`cache_n`) alongside incremental prefill (`prompt_n`).
- **Proper OpenAI tool-call replay**: Multi-turn trajectories append structured `assistant` (`tool_calls`) and `tool` (`tool_call_id`, `name`, `content`) messages rather than flattening tool outputs into plain `user` turns, and report `total_prompt_fresh_tokens` / `total_prompt_cached_tokens` per category.
- **Per-slot KV sizing (`--ctx-per-slot`)**: Sets `-c max(16384, ctx_per_slot * np)` (default `2048`). Pass `--ctx-per-slot 32768` when running `opencode_long` so multi-slot runs allocate enough KV cache for 26k+ token trajectories.

## Usage (inside ROCm podman container on Gorgon Halo)

### Default corpus (`sessions.json`)
```bash
python3 /replay/run_replay.py \
  --bin-dir /b \
  --model /m/UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
  --draft mtp-d2t-32k:/m/mtp-d2t-32k.gguf:3 \
  --np-list 1,4 \
  --out-dir /out
```

### OpenCode long-context corpus (`sessions_opencode.json`)
```bash
python3 /replay/run_replay.py \
  --bin-dir /b \
  --model /m/UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
  --draft mtp-d2t-32k:/m/mtp-d2t-32k.gguf:2 \
  --sessions /replay/sessions_opencode.json \
  --categories opencode_long \
  --ctx-per-slot 32768 \
  --np-list 1,4 \
  --out-dir /out
```
