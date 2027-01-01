#!/usr/bin/env python3
"""Generate a deterministic OpenCode-style long-context agentic replay corpus.

Builds `sessions_opencode.json` exclusively from files tracked inside this
repository (zero private data, 100% reproducible) so every session exercises:
  - Realistic OpenCode system instructions + AGENTS.md + repo file tree + 14
    full OpenAI tool schemas (~10k-14k tokens on Turn 0 cold prefill)
  - 5-turn multi-turn trajectories with proper `assistant` (tool_calls) +
    `tool` (tool_call_id) history growth (~1.5k-3.5k fresh tool-output tokens
    per turn, reaching ~20k-26k total context by Turn 4)
  - Stable token-0 prefix (`tools` passed on every turn) so `llama-server`
    exercises real KV prefix cache hits (`cache_n`) + incremental prefill
    (`prompt_n`)
  - Generous `max_tokens` (1024-2048) so `--reasoning-effort high` completes
    `[THINK]` and emits actual `content` / `tool_calls`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List


OPENCODE_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read",
            "description": "Reads a file from the local filesystem. Supports line offset and limit for large source files. Always read a file before editing it.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filePath": {"type": "string", "description": "Absolute or repo-relative path to the file to read"},
                    "offset": {"type": "integer", "description": "1-based starting line number"},
                    "limit": {"type": "integer", "description": "Maximum number of lines to return (default 2000)"},
                },
                "required": ["filePath"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit",
            "description": "Performs exact string replacements in a file. oldString must match uniquely unless replaceAll is true.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filePath": {"type": "string", "description": "Path to the file to modify"},
                    "oldString": {"type": "string", "description": "Exact existing text to replace"},
                    "newString": {"type": "string", "description": "Replacement text"},
                    "replaceAll": {"type": "boolean", "description": "Replace all occurrences (default false)"},
                },
                "required": ["filePath", "oldString", "newString"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write",
            "description": "Writes a new file or overwrites an existing file with the provided content.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filePath": {"type": "string", "description": "Target file path"},
                    "content": {"type": "string", "description": "Complete file contents to write"},
                },
                "required": ["filePath", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Executes a shell command in the workspace with an optional timeout and workdir. Prefer dedicated read/grep/glob tools for file inspection.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to execute"},
                    "description": {"type": "string", "description": "Short 5-10 word description of the command"},
                    "timeout": {"type": "integer", "description": "Optional timeout in milliseconds"},
                    "workdir": {"type": "string", "description": "Working directory for execution"},
                },
                "required": ["command", "description"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep",
            "description": "Fast regex content search across files in the repository, returning matching file paths and line numbers.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regular expression pattern to search for"},
                    "path": {"type": "string", "description": "Directory to search in"},
                    "include": {"type": "string", "description": "Glob pattern to filter files (e.g. '*.py', '*.cu')"},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "glob",
            "description": "Fast file pattern matching tool returning paths sorted by modification time.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Glob pattern such as 'bench/**/*.py'"},
                    "path": {"type": "string", "description": "Base directory to search"},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list",
            "description": "Lists files and directories at a given path with optional ignore globs.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Directory path to list"},
                    "ignore": {"type": "array", "items": {"type": "string"}, "description": "Glob patterns to ignore"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lsp_definition",
            "description": "Jump to the symbol definition at a given file, line, and character offset using the workspace language server.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filePath": {"type": "string"},
                    "line": {"type": "integer"},
                    "character": {"type": "integer"},
                },
                "required": ["filePath", "line", "character"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lsp_references",
            "description": "Find all references to the symbol at a given file, line, and character offset.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filePath": {"type": "string"},
                    "line": {"type": "integer"},
                    "character": {"type": "integer"},
                },
                "required": ["filePath", "line", "character"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lsp_diagnostics",
            "description": "Fetch compiler and linter diagnostics for a file or workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filePath": {"type": "string"},
                },
                "required": ["filePath"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "todowrite",
            "description": "Create and update a structured task list for tracking multi-step engineering work.",
            "parameters": {
                "type": "object",
                "properties": {
                    "todos": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": {"type": "string"},
                                "content": {"type": "string"},
                                "status": {"type": "string", "enum": ["pending", "in_progress", "completed", "cancelled"]},
                                "priority": {"type": "string", "enum": ["high", "medium", "low"]},
                            },
                            "required": ["id", "content", "status", "priority"],
                        },
                    }
                },
                "required": ["todos"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "todoread",
            "description": "Read the current session task list.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "webfetch",
            "description": "Fetch content from a URL and convert HTML to markdown or plain text.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string"},
                    "format": {"type": "string", "enum": ["text", "markdown", "html"]},
                    "timeout": {"type": "integer"},
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "task",
            "description": "Launch a specialized subagent (explore, general, plan) for multi-step codebase research or parallel work.",
            "parameters": {
                "type": "object",
                "properties": {
                    "description": {"type": "string"},
                    "prompt": {"type": "string"},
                    "subagent_type": {"type": "string", "enum": ["explore", "general", "plan"]},
                },
                "required": ["description", "prompt", "subagent_type"],
            },
        },
    },
]


def read_slice(repo_root: Path, rel_path: str, start_line: int = 1, max_lines: int = 300) -> str:
    full = repo_root / rel_path
    lines = full.read_text(encoding="utf-8", errors="replace").splitlines()
    chunk = lines[start_line - 1 : start_line - 1 + max_lines]
    numbered = [f"{start_line + i:05d}| {line}" for i, line in enumerate(chunk)]
    return f"<file path=\"{rel_path}\" lines=\"{start_line}-{start_line + len(chunk) - 1}\">\n" + "\n".join(numbered) + "\n</file>"


def build_repo_tree(repo_root: Path) -> str:
    entries: List[str] = []
    for root, dirs, files in os.walk(repo_root):
        dirs[:] = sorted(d for d in dirs if d not in {".git", "__pycache__", ".pytest_cache"})
        rel_dir = os.path.relpath(root, repo_root)
        for fn in sorted(files):
            rel = fn if rel_dir == "." else os.path.join(rel_dir, fn)
            entries.append(rel)
    return "\n".join(entries)


def build_system_prompt(repo_root: Path) -> str:
    agents_md = (repo_root / "AGENTS.md").read_text(encoding="utf-8")
    readme_md = (repo_root / "README.md").read_text(encoding="utf-8")
    series_md = (repo_root / "patches" / "SERIES.md").read_text(encoding="utf-8")
    tree = build_repo_tree(repo_root)

    return f"""You are OpenCode, an interactive CLI coding agent operating inside a software engineering repository.

# Core Operating Instructions
- You have access to filesystem, search, LSP, shell, and task tools. Prefer specialized read/grep/glob tools over raw shell commands for file inspection.
- Always read relevant files in full or targeted line slices before proposing edits. Never invent file paths, symbol names, or benchmark numbers not grounded in tool output.
- Preserve strict repository hygiene: never introduce private hostnames, RFC 1918 LAN IPs, or personal filesystem paths into tracked files.
- Keep responses concise, structured, and technically precise. When proposing code changes, include exact file paths, line ranges, and verification commands.
- When debugging GPU kernel performance or distributed RPC regressions, separate cold/one-time setup costs from steady-state measurements and cite concrete kernel/roofline evidence.
- When working with multi-step tasks, break work into verifiable stages and check invariants (zero VGPR/SGPR spills, bit-exact Tier 1 PPL, zero GDP 1-slot splits) before concluding.

# Environment Snapshot
- Platform: Linux x86_64 (AMD RDNA 3.5 gfx1151, ROCm 10.2)
- Workspace: /workspace/nemochonk-on-strix-halo-go-fast
- Git branch: main

# Repository File Tree
```text
{tree}
```

# Project Instructions (AGENTS.md)
{agents_md}

# Project Overview & Verified Baselines (README.md)
{readme_md}

# Patch Series Index (patches/SERIES.md)
{series_md}
"""


def build_sessions(repo_root: Path) -> Dict[str, Any]:
    system_prompt = build_system_prompt(repo_root)

    # Session 1: Flash-422B RPC + kernel optimization investigation (grows ~11k -> ~23k tokens)
    s1_turns = [
        {
            "user": (
                "We just moved our 2-node Flash-422B RPC setup from 2.5GbE SSH to a direct 40 Gbps "
                "Thunderbolt 4 link. Read `docs/research/flash-422b-rpc-bringup.md` and `bench/bench_phase.py` "
                "to audit what bottlenecks remain for both prefill and decode, and tell me which file to inspect first."
            ),
            "max_tokens": 1024,
            "assistant_tool_call": {
                "id": "call_s1_t0",
                "name": "read",
                "arguments": json.dumps({"filePath": "docs/research/flash-422b-rpc-bringup.md", "offset": 1, "limit": 260}),
            },
        },
        {
            "tool_call_id": "call_s1_t0",
            "tool_name": "read",
            "tool_result": read_slice(repo_root, "docs/research/flash-422b-rpc-bringup.md", 1, 260),
            "user": "Now inspect `bench/parse_rocprof.py` to see how kernel families are classified and whether any Flash-422B kernels are missing from the parser.",
            "max_tokens": 1024,
            "assistant_tool_call": {
                "id": "call_s1_t1",
                "name": "read",
                "arguments": json.dumps({"filePath": "bench/parse_rocprof.py", "offset": 1, "limit": 220}),
            },
        },
        {
            "tool_call_id": "call_s1_t1",
            "tool_name": "read",
            "tool_result": read_slice(repo_root, "bench/parse_rocprof.py", 1, 220),
            "user": "Next read `bench/telemetry.py` so we can verify whether GPU DPM state and thermal throttling are captured cleanly across multi-node runs.",
            "max_tokens": 1024,
            "assistant_tool_call": {
                "id": "call_s1_t2",
                "name": "read",
                "arguments": json.dumps({"filePath": "bench/telemetry.py", "offset": 1, "limit": 260}),
            },
        },
        {
            "tool_call_id": "call_s1_t2",
            "tool_name": "read",
            "tool_result": read_slice(repo_root, "bench/telemetry.py", 1, 260),
            "user": "Also inspect the first 260 lines of `bench/bench_phase.py` to check how Tier 1/2/3 gates are invoked.",
            "max_tokens": 1024,
            "assistant_tool_call": {
                "id": "call_s1_t3",
                "name": "read",
                "arguments": json.dumps({"filePath": "bench/bench_phase.py", "offset": 1, "limit": 260}),
            },
        },
        {
            "tool_call_id": "call_s1_t3",
            "tool_name": "read",
            "tool_result": read_slice(repo_root, "bench/bench_phase.py", 1, 260),
            "user": (
                "Synthesize a concrete engineering plan covering: (1) any Flash-422B kernels missing from "
                "`parse_rocprof.py`, (2) how to extend `telemetry.py` for 2-node RPC + Thunderbolt link telemetry, "
                "and (3) the single highest-leverage next optimization for decode throughput."
            ),
            "max_tokens": 1536,
        },
    ]

    # Session 2: Provenance, MTP vocabulary trimming, and replay harness audit (grows ~11k -> ~24k tokens)
    s2_turns = [
        {
            "user": (
                "We want to audit our supply-chain provenance script, our corpus-ranked `d2t` MTP vocabulary trimmer, "
                "and our replay harness for Flash-422B. Start by reading `scripts/verify_weights.py`."
            ),
            "max_tokens": 1024,
            "assistant_tool_call": {
                "id": "call_s2_t0",
                "name": "read",
                "arguments": json.dumps({"filePath": "scripts/verify_weights.py", "offset": 1, "limit": 260}),
            },
        },
        {
            "tool_call_id": "call_s2_t0",
            "tool_name": "read",
            "tool_result": read_slice(repo_root, "scripts/verify_weights.py", 1, 260),
            "user": "Now read `scripts/trim_mtp_d2t.py` to verify how Flash-422B MTP vocab trimming works and whether any edge cases exist.",
            "max_tokens": 1024,
            "assistant_tool_call": {
                "id": "call_s2_t1",
                "name": "read",
                "arguments": json.dumps({"filePath": "scripts/trim_mtp_d2t.py", "offset": 1, "limit": 260}),
            },
        },
        {
            "tool_call_id": "call_s2_t1",
            "tool_name": "read",
            "tool_result": read_slice(repo_root, "scripts/trim_mtp_d2t.py", 1, 260),
            "user": "Inspect `bench/replay/run_replay.py` (lines 1-260) to check how multi-turn tool calls and KV prefix caching are handled.",
            "max_tokens": 1024,
            "assistant_tool_call": {
                "id": "call_s2_t2",
                "name": "read",
                "arguments": json.dumps({"filePath": "bench/replay/run_replay.py", "offset": 1, "limit": 260}),
            },
        },
        {
            "tool_call_id": "call_s2_t2",
            "tool_name": "read",
            "tool_result": read_slice(repo_root, "bench/replay/run_replay.py", 1, 260),
            "user": "Read the remainder of `bench/replay/run_replay.py` (lines 261-542) as well.",
            "max_tokens": 1024,
            "assistant_tool_call": {
                "id": "call_s2_t3",
                "name": "read",
                "arguments": json.dumps({"filePath": "bench/replay/run_replay.py", "offset": 261, "limit": 290}),
            },
        },
        {
            "tool_call_id": "call_s2_t3",
            "tool_name": "read",
            "tool_result": read_slice(repo_root, "bench/replay/run_replay.py", 261, 290),
            "user": (
                "Give a concise, prioritized code review covering: (1) KV prefix cache invalidation bugs in `run_replay.py`, "
                "(2) any risks in `trim_mtp_d2t.py` or `verify_weights.py` for 422B MXFP4 shards, and "
                "(3) exact metrics we should log per turn to distinguish cold prefill from cached-prefix turns."
            ),
            "max_tokens": 1536,
        },
    ]

    corpus = {
        "description": (
            "Deterministic OpenCode-style long-context agentic replay corpus (~10k-14k token static prefix "
            "growing to ~20k-26k tokens across 5 tool-calling turns). Generated by build_opencode_corpus.py "
            "from tracked repository files."
        ),
        "generator": "bench/replay/build_opencode_corpus.py",
        "categories": {
            "opencode_long": [
                {
                    "id": "opencode_kernel_rpc_audit",
                    "system": system_prompt,
                    "tools": OPENCODE_TOOLS,
                    "turns": s1_turns,
                },
                {
                    "id": "opencode_provenance_replay_review",
                    "system": system_prompt,
                    "tools": OPENCODE_TOOLS,
                    "turns": s2_turns,
                },
            ]
        },
    }
    return corpus


def main() -> int:
    ap = argparse.ArgumentParser(description="Build deterministic OpenCode-style long-context replay corpus.")
    ap.add_argument(
        "--repo-root",
        default=str(Path(__file__).resolve().parents[2]),
        help="Path to nemochonk-on-strix-halo-go-fast repository root",
    )
    ap.add_argument(
        "--out",
        default=str(Path(__file__).resolve().parent / "sessions_opencode.json"),
        help="Output JSON path",
    )
    args = ap.parse_args()

    repo_root = Path(args.repo_root).resolve()
    corpus = build_sessions(repo_root)
    payload = json.dumps(corpus, indent=2, ensure_ascii=False) + "\n"
    out_path = Path(args.out)
    out_path.write_text(payload, encoding="utf-8")

    sha = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
    for s in corpus["categories"]["opencode_long"]:
        sys_chars = len(s["system"])
        tools_chars = len(json.dumps(s["tools"]))
        turn_chars = [len(t.get("tool_result", "")) + len(t.get("user", "")) for t in s["turns"]]
        total_chars = sys_chars + tools_chars + sum(turn_chars)
        print(
            f"[{s['id']}] turns={len(s['turns'])} "
            f"prefix~{(sys_chars + tools_chars)//4:,} tok "
            f"final~{total_chars//4:,} tok "
            f"(per-turn fresh~{[c//4 for c in turn_chars]})"
        )
    print(f"Wrote {out_path} ({len(payload):,} bytes, sha256:{sha})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
