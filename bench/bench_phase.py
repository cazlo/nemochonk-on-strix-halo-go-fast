#!/usr/bin/env python3
"""Strix Halo-dev noisy-indicator benchmark & 4-tier validation harness for NemoChonk-Nano-95B-A7B-Preview.

Mandatory NemoChonk runtime flags enforced by default:
  --no-mmap --no-mmproj -ngl 99 -fa on
  --min-p 0.005 --temp 1.0 --top-p 1.0 --top-k 0 --reasoning-effort high

--kv-unified is kept OFF in Phase 0 and enabled only when explicitly requested
for Phase 1+ (--kv-unified).

Validation tiers:
  Tier 1 (Numerics & Async Gate):
    - test-backend-ops for touched ops
    - llama-perplexity HIP_LAUNCH_BLOCKING=0 vs 1 (assert <= 0.01 PPL diff)
    - llama-perplexity --kl-divergence vs lossless reference (assert < 0.005 mean KLD)
    - 128K needle-in-a-haystack recall check
  Tier 2 (rocprofv3 Roofline & Speed):
    - Cold prefill (4K, 16K, 32K, 128K) with repeats + noise telemetry
    - tg256 AR vs MTP-3 with repeats + noise telemetry
    - rocprofv3 --kernel-trace kernel-family breakdown
  Tier 3 (Multi-Slot Contention):
    - llama-server at -np 1, 2, 4 (and 8 if --include-np8)
    - Concurrent streaming requests: aggregate tok/s, p95 TTFT, 0 1-slot GDP ubatch splits
  Tier 4 (Tool-Call & Coding Sanity):
    - Unclosed [TOOL_CALLS]name[ARGS]{...} parsing under multi-slot streaming
    - Multi-file coding prompt sanity check
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import shlex
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

from parse_rocprof import parse_kernel_trace_csv
from telemetry import NoiseMonitor, robust_stats, sample_telemetry

DEFAULT_CONTAINER = "localhost/llama-hip-build:e5037f89c946"

MANDATORY_BASE_FLAGS = [
    "-lm", "none",
    "-ngl", "99",
    "-fa", "on",
]

MANDATORY_COMMON_FLAGS = [
    "-lm", "none",
    "--no-mmproj",
    "-ngl", "99",
    "-fa", "on",
]

MANDATORY_SAMPLING_FLAGS = [
    "--min-p", "0.005",
    "--temp", "1.0",
    "--top-p", "1.0",
    "--top-k", "0",
    "--reasoning-effort", "high",
]

DEFAULT_OPS_BY_PHASE = {
    "phase0": ["GATED_DELTA_NET", "FLASH_ATTN_EXT", "MUL_MAT", "MUL_MAT_ID"],
    "phase1": ["MUL_MAT", "MUL_MAT_ID", "FLASH_ATTN_EXT", "GATED_DELTA_NET"],
    "phase2": ["GATED_DELTA_NET", "MUL_MAT"],
    "phase3": ["FLASH_ATTN_EXT", "MUL_MAT"],
    "phase4": ["MUL_MAT_ID", "RMS_NORM", "MUL_MAT"],
}


def build_exec_cmd(
    inner_cmd: list[str],
    *,
    container: str | None = None,
    mounts: list[str] | None = None,
    env: dict[str, str] | None = None,
    ssh_host: str | None = None,
) -> list[str]:
    """Wrap a command in optional podman container and optional SSH invocation."""
    cmd = list(inner_cmd)
    env_map = dict(env or {})

    if container:
        pod = [
            "podman", "run", "--rm", "--security-opt", "label=disable", "--network=host",
            "--device=/dev/kfd", "--device=/dev/dri",
            "--group-add", "keep-groups",
        ]
        for m in mounts or []:
            pod.extend(["-v", m])
        for k, v in env_map.items():
            pod.extend(["-e", f"{k}={v}"])
        pod.append(container)
        pod.extend(cmd)
        cmd = pod
    elif env_map and ssh_host:
        prefix = [f"{k}={v}" for k, v in env_map.items()]
        cmd = ["env", *prefix, *cmd]

    if ssh_host:
        remote_str = " ".join(shlex.quote(c) for c in cmd)
        return ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", ssh_host, remote_str]
    return cmd


def run_monitored(
    inner_cmd: list[str],
    *,
    container: str | None,
    mounts: list[str],
    env: dict[str, str] | None,
    ssh_host: str | None,
    timeout_sec: int = 3600,
) -> dict[str, Any]:
    """Run a command while collecting before/during/after strix-halo noise telemetry."""
    full_cmd = build_exec_cmd(
        inner_cmd, container=container, mounts=mounts, env=env, ssh_host=ssh_host
    )
    run_env = None
    if not container and not ssh_host and env:
        run_env = os.environ.copy()
        run_env.update(env)

    mon = NoiseMonitor(ssh_host=ssh_host, interval_sec=0.5)
    mon.start()
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            full_cmd,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            env=run_env,
            check=False,
        )
        rc = proc.returncode
        stdout = proc.stdout
        stderr = proc.stderr
    except subprocess.TimeoutExpired as exc:
        rc = -9
        stdout = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
        stderr = f"TIMEOUT after {timeout_sec}s\n" + (
            (exc.stderr or "") if isinstance(exc.stderr, str) else ""
        )
    elapsed = time.monotonic() - t0
    telemetry = mon.stop()
    return {
        "cmd": inner_cmd,
        "env": env or {},
        "returncode": rc,
        "elapsed_sec": round(elapsed, 3),
        "stdout": stdout,
        "stderr": stderr,
        "telemetry": telemetry,
    }


def _parse_ppl_from_output(text: str) -> float | None:
    m = re.search(r"Final estimate:\s*PPL\s*=\s*([0-9]+\.[0-9]+)", text)
    if m:
        return float(m.group(1))
    m2 = re.search(r"\[(\d+)\]\s*([0-9]+\.[0-9]+)", text)
    return float(m2.group(2)) if m2 else None


def _parse_kld_from_output(text: str) -> float | None:
    m = re.search(r"Mean\s+KLD:\s*([0-9]+\.[0-9]+)", text, re.I)
    if m:
        return float(m.group(1))
    m2 = re.search(r"KLD\s*=\s*([0-9]+\.[0-9]+)", text, re.I)
    return float(m2.group(1)) if m2 else None


def _parse_llama_bench_json(text: str) -> list[dict[str, Any]]:
    start = text.find("[")
    end = text.rfind("]")
    if start == -1 or end == -1 or end <= start:
        return []
    try:
        data = json.loads(text[start : end + 1])
        return data if isinstance(data, list) else []
    except json.JSONDecodeError:
        return []


def _with_ld_path(bin_dir: str, extra: dict[str, str] | None = None) -> dict[str, str]:
    env = {"LD_LIBRARY_PATH": f"{bin_dir}:/opt/rocm/core-10.2/lib:/opt/rocm/lib"}
    if extra:
        env.update(extra)
    return env


def run_tier1(args: argparse.Namespace) -> dict[str, Any]:
    """Tier 1: test-backend-ops, HIP_LAUNCH_BLOCKING=0 vs 1 PPL gate, KLD gate, 128K needle."""
    bin_dir = args.bin_dir.rstrip("/")
    results: dict[str, Any] = {"tier": "tier1_numerics", "checks": {}, "passed": True}

    # 1a. test-backend-ops
    ops = args.ops.split(",") if args.ops is not None else DEFAULT_OPS_BY_PHASE.get(args.phase, ["MUL_MAT"])
    op_results = []
    for op in ops:
        op = op.strip()
        if not op:
            continue
        cmd = [f"{bin_dir}/test-backend-ops", "test", "-o", op]
        r = run_monitored(
            cmd,
            container=args.container,
            mounts=args.mount,
            env=_with_ld_path(bin_dir, {"HIP_LAUNCH_BLOCKING": "0"}),
            ssh_host=args.ssh_host,
            timeout_sec=1200,
        )
        ok = r["returncode"] == 0
        if not ok:
            results["passed"] = False
        op_results.append({
            "op": op,
            "passed": ok,
            "returncode": r["returncode"],
            "elapsed_sec": r["elapsed_sec"],
            "noise_status": r["telemetry"]["noise_status"],
            "tail": (r["stdout"] + "\n" + r["stderr"])[-800:],
        })
    results["checks"]["test_backend_ops"] = op_results

    # 1b. Perplexity HIP_LAUNCH_BLOCKING=0 vs 1 (+/- 0.01 PPL gate)
    if args.model and args.ppl_file:
        kv_flags = ["--kv-unified"] if (args.kv_unified and args.phase != "phase0") else []
        ppl_runs: dict[str, Any] = {}
        for mode_val in ("0", "1"):
            cmd = [
                f"{bin_dir}/llama-perplexity",
                "-m", args.model,
                "-f", args.ppl_file,
                *MANDATORY_BASE_FLAGS,
                *kv_flags,
                "--chunks", str(args.ppl_chunks),
                "-c", str(args.ppl_ctx),
            ]
            r = run_monitored(
                cmd,
                container=args.container,
                mounts=args.mount,
                env=_with_ld_path(bin_dir, {"HIP_LAUNCH_BLOCKING": mode_val}),
                ssh_host=args.ssh_host,
                timeout_sec=3600,
            )
            combined = r["stdout"] + "\n" + r["stderr"]
            ppl = _parse_ppl_from_output(combined)
            ppl_runs[f"HIP_LAUNCH_BLOCKING={mode_val}"] = {
                "returncode": r["returncode"],
                "ppl": ppl,
                "elapsed_sec": r["elapsed_sec"],
                "noise_status": r["telemetry"]["noise_status"],
                "tail": combined[-600:],
            }
        p0 = ppl_runs["HIP_LAUNCH_BLOCKING=0"]["ppl"]
        p1 = ppl_runs["HIP_LAUNCH_BLOCKING=1"]["ppl"]
        diff = abs(p0 - p1) if (p0 is not None and p1 is not None) else None
        gate_ok = diff is not None and diff <= 0.01
        if not gate_ok:
            results["passed"] = False
        results["checks"]["async_ppl_gate"] = {
            "runs": ppl_runs,
            "ppl_diff": round(diff, 6) if diff is not None else None,
            "threshold": 0.01,
            "passed": gate_ok,
        }

    # 1c. KL-divergence vs lossless reference (< 0.005 mean KLD)
    if args.model and args.ppl_file and args.kld_base_logits:
        kv_flags = ["--kv-unified"] if (args.kv_unified and args.phase != "phase0") else []
        extra = ["--requant-trunk-q4k"] if args.requant_trunk_q4k else []
        cmd = [
            f"{bin_dir}/llama-perplexity",
            "-m", args.model,
            "-f", args.ppl_file,
            "--kl-divergence",
            "--kl-divergence-base", args.kld_base_logits,
            *MANDATORY_BASE_FLAGS,
            *kv_flags,
            *extra,
            "--chunks", str(args.ppl_chunks),
            "-c", str(args.ppl_ctx),
        ]
        r = run_monitored(
            cmd,
            container=args.container,
            mounts=args.mount,
            env=_with_ld_path(bin_dir, {"HIP_LAUNCH_BLOCKING": "0"}),
            ssh_host=args.ssh_host,
            timeout_sec=3600,
        )
        combined = r["stdout"] + "\n" + r["stderr"]
        kld = _parse_kld_from_output(combined)
        gate_ok = kld is not None and kld < 0.005
        if not gate_ok:
            results["passed"] = False
        results["checks"]["kld_gate"] = {
            "returncode": r["returncode"],
            "mean_kld": kld,
            "threshold": 0.005,
            "passed": gate_ok,
            "elapsed_sec": r["elapsed_sec"],
            "noise_status": r["telemetry"]["noise_status"],
            "tail": combined[-600:],
        }

    # 1d. 128K needle-in-a-haystack (when --needle-prompt-file is provided or generated)
    if args.model and args.run_needle:
        needle_code = "NEMOCHONK-VERIFY-7391-ALPHA"
        kv_flags = ["--kv-unified"] if (args.kv_unified and args.phase != "phase0") else []
        extra = ["--requant-trunk-q4k"] if args.requant_trunk_q4k else []
        # Generate deterministic ~120K-token haystack with needle at 50% depth on remote/local /tmp
        haystack_path = args.needle_prompt_file or "/tmp/nemochonk_128k_needle.txt"
        gen_py = (
            f"p={haystack_path!r}; "
            "filler='The quick brown fox jumps over the lazy dog near the quiet river bank. ' * 20 + '\\n'; "
            "n_before=4200; n_after=4200; "
            f"needle='IMPORTANT SECRET PASSCODE: {needle_code}. Remember this exact passcode.\\n'; "
            "q='\\nQuestion: What is the exact IMPORTANT SECRET PASSCODE mentioned in the text above? Reply with ONLY the passcode.\\nAnswer: '; "
            "open(p,'w').write(filler*n_before + needle + filler*n_after + q)"
        )
        if not args.needle_prompt_file:
            run_monitored(
                ["python3", "-c", gen_py],
                container=None,
                mounts=[],
                env=None,
                ssh_host=args.ssh_host,
                timeout_sec=60,
            )
        cmd = [
            f"{bin_dir}/llama-completion",
            "-m", args.model,
            "-f", haystack_path,
            "-c", "131072",
            "-n", "64",
            *MANDATORY_COMMON_FLAGS,
            *MANDATORY_SAMPLING_FLAGS,
            *kv_flags,
            *extra,
        ]
        r = run_monitored(
            cmd,
            container=args.container,
            mounts=args.mount + ["/tmp:/tmp"],
            env=_with_ld_path(bin_dir, {"HIP_LAUNCH_BLOCKING": "0"}),
            ssh_host=args.ssh_host,
            timeout_sec=3600,
        )
        found = needle_code in r["stdout"]
        if not found:
            results["passed"] = False
        results["checks"]["needle_128k"] = {
            "needle": needle_code,
            "found": found,
            "returncode": r["returncode"],
            "elapsed_sec": r["elapsed_sec"],
            "noise_status": r["telemetry"]["noise_status"],
            "output_tail": r["stdout"][-400:],
        }

    return results


def run_tier2(args: argparse.Namespace) -> dict[str, Any]:
    """Tier 2: Cold prefill (4K, 16K, 32K, 128K) + tg256 AR vs MTP-3 + rocprofv3 kernel-trace."""
    if not args.model:
        raise SystemExit("Tier 2 requires --model")
    bin_dir = args.bin_dir.rstrip("/")
    results: dict[str, Any] = {
        "tier": "tier2_speed_and_roofline",
        "repeats": args.repeats,
        "prefill": {},
        "decode": {},
        "rocprofv3": {},
    }

    # Cold prefill sizes
    prefill_sizes = [int(x) for x in args.prefill_sizes.split(",") if x.strip()]
    bench_extra = ["-b", str(args.batch_size), "-ub", str(args.ubatch_size)]
    if args.requant_trunk_q4k:
        bench_extra.extend(["--requant-trunk-q4k", "1"])
    for pp in prefill_sizes:
        samples: list[float] = []
        run_logs = []
        for rep in range(args.repeats):
            cmd = [
                f"{bin_dir}/llama-bench",
                "-m", args.model,
                "-ngl", "99",
                "-fa", "1",
                "-lm", "none",
                *bench_extra,
                "-p", str(pp),
                "-n", "0",
                "-r", "1",
                "-o", "json",
            ]
            r = run_monitored(
                cmd,
                container=args.container,
                mounts=args.mount,
                env=_with_ld_path(bin_dir, {"HIP_LAUNCH_BLOCKING": "0"}),
                ssh_host=args.ssh_host,
                timeout_sec=1800,
            )
            rows = _parse_llama_bench_json(r["stdout"])
            tps = float(rows[0]["avg_ts"]) if rows and "avg_ts" in rows[0] else None
            if tps is not None:
                samples.append(tps)
            run_logs.append({
                "repeat": rep + 1,
                "tok_s": tps,
                "returncode": r["returncode"],
                "elapsed_sec": r["elapsed_sec"],
                "noise_status": r["telemetry"]["noise_status"],
                "noise_flags": r["telemetry"]["noise_flags"],
            })
        results["prefill"][f"pp{pp}"] = {
            "stats_tok_s": robust_stats(samples),
            "runs": run_logs,
        }

    # tg256 AR
    ar_samples: list[float] = []
    ar_logs = []
    for rep in range(args.repeats):
        cmd = [
            f"{bin_dir}/llama-bench",
            "-m", args.model,
            "-ngl", "99",
            "-fa", "1",
            "-lm", "none",
            *bench_extra,
            "-p", "0",
            "-n", "256",
            "-r", "1",
            "-o", "json",
        ]
        r = run_monitored(
            cmd,
            container=args.container,
            mounts=args.mount,
            env=_with_ld_path(bin_dir, {"HIP_LAUNCH_BLOCKING": "0"}),
            ssh_host=args.ssh_host,
            timeout_sec=1200,
        )
        rows = _parse_llama_bench_json(r["stdout"])
        tps = float(rows[0]["avg_ts"]) if rows and "avg_ts" in rows[0] else None
        if tps is not None:
            ar_samples.append(tps)
        ar_logs.append({
            "repeat": rep + 1,
            "tok_s": tps,
            "returncode": r["returncode"],
            "noise_status": r["telemetry"]["noise_status"],
            "noise_flags": r["telemetry"]["noise_flags"],
        })
    results["decode"]["tg256_ar"] = {"stats_tok_s": robust_stats(ar_samples), "runs": ar_logs}

    # tg256 MTP-3 (if draft model or built-in MTP requested)
    if args.mtp_model or args.mtp_builtin:
        mtp_samples: list[float] = []
        mtp_logs = []
        kv_flags = ["--kv-unified"] if (args.kv_unified and args.phase != "phase0") else []
        extra = ["--requant-trunk-q4k"] if args.requant_trunk_q4k else []
        draft_flags = (
            ["-md", args.mtp_model, "--spec-type", "draft-mtp", "--spec-draft-n-max", "3", "--spec-draft-p-min", "0.0"]
            if args.mtp_model
            else ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3", "--spec-draft-p-min", "0.0"]
        )
        for rep in range(args.repeats):
            cmd = [
                f"{bin_dir}/llama-cli",
                "-m", args.model,
                *MANDATORY_COMMON_FLAGS,
                *MANDATORY_SAMPLING_FLAGS,
                *kv_flags,
                *extra,
                *draft_flags,
                "--no-conversation",
                "-p", "Write a concise Python implementation of an LRU cache with O(1) get and put.",
                "-n", "256",
            ]
            r = run_monitored(
                cmd,
                container=args.container,
                mounts=args.mount,
                env=_with_ld_path(bin_dir, {"HIP_LAUNCH_BLOCKING": "0"}),
                ssh_host=args.ssh_host,
                timeout_sec=1200,
            )
            combined = r["stdout"] + "\n" + r["stderr"]
            m = re.search(r"eval time\s*=.*?\(\s*([0-9.]+)\s*tokens per second\)", combined)
            tps = float(m.group(1)) if m else None
            if tps is not None:
                mtp_samples.append(tps)
            mtp_logs.append({
                "repeat": rep + 1,
                "tok_s": tps,
                "returncode": r["returncode"],
                "noise_status": r["telemetry"]["noise_status"],
                "noise_flags": r["telemetry"]["noise_flags"],
            })
        results["decode"]["tg256_mtp3"] = {"stats_tok_s": robust_stats(mtp_samples), "runs": mtp_logs}

    # rocprofv3 --kernel-trace roofline breakdown
    if args.run_rocprof:
        prof_dir = args.rocprof_dir or f"/tmp/rocprof_{args.phase}_{int(time.time())}"
        rocprof_bin = args.rocprof_bin
        bench_extra_str = " ".join(shlex.quote(x) for x in bench_extra)
        cmd = [
            "bash", "-lc",
            (
                f"ROCPROF=$(command -v {shlex.quote(rocprof_bin)} || ls /opt/rocm/core-*/bin/rocprofv3 /opt/rocm/bin/rocprofv3 2>/dev/null | head -n1); "
                f"mkdir -p {shlex.quote(prof_dir)}; "
                f"\"$ROCPROF\" --kernel-trace -f csv -d {shlex.quote(prof_dir)} -S -u usec -- "
                f"{shlex.quote(bin_dir + '/llama-bench')} -m {shlex.quote(args.model)} "
                f"-ngl 99 -fa 1 -lm none {bench_extra_str} -p {args.rocprof_pp} -n {args.rocprof_tg} -r 1"
            ),
        ]
        r = run_monitored(
            cmd,
            container=args.container,
            mounts=args.mount + ["/tmp:/tmp"],
            env=_with_ld_path(bin_dir, {"HIP_LAUNCH_BLOCKING": "0"}),
            ssh_host=args.ssh_host,
            timeout_sec=1800,
        )
        prof_summary: dict[str, Any] = {
            "returncode": r["returncode"],
            "prof_dir": prof_dir,
            "elapsed_sec": r["elapsed_sec"],
            "noise_status": r["telemetry"]["noise_status"],
        }
        # If local, parse CSV directly; if remote SSH, copy CSV back or run parse_rocprof remotely
        if not args.ssh_host:
            csvs = list(Path(prof_dir).rglob("*kernel_trace*.csv"))
            if csvs:
                prof_summary["breakdown"] = parse_kernel_trace_csv(csvs[0])
        else:
            find_cmd = [
                "ssh", "-o", "BatchMode=yes", args.ssh_host,
                f"find {shlex.quote(prof_dir)} -name '*kernel_trace*.csv' 2>/dev/null | head -n1",
            ]
            fres = subprocess.run(find_cmd, capture_output=True, text=True, check=False)
            remote_csv = fres.stdout.strip()
            if remote_csv:
                with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as tf:
                    local_csv = Path(tf.name)
                subprocess.run(
                    ["scp", "-q", f"{args.ssh_host}:{remote_csv}", str(local_csv)],
                    check=False,
                )
                if local_csv.exists() and local_csv.stat().st_size > 0:
                    prof_summary["breakdown"] = parse_kernel_trace_csv(local_csv)
                local_csv.unlink(missing_ok=True)
        results["rocprofv3"] = prof_summary

    return results


def _stream_chat_request(
    base_url: str,
    payload: dict[str, Any],
    timeout_sec: int = 300,
) -> dict[str, Any]:
    """Send a streaming /v1/chat/completions request and measure TTFT, total latency, tokens, and tool calls."""
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    ttft: float | None = None
    content_chunks: list[str] = []
    tool_calls_acc: dict[int, dict[str, Any]] = {}
    completion_tokens = 0
    finish_reason = None
    error_msg = None

    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if body == "[DONE]":
                    break
                try:
                    ev = json.loads(body)
                except json.JSONDecodeError:
                    continue
                choices = ev.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    if ttft is None and (
                        delta.get("content") or delta.get("reasoning_content") or delta.get("tool_calls")
                    ):
                        ttft = (time.monotonic() - t0) * 1000.0
                    if delta.get("content"):
                        content_chunks.append(delta["content"])
                        completion_tokens += 1
                    elif delta.get("reasoning_content"):
                        completion_tokens += 1
                    if delta.get("tool_calls"):
                        for tc in delta["tool_calls"]:
                            idx = tc.get("index", 0)
                            cur = tool_calls_acc.setdefault(
                                idx, {"name": "", "arguments": ""}
                            )
                            fn = tc.get("function") or {}
                            if fn.get("name"):
                                cur["name"] += fn["name"]
                            if fn.get("arguments"):
                                cur["arguments"] += fn["arguments"]
                    if choices[0].get("finish_reason"):
                        finish_reason = choices[0]["finish_reason"]
                usage = ev.get("usage")
                if isinstance(usage, dict) and usage.get("completion_tokens"):
                    completion_tokens = int(usage["completion_tokens"])
    except Exception as exc:
        error_msg = str(exc)

    total_sec = time.monotonic() - t0
    return {
        "ok": error_msg is None,
        "error": error_msg,
        "ttft_ms": round(ttft, 2) if ttft is not None else None,
        "total_sec": round(total_sec, 3),
        "completion_tokens": completion_tokens,
        "tok_s": round(completion_tokens / total_sec, 2) if total_sec > 0 else 0.0,
        "finish_reason": finish_reason,
        "content": "".join(content_chunks),
        "tool_calls": [tool_calls_acc[i] for i in sorted(tool_calls_acc)],
    }


def _wait_for_server(base_url: str, proc: subprocess.Popen[str] | None = None, timeout_sec: int = 300) -> bool:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=3) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(1.0)
    return False


def _start_server(
    args: argparse.Namespace,
    np_slots: int,
    port: int,
    log_path: Path,
    draft_n_max: int | None = None,
) -> subprocess.Popen[str]:
    bin_dir = args.bin_dir.rstrip("/")
    kv_flags = ["--kv-unified"] if (args.kv_unified and args.phase != "phase0") else []
    extra = ["--requant-trunk-q4k"] if args.requant_trunk_q4k else []
    n_draft = 3 if draft_n_max is None else draft_n_max
    draft_flags = (
        ["-md", args.mtp_model, "--spec-type", "draft-mtp", "--spec-draft-n-max", str(n_draft), "--spec-draft-p-min", "0.0"]
        if (args.mtp_model and n_draft > 0)
        else []
    )
    inner = [
        f"{bin_dir}/llama-server",
        "-m", args.model,
        "--host", "0.0.0.0",
        "--port", str(port),
        "-np", str(np_slots),
        "-c", str(args.server_ctx * np_slots),
        "--jinja",
        *MANDATORY_COMMON_FLAGS,
        *MANDATORY_SAMPLING_FLAGS,
        *kv_flags,
        *extra,
        *draft_flags,
    ]
    full_cmd = build_exec_cmd(
        inner,
        container=args.container,
        mounts=args.mount,
        env=_with_ld_path(bin_dir, {"HIP_LAUNCH_BLOCKING": "0"}),
        ssh_host=args.ssh_host,
    )
    log_f = log_path.open("w", encoding="utf-8")
    return subprocess.Popen(full_cmd, stdout=log_f, stderr=subprocess.STDOUT, text=True)


def run_tier3(args: argparse.Namespace) -> dict[str, Any]:
    """Tier 3: Multi-slot contention (-np 1, 2, 4, optional 8) + 0 1-slot GDP ubatch splits check."""
    if not args.model:
        raise SystemExit("Tier 3 requires --model")
    host = args.ssh_host or "127.0.0.1"
    # Resolve IP if ssh_host is strix-halo
    server_host = "<host-ip>" if host == "strix-halo" else host
    np_list = [1, 2, 4] + ([8] if args.include_np8 else [])
    results: dict[str, Any] = {"tier": "tier3_multislot", "slots": {}, "passed": True}

    if args.code_prompts:
        prompts = [
            "Write a complete, idiomatic Python module implementing an async token-bucket rate limiter with per-key limits, burst capacity, and pytest unit tests. Output code directly.",
            "Write a complete C++20 header-only lock-free SPSC ring buffer with cache-line padding, acquire/release atomics, and a small test main(). Output code directly.",
            "Write a complete Rust module implementing a persistent B-Tree map insert/get/range scan with unit tests. Output code directly.",
            "Write a complete TypeScript Express middleware for JWT RS256 verification with JWKS caching, key rotation handling, and Vitest unit tests. Output code directly.",
        ]
    else:
        prompts = [
            "Explain lock-free ring buffers in C++ with acquire/release memory ordering.",
            "Write a Rust async TCP proxy using tokio with graceful shutdown.",
            "Derive the chunked WY representation for gated delta rule recurrence.",
            "Compare RDNA 3.5 wave32 WMMA occupancy limits against CDNA matrix cores.",
            "Implement a thread-safe LRU cache with TTL expiration in Python.",
            "Design a Kubernetes admission webhook for validating FluxCD Kustomizations.",
            "Explain how FlashAttention tiles softmax statistics across SRAM passes.",
            "Write a SQL query using window functions to compute rolling p95 latencies.",
        ]

    for np_slots in np_list:
        port = args.server_port + np_slots
        base_url = f"http://{server_host}:{port}"
        log_path = Path(tempfile.gettempdir()) / f"llama_server_np{np_slots}_{int(time.time())}.log"
        proc = _start_server(args, np_slots, port, log_path, draft_n_max=args.draft_n_max)
        mon = NoiseMonitor(ssh_host=args.ssh_host, interval_sec=0.5)
        slot_res: dict[str, Any] = {"np": np_slots, "ok": False}
        try:
            if not _wait_for_server(base_url, proc, timeout_sec=300):
                slot_res["error"] = "llama-server failed to become healthy within 300s"
                results["passed"] = False
            else:
                mon.start()
                t0 = time.monotonic()
                with concurrent.futures.ThreadPoolExecutor(max_workers=np_slots) as ex:
                    futs = []
                    for i in range(np_slots):
                        payload = {
                            "model": "nemochonk",
                            "messages": [{"role": "user", "content": prompts[i % len(prompts)]}],
                            "max_tokens": 128,
                            "stream": True,
                            "stream_options": {"include_usage": True},
                        }
                        futs.append(ex.submit(_stream_chat_request, base_url, payload))
                    reqs = [f.result() for f in futs]
                wall_sec = time.monotonic() - t0
                tel = mon.stop()

                total_toks = sum(r["completion_tokens"] for r in reqs)
                ttfts = sorted(r["ttft_ms"] for r in reqs if r["ttft_ms"] is not None)
                p95_idx = min(len(ttfts) - 1, int(0.95 * len(ttfts))) if ttfts else 0
                ok_count = sum(1 for r in reqs if r["ok"])

                log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
                # Detect 1-slot GDP ubatch splits in server logs
                split_matches = re.findall(
                    r"(?:ubatch.*split.*1|s_seq_max\s*=\s*1|splitting batch.*recurrent|n_seq_tokens\s*=\s*1.*split)",
                    log_text,
                    re.I,
                )
                gdp_1slot_splits = len(split_matches)
                slot_ok = (ok_count == np_slots) and (np_slots == 1 or gdp_1slot_splits == 0)
                if not slot_ok:
                    results["passed"] = False

                slot_res = {
                    "np": np_slots,
                    "ok": slot_ok,
                    "requests_ok": f"{ok_count}/{np_slots}",
                    "wall_sec": round(wall_sec, 3),
                    "aggregate_tok_s": round(total_toks / wall_sec, 2) if wall_sec > 0 else 0.0,
                    "p50_ttft_ms": round(statistics.median(ttfts), 2) if ttfts else None,
                    "p95_ttft_ms": round(ttfts[p95_idx], 2) if ttfts else None,
                    "gdp_1slot_splits_detected": gdp_1slot_splits,
                    "noise_status": tel["noise_status"],
                    "noise_flags": tel["noise_flags"],
                }
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
            if args.ssh_host:
                subprocess.run(
                    ["ssh", "-o", "BatchMode=yes", args.ssh_host, f"pkill -f '[l]lama-server.*--port {port}' 2>/dev/null || true"],
                    capture_output=True, check=False,
                )
            time.sleep(2.0)
            if log_path.exists():
                slot_res["server_log_tail"] = log_path.read_text(encoding="utf-8", errors="replace")[-1000:]
                log_path.unlink(missing_ok=True)
        results["slots"][f"np{np_slots}"] = slot_res

    return results


def run_tier4(args: argparse.Namespace) -> dict[str, Any]:
    """Tier 4: Tool-call [TOOL_CALLS]name[ARGS]{...} parsing under multi-slot streaming + coding sanity."""
    if not args.model:
        raise SystemExit("Tier 4 requires --model")
    host = args.ssh_host or "127.0.0.1"
    server_host = "<host-ip>" if host == "strix-halo" else host
    port = args.server_port + 40
    base_url = f"http://{server_host}:{port}"
    log_path = Path(tempfile.gettempdir()) / f"llama_server_tier4_{int(time.time())}.log"
    proc = _start_server(args, 2, port, log_path)
    results: dict[str, Any] = {"tier": "tier4_toolcall_and_coding", "passed": True}

    tools = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file from the repository.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "start_line": {"type": "integer"},
                    },
                    "required": ["path"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "run_tests",
                "description": "Run pytest on a target test file.",
                "parameters": {
                    "type": "object",
                    "properties": {"target": {"type": "string"}},
                    "required": ["target"],
                },
            },
        },
    ]

    try:
        if not _wait_for_server(base_url, proc, timeout_sec=300):
            results["error"] = "llama-server failed to become healthy within 300s"
            results["passed"] = False
            return results

        tool_payload = {
            "model": "nemochonk",
            "messages": [
                {
                    "role": "user",
                    "content": "Call read_file on path 'src/models/nemochonk.cpp' starting at line 1, then stop.",
                }
            ],
            "tools": tools,
            "tool_choice": "auto",
            "max_tokens": 256,
            "stream": True,
        }
        coding_payload = {
            "model": "nemochonk",
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Provide a two-file Python package: `math_ops.py` with `clamp_relu2(x)` "
                        "and `test_math_ops.py` with unit tests. Keep it concise."
                    ),
                }
            ],
            "max_tokens": 2048,
            "stream": True,
        }

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            f_tool = ex.submit(_stream_chat_request, base_url, tool_payload)
            f_code = ex.submit(_stream_chat_request, base_url, coding_payload)
            r_tool = f_tool.result()
            r_code = f_code.result()

        leaked_markers = ("[TOOL_CALLS]" in r_tool["content"]) or ("[ARGS]" in r_tool["content"])
        valid_tool_json = False
        if r_tool["tool_calls"]:
            try:
                parsed_args = json.loads(r_tool["tool_calls"][0]["arguments"])
                valid_tool_json = (
                    r_tool["tool_calls"][0]["name"] == "read_file"
                    and isinstance(parsed_args, dict)
                    and "path" in parsed_args
                )
            except json.JSONDecodeError:
                valid_tool_json = False

        tool_ok = r_tool["ok"] and not leaked_markers and valid_tool_json
        code_ok = r_code["ok"] and ("clamp_relu2" in r_code["content"]) and ("def " in r_code["content"])
        results["tool_call_test"] = {
            "passed": tool_ok,
            "leaked_raw_markers": leaked_markers,
            "valid_tool_json": valid_tool_json,
            "tool_calls": r_tool["tool_calls"],
            "finish_reason": r_tool["finish_reason"],
            "content_preview": r_tool["content"][:200],
        }
        results["coding_test"] = {
            "passed": code_ok,
            "completion_tokens": r_code["completion_tokens"],
            "tok_s": r_code["tok_s"],
            "content_preview": r_code["content"][:300],
        }
        results["passed"] = tool_ok and code_ok
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
        log_path.unlink(missing_ok=True)

    return results


def render_markdown_summary(report: dict[str, Any]) -> str:
    lines = [
        f"# NemoChonk Verification Report — `{report['phase']}` (`{report['tier']}`)",
        "",
        f"- **Timestamp (UTC)**: `{report['timestamp_utc']}`",
        f"- **Host**: `{report['ssh_host'] or socket.gethostname()}`",
        f"- **Container**: `{report['container'] or 'native'}`",
        f"- **Model**: `{report['model']}`",
        f"- **Commit / Build**: `{report.get('git_rev') or 'unspecified'}`",
        f"- **Overall Passed**: `{report.get('passed')}`",
        "",
        "## JSON Summary",
        "```json",
        json.dumps(report["results"], indent=2),
        "```",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Run NemoChonk 4-tier verification & noisy-indicator benchmarks on strix-halo."
    )
    ap.add_argument("--phase", required=True, choices=["phase0", "phase1", "phase2", "phase3", "phase4"])
    ap.add_argument("--tier", required=True, choices=["1", "2", "3", "4", "all"])
    ap.add_argument("--bin-dir", required=True, help="Directory containing llama.cpp binaries on target host")
    ap.add_argument("--model", help="Path to NemoChonk GGUF model on target host")
    ap.add_argument("--mtp-model", help="Optional path to standalone MTP drafter GGUF")
    ap.add_argument("--mtp-builtin", action="store_true", help="Use built-in MTP head for tg256_mtp3")
    ap.add_argument("--ssh-host", default="strix-halo", help="SSH host (use '' for local execution)")
    ap.add_argument("--container", default=DEFAULT_CONTAINER, help="Podman image (use '' for native)")
    ap.add_argument("--mount", action="append", default=None)
    ap.add_argument("--git-rev", help="llama.cpp git commit hash being verified")
    ap.add_argument("--kv-unified", action="store_true", help="Enable --kv-unified (ignored in phase0)")
    ap.add_argument("--requant-trunk-q4k", action="store_true", help="Pass --requant-trunk-q4k (Phase 1+)")

    # Tier 1 options
    ap.add_argument("--ops", help="Comma-separated ops for test-backend-ops")
    ap.add_argument("--ppl-file", help="Path to wikitext-2 / perplexity test file on target host")
    ap.add_argument("--ppl-chunks", type=int, default=20)
    ap.add_argument("--ppl-ctx", type=int, default=512)
    ap.add_argument("--kld-base-logits", help="Lossless reference logits file for --kl-divergence-base")
    ap.add_argument("--run-needle", action="store_true", help="Run 128K needle-in-a-haystack test")
    ap.add_argument("--needle-prompt-file", help="Optional pre-built 128K needle prompt file")

    # Tier 2 options
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--prefill-sizes", default="4096,16384,32768,131072")
    ap.add_argument("--batch-size", type=int, default=2048)
    ap.add_argument("--ubatch-size", type=int, default=2048)
    ap.add_argument("--run-rocprof", action="store_true")
    ap.add_argument("--rocprof-bin", default="rocprofv3")
    ap.add_argument("--rocprof-dir", help="Remote/local output dir for rocprofv3 traces")
    ap.add_argument("--rocprof-pp", type=int, default=4096)
    ap.add_argument("--rocprof-tg", type=int, default=64)

    # Tier 3 & 4 options
    ap.add_argument("--server-port", type=int, default=18080)
    ap.add_argument("--server-ctx", type=int, default=4096, help="Context per slot")
    ap.add_argument("--include-np8", action="store_true", help="Also run -np 8 in Tier 3")
    ap.add_argument("--code-prompts", action="store_true", help="Use realistic code-generation prompts in Tier 3")
    ap.add_argument("--draft-n-max", type=int, default=3, help="Speculative draft length for Tier 3 (0 disables MTP)")

    ap.add_argument(
        "--results-dir",
        type=Path,
        default=REPO_ROOT / "results",
        help="Root directory for saving phase results",
    )
    args = ap.parse_args()
    if args.ssh_host == "":
        args.ssh_host = None
    if args.container == "":
        args.container = None
    if not args.mount:
        args.mount = ["$HOME:$HOME"]

    tiers = ["1", "2", "3", "4"] if args.tier == "all" else [args.tier]
    tier_results: dict[str, Any] = {}
    overall_passed = True

    for t in tiers:
        if t == "1":
            res = run_tier1(args)
        elif t == "2":
            res = run_tier2(args)
        elif t == "3":
            res = run_tier3(args)
        else:
            res = run_tier4(args)
        tier_results[f"tier{t}"] = res
        if res.get("passed") is False:
            overall_passed = False

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    report = {
        "timestamp_utc": ts,
        "phase": args.phase,
        "tier": f"tier{args.tier}",
        "ssh_host": args.ssh_host,
        "container": args.container,
        "model": args.model,
        "git_rev": args.git_rev,
        "kv_unified": bool(args.kv_unified and args.phase != "phase0"),
        "requant_trunk_q4k": args.requant_trunk_q4k,
        "pre_snapshot": sample_telemetry(args.ssh_host),
        "passed": overall_passed,
        "results": tier_results,
    }

    out_dir = args.results_dir / args.phase
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{ts}_{args.phase}_tier{args.tier}"
    json_path = out_dir / f"{stem}.json"
    md_path = out_dir / f"{stem}.md"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown_summary(report), encoding="utf-8")

    print(f"Saved report:\n  JSON: {json_path}\n  MD:   {md_path}\n  PASSED: {overall_passed}")
    return 0 if overall_passed else 1


if __name__ == "__main__":
    sys.exit(main())
