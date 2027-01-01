#!/usr/bin/env python3
"""NemoChonk agentic session replay benchmark (prose+thinking vs code vs multi-turn).

Replays realistic agentic sessions against `llama-server` with mandatory NemoChonk
sampling (`--temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.005 --reasoning-effort high`,
`--kv-unified --requant-trunk-q4k --load-mode none --no-mmproj -ngl 99 -fa on
-b 2048 -ub 2048`), comparing AR vs d2t MTP sidecars at `-np 1` and `-np 4`.

Captures per-category:
- Eval tok/s, aggregate wall tok/s, prompt/prefill tok/s, p50/p95 TTFT
- Draft acceptance rate (%) and mean accepted tokens/step (from llama-server logs)
- Thinking (`reasoning_content`) vs Content (`content`) vs Tool-Call chunk counts & phase TPS
- Zero 1-slot GDP ubatch splits and HIP graph reuse / realloc counts
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import json
import os
import re
import signal
import statistics
import subprocess
import sys
import time
import urllib.request
from typing import Any, Dict, List, Optional, Tuple


TIMING_PROMPT_RE = re.compile(
    r"slot print_timing:\s+id\s+(\d+)\s+\|\s+task\s+(\d+)\s+\|\s+prompt eval time\s+=\s+([\d.]+)\s+ms\s+/\s+(\d+)\s+tokens\s+\([^,]+,\s+([\d.]+)\s+tokens per second\)"
)
TIMING_EVAL_RE = re.compile(
    r"slot print_timing:\s+id\s+(\d+)\s+\|\s+task\s+(\d+)\s+\|\s+eval time\s+=\s+([\d.]+)\s+ms\s+/\s+(\d+)\s+tokens\s+\([^,]+,\s+([\d.]+)\s+tokens per second\)"
)
TIMING_ACCEPT_RE = re.compile(
    r"slot print_timing:\s+id\s+(\d+)\s+\|\s+task\s+(\d+)\s+\|\s+draft acceptance\s+=\s+([\d.]+)\s+\(\s*(\d+)\s+accepted\s+/\s+(\d+)\s+generated\),\s+mean len\s+=\s+([\d.]+)"
)
TIMING_GRAPHS_RE = re.compile(
    r"slot print_timing:\s+id\s+(\d+)\s+\|\s+task\s+(\d+)\s+\|\s+graphs reused\s+=\s+(\d+)"
)
TIMING_REALLOC_RE = re.compile(
    r"slot print_timing:\s+id\s+(\d+)\s+\|\s+task\s+(\d+)\s+\|\s+graph reallocs\s+=\s+(\d+)\s+/\s+(\d+)"
)


def wait_for_health(port: int, proc: subprocess.Popen, timeout_s: int = 180) -> None:
    deadline = time.monotonic() + timeout_s
    url = f"http://127.0.0.1:{port}/health"
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early with rc={proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if b"ok" in r.read():
                    return
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError(f"llama-server did not become healthy on port {port} within {timeout_s}s")


def stream_chat_completion(
    port: int,
    messages: List[Dict[str, Any]],
    max_tokens: int,
    seed: int,
    tools: Optional[List[Dict[str, Any]]] = None,
    timeout_s: int = 180,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "model": "nemochonk",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": 0,
        "min_p": 0.005,
        "seed": seed,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"

    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )

    t0 = time.monotonic()
    t_first: Optional[float] = None
    t_think_first: Optional[float] = None
    t_think_last: Optional[float] = None
    t_content_first: Optional[float] = None
    t_content_last: Optional[float] = None

    think_chunks = 0
    content_chunks = 0
    tool_chunks = 0
    think_parts: List[str] = []
    content_parts: List[str] = []
    tool_calls_seen = False
    usage: Dict[str, Any] = {}
    timings: Dict[str, Any] = {}

    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if not data_str or data_str == "[DONE]":
                continue
            obj = json.loads(data_str)
            if "usage" in obj and obj["usage"]:
                usage = obj["usage"]
            if "timings" in obj and obj["timings"]:
                timings = obj["timings"]
            choices = obj.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            now = time.monotonic()

            rc = delta.get("reasoning_content")
            if rc:
                if t_first is None:
                    t_first = now
                if t_think_first is None:
                    t_think_first = now
                t_think_last = now
                think_chunks += 1
                think_parts.append(rc)

            ct = delta.get("content")
            if ct:
                if t_first is None:
                    t_first = now
                if t_content_first is None:
                    t_content_first = now
                t_content_last = now
                content_chunks += 1
                content_parts.append(ct)

            tc = delta.get("tool_calls")
            if tc:
                if t_first is None:
                    t_first = now
                tool_calls_seen = True
                tool_chunks += 1

    t_end = time.monotonic()
    ttft_ms = (t_first - t0) * 1000.0 if t_first is not None else (t_end - t0) * 1000.0
    think_s = (t_think_last - t_think_first) if (t_think_first and t_think_last and t_think_last > t_think_first) else 0.0
    content_s = (t_content_last - t_content_first) if (t_content_first and t_content_last and t_content_last > t_content_first) else 0.0

    comp_toks = int(usage.get("completion_tokens") or timings.get("predicted_n") or (think_chunks + content_chunks + tool_chunks))
    prompt_toks = int(usage.get("prompt_tokens") or timings.get("prompt_n") or 0)
    cache_n = int(timings.get("cache_n") or (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    prompt_n = int(timings.get("prompt_n") or max(0, prompt_toks - cache_n))

    return {
        "wall_s": t_end - t0,
        "ttft_ms": ttft_ms,
        "prompt_tokens": prompt_toks,
        "prompt_n": prompt_n,
        "cache_n": cache_n,
        "completion_tokens": comp_toks,
        "think_chunks": think_chunks,
        "content_chunks": content_chunks,
        "tool_chunks": tool_chunks,
        "think_chars": sum(len(x) for x in think_parts),
        "content_chars": sum(len(x) for x in content_parts),
        "think_phase_s": think_s,
        "content_phase_s": content_s,
        "think_tok_s": (think_chunks / think_s) if think_s > 0.05 else None,
        "content_tok_s": (content_chunks / content_s) if content_s > 0.05 else None,
        "tool_calls_seen": tool_calls_seen,
        "assistant_content": "".join(content_parts),
        "timings": timings,
    }


def run_single_session(port: int, cat: str, sess: Dict[str, Any], seed_base: int) -> List[Dict[str, Any]]:
    if "turns" not in sess:
        res = stream_chat_completion(
            port=port,
            messages=sess["messages"],
            max_tokens=sess["max_tokens"],
            seed=seed_base,
            tools=sess.get("tools"),
        )
        res["session_id"] = sess["id"]
        res["turn"] = 0
        return [res]

    # Multi-turn agentic session with persistent system prompt, persistent tool schemas
    # (passed on EVERY turn so token-0 KV prefix caching stays intact), and proper
    # assistant(tool_calls) + tool(tool_call_id) message replay.
    system_prompt = sess.get(
        "system",
        "You are an autonomous software engineering agent. Use tools when asked, then provide concise explanations and clean fixes.",
    )
    tools = sess.get("tools")
    messages: List[Dict[str, Any]] = [{"role": "system", "content": system_prompt}]
    results: List[Dict[str, Any]] = []
    for ti, turn in enumerate(sess["turns"]):
        if ti > 0 and turn.get("tool_result"):
            if turn.get("tool_call_id"):
                messages.append({
                    "role": "tool",
                    "tool_call_id": turn["tool_call_id"],
                    "name": turn.get("tool_name", "read"),
                    "content": turn["tool_result"],
                })
                if turn.get("user"):
                    messages.append({"role": "user", "content": turn["user"]})
            else:
                messages.append({"role": "user", "content": f"Tool output:\n{turn['tool_result']}\n\n{turn['user']}"})
        else:
            messages.append({"role": "user", "content": turn["user"]})

        res = stream_chat_completion(
            port=port,
            messages=messages,
            max_tokens=turn["max_tokens"],
            seed=seed_base + ti * 17,
            tools=tools,
            timeout_s=300,
        )
        res["session_id"] = sess["id"]
        res["turn"] = ti
        results.append(res)

        scripted_tc = turn.get("assistant_tool_call")
        if scripted_tc:
            messages.append({
                "role": "assistant",
                "content": res["assistant_content"] or None,
                "tool_calls": [
                    {
                        "id": scripted_tc["id"],
                        "type": "function",
                        "function": {
                            "name": scripted_tc["name"],
                            "arguments": scripted_tc["arguments"],
                        },
                    }
                ],
            })
        else:
            messages.append({
                "role": "assistant",
                "content": res["assistant_content"] or "Called read_file.",
            })
    return results


def parse_server_log_slice(log_path: str, start_offset: int) -> Tuple[int, Dict[str, Any]]:
    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
        f.seek(start_offset)
        text = f.read()
        end_offset = f.tell()

    prompt_tps: List[float] = []
    eval_tps: List[float] = []
    eval_ms_total = 0.0
    eval_tok_total = 0
    prompt_ms_total = 0.0
    prompt_tok_total = 0
    accepted_total = 0
    generated_total = 0
    mean_lens: List[float] = []
    graphs_reused: List[int] = []
    realloc_same = 0
    realloc_diff = 0

    for m in TIMING_PROMPT_RE.finditer(text):
        prompt_ms_total += float(m.group(3))
        prompt_tok_total += int(m.group(4))
        prompt_tps.append(float(m.group(5)))
    for m in TIMING_EVAL_RE.finditer(text):
        eval_ms_total += float(m.group(3))
        eval_tok_total += int(m.group(4))
        eval_tps.append(float(m.group(5)))
    for m in TIMING_ACCEPT_RE.finditer(text):
        accepted_total += int(m.group(4))
        generated_total += int(m.group(5))
        mean_lens.append(float(m.group(6)))
    for m in TIMING_GRAPHS_RE.finditer(text):
        graphs_reused.append(int(m.group(3)))
    for m in TIMING_REALLOC_RE.finditer(text):
        realloc_same += int(m.group(3))
        realloc_diff += int(m.group(4))

    gdp_splits = text.count("split_equal: splitting into 1-slot") + text.count("single_seq")

    return end_offset, {
        "tasks_logged": len(eval_tps),
        "prompt_tok_total": prompt_tok_total,
        "prompt_ms_total": round(prompt_ms_total, 2),
        "prompt_tok_s_avg": round(statistics.mean(prompt_tps), 2) if prompt_tps else 0.0,
        "eval_tok_total": eval_tok_total,
        "eval_ms_total": round(eval_ms_total, 2),
        "eval_tok_s_per_slot_avg": round(statistics.mean(eval_tps), 2) if eval_tps else 0.0,
        "draft_accepted": accepted_total,
        "draft_generated": generated_total,
        "draft_accept_rate": round(accepted_total / generated_total, 4) if generated_total > 0 else None,
        "mean_accept_len": round(statistics.mean(mean_lens), 3) if mean_lens else None,
        "graphs_reused_sum": sum(graphs_reused),
        "graph_reallocs_same": realloc_same,
        "graph_reallocs_diff": realloc_diff,
        "gdp_1slot_splits": gdp_splits,
    }


def run_config(
    bin_dir: str,
    model_path: str,
    draft_path: Optional[str],
    n_max: int,
    draft_sampling: str,
    np_slots: int,
    port: int,
    sessions_data: Dict[str, Any],
    categories: List[str],
    log_dir: str,
    label: str,
    continuous_queue: bool = False,
    queue_seconds: float = 35.0,
    ctx_per_slot: int = 2048,
) -> Dict[str, Any]:
    log_path = os.path.join(log_dir, f"server_{label}_np{np_slots}.log")
    cmd = [
        os.path.join(bin_dir, "llama-server"),
        "-m", model_path,
        "--load-mode", "none",
        "--no-mmproj",
        "-ngl", "99",
        "-fa", "on",
        "--kv-unified",
        "--requant-trunk-q4k",
        "-c", str(max(16384, ctx_per_slot * np_slots)),
        "-b", "2048",
        "-ub", "2048",
        "-np", str(np_slots),
        "--temp", "1.0",
        "--top-p", "1.0",
        "--top-k", "0",
        "--min-p", "0.005",
        "--reasoning-effort", "high",
        "--port", str(port),
    ]
    if draft_path:
        cmd += [
            "-md", draft_path,
            "--spec-type", "draft-mtp",
            "--spec-draft-n-max", str(n_max),
            "--spec-draft-p-min", "0.0",
            "--spec-draft-sampling", draft_sampling,
        ]

    log_f = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT)
    cat_results: Dict[str, Any] = {}
    try:
        wait_for_health(port, proc, timeout_s=600)
        log_f.flush()
        log_off = os.path.getsize(log_path)

        for cat in categories:
            sess_list = sessions_data["categories"][cat]
            # At -np 1 run 2 sessions sequentially; at -np N run N concurrent slots (cycling prompts with distinct seeds)
            if np_slots == 1:
                active = sess_list[:2]
            else:
                active = [sess_list[i % len(sess_list)] for i in range(np_slots)]

            t_cat0 = time.monotonic()
            all_turns: List[Dict[str, Any]] = []
            if continuous_queue and np_slots > 1:
                # Continuous work-queue slot refill: keep all np_slots saturated until deadline
                # to measure true steady-state throughput without fixed-batch straggler tail-drain.
                deadline = t_cat0 + queue_seconds
                def _worker(slot_idx: int) -> List[Dict[str, Any]]:
                    out: List[Dict[str, Any]] = []
                    k = 0
                    while time.monotonic() < deadline:
                        s = sess_list[(slot_idx + k) % len(sess_list)]
                        out.extend(run_single_session(port, cat, s, 100 + slot_idx * 31 + k * 997))
                        k += 1
                    return out
                with concurrent.futures.ThreadPoolExecutor(max_workers=np_slots) as ex:
                    futs = [ex.submit(_worker, idx) for idx in range(np_slots)]
                    for fut in concurrent.futures.as_completed(futs):
                        all_turns.extend(fut.result())
            elif np_slots == 1:
                for idx, s in enumerate(active):
                    all_turns.extend(run_single_session(port, cat, s, 100 + idx * 31))
            else:
                with concurrent.futures.ThreadPoolExecutor(max_workers=np_slots) as ex:
                    futs = [
                        ex.submit(run_single_session, port, cat, s, 100 + idx * 31)
                        for idx, s in enumerate(active)
                    ]
                    for fut in concurrent.futures.as_completed(futs):
                        all_turns.extend(fut.result())
            t_cat_wall = time.monotonic() - t_cat0

            # Wait briefly so llama-server flushes final slot print_timing lines
            time.sleep(0.5)
            log_f.flush()
            log_off, srv_stats = parse_server_log_slice(log_path, log_off)

            ttfts = [x["ttft_ms"] for x in all_turns]
            ttfts_sorted = sorted(ttfts)
            p50_ttft = statistics.median(ttfts_sorted) if ttfts_sorted else 0.0
            p95_ttft = ttfts_sorted[min(len(ttfts_sorted) - 1, int(0.95 * len(ttfts_sorted)))] if ttfts_sorted else 0.0
            total_comp = sum(x["completion_tokens"] for x in all_turns)
            total_prompt_fresh = sum(x.get("prompt_n", 0) for x in all_turns)
            total_prompt_cached = sum(x.get("cache_n", 0) for x in all_turns)
            total_think_chunks = sum(x["think_chunks"] for x in all_turns)
            total_content_chunks = sum(x["content_chunks"] for x in all_turns)
            total_tool_chunks = sum(x["tool_chunks"] for x in all_turns)
            think_tps_vals = [x["think_tok_s"] for x in all_turns if x["think_tok_s"] is not None]
            content_tps_vals = [x["content_tok_s"] for x in all_turns if x["content_tok_s"] is not None]

            cat_results[cat] = {
                "sessions": len(active),
                "turns": len(all_turns),
                "wall_s": round(t_cat_wall, 3),
                "total_prompt_fresh_tokens": total_prompt_fresh,
                "total_prompt_cached_tokens": total_prompt_cached,
                "total_completion_tokens": total_comp,
                "agg_wall_tok_s": round(total_comp / t_cat_wall, 2) if t_cat_wall > 0 else 0.0,
                "p50_ttft_ms": round(p50_ttft, 1),
                "p95_ttft_ms": round(p95_ttft, 1),
                "think_chunks": total_think_chunks,
                "content_chunks": total_content_chunks,
                "tool_chunks": total_tool_chunks,
                "think_phase_tok_s_avg": round(statistics.mean(think_tps_vals), 2) if think_tps_vals else None,
                "content_phase_tok_s_avg": round(statistics.mean(content_tps_vals), 2) if content_tps_vals else None,
                "tool_calls_detected": sum(1 for x in all_turns if x["tool_calls_seen"]),
                "server": srv_stats,
            }
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log_f.close()

    return {
        "label": label,
        "np": np_slots,
        "draft_model": os.path.basename(draft_path) if draft_path else None,
        "n_max": n_max if draft_path else 0,
        "categories": cat_results,
    }


def render_markdown(report: Dict[str, Any]) -> str:
    lines = [
        "# NemoChonk Agentic Session Replay Benchmark",
        "",
        f"- **Timestamp (UTC)**: `{report['timestamp']}`",
        f"- **Host**: `{report['host']}`",
        f"- **Model**: `{report['model']}` (`--requant-trunk-q4k --kv-unified -b 2048 -ub 2048`)",
        f"- **Sampling**: `--temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.005 --reasoning-effort high` | MTP draft sampling: `--spec-draft-sampling {report.get('draft_sampling', 'probabilistic')}`",
        "",
        "## Per-Category Comparison (`prose_thinking` vs `code` vs `agentic_multiturn`)",
        "",
        "| Config | `-np` | Category | Eval tok/s (per-slot) | Agg Wall tok/s | Prefill tok/s | p95 TTFT (ms) | Draft Accept | Mean Len | Think / Content / Tool chunks | GDP 1-slot splits |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for run in report["runs"]:
        for cat, c in run["categories"].items():
            s = c["server"]
            acc = f"{s['draft_accept_rate']*100:.1f}%" if s["draft_accept_rate"] is not None else "—"
            mlen = f"{s['mean_accept_len']:.2f}" if s["mean_accept_len"] is not None else "—"
            chunks = f"{c['think_chunks']} / {c['content_chunks']} / {c['tool_chunks']}"
            lines.append(
                f"| `{run['label']}` | {run['np']} | `{cat}` | **{s['eval_tok_s_per_slot_avg']:.2f}** | "
                f"**{c['agg_wall_tok_s']:.2f}** | {s['prompt_tok_s_avg']:.1f} | {c['p95_ttft_ms']:.0f} | "
                f"{acc} | {mlen} | {chunks} | {s['gdp_1slot_splits']} |"
            )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="Run NemoChonk agentic session replay benchmark.")
    ap.add_argument("--bin-dir", required=True, help="Directory containing llama-server")
    ap.add_argument("--model", required=True, help="Main GGUF path (shard 1 of 2)")
    ap.add_argument("--draft", action="append", default=[], help="Draft spec: label:path:n_max (repeatable)")
    ap.add_argument("--draft-sampling", default="probabilistic", choices=["greedy", "probabilistic"], help="MTP draft sampling mode (default: probabilistic)")
    ap.add_argument("--np-list", default="1,4", help="Comma-separated -np values (default: 1,4)")
    ap.add_argument("--categories", default="prose_thinking,code,agentic_multiturn", help="Comma-separated categories")
    ap.add_argument("--sessions", default=os.path.join(os.path.dirname(__file__), "sessions.json"))
    ap.add_argument("--out-dir", required=True, help="Output directory for JSON/MD reports and server logs")
    ap.add_argument("--host-label", default="gorgon-halo")
    ap.add_argument("--port", type=int, default=18091)
    ap.add_argument("--skip-ar", action="store_true", help="Skip AR baseline")
    ap.add_argument("--continuous-queue", action="store_true", help="Refill finished slots continuously for --queue-seconds (eliminates fixed-batch tail drain)")
    ap.add_argument("--queue-seconds", type=float, default=35.0, help="Duration for --continuous-queue mode (default: 35s)")
    ap.add_argument("--ctx-per-slot", type=int, default=2048, help="KV context tokens per slot (e.g. 32768 for opencode_long; default: 2048)")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    with open(args.sessions, "r", encoding="utf-8") as f:
        sessions_data = json.load(f)

    np_list = [int(x.strip()) for x in args.np_list.split(",") if x.strip()]
    cats = [x.strip() for x in args.categories.split(",") if x.strip()]

    configs: List[Tuple[str, Optional[str], int]] = []
    if not args.skip_ar:
        configs.append(("AR", None, 0))
    for spec in args.draft:
        parts = spec.split(":")
        if len(parts) != 3:
            raise ValueError(f"Invalid --draft spec '{spec}'; expected label:path:n_max")
        configs.append((parts[0], parts[1], int(parts[2])))

    runs = []
    for np_slots in np_list:
        for label, dpath, nmax in configs:
            print(f"=== Running {label} @ -np {np_slots} ({','.join(cats)}) ===", flush=True)
            res = run_config(
                bin_dir=args.bin_dir,
                model_path=args.model,
                draft_path=dpath,
                n_max=nmax,
                draft_sampling=args.draft_sampling,
                np_slots=np_slots,
                port=args.port,
                sessions_data=sessions_data,
                categories=cats,
                log_dir=args.out_dir,
                label=label,
                continuous_queue=args.continuous_queue,
                queue_seconds=args.queue_seconds,
                ctx_per_slot=args.ctx_per_slot,
            )
            runs.append(res)
            for cat, c in res["categories"].items():
                s = c["server"]
                print(
                    f"  [{label} np={np_slots} {cat}] eval={s['eval_tok_s_per_slot_avg']:.2f} t/s "
                    f"agg={c['agg_wall_tok_s']:.2f} t/s accept={s['draft_accept_rate']} "
                    f"mean_len={s['mean_accept_len']} p95_ttft={c['p95_ttft_ms']:.0f}ms",
                    flush=True,
                )

    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    report = {
        "timestamp": ts,
        "host": args.host_label,
        "model": os.path.basename(args.model),
        "draft_sampling": args.draft_sampling,
        "runs": runs,
    }
    json_path = os.path.join(args.out_dir, f"{ts}_agentic_replay.json")
    md_path = os.path.join(args.out_dir, f"{ts}_agentic_replay.md")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    md = render_markdown(report)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md)

    print(f"\nWrote:\n  {json_path}\n  {md_path}\n", flush=True)
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
