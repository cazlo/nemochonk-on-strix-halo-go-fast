#!/usr/bin/env python3
"""Parse rocprofv3 --kernel-trace CSV output into NemoChonk kernel-family breakdown.

Per-kernel GPU execution time from rocprofv3 is significantly less sensitive to
host CPU / shared-box noise than wall-clock timing on strix-halo.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

# Ordered rules: first match wins
KERNEL_FAMILIES: list[tuple[str, re.Pattern[str]]] = [
    ("gdp_recurrent", re.compile(r"gated_delta|delta_net|gdp|ssm_conv|conv1d", re.I)),
    ("lightning_indexer", re.compile(r"lightning_indexer|nemochonk_indexer|indexer|topk_gather", re.I)),
    ("flash_attn", re.compile(r"flash_attn|fattn|gqa16|gqa8|fa_hip|soft_max", re.I)),
    ("moe_act_quant", re.compile(r"softcap|relu_sqr|moe_act|act_quant|quantize_mmq_q8_1", re.I)),
    ("moe_mul_mat_id", re.compile(r"mul_mat_id|moe|mxfp4|grouped_.*q4|kvalues_fp4", re.I)),
    ("dense_gemm_gemv", re.compile(r"mul_mat|mmvq|mmq|mmf|gemv|gemm|rocblas|Cijk_", re.I)),
    ("norms_hc_residual", re.compile(r"rms_norm|layer_norm|hc_read|hc_write|hc_residual|norm", re.I)),
    ("quant_and_copy", re.compile(r"quantize|dequantize|cpy|dup|cont|get_rows|set_rows|transpose|permute|rope", re.I)),
]


def classify_kernel(name: str) -> str:
    for fam, pat in KERNEL_FAMILIES:
        if pat.search(name):
            return fam
    return "elementwise_misc"


def parse_kernel_trace_csv(csv_path: Path) -> dict[str, Any]:
    """Parse rocprofv3 kernel_trace.csv (Start_Timestamp / End_Timestamp in ns)."""
    by_family: dict[str, dict[str, Any]] = defaultdict(lambda: {"calls": 0, "total_ns": 0})
    by_kernel: dict[str, dict[str, Any]] = defaultdict(lambda: {"calls": 0, "total_ns": 0, "family": ""})
    total_ns = 0
    total_calls = 0

    with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"{csv_path}: empty CSV")

        # Handle rocprofv3 column name variations across ROCm versions
        fields = set(reader.fieldnames)
        name_col = next(
            (c for c in ("Kernel_Name", "KernelName", "Name", "name") if c in fields),
            None,
        )
        start_col = next(
            (c for c in ("Start_Timestamp", "BeginNs", "StartNs", "start") if c in fields),
            None,
        )
        end_col = next(
            (c for c in ("End_Timestamp", "EndNs", "end") if c in fields),
            None,
        )
        dur_col = next(
            (c for c in ("Duration", "DurationNs", "duration_ns") if c in fields),
            None,
        )

        if not name_col or (not dur_col and not (start_col and end_col)):
            raise ValueError(f"{csv_path}: unrecognized rocprofv3 CSV columns: {reader.fieldnames}")

        for row in reader:
            kname = row[name_col]
            if dur_col and row.get(dur_col):
                dur_ns = int(float(row[dur_col]))
            else:
                dur_ns = int(row[end_col]) - int(row[start_col])  # type: ignore[index]
            if dur_ns < 0:
                continue

            fam = classify_kernel(kname)
            by_family[fam]["calls"] += 1
            by_family[fam]["total_ns"] += dur_ns

            by_kernel[kname]["calls"] += 1
            by_kernel[kname]["total_ns"] += dur_ns
            by_kernel[kname]["family"] = fam

            total_ns += dur_ns
            total_calls += 1

    families_out = []
    for fam, d in sorted(by_family.items(), key=lambda kv: kv[1]["total_ns"], reverse=True):
        pct = (d["total_ns"] / total_ns * 100.0) if total_ns else 0.0
        families_out.append({
            "family": fam,
            "calls": d["calls"],
            "total_ms": round(d["total_ns"] / 1e6, 3),
            "pct_gpu_time": round(pct, 2),
            "mean_us": round((d["total_ns"] / d["calls"]) / 1e3, 2) if d["calls"] else 0.0,
        })

    top_kernels = []
    for kname, d in sorted(by_kernel.items(), key=lambda kv: kv[1]["total_ns"], reverse=True)[:25]:
        pct = (d["total_ns"] / total_ns * 100.0) if total_ns else 0.0
        top_kernels.append({
            "kernel": kname[:180],
            "family": d["family"],
            "calls": d["calls"],
            "total_ms": round(d["total_ns"] / 1e6, 3),
            "pct_gpu_time": round(pct, 2),
            "mean_us": round((d["total_ns"] / d["calls"]) / 1e3, 2) if d["calls"] else 0.0,
        })

    return {
        "csv_path": str(csv_path),
        "total_calls": total_calls,
        "total_gpu_ms": round(total_ns / 1e6, 3),
        "families": families_out,
        "top_kernels": top_kernels,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Summarize rocprofv3 kernel-trace CSV by NemoChonk kernel family.")
    ap.add_argument("csv_path", type=Path, help="Path to rocprofv3 *_kernel_trace.csv")
    ap.add_argument("--json-out", type=Path, help="Optional JSON output path")
    args = ap.parse_args()

    result = parse_kernel_trace_csv(args.csv_path)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
