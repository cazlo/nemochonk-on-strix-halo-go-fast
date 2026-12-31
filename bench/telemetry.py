#!/usr/bin/env python3
"""System noise telemetry collector for strix-halo (RDNA 3.5 / gfx1151).

Captures CPU loadavg, GPU busy %, DPM SCLK/MCLK/FCLK/SOCCLK & performance level,
VRAM/GTT memory usage, and concurrent GPU processes BEFORE and DURING benchmark runs.

Uses zero-overhead Linux sysfs (/sys/class/drm/card*/device, /proc/loadavg, /proc/*/fd)
so polling every 0.5s adds negligible noise, and optionally queries amd-smi when available.
"""

from __future__ import annotations

import json
import os
import re
import statistics
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def _find_amdgpu_card_dir() -> Path | None:
    drm = Path("/sys/class/drm")
    if not drm.exists():
        return None
    for card in sorted(drm.glob("card[0-9]*")):
        dev = card / "device"
        if (dev / "gpu_busy_percent").exists() and (dev / "mem_info_gtt_total").exists():
            return dev
    return None


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return None


def _read_int(path: Path) -> int | None:
    s = _read_text(path)
    if s is None:
        return None
    try:
        return int(s)
    except ValueError:
        return None


def _parse_active_dpm_clock(text: str | None) -> str | None:
    if not text:
        return None
    for line in text.splitlines():
        if "*" in line:
            return line.strip()
    # Fallback: first line if no active marker
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    return lines[0] if lines else None


def _find_gpu_processes(exclude_pids: set[int] | None = None) -> list[dict[str, Any]]:
    """Find processes holding /dev/kfd or /dev/dri/render* fds."""
    exclude = exclude_pids or set()
    procs: list[dict[str, Any]] = []
    proc_root = Path("/proc")
    if not proc_root.exists():
        return procs

    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid in exclude:
            continue
        fd_dir = entry / "fd"
        devices: set[str] = set()
        try:
            for fd in fd_dir.iterdir():
                try:
                    target = os.readlink(fd)
                except OSError:
                    continue
                if target.startswith("/dev/kfd") or target.startswith("/dev/dri/render"):
                    devices.add(target)
        except OSError:
            continue
        if devices:
            comm = _read_text(entry / "comm") or "unknown"
            cmdline_raw = _read_text(entry / "cmdline") or ""
            cmdline = cmdline_raw.replace("\x00", " ").strip()[:160]
            procs.append({
                "pid": pid,
                "comm": comm,
                "cmdline": cmdline,
                "devices": sorted(devices),
                "has_kfd": any(d.startswith("/dev/kfd") for d in devices),
            })
    return procs


def sample_local_telemetry(exclude_pids: set[int] | None = None) -> dict[str, Any]:
    """Take a single low-overhead telemetry snapshot on the local host."""
    ts = time.time()
    loadavg = [None, None, None]
    la_txt = _read_text(Path("/proc/loadavg"))
    if la_txt:
        parts = la_txt.split()
        if len(parts) >= 3:
            loadavg = [float(parts[0]), float(parts[1]), float(parts[2])]

    card = _find_amdgpu_card_dir()
    gpu: dict[str, Any] = {}
    if card is not None:
        gpu = {
            "card_device": str(card),
            "gpu_busy_percent": _read_int(card / "gpu_busy_percent"),
            "vram_used_bytes": _read_int(card / "mem_info_vram_used"),
            "vram_total_bytes": _read_int(card / "mem_info_vram_total"),
            "gtt_used_bytes": _read_int(card / "mem_info_gtt_used"),
            "gtt_total_bytes": _read_int(card / "mem_info_gtt_total"),
            "sclk": _parse_active_dpm_clock(_read_text(card / "pp_dpm_sclk")),
            "mclk": _parse_active_dpm_clock(_read_text(card / "pp_dpm_mclk")),
            "fclk": _parse_active_dpm_clock(_read_text(card / "pp_dpm_fclk")),
            "socclk": _parse_active_dpm_clock(_read_text(card / "pp_dpm_socclk")),
            "dpm_level": _read_text(card / "power_dpm_force_performance_level"),
            "dpm_state": _read_text(card / "power_dpm_state"),
        }

    procs = _find_gpu_processes(exclude_pids)
    return {
        "timestamp": ts,
        "loadavg_1m": loadavg[0],
        "loadavg_5m": loadavg[1],
        "loadavg_15m": loadavg[2],
        "gpu": gpu,
        "gpu_processes": procs,
        "kfd_process_count": sum(1 for p in procs if p["has_kfd"]),
    }


REMOTE_SAMPLE_CMD = r"""python3 -c '
import json, os, time
from pathlib import Path

def rt(p):
    try: return Path(p).read_text().strip()
    except OSError: return None

def ri(p):
    s = rt(p)
    try: return int(s) if s is not None else None
    except ValueError: return None

def dpm(s):
    if not s: return None
    for l in s.splitlines():
        if "*" in l: return l.strip()
    ls = [l.strip() for l in s.splitlines() if l.strip()]
    return ls[0] if ls else None

la = (rt("/proc/loadavg") or "0 0 0").split()[:3]
card = None
for c in sorted(Path("/sys/class/drm").glob("card[0-9]*")):
    d = c / "device"
    if (d / "gpu_busy_percent").exists() and (d / "mem_info_gtt_total").exists():
        card = d; break

gpu = {}
if card:
    gpu = {
        "card_device": str(card),
        "gpu_busy_percent": ri(card / "gpu_busy_percent"),
        "vram_used_bytes": ri(card / "mem_info_vram_used"),
        "vram_total_bytes": ri(card / "mem_info_vram_total"),
        "gtt_used_bytes": ri(card / "mem_info_gtt_used"),
        "gtt_total_bytes": ri(card / "mem_info_gtt_total"),
        "sclk": dpm(rt(card / "pp_dpm_sclk")),
        "mclk": dpm(rt(card / "pp_dpm_mclk")),
        "fclk": dpm(rt(card / "pp_dpm_fclk")),
        "socclk": dpm(rt(card / "pp_dpm_socclk")),
        "dpm_level": rt(card / "power_dpm_force_performance_level"),
        "dpm_state": rt(card / "power_dpm_state"),
    }

procs = []
for e in Path("/proc").iterdir():
    if not e.name.isdigit(): continue
    devs = set()
    try:
        for fd in (e / "fd").iterdir():
            try: t = os.readlink(fd)
            except OSError: continue
            if t.startswith("/dev/kfd") or t.startswith("/dev/dri/render"):
                devs.add(t)
    except OSError: continue
    if devs:
        procs.append({
            "pid": int(e.name),
            "comm": rt(e / "comm") or "unknown",
            "cmdline": (rt(e / "cmdline") or "").replace("\x00", " ").strip()[:160],
            "devices": sorted(devs),
            "has_kfd": any(d.startswith("/dev/kfd") for d in devs),
        })

print(json.dumps({
    "timestamp": time.time(),
    "loadavg_1m": float(la[0]),
    "loadavg_5m": float(la[1]),
    "loadavg_15m": float(la[2]),
    "gpu": gpu,
    "gpu_processes": procs,
    "kfd_process_count": sum(1 for p in procs if p["has_kfd"]),
}))
'"""


def sample_telemetry(ssh_host: str | None = None, exclude_pids: set[int] | None = None) -> dict[str, Any]:
    """Sample telemetry locally or over SSH."""
    if not ssh_host:
        return sample_local_telemetry(exclude_pids)
    res = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", ssh_host, REMOTE_SAMPLE_CMD],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        return {"timestamp": time.time(), "error": res.stderr.strip() or f"ssh rc={res.returncode}"}
    try:
        return json.loads(res.stdout)
    except json.JSONDecodeError as exc:
        return {"timestamp": time.time(), "error": f"json decode error: {exc}"}


@dataclass
class NoiseMonitor:
    """Polls telemetry before and during a benchmark execution."""

    ssh_host: str | None = None
    interval_sec: float = 0.5
    pre_sample: dict[str, Any] = field(default_factory=dict)
    during_samples: list[dict[str, Any]] = field(default_factory=list)
    post_sample: dict[str, Any] = field(default_factory=dict)
    _stop: threading.Event = field(default_factory=threading.Event, repr=False)
    _thread: threading.Thread | None = field(default=None, repr=False)

    def start(self) -> None:
        self.pre_sample = sample_telemetry(self.ssh_host)
        self.during_samples = []
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_sec):
            self.during_samples.append(sample_telemetry(self.ssh_host))

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        self.post_sample = sample_telemetry(self.ssh_host)
        return self.summarize()

    def summarize(self) -> dict[str, Any]:
        pre_gpu = self.pre_sample.get("gpu", {})
        pre_busy = pre_gpu.get("gpu_busy_percent")
        pre_load = self.pre_sample.get("loadavg_1m")
        pre_kfd = self.pre_sample.get("kfd_process_count", 0)

        during_busys = [
            s["gpu"]["gpu_busy_percent"]
            for s in self.during_samples
            if isinstance(s.get("gpu", {}).get("gpu_busy_percent"), int)
        ]
        during_loads = [
            s["loadavg_1m"]
            for s in self.during_samples
            if isinstance(s.get("loadavg_1m"), (int, float))
        ]
        during_gtt_gb = [
            s["gpu"]["gtt_used_bytes"] / (1024**3)
            for s in self.during_samples
            if isinstance(s.get("gpu", {}).get("gtt_used_bytes"), int)
        ]
        during_kfd = [s.get("kfd_process_count", 0) for s in self.during_samples]

        flags: list[str] = []
        if pre_busy is not None and pre_busy > 10:
            flags.append(f"NOISY_PRE_GPU_BUSY({pre_busy}%)")
        if pre_kfd and pre_kfd > 0:
            flags.append(f"NOISY_PRE_KFD_PROCS({pre_kfd})")
        if pre_load is not None and pre_load > 4.0:
            flags.append(f"NOISY_PRE_CPU_LOAD({pre_load:.2f})")
        if during_kfd and max(during_kfd) > 1:
            flags.append(f"NOISY_CONCURRENT_KFD({max(during_kfd)})")

        return {
            "pre": self.pre_sample,
            "post": self.post_sample,
            "during_sample_count": len(self.during_samples),
            "during_gpu_busy_median": statistics.median(during_busys) if during_busys else None,
            "during_gpu_busy_max": max(during_busys) if during_busys else None,
            "during_loadavg_1m_max": max(during_loads) if during_loads else None,
            "during_gtt_used_gb_max": round(max(during_gtt_gb), 2) if during_gtt_gb else None,
            "noise_flags": flags,
            "noise_status": "CLEAN" if not flags else "NOISY",
        }


def robust_stats(values: list[float]) -> dict[str, Any]:
    """Compute median, IQR, min, max, and spread % for repeated measurements."""
    if not values:
        return {"n": 0, "median": None, "iqr": None, "min": None, "max": None, "spread_pct": None}
    s = sorted(values)
    n = len(s)
    med = statistics.median(s)
    if n >= 4:
        qs = statistics.quantiles(s, n=4)
        iqr = qs[2] - qs[0]
    elif n >= 2:
        iqr = s[-1] - s[0]
    else:
        iqr = 0.0
    spread_pct = (iqr / med * 100.0) if med else 0.0
    return {
        "n": n,
        "values": [round(v, 4) for v in values],
        "median": round(med, 4),
        "iqr": round(iqr, 4),
        "min": round(s[0], 4),
        "max": round(s[-1], 4),
        "spread_pct": round(spread_pct, 2),
        "high_variance": spread_pct > 5.0,
    }


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Sample GPU/CPU noise telemetry on local host or via SSH.")
    ap.add_argument("--ssh-host", help="Optional SSH host (e.g. strix-halo)")
    args = ap.parse_args()
    print(json.dumps(sample_telemetry(args.ssh_host), indent=2))
