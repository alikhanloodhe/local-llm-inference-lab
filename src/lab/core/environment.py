"""Environment capture (methodology rule 6). Ported from the pilot's `app/runtime.py`, plus MLX
versions, GPU limits, thermal state and the lab's own git commit.

Every run directory gets an `environment.json`, so each number can be traced to the hardware,
software versions and power state that produced it.
"""

from __future__ import annotations

import platform
import subprocess
import sys
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import psutil

from lab.core.config import ROOT


def _run(cmd: list[str]) -> str | None:
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL, timeout=5).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def sysctl(key: str) -> str | None:
    return _run(["sysctl", "-n", key]) if sys.platform == "darwin" else None


def on_ac_power() -> bool | None:
    battery = psutil.sensors_battery()
    return None if battery is None else bool(battery.power_plugged)


def thermal_state() -> str | None:
    """`pmset -g therm` text. macOS prints 'No thermal warning level has been recorded' when cool."""

    out = _run(["pmset", "-g", "therm"]) if sys.platform == "darwin" else None
    return " | ".join(line.strip() for line in out.splitlines() if line.strip()) if out else None


def _pkg(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def git_state() -> dict[str, Any]:
    commit = _run(["git", "-C", str(ROOT), "rev-parse", "HEAD"])
    dirty = _run(["git", "-C", str(ROOT), "status", "--porcelain"])
    return {"commit": commit, "dirty": bool(dirty) if dirty is not None else None}


def capture_environment(extra: dict[str, Any] | None = None) -> dict[str, Any]:
    battery = psutil.sensors_battery()
    wired = sysctl("iogpu.wired_limit_mb")
    return {
        "captured_at": datetime.now().isoformat(timespec="seconds"),
        "command": " ".join([Path(sys.argv[0]).name, *sys.argv[1:]]),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "hardware_model": sysctl("hw.model"),
        "cpu_brand": sysctl("machdep.cpu.brand_string") or platform.processor(),
        "cpu_physical_cores": psutil.cpu_count(logical=False),
        "total_memory_bytes": psutil.virtual_memory().total,
        "available_memory_bytes": psutil.virtual_memory().available,
        "on_ac_power": on_ac_power(),
        "battery_percent": battery.percent if battery else None,
        "thermal_state": thermal_state(),
        # 0 means "macOS default"; the effective GPU limit is MLX's max_recommended_working_set_size.
        "iogpu_wired_limit_mb": int(wired) if wired and wired.isdigit() else None,
        "packages": {p: _pkg(p) for p in ("mlx", "mlx-lm", "transformers", "huggingface_hub", "numpy", "pydantic")},
        "lab_git": git_state(),
        **(extra or {}),
    }
