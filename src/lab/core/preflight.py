"""Preflight (methodology rule 7): refuse to time anything on battery; warn on a busy machine.

The pilot ran on battery, which invalidated its timings: macOS lowers GPU/CPU clocks to save power.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import psutil

from lab.core.config import PreflightConfig
from lab.core.environment import on_ac_power


class PreflightError(SystemExit):
    pass


@dataclass
class PreflightReport:
    on_ac_power: bool | None
    background_cpu_percent: float
    warnings: list[str] = field(default_factory=list)


def run_preflight(cfg: PreflightConfig, *, ac_power: bool | None = None, cpu_percent: float | None = None,
                  allow_battery: bool = False) -> PreflightReport:
    """`ac_power` and `cpu_percent` are injectable for tests; by default they are measured."""

    ac = on_ac_power() if ac_power is None else ac_power
    cpu = psutil.cpu_percent(interval=1.0) if cpu_percent is None else cpu_percent
    report = PreflightReport(on_ac_power=ac, background_cpu_percent=cpu)
    if cfg.require_ac_power and ac is False:
        if not allow_battery:
            raise PreflightError("Preflight: running on battery. Plug in to AC power (timings on battery are "
                                 "invalid), or pass --allow-battery for a non-timing test run.")
        report.warnings.append("running on battery (--allow-battery): timings are not valid")
    if cpu > cfg.max_background_cpu:
        report.warnings.append(f"background CPU is {cpu:.0f}% (> {cfg.max_background_cpu:.0f}%): "
                               "close other apps for clean timings")
    return report
