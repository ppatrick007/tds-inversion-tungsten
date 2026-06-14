"""Stateful multi-stage thermal-history engine: irradiate -> (load -> ramp -> cool) x k."""
from __future__ import annotations
from dataclasses import dataclass, field


@dataclass
class Stage:
    kind: str            # "irradiate" | "load" | "ramp" | "cool" | "hold"
    duration_s: float
    T_start: float
    T_end: float
    beta: float          # K/s (ramp rate; 0 for constant-T stages)
    flux: float          # incident H/D flux during the stage (m^-2 s^-1), 0 if none
    meta: dict = field(default_factory=dict)

    def temperature(self, t_local: float) -> float:
        if self.kind in ("ramp", "cool") and self.duration_s > 0:
            frac = min(max(t_local / self.duration_s, 0.0), 1.0)
            return self.T_start + (self.T_end - self.T_start) * frac
        return self.T_start


@dataclass
class Protocol:
    stages: list[Stage]
