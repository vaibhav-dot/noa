"""
Cycling profile: which joint signal defines one crank revolution, how range of
motion is measured and how the fatigue components are weighted. The analysis
pipeline itself is in pose/analyzer.py.

Fatigue components (each 0 = baseline, 1 = "fully broken down", see FATIGUE_SCALE):
  rom_loss     shorter main range of motion
  speed_loss   slower peak limb speed
  sway         more upper-body rocking per cycle
  slouch       posture (trunk lean, head forward, trunk compression)
  variability  less steady cycle period (and range of motion, if in cv_keys)
  jerk         less smooth movement
  rate_loss    lower cadence
"""
from dataclasses import dataclass, field
from typing import Callable, Optional

from .signal import value_range


@dataclass(frozen=True)
class Profile:
    name: str
    band_hz: tuple             # plausible cycle frequency range (Hz)
    per_min: float             # cycles/s -> reported unit per minute
    rate_unit: str
    effector: str              # limb whose speed is tracked: "wrist" or "ankle"
    rom_label: str             # what rom_main measures
    signal: str                # per-frame feature whose oscillation defines one cycle
    rom_main: Callable         # cycle arrays (dict of np arrays) -> main range of motion
    weights: dict              # fatigue component weights (missing = 0)
    cv_keys: tuple = ("period",)       # cycle metrics whose variability counts
    baseline_cycles: int = 40
    extra_features: Optional[Callable] = None   # factory -> fn(f, P, side_idx, dt) adding frame keys
    extra_metrics: Optional[Callable] = None    # fn(arrays, t_start, t_end) -> dict of cycle metrics
    notes: str = field(default="", compare=False)


# --------------------------------------------------------------------------
# Cycling: one cycle = one crank revolution; signal = knee angle
# --------------------------------------------------------------------------
CYCLING = Profile(
    # 18-138 rpm: heavy resistance can push cadence down to ~20-35 rpm (P01, Wattbike at 10)
    name="cycling", band_hz=(0.3, 2.3), per_min=60.0, rate_unit="rpm",
    effector="ankle", rom_label="knee range of motion (deg)", signal="knee",
    rom_main=lambda a: value_range(a["knee"]),
    # Tuned on a 5-min seated cross-trainer video (2026-12-01):
    # - foot speed is set by cadence on a machine -> speed_loss unused, upper-body sway used instead
    # - knee range of motion is fixed by the crank -> changes are tracking drift (weight 0, still logged)
    # - jerk barely moves on a fixed pedal path -> small weight until a tiring session shows otherwise
    weights=dict(rom_loss=0.0, sway=0.20, slouch=0.30, variability=0.20, jerk=0.05, rate_loss=0.15),
)


PROFILES = {p.name: p for p in (CYCLING,)}
