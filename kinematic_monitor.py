#!/usr/bin/env python3
"""
kinematic_monitor.py
====================
Markerless kinematic monitoring for ergometer rowing, stationary cycling and
treadmill running with MediaPipe Pose + OpenCV.

Per frame it tracks joint angles, joint angular velocities, end-effector
speeds, posture (slouching) and cadence / stroke rate. Per movement cycle it
measures range of motion, left/right asymmetry, smoothness and variability.
After a short baseline it compares each new cycle with the athlete's own
"fresh" movement pattern and outputs two continuous scores:

  * Physical Intensity Score (0-100): how hard the athlete is moving right now
    (cadence + limb speed).
  * Fatigue Index (0-100): how far the movement has broken down from baseline
    (shorter range of motion, slower peak limb speed, slouching, more
    asymmetry, more cycle-to-cycle variability, jerkier motion, falling rate).

Usage
-----
  python kinematic_monitor.py --activity rowing  --source erg.mp4
  python kinematic_monitor.py --activity cycling --source 0            # webcam
  python kinematic_monitor.py --activity running --source run.mp4 --save-video --no-display

Outputs (in --out, default ./results/<source-name>/):
  frames.csv    one row per frame: rate, intensity, fatigue, slouch, angles, velocities
  cycles.csv    one row per stroke / revolution / stride, with fatigue components
  summary.json  session summary and baseline values
  timeline.png  plot of the scores over time (if matplotlib is installed)
  overlay.mp4   annotated video (with --save-video)

Camera set-up: side-on (sagittal) view, whole body in frame, camera at about
hip height, 3-4 m away, 60 fps if possible (needed for running). A 30-45
degree front-oblique view gives better left/right asymmetry, because in a pure
side view the far limbs are partly hidden.

Requires: pip install mediapipe opencv-python numpy   (matplotlib optional)
"""

import argparse
import csv
import json
import math
import os
import sys
import time
import urllib.request
from collections import deque
from dataclasses import dataclass, field

import numpy as np

# --------------------------------------------------------------------------
# MediaPipe landmark indices (33-point BlazePose topology)
# --------------------------------------------------------------------------
NOSE, L_EAR, R_EAR = 0, 7, 8
L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW, L_WRIST, R_WRIST = 11, 12, 13, 14, 15, 16
L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANKLE, R_ANKLE = 23, 24, 25, 26, 27, 28
L_HEEL, R_HEEL, L_FOOT, R_FOOT = 29, 30, 31, 32

# (shoulder, elbow, wrist, hip, knee, ankle, foot) per side
SIDES = {
    "L": (L_SHOULDER, L_ELBOW, L_WRIST, L_HIP, L_KNEE, L_ANKLE, L_FOOT),
    "R": (R_SHOULDER, R_ELBOW, R_WRIST, R_HIP, R_KNEE, R_ANKLE, R_FOOT),
}

SKELETON = [
    (L_SHOULDER, R_SHOULDER), (L_HIP, R_HIP), (L_SHOULDER, L_HIP), (R_SHOULDER, R_HIP),
    (L_SHOULDER, L_ELBOW), (L_ELBOW, L_WRIST), (R_SHOULDER, R_ELBOW), (R_ELBOW, R_WRIST),
    (L_HIP, L_KNEE), (L_KNEE, L_ANKLE), (R_HIP, R_KNEE), (R_KNEE, R_ANKLE),
    (L_ANKLE, L_HEEL), (L_HEEL, L_FOOT), (L_ANKLE, L_FOOT),
    (R_ANKLE, R_HEEL), (R_HEEL, R_FOOT), (R_ANKLE, R_FOOT), (L_EAR, R_EAR),
]

# Segment (proximal, distal, fraction of body mass), after Winter (2009).
# Forearm and hand are lumped into one segment.
SEGMENTS = [
    (L_SHOULDER, L_ELBOW, 0.028), (R_SHOULDER, R_ELBOW, 0.028),
    (L_ELBOW, L_WRIST, 0.022), (R_ELBOW, R_WRIST, 0.022),
    (L_HIP, L_KNEE, 0.100), (R_HIP, R_KNEE, 0.100),
    (L_KNEE, L_ANKLE, 0.0465), (R_KNEE, R_ANKLE, 0.0465),
    (L_ANKLE, L_FOOT, 0.0145), (R_ANKLE, R_FOOT, 0.0145),
]
TRUNK_MASS = 0.578  # trunk + head/neck

ANGLE_BASES = ("knee", "hip", "elbow", "ankle")
UP = np.array([0.0, -1.0, 0.0])  # MediaPipe world y-axis points down


# --------------------------------------------------------------------------
# Activity profiles
# --------------------------------------------------------------------------
@dataclass
class Profile:
    name: str
    band_hz: tuple          # plausible movement-cycle frequency range
    per_min: float          # cycles/s -> reported unit per minute
    rate_unit: str
    rate_ref: tuple         # reported rate that maps to intensity 0 and 1
    speed_keys: tuple       # end effectors used for limb speed
    speed_ref: float        # mean end-effector speed (m/s) that maps to intensity 1
    sym_keys: tuple         # L/R features compared for asymmetry
    rom_label: str          # what the main range-of-motion measure is
    antiphase: bool         # L/R move in antiphase (cycling, running) or together (rowing)
    weights: dict = field(default_factory=dict)  # fatigue component weights


PROFILES = {
    # One cycle = one stroke. Signal: mean knee angle (both legs drive together).
    "rowing": Profile(
        name="rowing", band_hz=(0.25, 0.80), per_min=60.0, rate_unit="spm",
        rate_ref=(16.0, 36.0), speed_keys=("wrist_L_speed", "wrist_R_speed"), speed_ref=1.1,
        sym_keys=("knee", "hip", "elbow"), rom_label="stroke length (hand-foot travel, m)",
        antiphase=False,
        weights=dict(rom_loss=0.20, speed_loss=0.20, slouch=0.20, asymmetry=0.10,
                     variability=0.10, jerk=0.10, rate_loss=0.10)),
    # One cycle = one crank revolution. Signal: left minus right knee angle.
    "cycling": Profile(
        name="cycling", band_hz=(0.6, 2.3), per_min=60.0, rate_unit="rpm",
        rate_ref=(50.0, 110.0), speed_keys=("ankle_L_speed", "ankle_R_speed"), speed_ref=1.8,
        sym_keys=("knee", "hip", "ankle"), rom_label="knee range of motion (deg)",
        antiphase=True,
        weights=dict(rom_loss=0.05, speed_loss=0.15, slouch=0.25, asymmetry=0.20,
                     variability=0.15, jerk=0.10, rate_loss=0.10)),
    # One cycle = one stride (two steps). Signal: fore-aft L-R ankle separation.
    "running": Profile(
        name="running", band_hz=(0.55, 1.9), per_min=120.0, rate_unit="steps/min",
        rate_ref=(140.0, 190.0), speed_keys=("ankle_L_speed", "ankle_R_speed"), speed_ref=3.5,
        sym_keys=("knee", "elbow", "ankle_exc"), rom_label="ankle fore-aft excursion (m)",
        antiphase=True,
        weights=dict(rom_loss=0.15, speed_loss=0.15, slouch=0.20, asymmetry=0.20,
                     variability=0.10, jerk=0.10, rate_loss=0.10)),
}

# Change in each fatigue component that counts as "fully broken down" (= 1.0)
FATIGUE_SCALE = dict(rom_loss=0.15,      # 15 % shorter range of motion
                     speed_loss=0.20,    # 20 % lower peak limb speed
                     asymmetry=10.0,     # +10 symmetry-index points
                     variability=0.05,   # +5 % coefficient of variation
                     jerk=1.0,           # +1 log-unit dimensionless jerk
                     rate_loss=0.10)     # 10 % lower cadence
# Slouch sub-scales: change that counts as 1.0
SLOUCH_SCALE = dict(neck_flex=15.0, trunk_flex=10.0, trunk_compression=0.06)


# --------------------------------------------------------------------------
# Small signal-processing helpers
# --------------------------------------------------------------------------
class OneEuroFilter:
    """Adaptive low-pass filter (Casiez et al. 2012); works on numpy arrays."""

    def __init__(self, min_cutoff=1.5, beta=1.5, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.reset()

    def reset(self):
        self.t_prev = self.x_prev = self.dx_prev = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, t, x):
        x = np.asarray(x, dtype=float)
        if self.t_prev is None or t - self.t_prev > 0.5:
            self.t_prev, self.x_prev, self.dx_prev = t, x, np.zeros_like(x)
            return x
        dt = max(t - self.t_prev, 1e-3)
        dx = (x - self.x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1 - a_d) * self.dx_prev
        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1 - a) * self.x_prev
        self.t_prev, self.x_prev, self.dx_prev = t, x_hat, dx_hat
        return x_hat


def ema_alpha(dt, tau):
    return 1.0 - math.exp(-dt / max(tau, 1e-6))


def angle3(a, b, c):
    """Angle ABC in degrees."""
    return angle_between(a - b, c - b)


def angle_between(u, v):
    n = np.linalg.norm(u) * np.linalg.norm(v)
    if n < 1e-9:
        return float("nan")
    return math.degrees(math.acos(float(np.clip(np.dot(u, v) / n, -1.0, 1.0))))


def gaussian_smooth(x, sigma_samples):
    if sigma_samples <= 0 or len(x) < 3:
        return x
    r = int(3 * sigma_samples)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma_samples) ** 2)
    k /= k.sum()
    xp = np.pad(x, r, mode="edge")
    return np.convolve(xp, k, mode="valid")


def jerk_cost(t, x, fs=60.0):
    """Log dimensionless jerk of one cycle of signal x (higher = less smooth)."""
    if len(t) < 8 or t[-1] - t[0] <= 0:
        return float("nan")
    tt = np.arange(t[0], t[-1], 1.0 / fs)
    if len(tt) < 8:
        return float("nan")
    xx = gaussian_smooth(np.interp(tt, t, x), sigma_samples=0.03 * fs)
    dt = 1.0 / fs
    v = np.gradient(xx, dt)
    j = np.gradient(np.gradient(v, dt), dt)
    vpeak = np.max(np.abs(v))
    if vpeak < 1e-9:
        return float("nan")
    T = tt[-1] - tt[0]
    dj = (T ** 3 / vpeak ** 2) * np.sum(j ** 2) * dt
    return float(math.log(max(dj, 1e-12)))


def symmetry_index(left, right):
    """Robinson symmetry index, 0 = perfectly symmetric (in %)."""
    m = 0.5 * (abs(left) + abs(right))
    if not np.isfinite(m) or m < 1e-9:
        return float("nan")
    return 100.0 * abs(left - right) / m


def pos(x):
    return max(0.0, x) if np.isfinite(x) else 0.0


def nanmedian(values):
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], dtype=float)
    return float(np.median(v)) if len(v) else float("nan")


# --------------------------------------------------------------------------
# Cadence: spectral estimate over a sliding window
# --------------------------------------------------------------------------
class RateEstimator:
    def __init__(self, band_hz, fs=30.0):
        self.band = band_hz
        self.window = max(8.0, 3.0 / band_hz[0])  # >= 3 cycles of the slowest rate
        self.fs = fs
        self.t, self.x = deque(), deque()

    def push(self, t, x):
        if not np.isfinite(x):
            return
        self.t.append(t)
        self.x.append(x)
        while self.t and t - self.t[0] > self.window:
            self.t.popleft()
            self.x.popleft()

    def estimate(self):
        """Returns (frequency Hz, confidence 0-1) or (nan, 0)."""
        if len(self.t) < 20 or self.t[-1] - self.t[0] < 2.0 / self.band[0]:
            return float("nan"), 0.0
        t, x = np.asarray(self.t), np.asarray(self.x)
        tt = np.arange(t[0], t[-1], 1.0 / self.fs)
        xx = np.interp(tt, t, x)
        xx = xx - np.polyval(np.polyfit(tt - tt[0], xx, 1), tt - tt[0])
        xx = xx * np.hanning(len(xx))
        n = 1 << int(math.ceil(math.log2(len(xx) * 8)))
        spec = np.abs(np.fft.rfft(xx, n)) ** 2
        freqs = np.fft.rfftfreq(n, 1.0 / self.fs)
        band = (freqs >= self.band[0]) & (freqs <= self.band[1])
        if not band.any():
            return float("nan"), 0.0
        idx = np.flatnonzero(band)
        k = idx[np.argmax(spec[idx])]
        # parabolic interpolation of the peak
        if 0 < k < len(spec) - 1:
            a, b, c = spec[k - 1], spec[k], spec[k + 1]
            denom = a - 2 * b + c
            shift = 0.5 * (a - c) / denom if denom != 0 else 0.0
        else:
            shift = 0.0
        f = freqs[k] + shift * (freqs[1] - freqs[0])
        near = np.abs(freqs - f) <= 0.08
        conf = float(spec[near & band].sum() / max(spec[band].sum(), 1e-12))
        return float(f), conf


# --------------------------------------------------------------------------
# Cycle segmentation: hysteresis crossings of the de-meaned cycle signal
# --------------------------------------------------------------------------
class CycleDetector:
    def __init__(self, band_hz):
        self.min_period = 1.0 / band_hz[1]
        self.max_period = 1.0 / band_hz[0]
        self.mean = self.amp = None
        self.state = 0
        self.t_start = None   # last rising crossing (= cycle start)
        self.t_half = None    # falling crossing inside the current cycle
        self.t_prev = None

    def update(self, t, x, expected_period=None):
        """Returns ('cycle', t_start, t_half, t_end) | ('reset', t) | None."""
        if not np.isfinite(x):
            return None
        if self.mean is None:
            self.mean, self.amp, self.t_prev = x, 0.0, t
            return None
        dt = max(t - self.t_prev, 1e-3)
        self.t_prev = t
        tau = 2.0 * (expected_period or self.max_period)
        a = ema_alpha(dt, tau)
        self.mean += a * (x - self.mean)
        d = x - self.mean
        self.amp += a * (abs(d) - self.amp)
        h = 0.3 * self.amp
        if self.amp < 1e-6:
            return None

        event = None
        if self.state <= 0 and d > h:
            if self.state == -1:
                event = self._rising(t, expected_period)
            self.state = 1
        elif self.state >= 0 and d < -h:
            self.state = -1
            self.t_half = t
        return event

    def _rising(self, t, expected):
        if self.t_start is None:
            self.t_start = t
            return ("reset", t)
        period = t - self.t_start
        lo, hi = self.min_period, self.max_period
        if expected:
            lo, hi = max(lo, 0.55 * expected), min(hi, 1.7 * expected)
        if period < lo:
            return None  # noise crossing; keep accumulating the current cycle
        start, half = self.t_start, self.t_half
        self.t_start = t
        if period > hi or half is None or not (start < half < t):
            return ("reset", t)  # pause / lost tracking: drop this cycle
        return ("cycle", start, half, t)


# --------------------------------------------------------------------------
# Per-frame features
# --------------------------------------------------------------------------
class FeatureExtractor:
    """Joint angles, angular velocities, segment speeds and posture from world landmarks."""

    VEL_TAU = 1.0 / (2 * math.pi * 6.0)  # ~6 Hz low-pass on derivatives

    def __init__(self, profile):
        self.profile = profile
        self.t_prev = self.P_prev = None
        self.ang_prev = {}
        self.vel = {}
        self.seg_vel = None
        # running: online PCA of L-R ankle separation to find the fore-aft axis
        self.cov = np.eye(3) * 1e-4
        self.mu = np.zeros(3)
        self.axis = None

    def _deriv(self, key, value, dt):
        prev = self.ang_prev.get(key)
        self.ang_prev[key] = value
        if prev is None or dt is None or not (np.isfinite(prev) and np.isfinite(value)):
            return self.vel.get(key, 0.0)
        raw = (value - prev) / dt
        v = self.vel.get(key, raw)
        v += ema_alpha(dt, self.VEL_TAU) * (raw - v)
        self.vel[key] = v
        return v

    def __call__(self, t, P, vis):
        dt = None if self.t_prev is None or t - self.t_prev > 0.3 else max(t - self.t_prev, 1e-3)
        f = {"t": t}
        sh = 0.5 * (P[L_SHOULDER] + P[R_SHOULDER])
        hp = 0.5 * (P[L_HIP] + P[R_HIP])
        trunk = sh - hp

        for side, (s, e, w, h, k, a, ft) in SIDES.items():
            f[f"knee_{side}"] = angle3(P[h], P[k], P[a])
            f[f"hip_{side}"] = angle3(P[s], P[h], P[k])
            f[f"elbow_{side}"] = angle3(P[s], P[e], P[w])
            f[f"ankle_{side}"] = angle3(P[k], P[a], P[ft])
            f[f"vis_{side}"] = float(np.mean(vis[[s, e, w, h, k, a]]))

        # Posture
        f["trunk_flex"] = angle_between(trunk, UP)          # trunk lean from vertical
        ve = vis[[L_EAR, R_EAR]] + 1e-6
        ear = (P[L_EAR] * ve[0] + P[R_EAR] * ve[1]) / ve.sum()
        f["neck_flex"] = angle_between(ear - sh, trunk)      # head-forward angle
        f["trunk_len"] = float(np.linalg.norm(trunk))        # shortens as the spine rounds
        f["hand_foot"] = float(np.linalg.norm(
            0.5 * (P[L_WRIST] + P[R_WRIST]) - 0.5 * (P[L_ANKLE] + P[R_ANKLE])))

        # Running: project ankles onto the dominant fore-aft axis
        if self.profile.name == "running":
            d = P[L_ANKLE] - P[R_ANKLE]
            a = ema_alpha(dt or 1 / 30, 5.0)
            self.mu += a * (d - self.mu)
            dc = d - self.mu
            self.cov += a * (np.outer(dc, dc) - self.cov)
            w_, V = np.linalg.eigh(self.cov)
            axis = V[:, -1]
            if self.axis is not None and np.dot(axis, self.axis) < 0:
                axis = -axis
            self.axis = axis
            f["ankle_diff"] = float(np.dot(dc, axis))
            f["ankle_exc_L"] = float(np.dot(P[L_ANKLE] - hp, axis))
            f["ankle_exc_R"] = float(np.dot(P[R_ANKLE] - hp, axis))

        # Joint angular velocities (deg/s)
        for base in ANGLE_BASES:
            for side in ("L", "R"):
                key = f"{base}_{side}"
                f[f"{key}_vel"] = self._deriv(key, f[key], dt)
        f["trunk_flex_vel"] = self._deriv("trunk_flex", f["trunk_flex"], dt)

        # Linear speeds (m/s) and a kinetic-energy proxy (J/kg)
        if dt is not None and self.P_prev is not None:
            raw = (P - self.P_prev) / dt
            if self.seg_vel is None:
                self.seg_vel = raw
            self.seg_vel = self.seg_vel + ema_alpha(dt, self.VEL_TAU) * (raw - self.seg_vel)
        V = self.seg_vel if self.seg_vel is not None else np.zeros_like(P)
        for name, idx in (("wrist_L", L_WRIST), ("wrist_R", R_WRIST),
                          ("ankle_L", L_ANKLE), ("ankle_R", R_ANKLE)):
            f[f"{name}_speed"] = float(np.linalg.norm(V[idx]))
        ke = sum(m * float(np.sum((0.5 * (V[p] + V[d])) ** 2)) for p, d, m in SEGMENTS)
        vt = 0.25 * (V[L_SHOULDER] + V[R_SHOULDER] + V[L_HIP] + V[R_HIP])
        f["kinetic"] = 0.5 * (ke + TRUNK_MASS * float(np.sum(vt ** 2)))

        self.t_prev, self.P_prev = t, P.copy()
        return f

    def cycle_signal(self, f):
        name = self.profile.name
        if name == "rowing":
            return 0.5 * (f["knee_L"] + f["knee_R"])
        if name == "cycling":
            return f["knee_L"] - f["knee_R"]
        return f.get("ankle_diff", float("nan"))


# --------------------------------------------------------------------------
# Main analyzer
# --------------------------------------------------------------------------
FRAME_FIELDS = [
    "t", "pose_ok", "rate", "rate_conf", "intensity", "fatigue", "slouch", "asymmetry",
    "cycles", "calibrated", "trunk_flex", "neck_flex", "trunk_len", "kinetic",
    "knee_L", "knee_R", "hip_L", "hip_R", "elbow_L", "elbow_R", "ankle_L", "ankle_R",
    "knee_L_vel", "knee_R_vel", "hip_L_vel", "hip_R_vel", "elbow_L_vel", "elbow_R_vel",
    "ankle_L_vel", "ankle_R_vel", "trunk_flex_vel",
    "wrist_L_speed", "wrist_R_speed", "ankle_L_speed", "ankle_R_speed",
]


class KinematicAnalyzer:
    def __init__(self, activity, warmup_s=20.0, baseline_cycles=15, fps_hint=30.0):
        self.profile = PROFILES[activity]
        self.warmup_s = warmup_s
        self.n_baseline = baseline_cycles
        self.lm_filter = OneEuroFilter()
        self.features = FeatureExtractor(self.profile)
        self.rate_est = RateEstimator(self.profile.band_hz, fs=fps_hint)
        self.detector = CycleDetector(self.profile.band_hz)
        self.t0 = None
        self.freq, self.rate_conf, self._last_rate_t = float("nan"), 0.0, -1e9
        self.cycle_buf = []
        self.cycles = []            # all cycle metric dicts
        self.baseline_pool = []
        self.baseline = None
        self.fatigue = 0.0
        self.asymmetry = float("nan")
        self.ema = {}               # slow EMAs of posture & speed for continuous scores
        self.t_last = None

    # ---------------- public -----------------
    def reset_baseline(self):
        self.baseline, self.baseline_pool, self.fatigue = None, [], 0.0
        self.warmup_s = 0.0

    def update(self, t, P_world, vis):
        """Feed one frame of world landmarks (33x3, metres) + visibility (33,)."""
        if self.t0 is None:
            self.t0 = t
        P = self.lm_filter(t, P_world)
        f = self.features(t, P, np.asarray(vis, dtype=float))
        sig = self.features.cycle_signal(f)
        f["signal"] = sig

        self.rate_est.push(t, sig)
        if t - self._last_rate_t >= 0.5:
            self.freq, self.rate_conf = self.rate_est.estimate()
            self._last_rate_t = t
        expected = 1.0 / self.freq if np.isfinite(self.freq) and self.rate_conf > 0.2 else None

        self.cycle_buf.append(f)
        ev = self.detector.update(t, sig, expected)
        if ev is not None:
            if ev[0] == "cycle":
                _, t_start, t_half, t_end = ev
                frames = [fr for fr in self.cycle_buf if t_start <= fr["t"] <= t_end]
                self._on_cycle(frames, t_start, t_half, t_end)
            self.cycle_buf = [self.cycle_buf[-1]]

        self._update_emas(t, f, expected)
        return self._frame_row(t, f)

    def missing(self, t):
        """Call when no pose was detected in a frame."""
        row = {k: "" for k in FRAME_FIELDS}
        row.update(t=round(t, 4), pose_ok=0, fatigue=round(self.fatigue, 2),
                   cycles=len(self.cycles), calibrated=int(self.baseline is not None))
        return row

    @property
    def rate(self):
        return self.freq * self.profile.per_min if self.rate_conf > 0.15 else float("nan")

    # ---------------- continuous scores -----------------
    def _update_emas(self, t, f, expected):
        dt = 1 / 30 if self.t_last is None else max(t - self.t_last, 1e-3)
        self.t_last = t
        tau = expected or 2.0  # average over ~one cycle so in-cycle motion cancels
        speed = float(np.nanmean([f[k] for k in self.profile.speed_keys]))
        for k, v in (("trunk_flex", f["trunk_flex"]), ("neck_flex", f["neck_flex"]),
                     ("trunk_len", f["trunk_len"]), ("speed", speed)):
            if not np.isfinite(v):
                continue
            if k not in self.ema:
                self.ema[k] = v
            self.ema[k] += ema_alpha(dt, tau if k != "speed" else 3.0) * (v - self.ema[k])

    def _slouch(self, trunk_flex, neck_flex, trunk_len):
        """0 = baseline posture, 1 = clearly slouched. Needs a baseline."""
        b = self.baseline
        if b is None:
            return float("nan")
        parts = [
            pos(neck_flex - b["neck_flex"]) / SLOUCH_SCALE["neck_flex"],
            pos(trunk_flex - b["trunk_flex"]) / SLOUCH_SCALE["trunk_flex"],
            pos((b["trunk_len"] - trunk_len) / b["trunk_len"]) / SLOUCH_SCALE["trunk_compression"],
        ]
        return float(np.clip(np.mean(parts), 0.0, 1.5))

    def _intensity(self):
        p = self.profile
        lo, hi = p.rate_ref
        speed_n = np.clip(self.ema.get("speed", 0.0) / p.speed_ref, 0.0, 1.2)
        r = self.rate
        if np.isfinite(r):
            score = 0.5 * np.clip((r - lo) / (hi - lo), 0.0, 1.0) + 0.5 * speed_n
        else:
            score = 0.5 * speed_n
        return float(np.clip(score, 0.0, 1.0) * 100.0)

    def _frame_row(self, t, f):
        slouch = self._slouch(self.ema.get("trunk_flex", np.nan), self.ema.get("neck_flex", np.nan),
                              self.ema.get("trunk_len", np.nan))
        row = {k: f.get(k, "") for k in FRAME_FIELDS}
        row.update(t=t, pose_ok=1, rate=self.rate, rate_conf=self.rate_conf,
                   intensity=self._intensity(), fatigue=self.fatigue,
                   slouch=100 * slouch if np.isfinite(slouch) else float("nan"),
                   asymmetry=self.asymmetry, cycles=len(self.cycles),
                   calibrated=int(self.baseline is not None))
        return {k: (round(v, 4) if isinstance(v, float) and np.isfinite(v) else
                    ("" if isinstance(v, float) else v)) for k, v in row.items()}

    # ---------------- per-cycle analysis -----------------
    def _on_cycle(self, frames, t_start, t_half, t_end):
        if len(frames) < 6:
            return
        m = self._cycle_metrics(frames, t_start, t_half, t_end)
        self.cycles.append(m)
        if not np.isnan(m["asymmetry"]):
            self.asymmetry = m["asymmetry"] if np.isnan(self.asymmetry) else \
                0.7 * self.asymmetry + 0.3 * m["asymmetry"]

        if self.baseline is None:
            if t_end - self.t0 >= self.warmup_s:
                self.baseline_pool.append(m)
                if len(self.baseline_pool) >= self.n_baseline:
                    self._build_baseline()
            m["phase"] = "warmup" if not self.baseline_pool else "baseline"
            return
        m["phase"] = "tracking"
        comps = self._fatigue_components(m)
        w = self.profile.weights
        raw = sum(w[k] * comps[k] for k in w) / sum(w.values())
        self.fatigue = 0.75 * self.fatigue + 0.25 * float(np.clip(raw, 0, 1)) * 100.0
        m.update({f"fc_{k}": round(v, 4) for k, v in comps.items()})
        m["fatigue"] = round(self.fatigue, 2)

    def _cycle_metrics(self, frames, t_start, t_half, t_end):
        p = self.profile

        def arr(k):
            return np.array([fr.get(k, np.nan) for fr in frames], dtype=float)

        t = arr("t")
        T = t_end - t_start
        m = {"t_start": round(t_start, 3), "t_end": round(t_end, 3), "period": T,
             "rate": p.per_min / T}

        # Range of motion and peak angular velocity per side
        vis_ok = min(np.nanmean(arr("vis_L")), np.nanmean(arr("vis_R"))) > 0.5
        sis = []
        for base in p.sym_keys:
            for side in ("L", "R"):
                x = arr(f"{base}_{side}")
                m[f"rom_{base}_{side}"] = float(np.nanmax(x) - np.nanmin(x))
                if base in ANGLE_BASES:
                    m[f"pkvel_{base}_{side}"] = float(np.nanmax(np.abs(arr(f"{base}_{side}_vel"))))
            if vis_ok:
                sis.append(symmetry_index(m[f"rom_{base}_L"], m[f"rom_{base}_R"]))
                if base in ANGLE_BASES:
                    sis.append(symmetry_index(m[f"pkvel_{base}_L"], m[f"pkvel_{base}_R"]))

        # Timing: L/R half-cycle symmetry (cycling/running) or drive:recovery (rowing)
        pos_half, neg_half = t_half - t_start, t_end - t_half
        if p.antiphase:
            m["timing_asym"] = symmetry_index(pos_half, neg_half)
            sis.append(m["timing_asym"])
        else:
            sig = arr("signal")
            i_max, i_min = int(np.nanargmax(sig)), int(np.nanargmin(sig))
            if i_max < i_min:
                drive = (t[i_max] - t_start) + (t_end - t[i_min])
                recovery = t[i_min] - t[i_max]
                m["drive_recovery_ratio"] = drive / recovery if recovery > 0 else float("nan")
        m["asymmetry"] = nanmedian(sis) if sis else float("nan")

        # Main range of motion
        if p.name == "rowing":
            hf = arr("hand_foot")
            m["rom_main"] = float(np.nanmax(hf) - np.nanmin(hf))
        elif p.name == "cycling":
            m["rom_main"] = 0.5 * (m["rom_knee_L"] + m["rom_knee_R"])
        else:
            m["rom_main"] = 0.5 * (m["rom_ankle_exc_L"] + m["rom_ankle_exc_R"])

        speed = np.nanmean(np.vstack([arr(k) for k in p.speed_keys]), axis=0)
        m["peak_speed"] = float(np.nanmax(speed))
        m["mean_speed"] = float(np.nanmean(speed))
        m["kinetic"] = float(np.nanmean(arr("kinetic")))
        for k in ("trunk_flex", "neck_flex", "trunk_len"):
            m[k] = float(np.nanmean(arr(k)))
        m["jerk"] = jerk_cost(t, arr("signal"))
        return m

    def _build_baseline(self):
        pool = self.baseline_pool
        keys = ("period", "rate", "rom_main", "peak_speed", "asymmetry", "jerk",
                "trunk_flex", "neck_flex", "trunk_len", "mean_speed")
        b = {k: nanmedian([c.get(k, np.nan) for c in pool]) for k in keys}
        b["cv"] = self._cv(pool)
        if not np.isfinite(b["asymmetry"]):
            b["asymmetry"] = 0.0
        self.baseline = b

    @staticmethod
    def _cv(cycles):
        cvs = []
        for k in ("period", "rom_main"):
            x = np.array([c[k] for c in cycles if np.isfinite(c.get(k, np.nan))])
            if len(x) >= 3 and np.mean(x) > 0:
                cvs.append(np.std(x) / np.mean(x))
        return float(np.mean(cvs)) if cvs else float("nan")

    def _fatigue_components(self, m):
        b = self.baseline
        recent = self.cycles[-5:]  # rolling median damps cycle-to-cycle noise
        r = {k: nanmedian([c.get(k, np.nan) for c in recent])
             for k in ("rom_main", "peak_speed", "asymmetry", "jerk", "rate",
                       "trunk_flex", "neck_flex", "trunk_len")}
        S = FATIGUE_SCALE

        def rel_loss(k):
            return pos((b[k] - r[k]) / b[k]) if b[k] and np.isfinite(b[k]) else 0.0

        comps = {
            "rom_loss": rel_loss("rom_main") / S["rom_loss"],
            "speed_loss": rel_loss("peak_speed") / S["speed_loss"],
            "slouch": self._slouch(r["trunk_flex"], r["neck_flex"], r["trunk_len"]),
            "asymmetry": pos(r["asymmetry"] - b["asymmetry"]) / S["asymmetry"],
            "variability": pos(self._cv(self.cycles[-8:]) - b["cv"]) / S["variability"]
            if np.isfinite(b["cv"]) else 0.0,
            "jerk": pos(r["jerk"] - b["jerk"]) / S["jerk"],
            "rate_loss": rel_loss("rate") / S["rate_loss"],
        }
        return {k: float(np.clip(v if np.isfinite(v) else 0.0, 0.0, 1.5)) for k, v in comps.items()}

    def summary(self):
        tracked = [c for c in self.cycles if c.get("phase") == "tracking"]
        last = tracked[-max(1, len(tracked) // 4):] if tracked else []
        return {
            "activity": self.profile.name,
            "rate_unit": self.profile.rate_unit,
            "main_rom": self.profile.rom_label,
            "cycles": len(self.cycles),
            "mean_rate": nanmedian([c["rate"] for c in self.cycles]),
            "baseline": self.baseline,
            "final_fatigue": round(self.fatigue, 2),
            "peak_fatigue": max([c.get("fatigue", 0) for c in tracked], default=0.0),
            "last_quarter_fatigue_components": {
                k: nanmedian([c.get(f"fc_{k}", np.nan) for c in last])
                for k in self.profile.weights} if last else {},
        }


# --------------------------------------------------------------------------
# Pose estimation (MediaPipe Tasks API, falling back to legacy solutions)
# --------------------------------------------------------------------------
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "pose_landmarker_{v}/float16/latest/pose_landmarker_{v}.task")


class PoseEstimator:
    def __init__(self, variant="full", model_dir=None):
        import mediapipe as mp
        self.mp = mp
        self.last_ts = -1
        self.landmarker = self.legacy = None
        try:
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision
            path = self._model_path(variant, model_dir)
            opts = vision.PoseLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=path),
                running_mode=vision.RunningMode.VIDEO, num_poses=1,
                min_pose_detection_confidence=0.5, min_pose_presence_confidence=0.5,
                min_tracking_confidence=0.5)
            self.landmarker = vision.PoseLandmarker.create_from_options(opts)
        except Exception as exc:  # no Tasks API / no network for the model
            if not hasattr(mp, "solutions"):
                raise
            print(f"[pose] Tasks API unavailable ({exc}); using legacy mp.solutions.pose")
            self.legacy = mp.solutions.pose.Pose(
                model_complexity={"lite": 0, "full": 1, "heavy": 2}[variant],
                smooth_landmarks=True, min_detection_confidence=0.5, min_tracking_confidence=0.5)

    @staticmethod
    def _model_path(variant, model_dir):
        model_dir = model_dir or os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
        os.makedirs(model_dir, exist_ok=True)
        path = os.path.join(model_dir, f"pose_landmarker_{variant}.task")
        if not os.path.exists(path):
            url = MODEL_URL.format(v=variant)
            print(f"[pose] downloading {url}")
            urllib.request.urlretrieve(url, path)
        return path

    def process(self, frame_bgr, t):
        """Returns (world 33x3, visibility 33, image xy 33x2 normalised) or None."""
        import cv2
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        if self.landmarker is not None:
            ts = max(int(t * 1000), self.last_ts + 1)
            self.last_ts = ts
            res = self.landmarker.detect_for_video(
                self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb), ts)
            if not res.pose_world_landmarks:
                return None
            world, img = res.pose_world_landmarks[0], res.pose_landmarks[0]
        else:
            res = self.legacy.process(rgb)
            if res.pose_world_landmarks is None:
                return None
            world, img = res.pose_world_landmarks.landmark, res.pose_landmarks.landmark
        W = np.array([[p.x, p.y, p.z] for p in world], dtype=float)
        vis = np.array([getattr(p, "visibility", 1.0) or 0.0 for p in img], dtype=float)
        xy = np.array([[p.x, p.y] for p in img], dtype=float)
        return W, vis, xy

    def close(self):
        if self.landmarker is not None:
            self.landmarker.close()
        if self.legacy is not None:
            self.legacy.close()


# --------------------------------------------------------------------------
# Visualisation
# --------------------------------------------------------------------------
def score_color(v):
    """Green -> yellow -> red for 0..100 (BGR)."""
    v = float(np.clip(v, 0, 100)) / 100.0
    return (0, int(255 * min(1, 2 * (1 - v))), int(255 * min(1, 2 * v)))


def draw_overlay(cv2, frame, xy, vis, row, profile, history):
    h, w = frame.shape[:2]
    if xy is not None:
        pts = (xy * [w, h]).astype(int)
        for a, b in SKELETON:
            if vis[a] > 0.4 and vis[b] > 0.4:
                left = a % 2 == 1 and b % 2 == 1
                cv2.line(frame, tuple(pts[a]), tuple(pts[b]),
                         (255, 180, 0) if left else (0, 140, 255), 2, cv2.LINE_AA)
        for i in range(11, 33):
            if vis[i] > 0.4:
                cv2.circle(frame, tuple(pts[i]), 3, (255, 255, 255), -1, cv2.LINE_AA)

    panel_w, panel_h = 300, 230
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (10 + panel_w, 10 + panel_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    def fmt(v, spec="{:.0f}"):
        return spec.format(v) if v not in ("", None) else "--"

    lines = [
        f"{profile.name.upper()}   cycles: {row.get('cycles', 0)}",
        f"Rate: {fmt(row.get('rate'))} {profile.rate_unit}",
        f"Slouch: {fmt(row.get('slouch'))}   Asym: {fmt(row.get('asymmetry'), '{:.1f}')}%",
        f"Trunk {fmt(row.get('trunk_flex'))} deg  Neck {fmt(row.get('neck_flex'))} deg",
        f"Knee vel L/R: {fmt(row.get('knee_L_vel'))}/{fmt(row.get('knee_R_vel'))} deg/s",
    ]
    if not row.get("calibrated"):
        lines.append("Calibrating baseline...")
    for i, s in enumerate(lines):
        cv2.putText(frame, s, (20, 35 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)

    y = 35 + 22 * len(lines) + 5
    for label, key in (("Intensity", "intensity"), ("Fatigue", "fatigue")):
        v = row.get(key)
        v = float(v) if v not in ("", None) else 0.0
        cv2.putText(frame, f"{label} {v:.0f}", (20, y + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)
        cv2.rectangle(frame, (130, y), (130 + 160, y + 14), (80, 80, 80), -1)
        cv2.rectangle(frame, (130, y), (130 + int(1.6 * v), y + 14), score_color(v), -1)
        y += 24

    # Sparkline of the last 60 s
    if len(history) > 2:
        x0, y0, gw, gh = 20, 10 + panel_h - 8, panel_w - 20, 40
        ts = np.array([p[0] for p in history])
        span = max(ts[-1] - ts[0], 1e-3)
        for idx, color in ((1, (255, 200, 0)), (2, (60, 60, 255))):
            pts = [(x0 + int(gw * (p[0] - ts[0]) / span), y0 - int(gh * p[idx] / 100.0))
                   for p in history]
            cv2.polylines(frame, [np.array(pts, np.int32)], False, color, 1, cv2.LINE_AA)
    return frame


def plot_timeline(rows, cycles, profile, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[plot] matplotlib not installed; skipping timeline.png")
        return

    def col(k):
        return np.array([float(r[k]) if r.get(k) not in ("", None) else np.nan for r in rows])

    t = col("t")
    fig, ax = plt.subplots(4, 1, figsize=(11, 10), sharex=True)
    ax[0].plot(t, col("rate"), color="#2a6fdb")
    ax[0].set_ylabel(f"Rate ({profile.rate_unit})")
    ax[1].plot(t, col("intensity"), label="Intensity", color="#e08a00")
    ax[1].plot(t, col("fatigue"), label="Fatigue", color="#c62828")
    ax[1].set_ylim(0, 100)
    ax[1].set_ylabel("Score (0-100)")
    ax[1].legend(loc="upper left")
    ax[2].plot(t, col("slouch"), label="Slouch", color="#6a1b9a")
    ax[2].plot(t, col("asymmetry"), label="Asymmetry (%)", color="#00897b")
    ax[2].legend(loc="upper left")
    ax[3].plot(t, col("knee_L_vel"), label="Knee L", lw=0.8)
    ax[3].plot(t, col("knee_R_vel"), label="Knee R", lw=0.8)
    ax[3].set_ylabel("Angular velocity (deg/s)")
    ax[3].set_xlabel("Time (s)")
    ax[3].legend(loc="upper left")
    for c in cycles:
        if c.get("phase") == "baseline":
            ax[1].axvspan(c["t_start"], c["t_end"], color="0.9", lw=0)
    fig.suptitle(f"{profile.name.capitalize()} kinematic timeline")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# --------------------------------------------------------------------------
# Main loop
# --------------------------------------------------------------------------
def write_csv(path, rows, fields=None):
    if not rows:
        return
    if fields is None:
        fields = []
        for r in rows:
            fields += [k for k in r if k not in fields]
    with open(path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=fields, restval="", extrasaction="ignore")
        wr.writeheader()
        for r in rows:
            wr.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})


def json_safe(o):
    if isinstance(o, dict):
        return {k: json_safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [json_safe(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return None if not np.isfinite(o) else round(float(o), 4)
    return o


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--activity", required=True, choices=sorted(PROFILES))
    ap.add_argument("--source", required=True, help="video file path or webcam index (e.g. 0)")
    ap.add_argument("--out", default=None, help="output directory")
    ap.add_argument("--model", default="full", choices=["lite", "full", "heavy"])
    ap.add_argument("--warmup", type=float, default=20.0, help="seconds ignored before baseline")
    ap.add_argument("--baseline-cycles", type=int, default=15)
    ap.add_argument("--save-video", action="store_true")
    ap.add_argument("--no-display", action="store_true")
    ap.add_argument("--max-seconds", type=float, default=None)
    args = ap.parse_args()

    import cv2

    is_cam = args.source.isdigit()
    cap = cv2.VideoCapture(int(args.source) if is_cam else args.source)
    if not cap.isOpened():
        sys.exit(f"Cannot open source {args.source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if fps <= 1 or fps > 240:
        fps = 30.0
    name = "webcam" if is_cam else os.path.splitext(os.path.basename(args.source))[0]
    out_dir = args.out or os.path.join("results", f"{name}_{args.activity}")
    os.makedirs(out_dir, exist_ok=True)

    pose = PoseEstimator(args.model)
    analyzer = KinematicAnalyzer(args.activity, args.warmup, args.baseline_cycles, fps)
    profile = analyzer.profile
    writer, rows, history = None, [], deque()
    t_wall0, idx = time.monotonic(), 0
    print(f"[run] {args.activity} from {args.source} @ {fps:.1f} fps -> {out_dir}")
    print("[run] keys: q = quit, b = reset baseline")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = (time.monotonic() - t_wall0) if is_cam else idx / fps
            idx += 1
            if args.max_seconds and t > args.max_seconds:
                break

            res = pose.process(frame, t)
            if res is None:
                row, xy, vis = analyzer.missing(t), None, None
            else:
                W, vis, xy = res
                row = analyzer.update(t, W, vis)
            rows.append(row)

            if row.get("intensity") not in ("", None):
                history.append((t, float(row["intensity"]), float(row["fatigue"])))
            while history and t - history[0][0] > 60:
                history.popleft()

            if args.save_video or not args.no_display:
                vis_frame = draw_overlay(cv2, frame, xy, vis, row, profile, history)
                if args.save_video:
                    if writer is None:
                        h, w = frame.shape[:2]
                        writer = cv2.VideoWriter(os.path.join(out_dir, "overlay.mp4"),
                                                 cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                    writer.write(vis_frame)
                if not args.no_display:
                    cv2.imshow("Kinematic monitor", vis_frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        break
                    if key == ord("b"):
                        analyzer.reset_baseline()
                        print(f"[run] baseline reset at t={t:.1f}s")

            if idx % int(fps * 5) == 0:
                print(f"  t={t:6.1f}s rate={row.get('rate')} {profile.rate_unit} "
                      f"intensity={row.get('intensity')} fatigue={row.get('fatigue')} "
                      f"cycles={row.get('cycles')}")
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        pose.close()
        if not args.no_display:
            cv2.destroyAllWindows()

    write_csv(os.path.join(out_dir, "frames.csv"), rows, FRAME_FIELDS)
    write_csv(os.path.join(out_dir, "cycles.csv"), analyzer.cycles)
    summary = analyzer.summary()
    with open(os.path.join(out_dir, "summary.json"), "w") as fh:
        json.dump(json_safe(summary), fh, indent=2)
    plot_timeline(rows, analyzer.cycles, profile, os.path.join(out_dir, "timeline.png"))
    print(json.dumps(json_safe(summary), indent=2))
    print(f"[done] results in {out_dir}")


if __name__ == "__main__":
    main()
