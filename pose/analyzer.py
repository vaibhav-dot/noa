"""
Fatigue analysis: frames -> movement cycles -> baseline -> continuous Fatigue Index.

Per frame: joint angles and velocities, posture, cadence (pose/features.py).
Per cycle: range of motion, peak limb speed, sway, smoothness, period.
After a warm-up, the median of the first `baseline_cycles` cycles is the
athlete's "fresh" pattern; every later cycle is compared with it and the
weighted, smoothed deviation is the Fatigue Index (0-100).
"""
import numpy as np

from .features import ANGLE_KEYS, FeatureExtractor
from .landmarks import SIDES
from .signal import (CycleDetector, OneEuroFilter, RateEstimator, ema_alpha, jerk_cost,
                     nanmedian, pos, value_range)

# Rate-peak confidence that counts as "steady movement has started", and how
# long it must hold; the warm-up clock starts then, so set-up time is ignored
ACTIVE_CONF = 0.3
ACTIVE_HOLD_S = 3.0

FATIGUE_TAU_S = 20.0      # smoothing of the Fatigue Index (s)
RECENT_CYCLES = 15        # recent cycles compared with the baseline (rolling median)
IRREGULAR_FRAC = 0.25     # cycles this far off the recent rate are ignored (stops, glitches)

# Change in each fatigue component that counts as "fully broken down" (= 1.0)
FATIGUE_SCALE = dict(rom_loss=0.15,      # 15 % shorter range of motion
                     speed_loss=0.20,    # 20 % lower peak limb speed
                     sway=3.0,           # +3 deg trunk rocking per cycle
                     variability=0.05,   # +5 % coefficient of variation
                     jerk=1.0,           # +1 log-unit dimensionless jerk
                     rate_loss=0.10)     # 10 % lower rate

# Slouch sub-scales (change that counts as 1.0) and on-screen scaling
SLOUCH_SCALE = dict(neck_flex=15.0, trunk_flex=10.0, trunk_compression=0.06)
SLOUCH_DISPLAY = 75.0
POSTURE_KEYS = ("trunk_flex", "neck_flex", "trunk_len")

# Turning the head or shoulders towards the camera shortens the measured trunk
# and changes its lean, which looks like slouching. A frame counts as "turned"
# when the image shoulder (or ear) spread rises this much above the athlete's
# usual value; posture and sway skip those frames.
TURN_SHOULDER = 0.04
TURN_EAR = 0.05
TURN_REF_CYCLES = 60      # cycles used for the athlete's usual spread
TURN_HOLD_S = 1.0         # posture stays paused this long after a turn
TURN_MAX_FRAC = 0.5       # cycles with more turned frames get no posture reading

FRAME_FIELDS = [
    "t", "pose_ok", "side", "rate", "rate_conf", "fatigue", "slouch",
    "cycles", "calibrated", "turned", *POSTURE_KEYS,
    *ANGLE_KEYS, *(f"{k}_vel" for k in ANGLE_KEYS), "trunk_flex_vel",
    "wrist_speed", "ankle_speed",
]


class KinematicAnalyzer:
    def __init__(self, profile, warmup_s=20.0, baseline_cycles=None, fps_hint=30.0, side="auto"):
        self.profile = profile
        self.warmup_s = warmup_s
        self.n_baseline = baseline_cycles or profile.baseline_cycles
        self.lm_filter = OneEuroFilter()
        self.features = FeatureExtractor(profile)
        self.rate_est = RateEstimator(profile.band_hz, fs=fps_hint)
        self.detector = CycleDetector(profile.band_hz)

        self.side = None if side == "auto" else side
        self.side_locked = self.side is not None
        self.vis_sum = {"L": 0.0, "R": 0.0}
        self.t_active = None          # when steady movement was first detected
        self._conf_since = None
        self.freq, self.rate_conf, self._last_rate_t = float("nan"), 0.0, -1e9

        self.cycle_buf = []
        self.cycles = []              # every cycle (cycles.csv)
        self.regular = []             # cycles not rejected as irregular
        self.baseline_pool = []
        self.baseline = None
        self.fatigue = 0.0
        self._tracking = False        # first fatigue value set?
        self.ema = {}                 # per-cycle EMAs of posture for the live slouch score
        self.t_last = None
        self._turn_ref = None         # athlete's usual (shoulder, ear) spread
        self._turn_until = -1e9

    # ---------------- public -----------------
    def update(self, t, P_world, vis, xy=None):
        """Feed one frame: world landmarks (33x3 m), visibility (33,), image landmarks (33x2) or None."""
        vis = np.asarray(vis, dtype=float)
        side = self._pick_side(t, vis)
        f = self.features(t, self.lm_filter(t, P_world), vis, side, xy)
        if self._turned(f):
            self._turn_until = t + TURN_HOLD_S
        f["turned"] = int(t < self._turn_until)

        self.rate_est.push(t, f["signal"])
        if t - self._last_rate_t >= 0.5:
            self._update_rate(t)
        expected = 1.0 / self.freq if np.isfinite(self.freq) and self.rate_conf > 0.2 else None

        self.cycle_buf.append(f)
        ev = self.detector.update(t, f["signal"], expected)
        if ev is not None:
            if ev[0] == "cycle":
                _, t0, t1 = ev
                self._on_cycle([fr for fr in self.cycle_buf if t0 <= fr["t"] <= t1], t0, t1)
            self.cycle_buf = [self.cycle_buf[-1]]

        self._update_posture_ema(t, f, expected)
        return self._frame_row(t, f)

    def missing(self, t):
        """Call when no pose was detected in a frame."""
        row = dict.fromkeys(FRAME_FIELDS, "")
        row.update(t=round(t, 4), pose_ok=0, fatigue=round(self.fatigue, 2),
                   cycles=len(self.cycles), calibrated=int(self.baseline is not None))
        return row

    def reset_baseline(self):
        self.baseline, self.baseline_pool, self.fatigue, self._tracking = None, [], 0.0, False
        self.warmup_s = 0.0

    @property
    def rate(self):
        return self.freq * self.profile.per_min if self.rate_conf > 0.15 else float("nan")

    def summary(self):
        tracked = [c for c in self.cycles if c.get("phase") == "tracking"]
        last = tracked[-max(1, len(tracked) // 4):]
        return {
            "activity": self.profile.name,
            "side": self.side,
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

    # ---------------- rate, warm-up, side -----------------
    def _update_rate(self, t):
        self.freq, self.rate_conf = self.rate_est.estimate()
        self._last_rate_t = t
        if self.rate_conf <= ACTIVE_CONF:
            self._conf_since = None
        elif self._conf_since is None:
            self._conf_since = t
        if self.t_active is None and self._conf_since is not None and t - self._conf_since >= ACTIVE_HOLD_S:
            self.t_active = self._conf_since
            if not self.side_locked:
                self.vis_sum = {"L": 0.0, "R": 0.0}  # forget set-up frames

    def _warmed_up(self, t):
        return self.t_active is not None and t - self.t_active >= self.warmup_s

    def _pick_side(self, t, vis):
        """Use the body side facing the camera; locked once the warm-up ends."""
        if not self.side_locked:
            for name, idx in SIDES.items():
                self.vis_sum[name] += float(np.mean(vis[list(idx[1:7])]))
            self.side = "L" if self.vis_sum["L"] >= self.vis_sum["R"] else "R"
            self.side_locked = self._warmed_up(t)
        return self.side

    # ---------------- posture -----------------
    def _turned(self, f):
        if self._turn_ref is None:
            return False
        ref_sh, ref_ear = self._turn_ref
        return bool((np.isfinite(ref_sh) and f["sh_spread"] > ref_sh + TURN_SHOULDER) or
                    (np.isfinite(ref_ear) and f["ear_spread"] > ref_ear + TURN_EAR))

    def _update_posture_ema(self, t, f, expected):
        dt = 1 / 30 if self.t_last is None else max(t - self.t_last, 1e-3)
        self.t_last = t
        if f["turned"]:
            return  # hold the last posture reading while the athlete looks away
        a = ema_alpha(dt, expected or 2.0)  # ~one cycle, so in-cycle motion cancels
        for k in POSTURE_KEYS:
            if np.isfinite(f[k]):
                self.ema[k] = self.ema.get(k, f[k])
                self.ema[k] += a * (f[k] - self.ema[k])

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

    def _frame_row(self, t, f):
        slouch = self._slouch(*(self.ema.get(k, np.nan) for k in POSTURE_KEYS))
        row = {k: f.get(k, "") for k in FRAME_FIELDS}
        row.update(t=t, pose_ok=1, rate=self.rate, rate_conf=self.rate_conf, fatigue=self.fatigue,
                   slouch=SLOUCH_DISPLAY * slouch, cycles=len(self.cycles),
                   calibrated=int(self.baseline is not None))
        return {k: (round(v, 4) if np.isfinite(v) else "") if isinstance(v, float) else v
                for k, v in row.items()}

    # ---------------- per cycle -----------------
    def _on_cycle(self, frames, t_start, t_end):
        if len(frames) < 6:
            return
        m = self._cycle_metrics(frames, t_start, t_end)
        self.cycles.append(m)

        # Far off the recent rate = stopping, a pause or a tracking glitch, not
        # fatigue: kept in cycles.csv but ignored
        recent = self.regular[-RECENT_CYCLES:]
        if len(recent) >= 5:
            med = nanmedian([c["rate"] for c in recent])
            if abs(m["rate"] - med) > IRREGULAR_FRAC * med:
                m["phase"] = "irregular"
                return
        self.regular.append(m)
        ref = self.regular[-TURN_REF_CYCLES:]
        if len(ref) >= 5:
            self._turn_ref = tuple(nanmedian([c[k] for c in ref]) for k in ("sh_spread", "ear_spread"))

        if self.baseline is None:
            if self._warmed_up(t_end):
                self.baseline_pool.append(m)
                if len(self.baseline_pool) >= self.n_baseline:
                    self._build_baseline()
            m["phase"] = "baseline" if self.baseline_pool else "warmup"
            return

        m["phase"] = "tracking"
        comps = self._fatigue_components()
        w = self.profile.weights
        raw = float(np.clip(sum(w[k] * comps[k] for k in w) / sum(w.values()), 0, 1)) * 100.0
        if not self._tracking:
            self.fatigue, self._tracking = raw, True
        else:
            self.fatigue += ema_alpha(m["period"], FATIGUE_TAU_S) * (raw - self.fatigue)
        m.update({f"fc_{k}": round(v, 4) for k, v in comps.items()})
        m["fatigue"] = round(self.fatigue, 2)

    def _cycle_metrics(self, frames, t_start, t_end):
        p = self.profile
        keys = set().union(*frames) - {"side"}
        a = {k: np.array([fr.get(k, np.nan) for fr in frames], dtype=float) for k in keys}
        T = t_end - t_start
        m = {"t_start": round(t_start, 3), "t_end": round(t_end, 3), "side": frames[-1]["side"],
             "period": T, "rate": p.per_min / T, "visibility": float(np.nanmean(a["vis"]))}

        for k in ANGLE_KEYS:
            m[f"rom_{k}"] = value_range(a[k])
            m[f"pkvel_{k}"] = float(np.nanmax(np.abs(a[f"{k}_vel"])))
        if p.extra_metrics:
            m.update(p.extra_metrics(a, t_start, t_end))
        m["rom_main"] = p.rom_main(a)

        speed = a[f"{p.effector}_speed"]
        m["peak_speed"] = float(np.nanmax(speed))
        m["mean_speed"] = float(np.nanmean(speed))
        for k in ("sh_spread", "ear_spread"):
            m[k] = float(np.nanmedian(a[k])) if np.isfinite(a[k]).any() else float("nan")

        # Posture and sway only from frames where the athlete faces forward
        facing = a["turned"] < 0.5
        m["turned_frac"] = float(1.0 - facing.mean())
        ok = m["turned_frac"] <= TURN_MAX_FRAC
        for k in POSTURE_KEYS:
            m[k] = float(np.nanmean(a[k][facing])) if ok else float("nan")
        m["sway"] = value_range(a["trunk_flex"][facing]) if ok else float("nan")  # trunk rocking (deg)
        m["jerk"] = jerk_cost(a["t"], a["signal"])
        return m

    def _build_baseline(self):
        pool = self.baseline_pool
        keys = ("period", "rate", "rom_main", "peak_speed", "mean_speed", "sway", "jerk", *POSTURE_KEYS)
        self.baseline = {k: nanmedian([c.get(k, np.nan) for c in pool]) for k in keys}
        self.baseline["cv"] = self._cv(pool)

    def _cv(self, cycles):
        """Mean coefficient of variation of the profile's cv_keys over these cycles."""
        cvs = []
        for k in self.profile.cv_keys:
            x = np.array([c[k] for c in cycles if np.isfinite(c.get(k, np.nan))])
            if len(x) >= 3 and np.mean(x) > 0:
                cvs.append(np.std(x) / np.mean(x))
        return float(np.mean(cvs)) if cvs else float("nan")

    def _fatigue_components(self):
        b, S = self.baseline, FATIGUE_SCALE
        recent = self.regular[-RECENT_CYCLES:]   # rolling median damps cycle-to-cycle noise
        r = {k: nanmedian([c.get(k, np.nan) for c in recent])
             for k in ("rom_main", "peak_speed", "sway", "jerk", "rate", *POSTURE_KEYS)}

        def rel_loss(k):
            return pos((b[k] - r[k]) / b[k]) if b[k] and np.isfinite(b[k]) else 0.0

        comps = {
            "rom_loss": rel_loss("rom_main") / S["rom_loss"],
            "speed_loss": rel_loss("peak_speed") / S["speed_loss"],
            "sway": pos(r["sway"] - b["sway"]) / S["sway"],
            "slouch": self._slouch(*(r[k] for k in POSTURE_KEYS)),
            "variability": pos(self._cv(recent) - b["cv"]) / S["variability"] if np.isfinite(b["cv"]) else 0.0,
            "jerk": pos(r["jerk"] - b["jerk"]) / S["jerk"],
            "rate_loss": rel_loss("rate") / S["rate_loss"],
        }
        return {k: float(np.clip(v if np.isfinite(v) else 0.0, 0.0, 1.5))
                for k, v in comps.items() if k in self.profile.weights}
