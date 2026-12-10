"""Per-frame features of the camera-facing body side: angles, velocities, posture, head/torso turn."""
import math

import numpy as np

from .landmarks import L_EAR, L_SHOULDER, R_EAR, R_SHOULDER, SIDES
from .signal import angle3, angle_between, ema_alpha

ANGLE_KEYS = ("knee", "hip", "elbow", "ankle")
UP = np.array([0.0, -1.0, 0.0])         # MediaPipe world y-axis points down
VEL_TAU = 1.0 / (2 * math.pi * 6.0)     # ~6 Hz low-pass on derivatives


class _Smoothed:
    """Finite-difference derivative with an EMA low-pass, kept per key."""

    def __init__(self):
        self.prev, self.vel = {}, {}

    def __call__(self, key, value, dt, zero):
        prev, self.prev[key] = self.prev.get(key), value
        if prev is None or dt is None or not (np.all(np.isfinite(prev)) and np.all(np.isfinite(value))):
            return self.vel.get(key, zero)
        raw = (value - prev) / dt
        v = self.vel.get(key, raw)
        v = v + ema_alpha(dt, VEL_TAU) * (raw - v)
        self.vel[key] = v
        return v


class FeatureExtractor:
    def __init__(self, profile):
        self.profile = profile
        self.extra = profile.extra_features() if profile.extra_features else None
        self.t_prev = None
        self._deriv = _Smoothed()

    def __call__(self, t, P, vis, side, xy=None):
        """P: filtered world landmarks (33x3 m); xy: image landmarks (33x2, normalised) or None."""
        dt = None if self.t_prev is None or t - self.t_prev > 0.3 else max(t - self.t_prev, 1e-3)
        self.t_prev = t
        idx = SIDES[side]
        ear, s, e, w, h, k, a, ft = idx
        f = {"t": t, "side": side,
             "knee": angle3(P[h], P[k], P[a]), "hip": angle3(P[s], P[h], P[k]),
             "elbow": angle3(P[s], P[e], P[w]), "ankle": angle3(P[k], P[a], P[ft]),
             "vis": float(np.mean(vis[[s, e, w, h, k, a]]))}

        # Posture
        trunk = P[s] - P[h]
        f["trunk_flex"] = angle_between(trunk, UP)              # trunk lean from vertical
        f["neck_flex"] = angle_between(P[ear] - P[s], trunk)    # head-forward angle
        f["trunk_len"] = float(np.linalg.norm(trunk))           # shortens as the spine rounds

        # Head / torso rotation towards the camera: image-plane shoulder and ear
        # spread relative to image trunk length (grows when the athlete turns)
        f["sh_spread"] = f["ear_spread"] = float("nan")
        if xy is not None:
            torso = float(np.linalg.norm(xy[s] - xy[h]))
            if torso > 1e-3:
                f["sh_spread"] = float(np.linalg.norm(xy[L_SHOULDER] - xy[R_SHOULDER])) / torso
                f["ear_spread"] = float(np.linalg.norm(xy[L_EAR] - xy[R_EAR])) / torso

        # Angular velocities (deg/s) and limb speeds (m/s); state is kept per side
        # so a side switch during warm-up does not create a velocity spike
        for key in ANGLE_KEYS + ("trunk_flex",):
            f[f"{key}_vel"] = self._deriv(f"{side}_{key}", f[key], dt, 0.0)
        for name, i in (("wrist", w), ("ankle", a)):
            v = self._deriv(f"{side}_{name}_pos", P[i].copy(), dt, np.zeros(3))
            f[f"{name}_speed"] = float(np.linalg.norm(v))

        if self.extra:
            self.extra(f, P, idx, dt)
        f["signal"] = f.get(self.profile.signal, float("nan"))
        return f
