"""
Rule-based fatigue cues: brain, muscle and cardiac, each from its own signal.

Every 10 s the monitor hands the detector one window per signal (the median of that window, as in
the report's change-point analysis). Each rule:

  calibrates   on a personal reference period after the task starts (cycling: 60-180 s, i.e. after
               the heart-rate / cadence on-kinetics and before the end of the 3 min warm-up;
               desk: 60-240 s), which sets the signal's own scale (robust SD of the 10 s medians
               around a straight line)
  watches      for its fatigue pattern, in units of that personal SD:
                 brain    dHbO slope reversal: falling >= 0.5 SD/min over the last 90 s AND
                          >= 1 SD below its running peak (it rose, now it is falling)
                 cardiac  HR drift: HR per pedal revolution (HR alone if no cadence) rising
                          >= 0.5 SD/min over the last 90 s AND >= 2 SD above the reference
                 muscle   pose Fatigue Index (0-100, movement breakdown vs the rider's fresh
                          pedalling) rising >= 0.5 SD/min over the last 90 s AND >= 2 SD above
                          the reference
  cues         only when the pattern holds for 3 windows in a row (30 s minimum duration),
               at most once per 120 s per type (cooldown)
  gates        on signal quality: a window with < 80 % valid 30 mm samples, < 5 heart-rate
               samples or < 5 pedal cycles is "no signal" and breaks the run. After a typed
               pause / adjust / removed mark the brain rule waits 60 s and restarts its running
               peak, because re-fitting the band moves the light level (report, desk contact check).
"""
from dataclasses import dataclass, field

import numpy as np

WIN_S = 10.0
SLOPE_SPAN = 9            # windows in the slope fit (90 s)
MIN_RUN = 3               # windows the pattern must hold (30 s)
COOLDOWN_S = 120.0
SETTLE_AFTER_MARK_S = 60.0
REFERENCE = {"cycling": (60.0, 180.0), "desk": (60.0, 240.0)}
SD_FLOOR = {"hbo": 0.1, "hr": 1.0, "hr_per_rev": 0.01, "fatigue": 2.0}
CONTACT_MARKS = ("pause", "adjust", "removed")

TYPES = {
    "brain": {"label": "Brain", "signal": "30 mm dHbO", "unit": "uM",
              "message": "Brain oxygenation is falling after its peak: central fatigue"},
    "muscle": {"label": "Muscle", "signal": "Fatigue Index", "unit": "",
               "message": "Movement is breaking down: muscle fatigue"},
    "cardiac": {"label": "Cardiac", "signal": "HR drift", "unit": "bpm",
                "message": "Heart rate is drifting up for the same work: cardiac fatigue"},
}


def theil_sen(t, y):
    """Robust slope (median of pairwise slopes), per second."""
    i, j = np.triu_indices(len(t), 1)
    dt = t[j] - t[i]
    ok = dt > 0
    return float(np.median((y[j] - y[i])[ok] / dt[ok])) if ok.any() else 0.0


def robust_sd(t, y, floor):
    """SD of y around its own straight line (MAD of residuals), at least `floor`."""
    if len(y) < 4:
        return floor
    r = y - np.polyval(np.polyfit(t, y, 1), t)
    return max(1.4826 * float(np.median(np.abs(r - np.median(r)))), floor)


@dataclass
class Rule:
    kind: str
    status: str = "waiting"          # waiting | calibrating | ok | watch | cue | no signal
    detail: str = ""
    value: float = float("nan")
    ref_mean: float = float("nan")
    ref_sd: float = float("nan")
    run: int = 0
    last_cue: float = -1e9
    peak: float = -np.inf
    hist_t: list = field(default_factory=list)
    hist_y: list = field(default_factory=list)

    def state(self):
        return {"status": self.status, "detail": self.detail,
                "value": None if not np.isfinite(self.value) else round(self.value, 3)}


class Detector:
    def __init__(self, mode="cycling"):
        self.mode = mode
        self.ref = REFERENCE.get(mode, REFERENCE["cycling"])
        self.rules = {k: Rule(k) for k in TYPES}
        self.cues = []                   # [{type, t, message, value}]
        self.last_contact_mark = -1e9

    def mark(self, t, label):
        """A typed event mark at t (s from task start)."""
        if any(m in label.lower() for m in CONTACT_MARKS):
            self.last_contact_mark = t
            b = self.rules["brain"]
            b.peak, b.hist_t, b.hist_y = -np.inf, [], []

    def update(self, t, w):
        """t = window end, s from task start. w = {'hbo': (median, valid_frac), 'hr': (median, n),
        'cadence': (median, n_cycles), 'fatigue': (median, n_cycles)}; missing keys = no sensor."""
        new = []
        hbo, frac = w.get("hbo", (np.nan, 0.0))
        self._trend("brain", t, hbo if frac >= 0.8 else np.nan, "hbo", direction=-1,
                    present="hbo" in w, gate=t - self.last_contact_mark >= SETTLE_AFTER_MARK_S,
                    why_gate="settling after a band adjustment", new=new)
        hr, n_hr = w.get("hr", (np.nan, 0))
        cad, n_cy = w.get("cadence", (np.nan, 0))
        if n_cy >= 5 and np.isfinite(cad) and cad > 0:
            y, key = (hr / cad if n_hr >= 5 else np.nan), "hr_per_rev"
        else:
            y, key = (hr if n_hr >= 5 else np.nan), "hr"
        self._trend("cardiac", t, y, key, direction=+1, present="hr" in w, gate=True, why_gate="", new=new,
                    shown=hr if n_hr >= 5 else np.nan)
        self._muscle(t, w, new)
        return new

    # ------------------------------------------------------------------
    def _set(self, r, status, detail=""):
        r.status, r.detail = status, detail
        if status not in ("watch", "cue"):
            r.run = 0

    def _fire(self, r, t, new):
        r.run += 1
        if r.run >= MIN_RUN:
            r.status = "cue"
            if t - r.last_cue >= COOLDOWN_S:
                r.last_cue = t
                cue = {"type": r.kind, "t": round(t, 1), "message": TYPES[r.kind]["message"],
                       "value": None if not np.isfinite(r.value) else round(r.value, 2)}
                self.cues.append(cue)
                new.append(cue)
        else:
            r.status = "watch"

    def _trend(self, kind, t, y, key, direction, present, gate, why_gate, new, shown=None):
        r = self.rules[kind]
        r.value = y if shown is None else shown
        if not present:
            return self._set(r, "waiting", "sensor not connected")
        if t < self.ref[0]:
            return self._set(r, "calibrating", "on-kinetics: waiting for a steady state")
        if not np.isfinite(y):
            return self._set(r, "no signal", "poor signal quality in this window")
        if not gate:
            return self._set(r, "no signal", why_gate)
        r.hist_t.append(t)
        r.hist_y.append(y)
        if t <= self.ref[1] or not np.isfinite(r.ref_sd):
            if t >= self.ref[1]:
                tt, yy = np.array(r.hist_t), np.array(r.hist_y)
                r.ref_mean, r.ref_sd = float(np.median(yy)), robust_sd(tt, yy, SD_FLOOR[key])
                r.peak = float(np.max(yy))
            return self._set(r, "calibrating", "learning your personal reference")
        r.peak = max(r.peak, y)
        tt, yy = np.array(r.hist_t[-SLOPE_SPAN:]), np.array(r.hist_y[-SLOPE_SPAN:])
        if len(tt) < 5:
            return self._set(r, "ok", "collecting")
        slope = theil_sen(tt, yy) * 60 / r.ref_sd          # SD per minute
        if direction < 0:
            drop = (r.peak - y) / r.ref_sd
            hit = slope <= -0.5 and drop >= 1.0
            detail = f"slope {slope:+.1f} SD/min, {drop:.1f} SD below peak"
        else:
            rise = (y - r.ref_mean) / r.ref_sd
            hit = slope >= 0.5 and rise >= 2.0
            detail = f"slope {slope:+.1f} SD/min, {rise:+.1f} SD vs reference"
        r.detail = detail
        if hit:
            self._fire(r, t, new)
        else:
            self._set(r, "ok", detail)

    def _muscle(self, t, w, new):
        if "fatigue" not in w:
            r = self.rules["muscle"]
            r.value = np.nan
            return self._set(r, "waiting", "camera not connected")
        fi, n = w["fatigue"]
        if n < 5:
            r = self.rules["muscle"]
            r.value = fi
            return self._set(r, "no signal", "rider not tracked / not pedalling")
        self._trend("muscle", t, fi, "fatigue", direction=+1, present=True, gate=True, why_gate="", new=new)

    def states(self):
        return {k: r.state() for k, r in self.rules.items()}
