"""
Signal sources for the app. Every source writes samples into one Buffer on the laptop clock
(host_time), so the monitor does not care where they came from:

  Recording    a finished session from its files (processed/headband_clean.csv if present, else
               the raw headband.csv; Polar HR; pose/cycles.csv); used for replay and summaries
  LiveSession  tails the files the recorders are writing (sensors.fnirs_check -> headband.csv and
               headband_events.json, sensors.polar -> polar_hr.csv), so the app never competes
               with a recorder for the USB port or the Bluetooth link
  Camera       optional live MediaPipe pose from a webcam -> cadence and Fatigue Index per cycle

Kinds in the buffer: hbo / hbr (uM, with a validity flag), hr (bpm), cadence (rpm) and fatigue
(Fatigue Index 0-100) per pedal cycle.
"""
import bisect
import csv
import json
import threading
import time
from pathlib import Path

import numpy as np

from sensors import fnirs

INVALID_FRAC = 0.4            # light below 40 % of its baseline = band lifted (as sensors.fnirs_clean)


class Buffer:
    def __init__(self):
        self.t, self.v, self.ok = {}, {}, {}
        self.lock = threading.Lock()

    def add(self, kind, t, v, ok=True):
        with self.lock:
            ts = self.t.setdefault(kind, [])
            if ts and t < ts[-1]:
                return                      # out of order: ignore
            ts.append(t)
            self.v.setdefault(kind, []).append(float(v))
            self.ok.setdefault(kind, []).append(bool(ok))

    def has(self, kind):
        return kind in self.t

    def window(self, kind, t0, t1):
        """(values, ok flags) with t0 <= t < t1."""
        with self.lock:
            ts = self.t.get(kind, [])
            i, j = bisect.bisect_left(ts, t0), bisect.bisect_left(ts, t1)
            if not ts:
                return np.array([]), np.array([], bool)
            return np.array(self.v[kind][i:j], float), np.array(self.ok[kind][i:j], bool)

    def last(self, kind, t1, span=5.0):
        v, ok = self.window(kind, t1 - span, t1)
        v = v[ok & np.isfinite(v)] if len(v) else v
        return float(np.median(v)) if len(v) else float("nan")


def read_csv(path):
    with open(path) as f:
        r = csv.DictReader(f)
        rows = list(r)
    out = {}
    for k in rows[0] if rows else []:
        try:
            out[k] = np.array([float(x[k]) if x[k] not in ("", None) else np.nan for x in rows])
        except ValueError:
            out[k] = np.array([x[k] for x in rows])
    return out


def read_events(session):
    """Typed marks from the recorder and from the app, sorted: [{'host_time', 'event'}]."""
    ev = []
    for name in ("headband_events.json", "app_events.json"):
        p = Path(session) / name
        if p.exists():
            try:
                ev += json.loads(p.read_text())
            except json.JSONDecodeError:
                pass                       # being rewritten right now: read next time
    return sorted(ev, key=lambda e: e["host_time"])


def event_time(events, label):
    for e in events:
        if e["event"] == label:
            return e["host_time"]
    return None


def pose_cycles(session):
    """[(host_time, cadence, fatigue)] per pedal cycle from pose/cycles.csv, or []."""
    d = Path(session) / "pose"
    if not (d / "cycles.csv").exists() or not (d / "frames.csv").exists():
        return []
    cy, fr = read_csv(d / "cycles.csv"), read_csv(d / "frames.csv")
    if "host_time" not in fr:
        return []
    ok = np.isfinite(fr["host_time"]) & np.isfinite(fr["t"])
    host = np.interp(cy["t_end"], fr["t"][ok], fr["host_time"][ok])
    return list(zip(host, cy["rate"], cy["fatigue"]))


class Recording:
    """A finished session, loaded whole. .series = {kind: (t, v, ok)} on host_time."""

    def __init__(self, session):
        self.dir = Path(session)
        self.meta = json.loads((self.dir / "meta.json").read_text())
        self.mode = self.meta.get("activity", "cycling")
        self.events = read_events(self.dir)
        self.series, self.notes = {}, []
        clean = self.dir / "processed" / "headband_clean.csv"
        if clean.exists():
            self._from_clean(clean)
        elif (self.dir / "headband.csv").exists():
            self._from_raw(self.dir / "headband.csv")
        for name in ("polar_hr.csv",):
            p = self.dir / name
            if p.exists() and "hr" not in self.series:
                d = read_csv(p)
                self.series["hr"] = (d["host_time"], d["hr_bpm"], np.isfinite(d["hr_bpm"]))
        cy = pose_cycles(self.dir)
        if cy:
            t, cad, fi = map(np.array, zip(*cy))
            self.series["cadence"] = (t, cad, np.isfinite(cad))
            self.series["fatigue"] = (t, fi, np.ones(len(t), bool))
        if not self.series:
            raise ValueError(f"{self.dir} has no headband, Polar or pose data")
        self.t_first = min(s[0][0] for s in self.series.values() if len(s[0]))
        self.t_last = max(s[0][-1] for s in self.series.values() if len(s[0]))
        self.task_start = self.task_start or event_time(self.events, "ride start") or self.t_first
        self.task_end = self.task_end or event_time(self.events, "ride stop") or self.t_last

    def _from_clean(self, path):
        c = read_csv(path)
        report = json.loads((path.parent / "report.json").read_text())
        t0 = c["host_time"][0]
        r0, r1 = report.get("ride_s_from_start", [None, None])
        self.task_start = t0 + r0 if r0 is not None else None
        self.task_end = t0 + r1 if r1 is not None else None
        task = (c["t_s"] >= (r0 or 0)) & (c["t_s"] <= (r1 or np.inf))
        use_brain = self.mode == "desk" and np.nanmean(c["valid_8mm"][task]) >= 0.8
        key, valid = ("brain", (c["valid_8mm"] > 0) & (c["valid_30mm"] > 0)) if use_brain else ("B", c["valid_30mm"] > 0)
        self.hb_source = "scalp-corrected (30 mm - 8 mm)" if use_brain else "30 mm channel"
        for k in ("hbo", "hbr"):
            self.series[k] = (c["host_time"], c[f"{key}_{k}"], valid & np.isfinite(c[f"{key}_{k}"]))
        if np.isfinite(c["polar_hr_bpm"]).any():
            self.series["hr"] = (c["host_time"], c["polar_hr_bpm"], np.isfinite(c["polar_hr_bpm"]))

    def _from_raw(self, path):
        d = read_csv(path)
        hb = RawHemoglobin(self.mode)
        base = (event_time(self.events, "baseline start"), event_time(self.events, "baseline end"))
        hb.set_baseline(d, *base) if all(base) else hb.set_baseline(d, d["host_time"][0], d["host_time"][0] + 60)
        t, out = hb.process(d)
        for k in ("hbo", "hbr"):
            self.series[k] = (t, out[k], out["ok"])
        self.hb_source = hb.source
        self.task_start = self.task_end = None
        self.notes.append("raw light, no motion correction")

    def replay(self, buf, until):
        """Push every sample with host_time <= until into buf (idempotent, keeps a cursor)."""
        cur = getattr(self, "_cur", None) or {k: 0 for k in self.series}
        self._cur = cur
        for k, (t, v, ok) in self.series.items():
            j = int(np.searchsorted(t, until, side="right"))
            for i in range(cur[k], j):
                buf.add(k, t[i], v[i], ok[i])
            cur[k] = max(cur[k], j)


class RawHemoglobin:
    """Raw headband light -> dHbO / dHbR (modified Beer-Lambert), relative to a baseline window.
    Cycling: 30 mm channel. Desk: 30 mm minus the scaled 8 mm channel, with the regression weight
    learned as the recording goes (short-channel regression)."""

    def __init__(self, mode, age=25.0):
        self.mode, self.age, self.base = mode, age, None
        self.sums = np.zeros(4)            # running sums for beta: sum(a*b), sum(a*a), sum(a), sum(b) per Hb kind
        self.reg = {"hbo": np.zeros(5), "hbr": np.zeros(5)}
        self.source = "30 mm channel" if mode != "desk" else "scalp-corrected (30 mm - 8 mm)"

    def set_baseline(self, d, t0, t1):
        m = (d["host_time"] >= t0) & (d["host_time"] < t1)
        if m.sum() < 10:
            return False
        I = fnirs.intensities(d)
        self.base = {ch: {wl: float(np.median(I[(ch, wl)][m])) for wl in fnirs.WAVELENGTHS} for ch in fnirs.CHANNELS}
        return True

    def process(self, d):
        """Column arrays (raw headband rows) -> (host_time, {'hbo', 'hbr', 'ok'})."""
        I = fnirs.intensities(d)
        n = len(d["host_time"])
        ok = {}
        hb = {}
        for ch, dist in fnirs.CHANNELS.items():
            flags = np.ones(n, bool)
            for wl in fnirs.WAVELENGTHS:
                flags &= d[f"{ch}_{wl}"] <= fnirs.ADC_MAX_MV
                flags &= I[(ch, wl)] >= max(fnirs.NO_LIGHT_MV, INVALID_FRAC * self.base[ch][wl])
            flags &= d[f"{ch}_dark"] <= fnirs.LIGHT_LEAK_MV
            ok[ch] = flags
            hb[ch] = fnirs.hemoglobin({wl: I[(ch, wl)] for wl in fnirs.WAVELENGTHS}, self.base[ch], dist, self.age)
        out = {}
        if self.mode == "desk":
            both = ok["A"] & ok["B"]
            for i, k in enumerate(("hbo", "hbr")):
                a, b = hb["A"][i], hb["B"][i]
                g = both & np.isfinite(a) & np.isfinite(b)
                s = self.reg[k]
                s += [np.sum(a[g] * b[g]), np.sum(a[g] ** 2), np.sum(a[g]), np.sum(b[g]), g.sum()]
                n_ = s[4]
                var = s[1] - s[2] ** 2 / n_ if n_ > 10 else 0
                beta = (s[0] - s[2] * s[3] / n_) / var if var > 0 else 0.0
                out[k] = b - beta * a
            out["ok"] = both
        else:
            out["hbo"], out["hbr"] = hb["B"]
            out["ok"] = ok["B"]
        return d["host_time"], out


class Tail:
    """New complete lines of a growing CSV file."""

    def __init__(self, path):
        self.path, self.pos, self.header, self.partial = Path(path), 0, None, ""

    def read(self):
        if not self.path.exists():
            return []
        with open(self.path) as f:
            f.seek(self.pos)
            chunk = f.read()
            self.pos = f.tell()
        text = self.partial + chunk
        lines = text.split("\n")
        self.partial = lines.pop()               # last piece may be half-written
        rows = []
        for line in lines:
            if not line:
                continue
            if self.header is None:
                self.header = line.split(",")
                continue
            try:
                rows.append([float(v) for v in line.split(",")])
            except ValueError:
                continue
        return rows


class LiveSession:
    """Follows a session that the recorders are writing right now."""

    def __init__(self, session, buf):
        self.dir, self.buf = Path(session), buf
        self.meta = json.loads((self.dir / "meta.json").read_text())
        self.mode = self.meta.get("activity", "cycling")
        self.head, self.polar = Tail(self.dir / "headband.csv"), Tail(self.dir / "polar_hr.csv")
        self.hb = RawHemoglobin(self.mode)
        self.hb_source = self.hb.source
        self.pending, self.events = [], []
        self.task_start = None
        self.notes = ["live: raw light, no motion correction"]

    def poll(self):
        self.events = read_events(self.dir)
        self.task_start = event_time(self.events, "ride start") or self.task_start
        rows = self.head.read()
        if rows:
            cols = {k: np.array([r[i] for r in rows]) for i, k in enumerate(self.head.header)}
            if self.hb.base is None:
                self.pending.append(cols)
                b0, b1 = event_time(self.events, "baseline start"), event_time(self.events, "baseline end")
                if b0 and b1:
                    allc = {k: np.concatenate([p[k] for p in self.pending]) for k in cols}
                    if self.hb.set_baseline(allc, b0, b1):
                        self._push(allc)
                        self.pending = []
                else:
                    self.pending = self.pending[-600:]      # keep ~1 h of 10 Hz chunks at most
            else:
                self._push(cols)
        hr = self.polar.read()
        if hr and self.polar.header:
            i_t, i_hr = self.polar.header.index("host_time"), self.polar.header.index("hr_bpm")
            for r in hr:
                self.buf.add("hr", r[i_t], r[i_hr], r[i_hr] > 0)

    def _push(self, cols):
        t, out = self.hb.process(cols)
        for i in range(len(t)):
            self.buf.add("hbo", t[i], out["hbo"][i], out["ok"][i])
            self.buf.add("hbr", t[i], out["hbr"][i], out["ok"][i])

    def add_event(self, label):
        p = self.dir / "app_events.json"
        items = json.loads(p.read_text()) if p.exists() else []
        items.append({"host_time": round(time.time(), 3), "event": label, "source": "app"})
        p.write_text(json.dumps(items, indent=1))


class Camera:
    """Live pose from a webcam in a background thread: cadence and Fatigue Index per pedal cycle."""

    def __init__(self, source, buf, activity="cycling"):
        self.source, self.buf, self.activity = source, buf, activity
        self.error = None
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        try:
            import cv2
            from pose.analyzer import KinematicAnalyzer
            from pose.estimator import PoseEstimator
            from pose.profiles import PROFILES
            cap = cv2.VideoCapture(int(self.source) if str(self.source).isdigit() else self.source)
            if not cap.isOpened():
                raise RuntimeError(f"cannot open camera {self.source}")
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            est = PoseEstimator("full")
            an = KinematicAnalyzer(PROFILES[self.activity], fps_hint=fps if 1 < fps <= 240 else 30.0)
            t0, seen = time.monotonic(), 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    time.sleep(0.05)
                    continue
                t = time.monotonic() - t0
                res = est.process(frame, t)
                an.missing(t) if res is None else an.update(t, *res)
                for c in an.cycles[seen:]:
                    host = time.time() - (t - c["t_end"])
                    self.buf.add("cadence", host, c["rate"], c.get("phase") != "irregular")
                    self.buf.add("fatigue", host, c.get("fatigue", np.nan), c.get("phase") != "irregular")
                seen = len(an.cycles)
        except Exception as e:      # camera / model problems must not stop the brain and heart cues
            self.error = f"{e.__class__.__name__}: {e}"
