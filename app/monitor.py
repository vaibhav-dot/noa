"""
Monitor: turns the sample buffer into 10 s windows for the detector, and keeps the history and
live values the app shows. Times sent to the app are seconds from the task start.
"""
import numpy as np

from .detector import TYPES, WIN_S, Detector
from .signals import Buffer, Recording


def _med(v):
    v = v[np.isfinite(v)]
    return float(np.median(v)) if len(v) else float("nan")


class Monitor:
    def __init__(self, source, buf):
        self.src, self.buf = source, buf
        self.mode = source.mode
        self.det = Detector(self.mode)
        self.history, self.next_end, self.marks_done = [], None, 0
        self.marks = []

    @property
    def task_start(self):
        return self.src.task_start

    def window(self, t0, t1):
        w = {}
        if self.buf.has("hbo"):
            v, ok = self.buf.window("hbo", t0, t1)
            w["hbo"] = (_med(v[ok]) if ok.any() else np.nan, float(ok.mean()) if len(ok) else 0.0)
        if self.buf.has("hr"):
            v, ok = self.buf.window("hr", t0, t1)
            v = v[ok]
            w["hr"] = (_med(v), int(np.isfinite(v).sum()))
        for k in ("cadence", "fatigue"):
            if self.buf.has(k):
                v, ok = self.buf.window(k, t0, t1)
                v = v[ok]
                w[k] = (_med(v), len(v))
        return w

    def tick(self, now):
        ts = self.task_start
        if ts is None:
            return []
        if self.next_end is None:
            self.next_end = ts + WIN_S
        new = []
        events = [e for e in self.src.events if e["host_time"] <= now]
        for e in events[self.marks_done:]:
            self.det.mark(e["host_time"] - ts, e["event"])
            self.marks.append({"t": round(e["host_time"] - ts, 1), "label": e["event"]})
        self.marks_done = len(events)
        while self.next_end <= now:
            t1 = self.next_end
            w = self.window(t1 - WIN_S, t1)
            cues = self.det.update(t1 - ts, w)
            row = {"t": round(t1 - ts, 1)}
            for k in ("hbo", "hr", "cadence", "fatigue"):
                if k in w and np.isfinite(w[k][0]):
                    row[k] = round(w[k][0], 3)
            row["status"] = {k: r.status for k, r in self.det.rules.items()}
            self.history.append(row)
            new += cues
            self.next_end += WIN_S
        return new

    def snapshot(self, now):
        ts = self.task_start
        live = {k: self.buf.last(k, now, 5.0 if k in ("hbo", "hr") else 15.0)
                for k in ("hbo", "hbr", "hr", "cadence", "fatigue")}
        return {
            "mode": self.mode,
            "phase": "task" if ts is not None and now >= ts else "setup",
            "t": None if ts is None else round(now - ts, 1),
            "hb_source": getattr(self.src, "hb_source", ""),
            "live": {k: (round(v, 2) if np.isfinite(v) else None) for k, v in live.items()},
            "sensors": {k: self.buf.has(k) for k in ("hbo", "hr", "fatigue")},
            "states": self.det.states(),
            "cues": self.det.cues,
            "marks": self.marks,
        }


def first_cues(cues):
    """Earliest cue per type, in order: the order-of-events summary."""
    first = {}
    for c in cues:
        first.setdefault(c["type"], c["t"])
    return sorted(({"type": k, "t": v} for k, v in first.items()), key=lambda x: x["t"])


def summarize(session):
    """Run the detector over a finished session -> history, cues, order and session info."""
    rec = Recording(session)
    buf = Buffer()
    rec.replay(buf, rec.t_last)
    mon = Monitor(rec, buf)
    mon.tick(min(rec.task_end, rec.t_last))
    return {
        "id": rec.dir.name, "mode": rec.mode, "subject": rec.meta.get("subject"),
        "started": rec.meta.get("started"), "protocol": rec.meta.get("protocol", ""),
        "duration_s": round(rec.task_end - rec.task_start, 1), "hb_source": getattr(rec, "hb_source", ""),
        "history": mon.history, "cues": mon.det.cues, "order": first_cues(mon.det.cues),
        "marks": mon.marks, "notes": rec.notes, "types": TYPES,
    }
