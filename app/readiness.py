"""
Daily readiness from the reaction-time test (PVT-B) taken before each desk session.

Today's pre-session test is compared with the same person's earlier pre-session tests:
  ready     median RT no more than 5 % slower than their usual, and lapses not above usual
  reduced   5-15 % slower, or more lapses than usual
  low       more than 15 % slower
With fewer than two earlier tests there is no personal reference yet ("building baseline").
The post-session tests show how much each session wore the person down (pre -> post).
"""
import json
from pathlib import Path

import numpy as np


def _pvt(d, when):
    p = d / f"pvt_{when}.json"
    if not p.exists():
        return None
    s = json.loads(p.read_text())["summary"]
    return {"median_rt_ms": s["median_rt_ms"], "lapse_pct": s["lapse_pct"], "responses": s["responses"]}


def compute(sessions_dir, subject=None):
    rows = []
    for d in sorted(Path(sessions_dir).glob("*")):
        if not (d / "meta.json").exists():
            continue
        m = json.loads((d / "meta.json").read_text())
        pre = _pvt(d, "pre")
        if pre is None or (subject and m.get("subject") != subject):
            continue
        rows.append({"id": d.name, "subject": m.get("subject"), "started": m.get("started"),
                     "notes": m.get("notes", ""), "pre": pre, "post": _pvt(d, "post")})
    if not rows:
        return {"status": "no data", "message": "No reaction-time tests yet: run python3 -m tasks.pvt "
                                                 "before a desk session.", "history": []}
    rows.sort(key=lambda r: r["started"] or "")
    today = rows[-1]
    earlier = [r for r in rows[:-1] if r["subject"] == today["subject"]]
    out = {"subject": today["subject"], "today": today, "history": rows}
    if len(earlier) < 2:
        out.update(status="building baseline",
                   message=f"{len(earlier)} earlier test{'s' if len(earlier) != 1 else ''}: needs 2 to compare "
                           "with your usual. Today's numbers are shown as they are.")
        return out
    usual_rt = float(np.median([r["pre"]["median_rt_ms"] for r in earlier]))
    usual_lapse = float(np.median([r["pre"]["lapse_pct"] for r in earlier]))
    slower = (today["pre"]["median_rt_ms"] / usual_rt - 1) * 100
    more_lapses = today["pre"]["lapse_pct"] > usual_lapse
    status = "low" if slower > 15 else "reduced" if slower > 5 or more_lapses else "ready"
    out.update(status=status, usual={"median_rt_ms": usual_rt, "lapse_pct": usual_lapse},
               slower_pct=round(slower, 1),
               message={"ready": "Reaction time is at your usual level.",
                        "reduced": "Reaction time is below your usual level: plan breaks sooner.",
                        "low": "Reaction time is well below your usual level: keep demanding work short."}[status])
    return out
