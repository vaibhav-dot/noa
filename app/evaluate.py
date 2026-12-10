"""
Evaluate the app's cues on recorded sessions (replayed offline, exactly as the live app runs them).

    python3 -m app.evaluate                                     # every local session with data
    python3 -m app.evaluate --onsets ../noa_analysis/outputs/changepoint_summary.json

  cues per session   each type's cues (s from task start) and the order of the first ones
  agreement          with --onsets: first cue minus the change-point onset of the same group
                     (central = brain, cardiac, movement = muscle); negative = the cue came first
  false alarms       cues in the first 5 min of desk work (desk sessions), where the report found
                     activation rising, not fatigue (a rough upper bound on false alarms)
  latency            design latency: a pattern must hold 3 windows (30 s) and a window closes every
                     10 s, so a cue follows the start of a sustained pattern by 30-40 s; plus the
                     compute time per 10 s window measured here
"""
import argparse
import json
import time
from pathlib import Path

from cloud.sessions import SESSIONS

from .monitor import summarize

GROUP = {"brain": "central", "cardiac": "cardiac", "muscle": "movement"}


def main():
    ap = argparse.ArgumentParser(prog="python3 -m app.evaluate", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--onsets", help="changepoint_summary.json from the analysis repository")
    a = ap.parse_args()
    onsets = {}
    if a.onsets:
        for p, s in json.loads(Path(a.onsets).read_text()).items():
            if isinstance(s, dict) and "session" in s:
                onsets[s["session"]] = s["first_change_away_from_protocol"]
    rows = []
    for d in sorted(SESSIONS.glob("*")):
        if not (d / "meta.json").exists():
            continue
        t0 = time.perf_counter()
        try:
            r = summarize(d)
        except ValueError:
            continue
        per_win = (time.perf_counter() - t0) / max(len(r["history"]), 1) * 1000
        print(f"\n{r['id']}  ({r['mode']}, {r['duration_s'] / 60:.1f} min, brain: {r['hb_source']}, "
              f"{per_win:.1f} ms per window)")
        for k in ("brain", "muscle", "cardiac"):
            ts = [c["t"] for c in r["cues"] if c["type"] == k]
            print(f"   {k:8s} {', '.join(f'{t:.0f}' for t in ts) or '-'}")
        print("   order    " + (" -> ".join(f"{o['type']} {o['t']:.0f} s" for o in r["order"]) or "no cues"))
        if r["id"] in onsets:
            for o in r["order"]:
                ref = onsets[r["id"]].get(GROUP[o["type"]])
                if ref:
                    rows.append((r["id"], o["type"], o["t"] - ref["t_s"]))
                    print(f"   {o['type']:8s} first cue {o['t']:.0f} s vs change-point {ref['t_s']:.0f} s "
                          f"({o['t'] - ref['t_s']:+.0f} s)")
        if r["mode"] == "desk":
            early = [c for c in r["cues"] if c["t"] < 300]
            print(f"   cues in the first 5 min of work: {len(early)}")
    if rows:
        lags = [x[2] for x in rows]
        within = sum(abs(x) <= 60 for x in lags)
        print(f"\nfirst cue vs change-point: median {sorted(lags)[len(lags) // 2]:+.0f} s, "
              f"{within}/{len(lags)} within 60 s")


if __name__ == "__main__":
    main()
