"""
Psychomotor Vigilance Test (PVT-B, 3 min): the standard reaction-time measure of mental fatigue.

    python3 -m tasks.pvt --session sessions/<id> --when pre      # before the work block
    python3 -m tasks.pvt --session sessions/<id> --when post     # after it (also prints the comparison)
    python3 -m tasks.pvt --session sessions/<id> --compare       # just the before/after comparison

A red box appears at random moments (every 1-4 s) with a millisecond counter running.
Press SPACE as fast as you can when it appears. Pressing before it appears is a false start.
Fatigue shows up as slower median reaction time, lower response speed (mean 1/RT) and
more lapses (responses >= 355 ms, the PVT-B threshold; Basner et al. 2011).

Saved in the session folder: pvt_pre.csv / pvt_post.csv (one row per trial, laptop time
of each stimulus, so it lines up with headband.csv and polar_*.csv) and pvt_pre.json /
pvt_post.json (summary). Without --session, files go to results/.

Terminal timing adds a few ms of delay, the same before and after, so the comparison
holds; absolute values are not comparable with lab PVT devices.
"""
import argparse
import json
import random
import select
import sys
import termios
import time
import tty
from pathlib import Path

import numpy as np

DURATION_S = 180            # PVT-B
ISI_S = (1.0, 4.0)          # random wait before each stimulus
LAPSE_MS = 355              # PVT-B lapse threshold
FALSE_START_MS = 100        # responses faster than this are anticipations, not reactions
TIMEOUT_S = 10.0            # no response -> counted as a lapse, test moves on
RED, BOLD, RESET, CLEAR = "\033[41;97m", "\033[1m", "\033[0m", "\033[2J\033[H"


class Keys:
    """Single key presses without Enter (cbreak mode), restored on exit."""

    def __enter__(self):
        self.fd = sys.stdin.fileno()
        self.old = termios.tcgetattr(self.fd)
        tty.setcbreak(self.fd)
        return self

    def __exit__(self, *exc):
        termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old)

    def pressed(self, timeout):
        """Wait up to `timeout` s for a key; returns (key, perf_counter at press) or (None, None)."""
        if select.select([sys.stdin], [], [], max(0.0, timeout))[0]:
            t = time.perf_counter()
            return sys.stdin.read(1), t
        return None, None

    def flush(self):
        termios.tcflush(self.fd, termios.TCIFLUSH)


def screen(text):
    print(CLEAR + "\n" * 6 + text, end="", flush=True)


def run_test(duration=DURATION_S, seed=None):
    """Run the PVT; returns a list of trial dicts."""
    rng = random.Random(seed)
    trials = []
    with Keys() as keys:
        screen(f"{BOLD}Reaction-time test ({duration // 60} min){RESET}\n\n"
               "   Look at this window. When the red box appears, press SPACE as fast as you can.\n"
               "   Don't press before it appears.\n\n   Press SPACE to begin.")
        while keys.pressed(3600)[0] not in (" ",):
            pass
        end = time.perf_counter() + duration
        while time.perf_counter() < end:
            screen("")
            wait = rng.uniform(*ISI_S)
            t_wait = time.perf_counter()
            key, t_key = keys.pressed(wait)
            if key is not None:                                   # pressed during the wait
                trials.append({"host_time": round(time.time(), 4), "type": "false_start", "rt_ms": "",
                               "isi_s": round(t_key - t_wait, 3)})
                screen(f"   {BOLD}Too early!{RESET}  Wait for the red box.")
                time.sleep(1.0)
                keys.flush()
                continue
            onset, host_onset = time.perf_counter(), time.time()
            rt = None
            while True:                                           # running ms counter, like a PVT device
                ms = (time.perf_counter() - onset) * 1000
                screen(f"   {RED}   {ms:5.0f} ms   {RESET}")
                key, t_key = keys.pressed(0.017)
                if key is not None:
                    rt = (t_key - onset) * 1000
                    break
                if ms >= TIMEOUT_S * 1000:
                    break
            kind = ("timeout" if rt is None else "false_start" if rt < FALSE_START_MS else "response")
            trials.append({"host_time": round(host_onset, 4), "type": kind,
                           "rt_ms": "" if rt is None else round(rt, 1), "isi_s": round(wait, 3)})
            screen(f"   {BOLD}{'no response' if rt is None else f'{rt:.0f} ms'}{RESET}")
            time.sleep(0.6)
            keys.flush()
    print(CLEAR, end="")
    return trials


def summarise(trials):
    rts = np.array([t["rt_ms"] for t in trials if t["type"] == "response"], dtype=float)
    timeouts = sum(t["type"] == "timeout" for t in trials)
    false = sum(t["type"] == "false_start" for t in trials)
    if len(rts) == 0:
        return {"responses": 0, "false_starts": false, "timeouts": timeouts}
    srt = np.sort(rts)
    k = max(1, len(srt) // 10)
    return {
        "responses": int(len(rts)),
        "median_rt_ms": round(float(np.median(rts)), 1),
        "mean_speed_per_s": round(float(np.mean(1000.0 / rts)), 3),            # mean 1/RT: most sensitive
        "lapses": int((rts >= LAPSE_MS).sum() + timeouts),
        "lapse_pct": round(100 * ((rts >= LAPSE_MS).sum() + timeouts) / (len(rts) + timeouts), 1),
        "false_starts": int(false),
        "fastest_10pct_ms": round(float(srt[:k].mean()), 1),
        "slowest_10pct_speed_per_s": round(float(np.mean(1000.0 / srt[-k:])), 3),
    }


def compare(folder):
    pre, post = (folder / "pvt_pre.json", folder / "pvt_post.json")
    if not (pre.exists() and post.exists()):
        print("need both pvt_pre.json and pvt_post.json to compare")
        return
    a, b = json.loads(pre.read_text())["summary"], json.loads(post.read_text())["summary"]
    rows = [("median reaction time (ms)", "median_rt_ms", +1), ("response speed (1/s)", "mean_speed_per_s", -1),
            ("lapses (>= 355 ms)", "lapses", +1), ("false starts", "false_starts", +1),
            ("slowest 10% speed (1/s)", "slowest_10pct_speed_per_s", -1)]
    print(f"\n{BOLD}Before vs after{RESET}")
    print(f"   {'':28s}{'before':>9s}{'after':>9s}{'change':>10s}")
    worse = 0
    for label, key, bad in rows:
        x, y = a.get(key), b.get(key)
        if x is None or y is None:
            continue
        d = y - x
        flag = "  worse" if d * bad > 0 and abs(d) > 1e-9 else ""
        worse += bool(flag) and key in ("median_rt_ms", "mean_speed_per_s", "lapses")
        print(f"   {label:28s}{x:9.3g}{y:9.3g}{d:+10.3g}{flag}")
    print("   -> " + ("performance dropped: consistent with mental fatigue" if worse >= 2 else
                      "no clear drop in performance" if worse == 0 else "mixed: small or unclear change"))


def main():
    ap = argparse.ArgumentParser(prog="python3 -m tasks.pvt", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", help="session folder (files saved there); default results/")
    ap.add_argument("--when", choices=["pre", "post"], help="before or after the work block")
    ap.add_argument("--compare", action="store_true", help="only print the before/after comparison")
    ap.add_argument("--seconds", type=int, default=DURATION_S, help="test length (default 180 = PVT-B)")
    a = ap.parse_args()
    folder = Path(a.session) if a.session else Path("results")
    folder.mkdir(exist_ok=True)
    if a.compare:
        return compare(folder)
    if not a.when:
        ap.error("--when pre or --when post is required")

    started = time.time()
    trials = run_test(a.seconds)
    summary = summarise(trials)
    stem = folder / f"pvt_{a.when}"
    with open(f"{stem}.csv", "w") as f:
        f.write("trial,host_time,type,rt_ms,isi_s\n")
        f.writelines(f"{i},{t['host_time']},{t['type']},{t['rt_ms']},{t['isi_s']}\n" for i, t in enumerate(trials, 1))
    Path(f"{stem}.json").write_text(json.dumps(
        {"when": a.when, "host_time_start": round(started, 3), "host_time_end": round(time.time(), 3),
         "seconds": a.seconds, "lapse_threshold_ms": LAPSE_MS, "summary": summary}, indent=2))
    print(f"{BOLD}Reaction-time test ({a.when}) done{RESET}")
    for k, v in summary.items():
        print(f"   {k:28s} {v}")
    print(f"   saved {stem}.csv / .json")
    if a.when == "post":
        compare(folder)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print(RESET + "\nstopped (nothing saved)")
