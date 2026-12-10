"""
Headband recording for a cycling session: fit check, seated baseline, then raw data until you stop.

    python3 -m sensors.fnirs_check --subject P01
    python3 -m sensors.fnirs_check --session sessions/<id>     # writes headband.csv into that session

  1. Fit check   (seated on the bike, not pedalling) live light levels and heartbeat
                 every 3 s; adjust the headband until everything reads PASS, then press Enter.
  2. Baseline    60 s seated still, not pedalling, eyes on the wall target: the resting
                 reference all later changes are compared with. The ride then starts
                 automatically after 10 s; type r + Enter in that time to redo the baseline.
  3. Ride        raw data until Ctrl-C. Type a note and press Enter at any time to mark an
                 event with the laptop time, e.g.  rpe 13 | res 5 | drink | adjusted band |
                 cooldown | recovery.  A status line every 10 s flags saturation,
                 light leaks or a dropped connection.

Everything is written to the CSV as it arrives (host_time + the board's columns), so a
crash loses nothing. Event marks go to <file>_events.json. With --session, upload later
with  python3 -m cloud upload sessions/<id> --delete-local.

Cycling tips: cover the headband with a dark sweatband (gym lights and windows change),
clip the cable to the collar with slack so pedalling doesn't tug it, wipe sweat from the
forehead before fitting, and run the fit check with the rider in their riding position.
"""
import argparse
import json
import threading
import time
from pathlib import Path

import numpy as np

from .fnirs import COLOURS, NAMES, best_pulse, intensities, print_status, signal_status, smooth, worst
from .headband import Stream

FIT_REFRESH_S = 3
FIT_WINDOW_S = 10
BASELINE_S = 60
STATUS_EVERY_S = 10
AUTO_START_S = 10          # the ride starts this long after the baseline unless the operator types r


def timed_input(prompt, seconds):
    """input() that gives up after `seconds` and returns '' (macOS / Linux terminals)."""
    import select
    import sys
    print(prompt, end="", flush=True)
    ready, _, _ = select.select([sys.stdin], [], [], seconds)
    if ready:
        return sys.stdin.readline()
    print()
    return ""


class Events:
    """Timestamped notes, saved to JSON after every entry."""

    def __init__(self, path):
        self.path, self.items, self.lock = path, [], threading.Lock()

    def add(self, label, **extra):
        with self.lock:
            self.items.append({"host_time": round(time.time(), 3), "event": label, **extra})
            self.path.write_text(json.dumps(self.items, indent=1))


def wait_for_data(stream, seconds=15):
    t0 = time.time()
    while len(stream) < 30 and time.time() - t0 < seconds:
        time.sleep(0.2)
    return len(stream) >= 30


def fit_check(stream):
    """Live light levels, redrawn every few seconds, until the operator presses Enter."""
    print("\n\033[1m1. Fit check\033[0m  rider seated on the bike, not pedalling, in riding position.")
    done = threading.Event()
    threading.Thread(target=lambda: (input(), done.set()), daemon=True).start()
    while not done.is_set():
        d = stream.window(time.time() - FIT_WINDOW_S)
        if d is not None:
            rows = signal_status(d)
            fs = (len(d["t"]) - 1) / (d["t"][-1] - d["t"][0])
            hr, clarity, src = best_pulse(intensities(d), fs, slice(None))
            print("\033[2J\033[H", end="")        # redraw in place
            print("\033[1m1. Fit check\033[0m  rider seated on the bike, not pedalling, in riding position.")
            print("   Adjust the headband until all rows read PASS (30 mm 740 nm may stay WARN"
                  " with the current LED).\n")
            print_status(rows)
            print("\n   " + (f"heartbeat {hr:.0f} bpm from {src} (clarity {clarity:.1f})" if np.isfinite(hr)
                             else f"no clear heartbeat yet (clarity {clarity:.1f}): press the band on firmly"))
            print(f"   overall: {COLOURS[worst([r[5] for r in rows])]}      Press Enter to continue")
        done.wait(FIT_REFRESH_S)


def baseline(stream, events):
    """60 s seated-still baseline with a quality report; repeats if the operator asks."""
    while True:
        input(f"\n\033[1m2. Baseline\033[0m  {BASELINE_S} s seated still, not pedalling, looking at the target,"
              " breathing normally.\n   Press Enter to start... ")
        t0 = time.time()
        events.add("baseline start")
        while (left := BASELINE_S - (time.time() - t0)) > 0:
            print(f"\r   keep still: {left:3.0f} s ", end="", flush=True)
            time.sleep(0.25)
        events.add("baseline end")
        print("\r   baseline: done         ")
        d = stream.window(t0)
        if d is None:
            print("   no data during the baseline: check the cable")
            continue
        rows = signal_status(d)
        fs = (len(d["t"]) - 1) / (d["t"][-1] - d["t"][0])
        I = intensities(d)
        hr, clarity, _ = best_pulse(I, fs, slice(None))
        # movement: largest second-to-second jump of the smoothed 850 nm signals, % of level
        step = max(1, int(fs))
        jumps = {ch: float(np.max(np.abs(np.diff(smooth(I[(ch, 850)], step)[::step])))
                           / max(I[(ch, 850)].mean(), 1e-3) * 100) for ch in NAMES}
        moved = [f"{NAMES[ch]} {j:.0f} %" for ch, j in jumps.items() if j > 5]
        level = worst([r[5] for r in rows] + (["WARN"] if moved else []))
        print_status(rows)
        print(f"   heartbeat: {f'{hr:.0f} bpm (clarity {clarity:.1f})' if np.isfinite(hr) else 'not clear'}")
        print(f"   movement: {'jumps of ' + ', '.join(moved) + ' (the band shifted)' if moved else 'steady'}")
        print(f"   -> baseline {COLOURS[level]}")
        events.add("baseline result", level=level, hr=round(hr) if np.isfinite(hr) else None, moved=moved)
        if timed_input(f"   Ride starts in {AUTO_START_S} s (type r + Enter to redo the baseline): ",
                       AUTO_START_S).strip().lower() != "r":
            return


def ride(stream, events):
    """Record until Ctrl-C; typed notes become timestamped events."""
    print("\n\033[1m3. Ride\033[0m  start pedalling. Recording until Ctrl-C.")
    print("   Type a note + Enter to mark an event:  rpe 13 | res 5 | drink | adjusted band | cooldown | recovery\n")
    events.add("ride start")
    t0, stop = time.time(), threading.Event()

    def status():
        n0 = len(stream)
        while not stop.wait(STATUS_EVERY_S):
            n1, el = len(stream), time.time() - t0
            rate, n0 = (n1 - n0) / STATUS_EVERY_S, n1
            d = stream.window(time.time() - STATUS_EVERY_S)
            flags = "NO DATA: check the cable" if d is None else ", ".join(
                f"{NAMES[ch]} {wl} {why.split(':')[0].split(';')[0]}" for ch, wl, *_, level, why in signal_status(d)
                if level == "FAIL" or "leaking" in why) or "ok"
            print(f"   [{int(el // 60):02d}:{int(el % 60):02d}] {rate:4.1f} readings/s   signals: {flags}")

    threading.Thread(target=status, daemon=True).start()
    try:
        while True:
            note = input().strip()
            if note:
                events.add(note)
                print(f"   marked '{note}' at {time.strftime('%H:%M:%S')}")
    except (KeyboardInterrupt, EOFError):
        pass
    stop.set()
    events.add("ride stop")
    return time.time() - t0


def main():
    ap = argparse.ArgumentParser(prog="python3 -m sensors.fnirs_check", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    where = ap.add_mutually_exclusive_group(required=True)
    where.add_argument("--subject", help="participant code, e.g. P01 (saves to results/)")
    where.add_argument("--session", help="session folder from python3 -m cloud new (saves headband.csv there)")
    ap.add_argument("--port", help="serial port, or 'ble' for Bluetooth (default: USB if plugged in, else Bluetooth)")
    a = ap.parse_args()

    if a.session:
        folder = Path(a.session)
        if not (folder / "meta.json").exists():
            raise SystemExit(f"{folder} is not a session folder (no meta.json)")
        path, n = folder / "headband.csv", 2
        while path.exists():                       # never overwrite an earlier recording
            path, n = folder / f"headband_{n}.csv", n + 1
    else:
        path = Path("results") / time.strftime(f"fnirs_cycling_{a.subject}_%Y%m%d_%H%M%S.csv")
        path.parent.mkdir(exist_ok=True)
    events = Events(path.with_name(path.stem + "_events.json"))
    stream = Stream(a.port, path, on_message=lambda m: print(f"\n[headband] {m}"))
    print(f"recording raw data to {path}")
    if not wait_for_data(stream):
        raise SystemExit("no data from the headband: check the cable and close the Arduino Serial Monitor")

    duration = 0.0
    try:
        fit_check(stream)
        baseline(stream, events)
        duration = ride(stream, events)
    except KeyboardInterrupt:
        events.add("stopped early")
    finally:
        stream.close()
    d = stream.window(0)
    gaps = 0 if d is None else int((np.diff(d["t_ms"]) > 200).sum())
    print(f"\nsaved {path} ({len(stream)} readings, ride {duration / 60:.1f} min, {gaps} gaps)")
    print(f"events: {events.path}")
    if a.session:
        print(f"upload: python3 -m cloud upload {a.session} --delete-local")


if __name__ == "__main__":
    main()
