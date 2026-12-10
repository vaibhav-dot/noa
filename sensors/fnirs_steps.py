"""
Step-by-step test: is the headband actually reading signals?

    python3 -m sensors.fnirs_steps

Walks you through five short steps in the terminal (press Enter to start each one)
and prints PASS / WARN / FAIL with the numbers behind it:

  1. connection    the board is sending data at a steady rate
  2. light         each LED reaches each photodiode, without saturating
  3. heartbeat     your pulse is visible in the light (proves light goes through skin)
  4. press test    pressing the headband changes the light (blood pushed out of the tissue)
  5. breath-hold   the blood under the sensor changes during a 20 s hold

The raw data is saved to results/fnirs_steps_<time>.csv (with laptop time and step marks).

Wear the headband on your forehead, covered by something dark, and sit still
except when a step asks you to move. To record a cycling session afterwards,
run python3 -m sensors.fnirs_check.
"""
import json
import time
from pathlib import Path

import numpy as np

from .fnirs import (CHANNELS, COLOURS, NAMES, WAVELENGTHS, hemoglobin, intensities, print_status, pulse,
                    signal_status, smooth, worst)
from .headband import Stream

PASS, WARN, FAIL = COLOURS["PASS"], COLOURS["WARN"], COLOURS["FAIL"]
SIGNALS = [(ch, wl) for ch in CHANNELS for wl in WAVELENGTHS]
MARKS = []                                   # (label, t0, t1) laptop times of each recorded step


def record(reader, seconds, label):
    """Record for `seconds` with a countdown; returns (t_start, t_end) on the laptop clock."""
    t0 = time.time()
    while (left := seconds - (time.time() - t0)) > 0:
        print(f"\r   {label}: {left:4.0f} s ", end="", flush=True)
        time.sleep(0.25)
    print(f"\r   {label}: done      ")
    MARKS.append((label, t0, time.time()))
    return t0, time.time()


def step(n, title, instructions):
    print(f"\n\033[1mStep {n}: {title}\033[0m")
    for line in instructions:
        print(f"   {line}")
    input("   Press Enter to start... ")


def fs_of(d):
    return (len(d["t"]) - 1) / (d["t"][-1] - d["t"][0])


def main():
    import argparse
    ap = argparse.ArgumentParser(prog="python3 -m sensors.fnirs_steps", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", help="serial port, or 'ble' for Bluetooth (default: USB if plugged in, else Bluetooth)")
    a = ap.parse_args()
    results = []

    def verdict(name, status, detail):
        results.append((name, status))
        print(f"   -> {status}  {detail}")

    # 1. Connection --------------------------------------------------------------
    print(__doc__.split("\n\n")[0].strip())
    path = Path("results") / time.strftime("fnirs_steps_%Y%m%d_%H%M%S.csv")
    path.parent.mkdir(exist_ok=True)
    reader = Stream(a.port, path, on_message=lambda m: print(f"\n[headband] {m}"))
    step(1, "connection", ["Plug the headband into the laptop (close the Arduino Serial Monitor)."])
    t0 = time.time()
    while len(reader) < 30 and time.time() - t0 < 15:
        time.sleep(0.2)
    d = reader.window(t0 - 60, time.time())
    if d is None:
        verdict("connection", FAIL, "no data: check the cable, the port, and that the sketch is uploaded")
        return summary(results)
    global _reader
    _reader = reader
    gaps = int((np.diff(d["t_ms"]) > 3 * np.median(np.diff(d["t_ms"]))).sum())
    verdict("connection", PASS if gaps == 0 else WARN,
            f"{fs_of(d):.1f} readings/s, {gaps} gaps")

    # 2. Light levels --------------------------------------------------------------
    step(2, "light from each LED", ["Headband on your forehead, covered with something dark. Sit still."])
    d = reader.window(*record(reader, 5, "measuring"))
    rows = signal_status(d)
    print_status(rows)
    issues = [f"{NAMES[ch]} {wl} nm" for ch, wl, *_, level, _ in rows if level != "PASS"]
    verdict("light", COLOURS[worst([r[5] for r in rows])],
            "all four signals in range" if not issues else "check: " + ", ".join(issues))

    # 3. Heartbeat ----------------------------------------------------------------
    step(3, "heartbeat", ["Sit completely still and breathe normally."])
    rest = reader.window(*record(reader, 15, "sit still"))
    fs = fs_of(rest)
    Ir = intensities(rest)
    best = (0.0, np.nan, "")
    for ch, wl in SIGNALS:
        hr, c = pulse(Ir[(ch, wl)], fs)
        print(f"   {NAMES[ch]:>5s} {wl} nm   pulse clarity {c:4.1f}   {'%.0f bpm' % hr if c >= 2 else ''}")
        if c > best[0]:
            best = (c, hr, f"{NAMES[ch]} {wl} nm")
    verdict("heartbeat", PASS if best[0] >= 3 else WARN if best[0] >= 2 else FAIL,
            f"{best[1]:.0f} bpm from {best[2]} (clarity {best[0]:.1f}; >3 is clear). "
            "Compare with the Polar strap or your wrist pulse." if best[0] >= 2 else
            "no heartbeat in any channel: check contact with the skin and light leaks")

    # 4. Press test ---------------------------------------------------------------
    step(4, "press test", ["Keep still for 5 s, then when told PRESS the headband firmly",
                           "against your forehead with two fingers for 8 s, then let go."])
    pre = record(reader, 5, "still")
    print("   \a\033[1mPRESS NOW\033[0m")
    press = record(reader, 8, "pressing")
    print("   let go")
    record(reader, 4, "still")
    p0, p1 = reader.window(*pre), reader.window(*press)
    moved = 0
    for ch, wl in SIGNALS:
        base = p0[f"{ch}_{wl}"] - p0[f"{ch}_dark"]
        x = smooth(Ir[(ch, wl)], max(1, int(fs)))
        noise = np.std(x - np.polyval(np.polyfit(np.arange(len(x)), x, 1), np.arange(len(x)))) / max(base.mean(), 1e-3)
        during = (p1[f"{ch}_{wl}"] - p1[f"{ch}_dark"])[len(p1["t"]) // 3:]      # after the press settles
        change = during.mean() / max(base.mean(), 1e-3) - 1
        ok = abs(change) > max(3 * noise, 0.01)
        moved += ok
        print(f"   {NAMES[ch]:>5s} {wl} nm   {change * 100:+6.1f} %   (resting wobble {noise * 100:.1f} %)  {'changed' if ok else 'no change'}")
    verdict("press test", PASS if moved >= 2 else WARN if moved == 1 else FAIL,
            "light changes when blood is pushed out: the light path goes through tissue" if moved >= 2 else
            "little or no change: the light may be bouncing off the surface rather than going through skin")

    # 5. Breath-hold --------------------------------------------------------------
    step(5, "breath-hold", ["Sit still for 10 s, then when told breathe in normally and",
                            "HOLD YOUR BREATH for 20 s, then breathe normally."])
    base_w = record(reader, 10, "still")
    print("   \a\033[1mHOLD YOUR BREATH\033[0m")
    hold_w = record(reader, 20, "holding")
    print("   \a\033[1mBREATHE\033[0m")
    after_w = record(reader, 8, "breathe normally")
    b, h = reader.window(*base_w), reader.window(hold_w[0] + 12, after_w[0] + 5)
    rows = []
    for ch, dist in CHANNELS.items():
        Ib, Ih = intensities(b), intensities(h)
        ref = {wl: float(np.median(Ib[(ch, wl)])) for wl in WAVELENGTHS}
        bo, br = hemoglobin({wl: Ib[(ch, wl)] for wl in WAVELENGTHS}, ref, dist)
        ho, hr_ = hemoglobin({wl: Ih[(ch, wl)] for wl in WAVELENGTHS}, ref, dist)
        noise = np.nanstd(smooth(bo, max(1, int(2 * fs))))
        d_o, d_r = np.nanmean(ho) - np.nanmean(bo), np.nanmean(hr_) - np.nanmean(br)
        rows.append((ch, d_o, d_r, noise))
        print(f"   {NAMES[ch]:>5s}   HbO {d_o:+6.2f} uM   HbR {d_r:+6.2f} uM   HbT {d_o + d_r:+6.2f} uM"
              f"   (resting noise {noise:.2f})")
    moved = [(ch, d_o) for ch, d_o, _, n in rows if np.isfinite(d_o) and abs(d_o) > max(3 * n, 0.3)]
    desc = ", ".join(f"{'rose' if d > 0 else 'fell'} on {NAMES[c]}" for c, d in moved)
    verdict("breath-hold", PASS if moved else WARN,
            f"HbO {desc}: the blood under the sensor responds. (Brain HbO rises; forehead skin often falls"
            " from the diving reflex - or from tensing your forehead. Repeat to see if it is consistent.)"
            if moved else "no clear change from one hold; repeat this step to check")
    save(reader)
    summary(results)


def save(reader):
    reader.close()
    reader.path.with_suffix(".json").write_text(json.dumps(
        [{"step": m, "host_t0": a, "host_t1": b} for m, a, b in MARKS], indent=1))
    print(f"\nraw data saved: {reader.path}")


def summary(results):
    print("\n\033[1mSummary\033[0m")
    for name, status in results:
        print(f"   {status}  {name}")
    if results and all(s == PASS for _, s in results):
        print("   The headband is reading real signals from your forehead.")


_reader = None

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nstopped")
        if _reader is not None:
            save(_reader)
