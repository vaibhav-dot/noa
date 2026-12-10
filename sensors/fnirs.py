"""
fNIRS headband readings: heart rate, oxygenation (HbO / HbR) and blood volume (HbT).

    python3 -m sensors.fnirs                      # live from the headband (auto-finds the USB port)
    python3 -m sensors.fnirs --file data.csv      # analyse a saved recording, writes data.png

    python3 -m sensors.fnirs --warmup 30          # shorter LED warm-up (default 60 s)

Live mode saves the raw stream to results/fnirs_<time>.csv so it can be re-analysed.
Timeline: warm-up (default 60 s; LEDs settle and you can adjust the fit while watching
heart rate and signal quality), then a 10 s baseline (keep still) that all
oxygenation changes are measured against.

How the numbers are made (one optode: 740 + 850 nm LEDs, photodiodes at 8 mm and 30 mm):
  intensity    I = LED-on reading - dark reading (removes room light)
  heart rate   dominant 0.7-3 Hz pulsation of the channel with the clearest pulse
  dHbO, dHbR   modified Beer-Lambert law: optical density change at both wavelengths
               -> concentration change (uM), using Prahl extinction coefficients and
               the age-dependent differential pathlength factor (Scholkmann & Wolf 2013)
  dHbT         dHbO + dHbR = change in blood volume
  brain        30 mm channel minus the scaled 8 mm (scalp) channel (short-channel regression)
These are changes from baseline, not absolute values; absolute oxygen saturation needs calibration.

Signal quality per channel: NO LIGHT = LEDs add nothing (off, unplugged or firmware fault),
SAT = photodiode saturated, LOW = too little light reaching it, LIGHT = room light leaking in
(dark reading > 300 mV; cover the headband), pulse = heartbeat-to-noise ratio (>3 is good). Heart rate is shown
only when a channel's pulse clarity is at least 2.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

# Prahl molar extinction coefficients (cm^-1 / M, base-10): (HbO2, HbR)
EXTINCTION = {740: (446.0, 1115.88), 850: (1058.0, 691.32)}
WAVELENGTHS = (740, 850)
CHANNELS = {"A": 0.8, "B": 3.0}          # photodiode -> source distance (cm): A = short (scalp), B = long
ADC_MAX_MV = 3000.0                      # ADC_11db full scale is ~3.1 V
MIN_SIGNAL_MV = 20.0
LIGHT_LEAK_MV = 300.0                    # dark reading above this = room light (board offset is ~175 mV)
NO_LIGHT_MV = 5.0                        # LED-on minus dark below this = LEDs not lighting
MIN_PULSE_CLARITY = 2.0
HR_BAND, NOISE_BAND = (0.7, 3.3), (4.0, 6.5)    # 42-198 bpm covers rest to vigorous exercise


# --------------------------------------------------------------------------
# Processing (pure numpy, works on whole recordings or rolling windows)
# --------------------------------------------------------------------------
def dpf(wavelength, age=25.0):
    """Differential pathlength factor of adult head tissue (Scholkmann & Wolf 2013)."""
    l = wavelength
    return 223.3 + 0.05624 * age ** 0.8493 - 5.723e-7 * l ** 3 + 0.001245 * l ** 2 - 0.9025 * l


def intensities(data):
    """{(channel, wavelength): LED-on minus dark (mV)} from column arrays."""
    return {(ch, wl): data[f"{ch}_{wl}"] - data[f"{ch}_dark"] for ch in CHANNELS for wl in WAVELENGTHS}


def hemoglobin(I, baseline, distance_cm, age=25.0):
    """Modified Beer-Lambert law -> (dHbO, dHbR) in uM, relative to `baseline` intensities."""
    if min(baseline.values()) < NO_LIGHT_MV:      # no usable light at baseline
        return np.full(len(I[WAVELENGTHS[0]]), np.nan), np.full(len(I[WAVELENGTHS[0]]), np.nan)
    dod = {wl: -np.log10(np.clip(I[wl], 1e-3, None) / baseline[wl]) for wl in WAVELENGTHS}
    return od_to_hb(dod, distance_cm, age)


def od_to_hb(dod, distance_cm, age=25.0):
    """Optical density changes {wavelength: array} -> (dHbO, dHbR) in uM (modified Beer-Lambert)."""
    E = np.array([[e * distance_cm * dpf(wl, age) for e in EXTINCTION[wl]] for wl in WAVELENGTHS])
    hbo, hbr = np.linalg.solve(E, np.vstack([dod[wl] for wl in WAVELENGTHS])) * 1e6
    return hbo, hbr


def short_channel_regression(long, short):
    """Remove the scalp signal (short channel) from the long channel by least squares."""
    s = short - short.mean()
    beta = float(np.dot(long - long.mean(), s) / np.dot(s, s)) if np.dot(s, s) > 0 else 0.0
    return long - beta * s


def band_rms(x, fs, lo, hi):
    """RMS of x inside a frequency band (FFT mask)."""
    x = x - np.polyval(np.polyfit(np.arange(len(x)), x, 1), np.arange(len(x)))
    spec = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / fs)
    spec[(f < lo) | (f > hi)] = 0
    return float(np.std(np.fft.irfft(spec, len(x))))


def pulse(x, fs):
    """(heart rate bpm, pulse-to-noise ratio) from one intensity window (>= ~8 s)."""
    if len(x) < 4 * fs:
        return float("nan"), 0.0
    from scipy.signal import butter, sosfiltfilt
    xd = x - np.polyval(np.polyfit(np.arange(len(x)), x, 1), np.arange(len(x)))
    xd = sosfiltfilt(butter(2, 0.5, "highpass", fs=fs, output="sos"), xd)   # slow drift would win the peak
    n = 1 << int(np.ceil(np.log2(len(xd) * 8)))
    spec = np.abs(np.fft.rfft(xd * np.hanning(len(xd)), n)) ** 2
    f = np.fft.rfftfreq(n, 1 / fs)
    band = np.flatnonzero((f >= HR_BAND[0]) & (f <= HR_BAND[1]))
    k = band[np.argmax(spec[band])]
    if 0 < k < len(spec) - 1:   # parabolic peak interpolation
        a, b, c = spec[k - 1], spec[k], spec[k + 1]
        k = k + (float(np.clip(0.5 * (a - c) / (a - 2 * b + c), -0.5, 0.5)) if a - 2 * b + c else 0.0)
    noise = band_rms(x, fs, NOISE_BAND[0], min(NOISE_BAND[1], 0.45 * fs))
    snr = band_rms(x, fs, *HR_BAND) / noise if noise > 0 else 0.0
    return float(k * (f[1] - f[0]) * 60.0), snr


def quality(data, I, fs, sl):
    """Per-channel quality flags over the slice `sl`."""
    out = {}
    for ch in CHANNELS:
        flags = []
        if max(I[(ch, wl)][sl].mean() for wl in WAVELENGTHS) < NO_LIGHT_MV:
            out[ch] = (["NO LIGHT"], 0.0)
            continue
        if max(data[f"{ch}_{wl}"][sl].max() for wl in WAVELENGTHS) > ADC_MAX_MV:
            flags.append("SAT")
        if min(I[(ch, wl)][sl].mean() for wl in WAVELENGTHS) < MIN_SIGNAL_MV:
            flags.append("LOW")
        if data[f"{ch}_dark"][sl].mean() > LIGHT_LEAK_MV:
            flags.append("LIGHT")
        snr = pulse(I[(ch, 850)][sl], fs)[1]
        out[ch] = (flags, snr)
    return out


NAMES = {"A": "8 mm", "B": "30 mm"}
WEAK_MV = 50.0                           # LED-on minus dark below this = usable but noisy
COLOURS = {"PASS": "\033[32mPASS\033[0m", "WARN": "\033[33mWARN\033[0m", "FAIL": "\033[31mFAIL\033[0m"}


def signal_status(data):
    """Light level of every channel x wavelength -> [(ch, wl, net_mV, raw_max_mV, dark_mV, level, why)],
    level PASS / WARN / FAIL."""
    I = intensities(data)
    out = []
    for ch in CHANNELS:
        for wl in WAVELENGTHS:
            net, raw, dark = float(I[(ch, wl)].mean()), float(data[f"{ch}_{wl}"].max()), float(data[f"{ch}_dark"].mean())
            if net < NO_LIGHT_MV:
                level, why = "FAIL", "no light: LED off, unplugged or blocked"
            elif raw > ADC_MAX_MV:
                level, why = "FAIL", f"saturated: lower BRIGHT_{wl}_{ch} in the sketch"
            elif net < WEAK_MV:
                level, why = "WARN", "weak: noisy (needs more LED current or gain)"
            else:
                level, why = "PASS", ""
            if dark > LIGHT_LEAK_MV:
                level = "WARN" if level == "PASS" else level
                why = (why + "; room light leaking in, cover the headband").strip("; ")
            out.append((ch, wl, net, raw, dark, level, why))
    return out


def worst(levels):
    return "FAIL" if "FAIL" in levels else "WARN" if "WARN" in levels else "PASS"


def print_status(rows, indent="   "):
    print(f"{indent}{'':14s}{'LED-on minus dark':>18s}{'raw max':>10s}{'dark':>8s}")
    for ch, wl, net, raw, dark, level, why in rows:
        print(f"{indent}{NAMES[ch]:>5s} {wl} nm {net:11.0f} mV {raw:8.0f} mV {dark:6.0f} mV   {COLOURS[level]} {why}")


def best_pulse(I, fs, sl):
    """Heart rate from whichever channel / wavelength shows the clearest pulse."""
    best = (float("nan"), 0.0, "")
    for (ch, wl), x in I.items():
        hr, snr = pulse(x[sl], fs)
        if snr > best[1]:
            best = (hr, snr, f"{ch}{wl}")
    if best[1] < MIN_PULSE_CLARITY:          # no real heartbeat: don't report noise as a rate
        best = (float("nan"), best[1], "")
    return best


def analyse(data, baseline_s=10.0, age=25.0, warmup_s=0.0):
    """Hemoglobin changes for a whole recording -> dict of arrays (uM).
    The first warmup_s seconds are ignored (NaN); the baseline is the baseline_s after them."""
    t = data["t"] - data["t"][0]
    used = t >= warmup_s
    base = used & (t < warmup_s + baseline_s)
    I = intensities(data)
    out = {}
    for ch, d in CHANNELS.items():
        b = {wl: float(np.median(I[(ch, wl)][base])) for wl in WAVELENGTHS}
        out[f"{ch}_hbo"], out[f"{ch}_hbr"] = hemoglobin({wl: I[(ch, wl)][used] for wl in WAVELENGTHS}, b, d, age)
    for k in ("hbo", "hbr"):
        out[f"brain_{k}"] = short_channel_regression(out[f"B_{k}"], out[f"A_{k}"])
    for p in ("A", "B", "brain"):
        out[f"{p}_hbt"] = out[f"{p}_hbo"] + out[f"{p}_hbr"]
    full = {}
    for k, v in out.items():              # pad warm-up back in as NaN so arrays line up with t
        full[k] = np.full(len(t), np.nan)
        full[k][used] = v
    return full


def smooth(x, n):
    """Centred moving average over n samples (removes the heartbeat from Hb traces)."""
    if n <= 1 or len(x) < n:
        return x
    return np.convolve(np.pad(x, (n // 2, n - 1 - n // 2), mode="edge"), np.ones(n) / n, mode="valid")


# --------------------------------------------------------------------------
# Input
# --------------------------------------------------------------------------
def to_arrays(header, rows):
    """CSV header + rows of floats -> {column: array}, with 't' in seconds from the board clock."""
    cols = {name: np.array([r[i] for r in rows], dtype=float) for i, name in enumerate(header)}
    cols["t"] = cols["t_ms"] / 1000.0
    return cols


def load_csv(path):
    import csv
    with open(path) as f:
        r = csv.reader(f)
        header = next(r)
        rows = [[float(v) for v in row] for row in r if row and row[0][0].isdigit()]
    return to_arrays(header, rows)


# --------------------------------------------------------------------------
# Live mode
# --------------------------------------------------------------------------
def fmt(v, spec="{:+6.2f}"):
    return spec.format(v) if np.isfinite(v) else "   -- "


def live(port, age, baseline_s, warmup_s, window_s=12.0):
    from .headband import DEFAULT_HEADER, serial_lines
    out_path = Path("results") / time.strftime("fnirs_%Y%m%d_%H%M%S.csv")
    out_path.parent.mkdir(exist_ok=True)
    header, rows = DEFAULT_HEADER.split(","), []
    print(f"saving raw data to {out_path}\n{warmup_s:.0f} s warm-up (adjust the fit until quality is ok), "
          f"then keep still for the {baseline_s:.0f} s baseline\n")
    print(f"{'time':>5}  {'HR':>4} {'(from, clarity)':<15}  {'brain dHbO':>10} {'dHbR':>6} {'dHbT':>6}"
          f"   {'scalp dHbO':>10} {'dHbR':>6}   quality (uM = micromolar)")
    t_print = 0.0
    with open(out_path, "w", buffering=1) as f:
        f.write(",".join(header) + "\n")
        for _, line in serial_lines(port):
            if not line[0].isdigit():
                if line.startswith("t_ms,"):
                    header = line.split(",")
                elif line.startswith("#"):
                    print(f"[headband] {line[1:].strip()}")
                continue
            try:
                rows.append([float(v) for v in line.split(",")])
            except ValueError:
                continue
            f.write(line + "\n")
            ti = header.index("t_ms")
            elapsed = (rows[-1][ti] - rows[0][ti]) / 1000.0
            if elapsed - t_print < 1.0 or len(rows) < 10:
                continue
            t_print = elapsed
            data = to_arrays(header, rows)
            t = data["t"]
            fs = (len(t) - 1) / elapsed
            I = intensities(data)
            sl = slice(max(0, len(t) - int(window_s * fs)), len(t))
            hr, snr, src = best_pulse(I, fs, sl)
            q = quality(data, I, fs, sl)
            qs = "  ".join(f"{ch}:{'/'.join(fl) or 'ok'} pulse {s:.1f}" for ch, (fl, s) in q.items())
            head = f"{elapsed:5.0f}  {fmt(hr, '{:4.0f}')} ({src or '-'}, {snr:4.1f})    "
            if elapsed < warmup_s + baseline_s:     # HR and quality only, so the fit can be adjusted
                phase = (f"warm-up, {warmup_s - elapsed:3.0f} s left" if elapsed < warmup_s
                         else f"baseline: keep still {warmup_s + baseline_s - elapsed:2.0f} s")
                print(f"{head}{phase:<44}{qs}")
                continue
            hb = analyse(data, baseline_s, age, warmup_s)
            last = slice(max(0, len(t) - int(2 * fs)), len(t))   # 2 s mean removes the heartbeat
            m = {k: float(np.mean(v[last])) for k, v in hb.items()}
            print(f"{head}{fmt(m['brain_hbo']):>10} {fmt(m['brain_hbr'])} {fmt(m['brain_hbt'])}   "
                  f"{fmt(m['A_hbo']):>10} {fmt(m['A_hbr'])}   {qs}")


# --------------------------------------------------------------------------
# File mode
# --------------------------------------------------------------------------
def report(path, age, baseline_s, warmup_s, window_s=12.0):
    data = load_csv(path)
    t = data["t"] - data["t"][0]
    fs = (len(t) - 1) / t[-1]
    I = intensities(data)
    print(f"{path}: {t[-1]:.0f} s at {fs:.1f} Hz")
    if t[-1] < warmup_s + baseline_s + 5:
        warmup_s = max(0.0, t[-1] - baseline_s - 5)
        print(f"  (recording is short: warm-up cut to {warmup_s:.0f} s)")
    hb = analyse(data, baseline_s, age, warmup_s)
    q = quality(data, I, fs, slice(None))
    for ch, (flags, snr) in q.items():
        print(f"  channel {ch} ({CHANNELS[ch]} cm): {'/'.join(flags) or 'ok'}, pulse clarity {snr:.1f}, "
              f"I740 {I[(ch, 740)].mean():.0f} mV, I850 {I[(ch, 850)].mean():.0f} mV, "
              f"dark {data[f'{ch}_dark'].mean():.0f} mV")

    step, win = int(2 * fs), int(window_s * fs)
    hr_t, hr = [], []
    for end in range(win, len(t) + 1, step):
        bpm, snr, _ = best_pulse(I, fs, slice(end - win, end))
        hr_t.append(t[end - 1])
        hr.append(bpm)
    print(f"  heart rate: median {np.nanmedian(hr):.0f} bpm" if np.isfinite(hr).any() else "  heart rate: no clear pulse")
    n = max(1, int(2 * fs))
    for p, name in (("brain", "brain (30 mm - scalp)"), ("A", "scalp (8 mm)")):
        end = {k: smooth(hb[f"{p}_{k}"], n)[-1] for k in ("hbo", "hbr", "hbt")}
        if not np.isfinite(end["hbo"]):
            print(f"  {name}: not available (no usable light)")
            continue
        print(f"  {name}: end of recording dHbO {end['hbo']:+.2f}, dHbR {end['hbr']:+.2f}, dHbT {end['hbt']:+.2f} uM")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(4, 1, figsize=(11, 10), sharex=True)
    for (ch, wl), x in I.items():
        ax[0].plot(t, x, lw=0.7, label=f"{ch} {wl} nm")
    ax[0].set_ylabel("intensity (mV)")
    ax[0].legend(ncol=4, fontsize=8)
    ax[1].plot(hr_t, hr, "o-", ms=3)
    ax[1].set_ylabel("heart rate (bpm)")
    for i, p in ((2, "brain"), (3, "A")):
        for k, c in (("hbo", "#c62828"), ("hbr", "#1565c0"), ("hbt", "#2e7d32")):
            ax[i].plot(t, smooth(hb[f"{p}_{k}"], n), color=c, lw=1, label=f"d{k[:2].upper()}{k[2:].upper()}")
        ax[i].axvspan(0, warmup_s, color="0.85", lw=0, label="warm-up")
        ax[i].axvspan(warmup_s, warmup_s + baseline_s, color="0.93", lw=0, label="baseline")
        ax[i].legend(fontsize=8)
    ax[2].set_ylabel("brain (uM)")
    ax[3].set_ylabel("scalp (uM)")
    ax[3].set_xlabel("time (s)")
    fig.tight_layout()
    png = Path(path).with_suffix(".png")
    fig.savefig(png, dpi=110)
    print(f"  plot: {png}")


def main():
    ap = argparse.ArgumentParser(prog="python3 -m sensors.fnirs", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--file", help="analyse a saved CSV instead of reading the headband live")
    ap.add_argument("--port", help="serial port, or 'ble' for Bluetooth (default: USB if plugged in, else Bluetooth)")
    ap.add_argument("--age", type=float, default=25.0, help="wearer's age (sets the pathlength factor)")
    ap.add_argument("--warmup", type=float, default=60.0,
                    help="seconds ignored at the start while the LEDs and headband settle (default 60)")
    ap.add_argument("--baseline", type=float, default=10.0, help="seconds after the warm-up used as the baseline")
    a = ap.parse_args()
    try:
        if a.file:
            report(a.file, a.age, a.baseline, a.warmup)
        else:
            live(a.port, a.age, a.baseline, a.warmup)
    except KeyboardInterrupt:
        print("\nstopped")
        sys.exit(0)


if __name__ == "__main__":
    main()
