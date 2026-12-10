"""
Clean a session's headband recording and line it up with the Polar strap.

    python3 -m sensors.fnirs_clean sessions/<id> [--age 25]

The raw headband.csv is never changed. Everything goes to sessions/<id>/processed/:

  headband_clean.csv   one row per headband reading: laptop time, phase, validity flags,
                       dHbO / dHbR / dHbT (uM) for the 8 mm, 30 mm and brain (30 mm minus
                       scalp) signals, and the Polar heart rate at that moment
  heart_rate_check.csv every 15 s: Polar heart rate, the headband's own pulse-rate estimate,
                       and how strongly the headband shows a pulse AT the Polar rate
  report.json          what was done (with parameters), ride window, baseline used, how much
                       data was flagged, headband-vs-Polar heart-rate agreement, phase averages
  report.png           overview plot

Processing (standard fNIRS steps, all documented in report.json):
  1. clock      headband and Polar rows already share the laptop clock (host_time)
  2. phases     baseline = the last baseline in headband_events.json; ride = the longest
                stretch of pedalling-level chest movement in the Polar accelerometer
                (the typed ride marks are used only if they bracket real movement)
  3. validity   a reading is flagged invalid if its photodiode saturated, got no LED light,
                saw room light, or dropped below 40 % of baseline (headband lifted / off)
  4. motion     temporal derivative distribution repair (TDDR; Fishburn et al. 2019) on
                optical density: removes the sudden jumps from the band shifting
  5. haemo      modified Beer-Lambert law, 0.5 Hz low-pass (removes heartbeat), short-channel
                regression for the brain signal
  6. heart rate validation only, nothing is adjusted to make them agree: (a) the headband's
                own pulse-rate estimate vs Polar, (b) whether the headband spectrum has a peak at
                the Polar heart rate (ratio to the median 0.7-3.5 Hz power; >= 3 = pulse visible)
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from .fnirs import (ADC_MAX_MV, CHANNELS, LIGHT_LEAK_MV, NAMES, NO_LIGHT_MV, WAVELENGTHS, best_pulse,
                    intensities, od_to_hb, short_channel_regression)

OFF_HEAD_FRAC = 0.40          # intensity below this fraction of baseline = headband lifted
ACTIVE_SD_MG = 25.0           # chest accelerometer movement that counts as pedalling
MIN_RIDE_S = 60.0
MERGE_GAP_S = 45.0            # pedalling stretches closer than this are one ride
HR_CHECK_WINDOW_S = 15.0
PULSE_VISIBLE_RATIO = 3.0
PLAUSIBLE_UM = 15.0           # forehead changes beyond this are band movement / sweat, not blood
HEMO_LOWPASS_HZ = 0.5


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def load_columns(path):
    with open(path) as f:
        r = csv.reader(f)
        header = next(r)
        rows = [[float(v) if v else np.nan for v in row] for row in r if row and row[0][:1].isdigit()]
    a = np.array(rows, dtype=float)
    return {k: a[:, i] for i, k in enumerate(header)}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --------------------------------------------------------------------------
# Signal processing
# --------------------------------------------------------------------------
def lowpass(x, fs, cutoff, order=3):
    from scipy.signal import butter, filtfilt
    if cutoff >= 0.5 * fs:
        return x
    b, a = butter(order, cutoff / (0.5 * fs))
    return filtfilt(b, a, x)


def tddr(x, fs):
    """Temporal Derivative Distribution Repair (Fishburn et al. 2019, NeuroImage 184:171).
    Down-weights derivative outliers (motion jumps) with robust Tukey weights."""
    mean = x.mean()
    low = lowpass(x - mean, fs, 0.5)
    high = (x - mean) - low
    deriv = np.diff(low)
    w = np.ones_like(deriv)
    mu = np.inf
    for _ in range(50):
        mu0 = mu
        mu = np.sum(w * deriv) / np.sum(w)
        dev = np.abs(deriv - mu)
        sigma = 1.4826 * np.median(dev)
        if sigma == 0:
            break
        r = dev / (sigma * 4.685)
        w = ((1 - r ** 2) * (r < 1)) ** 2
        if abs(mu - mu0) < np.sqrt(np.finfo(float).eps) * max(abs(mu), abs(mu0)):
            break
    corrected = np.concatenate([[0.0], np.cumsum(w * (deriv - mu))])
    return corrected - corrected.mean() + high + mean


def fill_gaps(x, valid):
    """Linear interpolation across invalid samples (so filters can run); NaN-free copy."""
    idx = np.arange(len(x))
    if valid.sum() < 2:
        return np.zeros_like(x)
    return np.interp(idx, idx[valid], x[valid])


def active_stretches(t, x, y, z, threshold, min_s):
    """[(start, end)] laptop times where 5 s rolling SD of acceleration magnitude > threshold."""
    mag = np.sqrt(x ** 2 + y ** 2 + z ** 2)
    edges = np.arange(t[0], t[-1], 1.0)
    sd = np.array([np.std(mag[(t >= e - 2.5) & (t < e + 2.5)]) if np.any((t >= e - 2.5) & (t < e + 2.5))
                   else 0.0 for e in edges])
    on = sd > threshold
    out, start = [], None
    for e, a in zip(edges, on):
        if a and start is None:
            start = e
        if not a and start is not None:
            if e - start >= min_s / 4:                 # keep pieces; merged and length-checked below
                out.append((start, e))
            start = None
    if start is not None and edges[-1] - start >= min_s:
        out.append((start, edges[-1]))
    merged = []
    for s0, s1 in out:                                 # short pauses don't split the ride
        if merged and s0 - merged[-1][1] <= MERGE_GAP_S:
            merged[-1] = (merged[-1][0], s1)
        else:
            merged.append((s0, s1))
    return [m for m in merged if m[1] - m[0] >= min_s], edges, sd


def pulse_at(x, fs, bpm):
    """Spectral power at `bpm` (+-5 bpm) divided by the median power in 0.7-3.5 Hz."""
    if not np.isfinite(bpm) or len(x) < 4 * fs:
        return np.nan
    x = x - np.polyval(np.polyfit(np.arange(len(x)), x, 1), np.arange(len(x)))
    n = 1 << 14
    sp = np.abs(np.fft.rfft(x * np.hanning(len(x)), n)) ** 2
    f = np.fft.rfftfreq(n, 1 / fs)
    band = (f > 0.7) & (f < 3.5)
    return float(sp[np.abs(f - bpm / 60) < 5 / 60].max() / np.median(sp[band]))


def polar_rate(hr, t):
    """Beat-to-beat heart rate (from RR intervals, artefacts removed) interpolated onto times t."""
    rr = hr["rr_ms"]
    ok = np.isfinite(rr) & (rr > 300) & (rr < 2000)
    th, rr = hr["host_time"][ok], rr[ok]
    med = np.array([np.median(rr[max(0, i - 5):i + 6]) for i in range(len(rr))])
    keep = np.abs(rr - med) < 0.25 * med             # drop ectopic / missed-beat intervals
    if keep.sum() < 2:
        return np.full(len(t), np.nan)
    bpm = np.interp(t, th[keep], 60000.0 / rr[keep], left=np.nan, right=np.nan)
    return bpm


# --------------------------------------------------------------------------
# Pipeline
# --------------------------------------------------------------------------
def clean(session, age=25.0):
    session = Path(session)
    raw = session / "headband.csv"
    d = load_columns(raw)
    host = d["host_time"]
    d["t"] = d["t_ms"] / 1000.0
    fs = (len(host) - 1) / (host[-1] - host[0])
    events = json.loads((session / "headband_events.json").read_text()) if (session / "headband_events.json").exists() else []
    hr = load_columns(session / "polar_hr.csv") if (session / "polar_hr.csv").exists() else None
    acc = load_columns(session / "polar_acc.csv") if (session / "polar_acc.csv").exists() else None
    notes = []

    # 2. phases -----------------------------------------------------------------
    starts = [e["host_time"] for e in events if e["event"] == "baseline start"]
    ends = [e["host_time"] for e in events if e["event"] == "baseline end"]
    if starts and ends:
        base = (starts[-1], ends[-1])
    else:
        base = (host[0], host[0] + 60)
        notes.append("no baseline event: first 60 s used as baseline")
    ride, stretches = None, []
    if acc is not None:
        stretches, _, _ = active_stretches(acc["host_time"], acc["x_mg"], acc["y_mg"], acc["z_mg"],
                                           ACTIVE_SD_MG, MIN_RIDE_S)
        stretches = [s for s in stretches if s[0] >= base[1] - 5]       # after the baseline
        if stretches:
            ride = max(stretches, key=lambda s: s[1] - s[0])
    typed = [e["host_time"] for e in events if e["event"] in ("ride start", "ride stop")]
    if ride is None and len(typed) == 2 and typed[1] - typed[0] >= MIN_RIDE_S:
        ride = tuple(typed)
        notes.append("ride window from typed marks (no Polar accelerometer)")
    elif ride is not None:
        notes.append("ride window estimated from Polar chest accelerometer (typed marks ignored)")

    # 3. validity ---------------------------------------------------------------
    I = intensities(d)
    in_base = (host >= base[0]) & (host < base[1])
    valid = {}
    for ch in CHANNELS:
        v = np.ones(len(host), bool)
        for wl in WAVELENGTHS:
            ref = np.median(I[(ch, wl)][in_base])
            v &= d[f"{ch}_{wl}"] < ADC_MAX_MV
            v &= I[(ch, wl)] > NO_LIGHT_MV
            v &= I[(ch, wl)] > OFF_HEAD_FRAC * ref
        v &= d[f"{ch}_dark"] < LIGHT_LEAK_MV
        valid[ch] = v

    # 4-5. optical density -> TDDR -> haemoglobin -> low-pass -> brain ----------------
    out = {}
    for ch, dist in CHANNELS.items():
        dod = {}
        for wl in WAVELENGTHS:
            od = -np.log10(np.clip(I[(ch, wl)], 1e-3, None) / np.median(I[(ch, wl)][in_base]))
            od = tddr(fill_gaps(od, valid[ch]), fs)
            dod[wl] = od - np.median(od[in_base])
        hbo, hbr = od_to_hb(dod, dist, age)
        out[f"{ch}_hbo"] = lowpass(hbo, fs, HEMO_LOWPASS_HZ)
        out[f"{ch}_hbr"] = lowpass(hbr, fs, HEMO_LOWPASS_HZ)
    both = valid["A"] & valid["B"]
    for k in ("hbo", "hbr"):
        brain = np.full(len(host), np.nan)
        if both.sum() > 10:
            brain[both] = short_channel_regression(out[f"B_{k}"][both], out[f"A_{k}"][both])
        out[f"brain_{k}"] = brain
    for p in ("A", "B", "brain"):
        out[f"{p}_hbt"] = out[f"{p}_hbo"] + out[f"{p}_hbr"]
    for ch in CHANNELS:                                # invalid readings are reported as blank
        for k in ("hbo", "hbr", "hbt"):
            out[f"{ch}_{k}"][~valid[ch]] = np.nan

    # 6. heart rate (validation only) ---------------------------------------------------
    polar = polar_rate(hr, host) if hr is not None else np.full(len(host), np.nan)
    checks = []
    win = int(HR_CHECK_WINDOW_S * fs)
    for i0 in range(0, len(host) - win + 1, win):
        sl = slice(i0, i0 + win)
        ref = float(np.nanmean(polar[sl])) if np.isfinite(polar[sl]).any() else np.nan
        bpm, c, _ = best_pulse({k: v[sl] for k, v in I.items()}, fs, slice(None))
        ratio = max(pulse_at(I[k][sl], fs, ref) for k in I) if np.isfinite(ref) else np.nan
        checks.append({"host_time": float(host[i0 + win // 2]), "polar_hr": ref, "headband_estimate": bpm,
                       "estimate_clarity": c, "pulse_ratio_at_polar_hr": ratio,
                       "valid": bool(valid["A"][sl].all() or valid["B"][sl].all())})

    phase = np.full(len(host), "rest", dtype=object)
    phase[host < base[0]] = "setup"
    phase[in_base] = "baseline"
    if ride:
        phase[(host >= ride[0]) & (host < ride[1])] = "ride"
        phase[host >= ride[1]] = "after"

    return dict(session=session, raw=raw, host=host, fs=fs, base=base, ride=ride, stretches=stretches,
                link=link_stats(d),
                valid=valid, out=out, polar=polar, checks=checks,
                phase=phase, notes=notes, age=age, acc=acc)


def link_stats(d):
    """Frames lost between board and laptop, from the firmware's `seq` counter (absent in older recordings).
    A drop in seq means the board restarted; each run is counted separately."""
    if "seq" not in d:
        return None
    seq = d["seq"][np.isfinite(d["seq"])].astype(np.int64)
    if len(seq) < 2:
        return None
    steps = np.diff(seq)
    restarts = int((steps <= 0).sum())
    gaps = steps[steps > 0] - 1
    lost = int(gaps.sum())
    received = len(seq)
    lat = None
    if "host_time" in d and "t_ms" in d:     # laptop arrival minus board clock, minus its minimum = transport jitter
        off = d["host_time"] - d["t_ms"] / 1000.0
        off = off - np.nanmin(off)
        lat = {"median_ms": round(1000 * float(np.nanmedian(off)), 1),
               "p95_ms": round(1000 * float(np.nanpercentile(off, 95)), 1)}
    return {"frames_received": received, "frames_lost": lost,
            "loss_pct": round(100 * lost / (received + lost), 3), "longest_gap_frames": int(gaps.max()) if len(gaps) else 0,
            "board_restarts": restarts, "arrival_jitter": lat}


def hr_agreement(r, phase_names):
    """Headband vs Polar over 15 s windows whose middle falls in the given phases."""
    rows = []
    for c in r["checks"]:
        i = np.searchsorted(r["host"], c["host_time"])
        if c["valid"] and np.isfinite(c["polar_hr"]) and r["phase"][min(i, len(r["host"]) - 1)] in phase_names:
            rows.append(c)
    if not rows:
        return {"windows": 0}
    est = np.array([c["headband_estimate"] for c in rows], float)
    pol = np.array([c["polar_hr"] for c in rows])
    ratio = np.array([c["pulse_ratio_at_polar_hr"] for c in rows])
    err = np.abs(est - pol)
    return {"windows": len(rows),
            "pulse_visible_at_polar_hr_pct": round(100 * float(np.mean(ratio >= PULSE_VISIBLE_RATIO)), 1),
            "median_pulse_ratio": round(float(np.nanmedian(ratio)), 1),
            "headband_estimate_within_5_bpm_pct": round(100 * float(np.nanmean(err <= 5)), 1),
            "headband_estimate_mean_abs_error_bpm": round(float(np.nanmean(err)), 1)}


def write(r):
    proc = r["session"] / "processed"
    proc.mkdir(exist_ok=True)
    host, out, t0 = r["host"], r["out"], r["host"][0]
    cols = ["A_hbo", "A_hbr", "A_hbt", "B_hbo", "B_hbr", "B_hbt", "brain_hbo", "brain_hbr", "brain_hbt"]
    with open(proc / "headband_clean.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["host_time", "t_s", "phase", "valid_8mm", "valid_30mm", *cols, "polar_hr_bpm"])
        for i in range(len(host)):
            vals = [out[c][i] for c in cols] + [r["polar"][i]]
            w.writerow([f"{host[i]:.4f}", f"{host[i] - t0:.3f}", r["phase"][i], int(r["valid"]["A"][i]),
                        int(r["valid"]["B"][i])] + ["" if not np.isfinite(v) else f"{v:.4f}" for v in vals])

    with open(proc / "heart_rate_check.csv", "w", newline="") as f:
        w = csv.writer(f)
        keys = ["host_time", "polar_hr", "headband_estimate", "estimate_clarity", "pulse_ratio_at_polar_hr", "valid"]
        w.writerow(["t_s"] + keys)
        for c in r["checks"]:
            w.writerow([f"{c['host_time'] - t0:.1f}"] + [f"{c[k]:.4f}" if isinstance(c[k], float) and np.isfinite(c[k])
                                                        else ("" if isinstance(c[k], float) else int(c[k])) for k in keys])

    def mean_in(mask, key):
        v = out[key][mask]
        return round(float(np.nanmean(v)), 3) if np.isfinite(v).any() else None

    phases = {}
    for name in ("baseline", "ride", "after"):
        m = r["phase"] == name
        if m.any():
            phases[name] = {"seconds": round(float(m.sum() / r["fs"]), 1),
                            "polar_hr_mean": round(float(np.nanmean(r["polar"][m])), 1) if np.isfinite(r["polar"][m]).any() else None,
                            **{k: mean_in(m, k) for k in cols}}
    if r["ride"]:
        last2 = (host >= r["ride"][1] - 120) & (host < r["ride"][1])
        phases["ride_last_2_min"] = {k: mean_in(last2, k) for k in cols}
    # plausibility: haemoglobin swings far beyond what exercise produces mean the band moved or sweat built up
    plaus = {}
    for p, name in (("A", "8 mm"), ("B", "30 mm"), ("brain", "brain")):
        peak = max(float(np.nanmax(np.abs(out[f"{p}_{k}"]))) if np.isfinite(out[f"{p}_{k}"]).any() else 0.0
                   for k in ("hbo", "hbr"))
        plaus[name] = {"max_abs_change_uM": round(peak, 1),
                       "plausible": peak <= PLAUSIBLE_UM}
    report = {
        "raw_file": r["raw"].name, "raw_sha256": sha256(r["raw"]),
        "duration_s": round(float(host[-1] - t0), 1), "sample_rate_hz": round(r["fs"], 2),
        "baseline_s_from_start": [round(r["base"][0] - t0, 1), round(r["base"][1] - t0, 1)],
        "ride_s_from_start": [round(r["ride"][0] - t0, 1), round(r["ride"][1] - t0, 1)] if r["ride"] else None,
        "link": r["link"],
        "valid_pct": {NAMES[ch]: round(100 * float(v.mean()), 1) for ch, v in r["valid"].items()},
        "plausibility": plaus,
        "heart_rate_vs_polar": {"rest": hr_agreement(r, ("setup", "baseline", "rest")),
                                "ride": hr_agreement(r, ("ride",)), "after": hr_agreement(r, ("after",))},
        "phase_means_uM": phases,
        "processing": {"motion_correction": "TDDR (Fishburn et al. 2019) on optical density",
                       "hemodynamics": f"modified Beer-Lambert, DPF Scholkmann & Wolf 2013 (age {r['age']}), "
                                       f"{HEMO_LOWPASS_HZ} Hz low-pass, short-channel regression for brain",
                       "invalid_if": f"saturated (>{ADC_MAX_MV} mV), no LED light (<{NO_LIGHT_MV} mV), "
                                     f"room light (dark >{LIGHT_LEAK_MV} mV), or <{OFF_HEAD_FRAC:.0%} of baseline",
                       "ride_detection": f"Polar accelerometer 5 s SD > {ACTIVE_SD_MG} mg for >= {MIN_RIDE_S} s",
                       "notes": r["notes"]},
    }
    (proc / "report.json").write_text(json.dumps(report, indent=2))
    plot(r, proc / "report.png")
    return proc, report


def plot(r, png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    host, out, t0 = r["host"], r["out"], r["host"][0]
    t = (host - t0) / 60
    fig, ax = plt.subplots(4, 1, figsize=(11, 11), sharex=True)
    for a in ax:
        a.axvspan((r["base"][0] - t0) / 60, (r["base"][1] - t0) / 60, color="0.9", lw=0)
        if r["ride"]:
            a.axvspan((r["ride"][0] - t0) / 60, (r["ride"][1] - t0) / 60, color="#fff3e0", lw=0)
    ax[0].plot(t, r["polar"], color="k", lw=1, label="Polar (ECG)")
    ct = np.array([(c["host_time"] - t0) / 60 for c in r["checks"]])
    est = np.array([c["headband_estimate"] for c in r["checks"]], float)
    vis = np.array([c["pulse_ratio_at_polar_hr"] >= PULSE_VISIBLE_RATIO for c in r["checks"]])
    ax[0].plot(ct, est, "o", ms=3, color="#c62828", mfc="none", label="headband estimate")
    pol_c = np.array([c["polar_hr"] for c in r["checks"]])
    ax[0].plot(ct[vis], pol_c[vis], "s", ms=5, color="#2e7d32", label="headband shows pulse at Polar rate")
    ax[0].set_ylabel("heart rate (bpm)")
    ax[0].legend(fontsize=8)
    for i, p, name in ((1, "A", "8 mm (scalp)"), (2, "B", "30 mm"), (3, "brain", "brain (30 mm - scalp)")):
        for k, c in (("hbo", "#c62828"), ("hbr", "#1565c0"), ("hbt", "#2e7d32")):
            ax[i].plot(t, out[f"{p}_{k}"], color=c, lw=1, label=f"d{k.upper()}")
        ax[i].axhline(0, color="0.6", lw=0.5)
        ax[i].set_ylabel(f"{name} (uM)")
        ax[i].legend(fontsize=8, loc="upper left")
    ax[0].set_title("grey = baseline, orange = ride (from Polar accelerometer)")
    ax[3].set_xlabel("minutes from start of headband recording")
    fig.tight_layout()
    fig.savefig(png, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(prog="python3 -m sensors.fnirs_clean", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", help="session folder containing headband.csv (and polar_*.csv)")
    ap.add_argument("--age", type=float, default=25.0, help="participant age (pathlength factor)")
    a = ap.parse_args()
    proc, rep = write(clean(a.session, a.age))
    print(json.dumps({k: rep[k] for k in ("duration_s", "baseline_s_from_start", "ride_s_from_start",
                                          "valid_pct", "plausibility", "heart_rate_vs_polar")}, indent=2))
    print(f"\nwritten: {proc}/headband_clean.csv, report.json, report.png  (raw headband.csv unchanged)")


if __name__ == "__main__":
    main()
