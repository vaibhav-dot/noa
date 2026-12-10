"""Results: annotated video overlay, timeline plot, CSV and JSON files."""
import csv
import json

import numpy as np

from .landmarks import SIDES, SKELETON

WHITE, GREY, ORANGE = (255, 255, 255), (150, 150, 150), (0, 140, 255)   # BGR


def score_color(v):
    """Green -> yellow -> red for 0..100 (BGR)."""
    v = float(np.clip(v, 0, 100)) / 100.0
    return (0, int(255 * min(1, 2 * (1 - v))), int(255 * min(1, 2 * v)))


def draw_overlay(cv2, frame, xy, vis, row, profile, history):
    """Skeleton (analysed side highlighted), live readings and a 60 s fatigue sparkline."""
    h, w = frame.shape[:2]
    side = row.get("side") or ""
    if xy is not None:
        pts = (xy * [w, h]).astype(int)
        near = set(SIDES.get(side, ()))
        for a, b in SKELETON:
            if vis[a] > 0.4 and vis[b] > 0.4:
                analysed = a in near and b in near
                cv2.line(frame, tuple(pts[a]), tuple(pts[b]), ORANGE if analysed else GREY,
                         3 if analysed else 1, cv2.LINE_AA)
        for i in range(11, 33):
            if vis[i] > 0.4:
                cv2.circle(frame, tuple(pts[i]), 3, WHITE, -1, cv2.LINE_AA)

    panel_w, panel_h = 300, 200
    shade = frame.copy()
    cv2.rectangle(shade, (10, 10), (10 + panel_w, 10 + panel_h), (20, 20, 20), -1)
    cv2.addWeighted(shade, 0.6, frame, 0.4, 0, frame)

    def fmt(v):
        return "--" if v in ("", None) else f"{v:.0f}"

    lines = [
        f"{profile.name.upper()}   cycles: {row.get('cycles', 0)}   side: {side or '--'}",
        f"Rate: {fmt(row.get('rate'))} {profile.rate_unit}",
        f"Slouch: {fmt(row.get('slouch'))}" + ("  (paused: turned)" if row.get("turned") == 1 else ""),
        f"Trunk {fmt(row.get('trunk_flex'))} deg  Neck {fmt(row.get('neck_flex'))} deg",
        f"Knee vel: {fmt(row.get('knee_vel'))} deg/s",
    ]
    if not row.get("calibrated"):
        lines.append("Calibrating baseline...")
    for i, s in enumerate(lines):
        cv2.putText(frame, s, (20, 35 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1, cv2.LINE_AA)

    y = 35 + 22 * len(lines) + 5
    v = float(row["fatigue"]) if row.get("fatigue") not in ("", None) else 0.0
    cv2.putText(frame, f"Fatigue {v:.0f}", (20, y + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1, cv2.LINE_AA)
    cv2.rectangle(frame, (130, y), (290, y + 14), (80, 80, 80), -1)
    cv2.rectangle(frame, (130, y), (130 + int(1.6 * v), y + 14), score_color(v), -1)

    if len(history) > 2:
        x0, y0, gw, gh = 20, 10 + panel_h - 8, panel_w - 20, 30
        t0, span = history[0][0], max(history[-1][0] - history[0][0], 1e-3)
        pts = [(x0 + int(gw * (t - t0) / span), y0 - int(gh * f / 100.0)) for t, f in history]
        cv2.polylines(frame, [np.array(pts, np.int32)], False, (60, 60, 255), 1, cv2.LINE_AA)
    return frame


def open_video_writer(cv2, path, fps, size):
    """H.264 where OpenCV supports it (small, plays everywhere), else MPEG-4."""
    for codec in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, size)
        if writer.isOpened():
            return writer
    return writer


def plot_timeline(rows, cycles, profile, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[plot] matplotlib not installed; skipping timeline.png")
        return

    def col(k):
        return np.array([float(r[k]) if r.get(k) not in ("", None) else np.nan for r in rows])

    t = col("t")
    fig, ax = plt.subplots(4, 1, figsize=(11, 10), sharex=True)
    ax[0].plot(t, col("rate"), color="#2a6fdb")
    ax[0].set_ylabel(f"Rate ({profile.rate_unit})")
    ax[1].plot(t, col("fatigue"), color="#c62828")
    ax[1].set_ylim(0, 100)
    ax[1].set_ylabel("Fatigue Index")
    ax[2].plot(t, col("slouch"), color="#6a1b9a")
    ax[2].set_ylabel("Slouch")
    ax[3].plot(t, col("knee_vel"), label="Knee", lw=0.8)
    ax[3].plot(t, col("hip_vel"), label="Hip", lw=0.8)
    ax[3].set_ylabel("Angular velocity (deg/s)")
    ax[3].set_xlabel("Time (s)")
    ax[3].legend(loc="upper left")
    for c in cycles:
        if c.get("phase") == "baseline":
            ax[1].axvspan(c["t_start"], c["t_end"], color="0.9", lw=0)
    fig.suptitle(f"{profile.name.capitalize()} kinematic timeline")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def write_csv(path, rows, fields=None):
    if not rows:
        return
    if fields is None:   # union of keys, in first-seen order
        fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=fields, restval="", extrasaction="ignore")
        wr.writeheader()
        wr.writerows({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in rows)


def json_safe(o):
    if isinstance(o, dict):
        return {k: json_safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [json_safe(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return round(float(o), 4) if np.isfinite(o) else None
    return o


def write_json(path, obj):
    with open(path, "w") as fh:
        json.dump(json_safe(obj), fh, indent=2)
