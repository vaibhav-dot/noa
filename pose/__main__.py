"""
Markerless fatigue monitoring of stationary cycling from a side-on video (or webcam) with MediaPipe Pose.

    python3 -m pose cycling --source bike.mp4
    python3 -m pose cycling --session sessions/<id>          # all clips in <id>/ (.mov/.mp4), writes <id>/pose/
    python3 -m pose cycling --source 0                       # webcam
    python3 -m pose cycling --source bike.mp4 --save-video --no-display

Outputs (in --out; default results/<video>_<activity>/, or <session>/pose/):
  frames.csv    one row per frame: rate, fatigue, slouch, angles, velocities; with a session,
                also host_time (laptop clock, from the clip's recorded start time) and clip
  cycles.csv    one row per crank revolution, with fatigue components
  summary.json  session summary and baseline values
  timeline.png  scores over time
  overlay.mp4   annotated video (with --save-video)

Camera: side-on, whole body in frame, camera at hip height 3-4 m away.
Only the body side facing the camera is analysed.
Keys while displaying: q = quit, b = reset baseline.

Several clips in one session (e.g. the recording was stopped for a break) are analysed as
one timeline: each clip is placed at its real start time, so breaks appear as gaps and the
baseline from the first clip carries on.
"""
import argparse
import json
import sys
import time
from collections import deque
from pathlib import Path


from .analyzer import FRAME_FIELDS, KinematicAnalyzer
from .output import draw_overlay, json_safe, open_video_writer, plot_timeline, write_csv, write_json
from .profiles import PROFILES
from .video import find_videos, start_time


def parse_args(argv=None):
    ap = argparse.ArgumentParser(prog="python3 -m pose", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("activity", choices=sorted(PROFILES))
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--source", help="video file or webcam index (e.g. 0)")
    src.add_argument("--session", help="session folder containing one or more video clips")
    ap.add_argument("--out", help="output folder")
    ap.add_argument("--model", default="full", choices=["lite", "full", "heavy"])
    ap.add_argument("--side", default="auto", choices=["auto", "L", "R"],
                    help="athlete's body side facing the camera (default: auto-detect)")
    ap.add_argument("--warmup", type=float, default=20.0,
                    help="seconds after steady movement starts that are ignored before the baseline")
    ap.add_argument("--baseline-cycles", type=int, help="cycles averaged for the fresh baseline (default 40)")
    ap.add_argument("--save-video", action="store_true")
    ap.add_argument("--no-display", action="store_true")
    ap.add_argument("--max-seconds", type=float)
    a = ap.parse_args(argv)
    a.clips = None
    if a.session:
        a.clips = find_videos(a.session)
        if not a.clips:
            ap.error(f"no .mov / .mp4 video in {a.session}")
        a.source = str(a.clips[0])
        a.out = a.out or str(Path(a.session) / "pose")
    return a


def clip_offsets(clips, fps_of):
    """Seconds from the first clip's start to each clip's start (real start times when known,
    otherwise back to back with a 1 s gap). Returns (offsets, first start as Unix time or None)."""
    starts = [start_time(c) for c in clips]
    if all(starts):
        return [s - starts[0] for s in starts], starts[0]
    offsets, t = [], 0.0
    for c in clips:
        offsets.append(t)
        t += fps_of(c)[1] + 1.0
    return offsets, None


def open_capture(cv2, source):
    cap = cv2.VideoCapture(int(source) if str(source).isdigit() else str(source))
    if not cap.isOpened():
        sys.exit(f"Cannot open source {source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    return cap, fps if 1 < fps <= 240 else 30.0


def main(argv=None):
    import cv2
    from .estimator import PoseEstimator

    a = parse_args(argv)
    profile = PROFILES[a.activity]
    is_cam = a.source.isdigit()
    clips = a.clips or [a.source]
    first_cap, fps = open_capture(cv2, clips[0])
    first_cap.release()

    def info(c):
        cap, f = open_capture(cv2, c)
        n = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        cap.release()
        return f, n / f
    offsets, t_start = clip_offsets(clips, info) if a.clips else ([0.0], None)
    name = "webcam" if is_cam else Path(a.source).stem
    out = Path(a.out or Path("results") / f"{name}_{a.activity}")
    out.mkdir(parents=True, exist_ok=True)

    pose = PoseEstimator(a.model)
    analyzer = KinematicAnalyzer(profile, a.warmup, a.baseline_cycles, fps, a.side)
    show, writer, rows, history = not a.no_display, None, [], deque()
    for c, off in zip(clips, offsets):
        print(f"[run] {a.activity} from {c} @ {fps:.1f} fps, starts at +{off:.0f} s -> {out}")

    try:
        for clip_no, (clip, offset) in enumerate(zip(clips, offsets), 1):
            cap, clip_fps = open_capture(cv2, clip)
            t_wall0, idx = time.monotonic(), 0
            stop = False
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                t = (time.monotonic() - t_wall0) if is_cam else offset + idx / clip_fps
                idx += 1
                if a.max_seconds and t > a.max_seconds:
                    stop = True
                    break

                res = pose.process(frame, t)
                xy = vis = None
                if res is None:
                    row = analyzer.missing(t)
                else:
                    W, vis, xy = res
                    row = analyzer.update(t, W, vis, xy)
                if a.clips:
                    row["clip"] = clip_no
                    row["host_time"] = round(t_start + t, 3) if t_start else ""
                rows.append(row)

                if row["calibrated"]:
                    history.append((t, float(row["fatigue"])))
                while history and t - history[0][0] > 60:
                    history.popleft()

                if a.save_video or show:
                    img = draw_overlay(cv2, frame, xy, vis, row, profile, history)
                    if a.save_video:
                        if writer is None:
                            size = img.shape[1::-1]
                            writer = open_video_writer(cv2, out / "overlay.mp4", fps, size)
                        writer.write(img if img.shape[1::-1] == size else cv2.resize(img, size))
                    if show:
                        cv2.imshow("Kinematic monitor", img)
                        key = cv2.waitKey(1) & 0xFF
                        if key == ord("q"):
                            stop = True
                            break
                        if key == ord("b"):
                            analyzer.reset_baseline()
                            print(f"[run] baseline reset at t={t:.1f}s")

                if idx % int(clip_fps * 5) == 0:
                    print(f"  t={t:6.1f}s rate={row['rate']} {profile.rate_unit} "
                          f"fatigue={row['fatigue']} cycles={row['cycles']}")
            cap.release()
            if stop:
                break
    finally:
        if writer is not None:
            writer.release()
        pose.close()
        if show:
            cv2.destroyAllWindows()

    summary = analyzer.summary()
    if a.clips:
        summary["clips"] = [{"file": c.name, "starts_at_s": round(o, 1),
                             "start_unix": None if t_start is None else round(t_start + o, 1)}
                            for c, o in zip(clips, offsets)]
        summary["timing"] = ("clip start times from the video files' recorded creation time (1 s resolution); "
                             "refine with the sync stomps" if t_start else "start times unknown: clips placed back to back")
    fields = FRAME_FIELDS + (["clip", "host_time"] if a.clips else [])
    write_csv(out / "frames.csv", rows, fields)
    write_csv(out / "cycles.csv", analyzer.cycles)
    write_json(out / "summary.json", summary)
    plot_timeline(rows, analyzer.cycles, profile, out / "timeline.png")
    print(json.dumps(json_safe(summary), indent=2))
    print(f"[done] results in {out}")


if __name__ == "__main__":
    main()
