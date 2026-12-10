"""
Noa app: live fatigue cues on your phone (brain, muscle, cardiac), session summaries and daily readiness.

    python3 -m app --session sessions/<id>                 # live: follow the session being recorded
    python3 -m app --session sessions/<id> --camera 0      # + live pose from a webcam (muscle cues)
    python3 -m app --replay sessions/<id> --speed 10       # replay a finished session as if live
    python3 -m app                                         # summaries and readiness only

Open the printed address on your phone (same Wi-Fi as the laptop). The app works alongside the
recorders: start them as usual (README, "Recording a session"); the app reads the files they write
(headband.csv, headband_events.json, polar_hr.csv), so it never competes for the USB port or the
Bluetooth link. Its own marks (KSS taps from the phone) go to app_events.json.

Cues need the task to have started (sensors.fnirs_check's "ride start" mark) and a
personal reference period after it (cycling 60-180 s, desk 60-240 s). Each cue is logged to
<session>/app_cues.json.
"""
import argparse
import json
import sys
import time
from pathlib import Path

from .detector import TYPES
from .monitor import Monitor
from .server import Hub, lan_address, serve
from .signals import Buffer, Camera, LiveSession, Recording

COLOUR = {"brain": "\033[31m", "muscle": "\033[33m", "cardiac": "\033[34m"}


class Live:
    """One live (or replayed) session: sources -> buffer -> monitor -> phones."""

    def __init__(self, source, buf, replay=None, speed=1.0, camera=None):
        self.src, self.buf, self.replay, self.speed, self.camera = source, buf, replay, speed, camera
        self.mon = Monitor(source, buf)
        self.wall0 = time.time()
        self.virt0 = (replay.task_start - 75) if replay else None    # replay: start just before the baseline ends
        self.ended = False
        self.log = Path(source.dir) / "app_cues.json" if not replay else None

    def now(self):
        if self.replay:
            return min(self.virt0 + (time.time() - self.wall0) * self.speed, self.replay.task_end)
        return time.time()

    def info(self):
        return {"id": self.src.dir.name, "mode": self.src.mode, "replay": bool(self.replay), "speed": self.speed,
                "subject": self.src.meta.get("subject")}

    def hello(self):
        now = getattr(self, "last_now", None) or self.now()     # the time the buffer was last filled to
        return {"type": "hello", "session": self.info(), "types": TYPES, "history": self.mon.history,
                **self.mon.snapshot(now)}

    def step(self):
        now = self.last_now = self.now()
        if self.replay:
            self.replay.replay(self.buf, now)
            self.ended = bool(now >= self.replay.task_end)
        else:
            self.src.poll()
        new = self.mon.tick(now)
        snap = self.mon.snapshot(now)
        snap.update(type="state", ended=self.ended,
                    history_tail=self.mon.history[-3:], camera_error=getattr(self.camera, "error", None))
        return new, snap

    def on_message(self, msg):
        if msg.get("type") == "mark" and not self.replay:
            label = str(msg["label"])[:60]
            self.src.add_event(label)
            print(f"   mark from phone: {label}")

    def save_cues(self):
        if self.log:
            self.log.write_text(json.dumps(self.mon.det.cues, indent=1))


def main():
    ap = argparse.ArgumentParser(prog="python3 -m app", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--session", help="session being recorded now (folder from python3 -m cloud new)")
    src.add_argument("--replay", help="finished session to replay as if live")
    ap.add_argument("--speed", type=float, default=10.0, help="replay speed (default 10x)")
    ap.add_argument("--camera", help="webcam index or video file for live pose (muscle cues)")
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()

    hub, live, buf = Hub(), None, Buffer()
    if a.session:
        d = Path(a.session)
        if not (d / "meta.json").exists():
            sys.exit(f"{d} is not a session folder (no meta.json)")
        source = LiveSession(d, buf)
        cam = Camera(a.camera, buf, "cycling") if a.camera else None
        live = Live(source, buf, camera=cam)
    elif a.replay:
        rec = Recording(a.replay)
        live = Live(rec, buf, replay=rec, speed=a.speed)
    hub.live = live
    serve(hub, a.port)
    url = f"http://{lan_address()}:{a.port}"
    print(f"Noa app: open {url} on your phone (same Wi-Fi), or http://localhost:{a.port} here")
    if live:
        what = f"replaying {live.src.dir.name} at {a.speed:g}x" if a.replay else f"following {live.src.dir.name}"
        print(f"{what} ({live.src.mode}); Ctrl-C to stop")
    try:
        while True:
            if live:
                new, snap = live.step()
                for c in new:
                    print(f"   {COLOUR[c['type']]}{TYPES[c['type']]['label'].upper()}\033[0m "
                          f"at {int(c['t'] // 60):02d}:{int(c['t'] % 60):02d}  {c['message']}")
                    hub.send_all({"type": "cue", **c})
                    live.save_cues()
                hub.send_all(snap)
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\nstopped")
        if live:
            live.save_cues()


if __name__ == "__main__":
    main()
