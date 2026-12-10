"""
Shared plumbing for sensor recorders: session folder, timestamped CSV logs,
timed stop, and upload to S3 when recording stops.

A recorder only implements `record(session, stop_at)`, which reads its device
until Ctrl-C or until time.time() >= stop_at, and lists the files it writes.
`run()` does the rest: after stopping it uploads those files (plus meta.json)
and deletes each local copy once S3 holds an identical one. If the upload
fails (no internet, expired `aws login`), the files stay on disk and the retry
command is printed.
"""
import argparse
import sys
import time
from pathlib import Path

from cloud import sessions


class CsvLog:
    """Append-only CSV with a header, line-buffered so a crash loses at most one row."""

    def __init__(self, path, header):
        path = Path(path)
        new = not path.exists() or path.stat().st_size == 0
        self.f = open(path, "a", buffering=1)
        if new:
            self.f.write(header + "\n")

    def write(self, line):
        self.f.write(line + "\n")

    def close(self):
        self.f.close()


def log(msg):
    print(msg, file=sys.stderr, flush=True)


def parser(description, prog):
    """Argument parser with the options every recorder shares."""
    ap = argparse.ArgumentParser(prog=prog, description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    where = ap.add_mutually_exclusive_group(required=True)
    where.add_argument("--session", help="existing session folder (e.g. to record several sensors together)")
    where.add_argument("--subject", help="start a new session for this subject code, e.g. S01")
    ap.add_argument("--activity", choices=sessions.ACTIVITIES, help="needed with --subject")
    ap.add_argument("--notes", default="")
    ap.add_argument("--minutes", type=float, help="stop automatically after this long (default: until Ctrl-C)")
    ap.add_argument("--no-upload", action="store_true", help="keep the recording local only")
    ap.add_argument("--keep-local", action="store_true", help="upload, but keep the local copy")
    return ap


def run(args, record, files):
    """Resolve the session, record until Ctrl-C / --minutes, then upload `files`."""
    if args.session:
        session = Path(args.session)
        if not (session / "meta.json").exists():
            sys.exit(f"{session} is not a session folder (no meta.json)")
    else:
        if not args.activity:
            sys.exit("--activity is required with --subject")
        session = sessions.new_session(args.subject, args.activity, notes=args.notes)
    log(f"session {session}")

    stop_at = time.time() + 60 * args.minutes if args.minutes else None
    try:
        record(session, stop_at)
        log("time limit reached")
    except KeyboardInterrupt:
        log("stopped")

    written = [f for f in files if (session / f).exists()]
    if args.no_upload or not written:
        log(f"saved locally in {session}")
        return
    log("uploading to S3...")
    try:
        sessions.upload(session, files=written + ["meta.json"], delete_local=not args.keep_local)
    except Exception as e:  # network / credentials: never lose the recording
        log(f"upload failed ({e.__class__.__name__}: {e}); data kept in {session}\n"
            f"retry with:  python3 -m cloud upload {session} --delete-local")
