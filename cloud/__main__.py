"""
Manage recording sessions in S3.

    python3 -m cloud new --subject S01 --activity cycling
    python3 -m cloud upload sessions/<id> [--delete-local]
    python3 -m cloud list
    python3 -m cloud pull <id> [--no-video]
    python3 -m cloud share [<id> ...] [--days 7] [--video] [--out links.txt]
"""
import argparse
from pathlib import Path

from . import sessions


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python3 -m cloud", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    n = sub.add_parser("new", help="create a local session folder")
    n.add_argument("--subject", required=True, help="pseudonymous code, e.g. S01")
    n.add_argument("--activity", required=True, choices=sessions.ACTIVITIES)
    n.add_argument("--equipment", default="")
    n.add_argument("--protocol", default="", help="e.g. '15 min steady 80 rpm'")
    n.add_argument("--notes", default="")
    u = sub.add_parser("upload", help="upload a session folder to S3")
    u.add_argument("dir")
    u.add_argument("--delete-local", action="store_true",
                   help="then delete local raw files whose S3 copy is verified identical")
    sub.add_parser("list", help="list sessions in S3")
    p = sub.add_parser("pull", help="download a session from S3")
    p.add_argument("session_id")
    p.add_argument("--dest")
    p.add_argument("--no-video", action="store_true")
    sh = sub.add_parser("share", help="time-limited download links for someone without AWS access")
    sh.add_argument("session_ids", nargs="*", help="default: every session")
    sh.add_argument("--days", type=float, default=7, help="link lifetime, at most 7")
    sh.add_argument("--video", action="store_true", help="include the raw videos (large, identifiable)")
    sh.add_argument("--out", help="write the links to this file instead of printing them")
    a = ap.parse_args(argv)

    if a.cmd == "new":
        print(sessions.new_session(a.subject, a.activity, a.equipment, a.protocol, a.notes))
    elif a.cmd == "upload":
        sessions.upload(a.dir, delete_local=a.delete_local)
    elif a.cmd == "list":
        print("\n".join(sessions.list_sessions()))
    elif a.cmd == "share":
        lines = sessions.share(a.session_ids, a.days, a.video)
        if a.out:
            Path(a.out).write_text("\n".join(lines) + "\n")
            print(f"{len(lines)} links -> {a.out}")
        else:
            print("\n".join(lines))
    else:
        print(sessions.pull(a.session_id, a.dest, video=not a.no_video))


if __name__ == "__main__":
    main()
