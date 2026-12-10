"""
Recording sessions: create them locally, upload them to S3, pull them back.

One session = one person doing one activity once. Everything recorded lives in
one folder, and every sensor file carries a `host_time` column (Unix seconds,
this laptop's clock) so the streams can be lined up later.

    sessions/20261202-101500_S01_cycling/
        meta.json        who / what / when / equipment / notes / effort ratings
        video.mp4        camera recording
        headband.csv     fNIRS (python3 -m sensors.headband)
        polar_*.csv      Polar H10 (python3 -m sensors.polar)
        pose/            python3 -m pose <activity> --session ...
        processed/       python3 -m sensors.fnirs_clean (cleaned headband data + report)

S3 (bucket from $NOA_BUCKET or the `noa` CloudFormation stack):
    raw/sessions/<id>/...     everything except pose/ and processed/ (never modified)
    derived/pose/<id>/...     pose/ output
    derived/processed/<id>/   processed/ output
    datasets/, models/        written by training jobs

Each object stores its SHA-256 in its metadata, so unchanged files are skipped
and local copies are deleted only when S3 holds an identical copy.
Use pseudonymous subject codes (S01, S02...); keep the code-to-name list off the cloud.
"""
import datetime as dt
import functools
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SESSIONS = ROOT / "sessions"
ACTIVITIES = ("cycling",
              "desk")    # 15-20 min seated desk work (cognitive load, no exercise)
KEEP_LOCAL = {"meta.json"}     # never deleted locally (tiny); derived results are kept too
DERIVED = ("pose/", "processed/")    # derived results -> derived/<folder>/<id>/ in S3
SKIP = {".DS_Store"}


# --------------------------------------------------------------------------
# Local sessions
# --------------------------------------------------------------------------
def new_session(subject, activity, equipment="", protocol="", notes=""):
    """Create sessions/<timestamp>_<subject>_<activity>/meta.json and return the folder."""
    if activity not in ACTIVITIES:
        raise ValueError(f"activity must be one of {ACTIVITIES}")
    now = dt.datetime.now().astimezone()
    sid = f"{now:%Y%m%d-%H%M%S}_{subject}_{activity}"
    d = SESSIONS / sid
    d.mkdir(parents=True)
    meta = {
        "session_id": sid, "subject": subject, "activity": activity,
        "started": now.isoformat(timespec="seconds"), "host_time_start": now.timestamp(),
        "equipment": equipment, "protocol": protocol, "notes": notes,
        "camera": {"view": "side", "side_facing_camera": None, "fps": None},
        # Optional, only with participant consent: affects how much light reaches the
        # photodiodes (melanin absorbs more at 740 nm), so record it to explain signal levels
        "skin_type_fitzpatrick": None,     # I-VI
        "age": None,
        "target_rate": None,       # e.g. 80 rpm, if the athlete held a target
        "effort_ratings": [],      # [{"t_s": 60, "rpe": 11}, ...] Borg 6-20
        "sync_events": [],         # [{"host_time": ..., "video_t_s": ..., "what": "3 stomps"}]
    }
    (d / "meta.json").write_text(json.dumps(meta, indent=2))
    return d


def session_id(d):
    return json.loads((Path(d) / "meta.json").read_text())["session_id"]


def s3_key(sid, rel):
    for prefix in DERIVED:
        if rel.startswith(prefix):
            return f"derived/{prefix}{sid}/{rel[len(prefix):]}"
    return f"raw/sessions/{sid}/{rel}"


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


# --------------------------------------------------------------------------
# S3
# --------------------------------------------------------------------------
@functools.lru_cache(maxsize=None)
def bucket():
    if os.environ.get("NOA_BUCKET"):
        return os.environ["NOA_BUCKET"]
    outs = _client("cloudformation").describe_stacks(StackName="noa")["Stacks"][0]["Outputs"]
    return next(o["OutputValue"] for o in outs if o["OutputKey"] == "BucketName")


@functools.lru_cache(maxsize=None)
def _client(service):
    import boto3
    return boto3.client(service)


def _remote_sha(s3, key):
    """(size, sha256) of an S3 object, or None if it does not exist."""
    from botocore.exceptions import ClientError
    try:
        head = s3.head_object(Bucket=bucket(), Key=key)
    except ClientError as e:
        if e.response["Error"]["Code"] in ("404", "NoSuchKey", "NotFound"):
            return None
        raise
    return head["ContentLength"], head.get("Metadata", {}).get("sha256")


def upload(d, files=None, delete_local=False):
    """Upload a session folder (or only `files`, relative paths) to S3.
    With delete_local, raw files are then deleted locally, but only if S3 holds a
    copy with the same size and SHA-256 and the file has not changed since."""
    from boto3.s3.transfer import TransferConfig
    d = Path(d).resolve()
    sid, s3 = session_id(d), _client("s3")
    cfg = TransferConfig(multipart_threshold=64 << 20, multipart_chunksize=64 << 20)
    paths = ([d / f for f in files] if files is not None else sorted(d.rglob("*")))
    freed = 0
    for p in paths:
        if not p.is_file() or p.name in SKIP:
            continue
        rel, st = p.relative_to(d).as_posix(), p.stat()
        key, digest = s3_key(sid, rel), sha256(p)
        if _remote_sha(s3, key) == (st.st_size, digest):
            print(f"  same     {rel}")
        else:
            print(f"  upload   {rel} ({st.st_size / 1e6:.1f} MB)")
            s3.upload_file(str(p), bucket(), key, Config=cfg, ExtraArgs={"Metadata": {"sha256": digest}})

        if not delete_local or rel in KEEP_LOCAL or rel.startswith(DERIVED):
            continue
        now = p.stat()
        if (now.st_size, now.st_mtime) != (st.st_size, st.st_mtime) or _remote_sha(s3, key) != (st.st_size, digest):
            print(f"  KEPT     {rel} (changed or S3 copy does not match)")
            continue
        p.unlink()
        freed += st.st_size
        print(f"  deleted  local {rel} (verified in S3)")
    print(f"done: s3://{bucket()}/raw/sessions/{sid}/" + (f"  (freed {freed / 1e6:.1f} MB)" if freed else ""))


def list_sessions():
    pages = _client("s3").get_paginator("list_objects_v2").paginate(
        Bucket=bucket(), Prefix="raw/sessions/", Delimiter="/")
    return [p["Prefix"].split("/")[2] for page in pages for p in page.get("CommonPrefixes", [])]


def pull(sid, dest=None, video=True):
    """Download a session (raw files and pose results) into sessions/<id>/."""
    s3 = _client("s3")
    dest = Path(dest or SESSIONS / sid)
    for prefix, sub in [(f"raw/sessions/{sid}/", "")] + [(f"derived/{d}{sid}/", d) for d in DERIVED]:
        for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket(), Prefix=prefix):
            for o in page.get("Contents", []):
                if not video and o["Key"].lower().endswith((".mp4", ".mov", ".m4v")):
                    continue
                out = dest / sub / o["Key"][len(prefix):]
                out.parent.mkdir(parents=True, exist_ok=True)
                print(f"  {out.relative_to(dest)}")
                s3.download_file(bucket(), o["Key"], str(out))
    return dest


def share(sids, days=7, video=False):
    """Time-limited HTTPS download links (presigned URLs) for sessions, so someone without
    AWS access can download them. Links stop working after `days` (S3 maximum: 7), or sooner
    if the credentials that signed them expire (e.g. an `aws login` session)."""
    s3 = _client("s3")
    sids = sids or list_sessions()
    lines = []
    for sid in sids:
        for prefix in [f"raw/sessions/{sid}/"] + [f"derived/{d}{sid}/" for d in DERIVED]:
            for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket(), Prefix=prefix):
                for o in page.get("Contents", []):
                    if not video and o["Key"].lower().endswith((".mp4", ".mov", ".m4v")):
                        continue
                    url = s3.generate_presigned_url("get_object", Params={"Bucket": bucket(), "Key": o["Key"]},
                                                    ExpiresIn=int(min(days, 7) * 86400))
                    lines.append(f"{o['Key']}\t{o['Size'] / 1e6:.2f} MB\t{url}")
    return lines

