"""Finding a session's video clips and reading when each one started recording."""
import datetime
import struct
from pathlib import Path

VIDEO_SUFFIXES = (".mp4", ".mov", ".m4v")
QT_EPOCH = datetime.datetime(1904, 1, 1, tzinfo=datetime.timezone.utc)


def find_videos(folder):
    """All video files directly in a session folder (any case: .MOV, .mp4 ...), in recording order."""
    clips = [p for p in Path(folder).iterdir() if p.is_file() and p.suffix.lower() in VIDEO_SUFFIXES]
    return sorted(clips, key=lambda p: (start_time(p) or 0.0, p.name))


def start_time(path):
    """Unix time the clip started recording, from the QuickTime 'mvhd' atom (iPhone and most
    cameras write it, 1 s resolution, UTC), or None if it can't be read."""
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            size, pos = f.tell(), 0
            while pos + 8 <= size:                       # walk top-level atoms to 'moov'
                f.seek(pos)
                head = f.read(16)
                n, kind = struct.unpack(">I4s", head[:8])
                if n == 1:
                    n = struct.unpack(">Q", head[8:16])[0]
                elif n == 0:
                    n = size - pos
                if kind == b"moov":
                    f.seek(pos)
                    moov = f.read(min(n, 64 << 20))
                    i = moov.find(b"mvhd")
                    version = moov[i + 4]
                    created = (struct.unpack(">I", moov[i + 8:i + 12])[0] if version == 0
                               else struct.unpack(">Q", moov[i + 8:i + 16])[0])
                    return (QT_EPOCH + datetime.timedelta(seconds=created)).timestamp() if created else None
                if n < 8:
                    return None
                pos += n
    except (OSError, struct.error, IndexError):
        return None
    return None
