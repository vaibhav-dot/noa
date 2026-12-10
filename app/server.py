"""
Laptop server for the Noa app: serves the web app (app/web), pushes live state to every phone
over a WebSocket (/ws) once a second, and answers JSON requests:

  GET /api/sessions             local sessions, plus S3 sessions with ?s3=1
  GET /api/summary?id=<id>      run the detector over a finished session (local files)
  GET /api/readiness            daily readiness from the PVT before each desk session
  WS  /ws                       {"type": "state", ...} every second, {"type": "cue", ...} at once;
                                the phone sends {"type": "mark", "label": "kss 5"}

Standard library only (a minimal RFC 6455 WebSocket: text frames, ping/pong, close).
"""
import base64
import hashlib
import json
import socket
import struct
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from cloud.sessions import ROOT

from . import readiness
from .monitor import summarize

WEB = Path(__file__).resolve().parent / "web"
SESSIONS = ROOT / "sessions"
WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


def dumps(obj):
    """JSON that also accepts numpy scalars."""
    return json.dumps(obj, default=lambda o: o.item() if hasattr(o, "item") else str(o))


def ws_frame(text):
    data = text.encode()
    n = len(data)
    head = bytes([0x81]) + (bytes([n]) if n < 126 else bytes([126]) + struct.pack(">H", n) if n < 65536
                            else bytes([127]) + struct.pack(">Q", n))
    return head + data


def ws_read(rfile):
    """One client frame -> (opcode, payload bytes), or (None, b'') when the socket closes."""
    h = rfile.read(2)
    if len(h) < 2:
        return None, b""
    op, n = h[0] & 0x0F, h[1] & 0x7F
    if n == 126:
        n = struct.unpack(">H", rfile.read(2))[0]
    elif n == 127:
        n = struct.unpack(">Q", rfile.read(8))[0]
    mask = rfile.read(4) if h[1] & 0x80 else b"\0\0\0\0"
    data = bytes(b ^ mask[i % 4] for i, b in enumerate(rfile.read(n)))
    return op, data


class Hub:
    """Connected phones and the session they are watching."""

    def __init__(self, live=None):
        self.live = live              # app.__main__.Live or None (history-only server)
        self.clients, self.lock = [], threading.Lock()

    def add(self, c):
        with self.lock:
            self.clients.append(c)

    def drop(self, c):
        with self.lock:
            if c in self.clients:
                self.clients.remove(c)

    def send_all(self, msg):
        frame = ws_frame(dumps(msg))
        with self.lock:
            clients = list(self.clients)
        for c in clients:
            try:
                with c["lock"]:
                    c["sock"].sendall(frame)
            except OSError:
                self.drop(c)


def local_sessions():
    out = []
    for d in sorted(SESSIONS.glob("*"), reverse=True):
        if not (d / "meta.json").exists():
            continue
        m = json.loads((d / "meta.json").read_text())
        has = any((d / f).exists() for f in ("processed/headband_clean.csv", "headband.csv", "polar_hr.csv",
                                              "pose/cycles.csv"))
        out.append({"id": d.name, "subject": m.get("subject"), "activity": m.get("activity"),
                    "started": m.get("started"), "notes": m.get("notes", ""), "has_data": has})
    return out


def make_handler(hub):
    cache = {}

    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *a, **k):
            super().__init__(*a, directory=str(WEB), **k)

        def log_message(self, fmt, *args):     # quiet: the terminal shows cues instead
            pass

        def end_headers(self):
            self.send_header("Cache-Control", "no-cache")
            super().end_headers()

        def json(self, obj, code=200):
            body = dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path)
            q = parse_qs(u.query)
            if u.path == "/ws":
                return self.websocket()
            if u.path == "/api/sessions":
                items = local_sessions()
                if q.get("s3"):
                    try:
                        from cloud.sessions import list_sessions
                        local = {i["id"] for i in items}
                        items += [{"id": s, "remote": True} for s in list_sessions() if s not in local]
                    except Exception as e:         # no credentials / offline
                        return self.json({"sessions": items, "s3_error": str(e)})
                return self.json({"sessions": items, "live": hub.live.info() if hub.live else None})
            if u.path == "/api/summary":
                sid = (q.get("id") or [""])[0]
                d = SESSIONS / Path(sid).name
                if not (d / "meta.json").exists():
                    return self.json({"error": f"no local session {sid}"}, 404)
                try:
                    key = (sid, max(f.stat().st_mtime for f in d.rglob("*") if f.is_file()))
                    if key not in cache:
                        cache[key] = summarize(d)
                    return self.json(cache[key])
                except Exception as e:
                    return self.json({"error": str(e)}, 422)
            if u.path == "/api/readiness":
                return self.json(readiness.compute(SESSIONS))
            return super().do_GET()

        def websocket(self):
            key = self.headers.get("Sec-WebSocket-Key")
            if not key:
                return self.send_error(400)
            acc = base64.b64encode(hashlib.sha1((key + WS_GUID).encode()).digest()).decode()
            self.send_response(101)
            self.send_header("Upgrade", "websocket")
            self.send_header("Connection", "Upgrade")
            self.send_header("Sec-WebSocket-Accept", acc)
            self.end_headers()
            self.wfile.flush()
            c = {"sock": self.connection, "lock": threading.Lock()}
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            hub.add(c)
            if hub.live:
                with c["lock"]:
                    self.connection.sendall(ws_frame(dumps(hub.live.hello())))
            try:
                while True:
                    op, data = ws_read(self.rfile)
                    if op is None or op == 0x8:
                        break
                    if op == 0x9:
                        with c["lock"]:
                            self.connection.sendall(bytes([0x8A, len(data)]) + data)
                    elif op == 0x1 and hub.live:
                        try:
                            hub.live.on_message(json.loads(data))
                        except (ValueError, KeyError):
                            pass
            except OSError:
                pass
            finally:
                hub.drop(c)
            self.close_connection = True

    return Handler


def lan_address():
    """This laptop's address on the local network (what the phone should open)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("192.0.2.1", 80))          # no packet is sent; picks the outgoing interface
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def serve(hub, port=8765, host="0.0.0.0"):
    httpd = ThreadingHTTPServer((host, port), make_handler(hub))
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd
