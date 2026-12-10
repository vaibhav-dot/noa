"""
Record a Polar H10 chest strap over Bluetooth, then upload to S3.

    polar_hr.csv    one row per beat: heart rate (bpm), RR interval (ms, 1/1024 s resolution), skin contact
    polar_ecg.csv   raw single-lead ECG, 130 Hz, microvolts
    polar_acc.csv   chest accelerometer, 25-200 Hz, milli-g (x, y, z)

Every row has the laptop's Unix time (`host_time`); ECG and accelerometer rows
also keep the strap's own timestamp (`sensor_ns`), which has exact sample
spacing (host_time on those rows is estimated from packet arrival, ~10-50 ms jitter).

    python3 -m sensors.polar --subject S01 --activity cycling
    python3 -m sensors.polar --session sessions/<id> --minutes 20 --name "Polar H10 70EB7025"

Before starting: wet the electrodes, put the strap on (it only advertises with
skin contact) and close Polar Beat / Flow / other apps using it. Allow Bluetooth
for your terminal app (System Settings > Privacy & Security > Bluetooth).
At the start, do 3 hard stomps on camera: they mark the video-to-laptop clock offset.
Stop with Ctrl-C. Reconnects automatically if the link drops.
"""
import asyncio
import struct
import time

from .recording import CsvLog, log, parser, run

HR_MEASUREMENT = "00002a37-0000-1000-8000-00805f9b34fb"
BATTERY_LEVEL = "00002a19-0000-1000-8000-00805f9b34fb"
PMD_CONTROL = "fb005c81-02e7-f387-1cad-8acd2d8df0c8"   # Polar Measurement Data service
PMD_DATA = "fb005c82-02e7-f387-1cad-8acd2d8df0c8"

ECG, ACC = 0x00, 0x02
ECG_FS = 130
ACC_RATES = (25, 50, 100, 200)
FILES = {"hr": "polar_hr.csv", ECG: "polar_ecg.csv", ACC: "polar_acc.csv"}
HEADERS = {"hr": "host_time,hr_bpm,rr_ms,contact", ECG: "host_time,sensor_ns,ecg_uv",
           ACC: "host_time,sensor_ns,x_mg,y_mg,z_mg"}


# --------------------------------------------------------------------------
# Packet parsing (pure functions, testable without a strap)
# --------------------------------------------------------------------------
def parse_hr(data: bytes):
    """Standard BLE Heart Rate Measurement -> (bpm, [rr_ms...], contact or None)."""
    flags, i = data[0], 1
    if flags & 0x01:
        hr = struct.unpack_from("<H", data, i)[0]
        i += 2
    else:
        hr = data[i]
        i += 1
    contact = bool(flags & 0x02) if flags & 0x04 else None
    if flags & 0x08:            # energy expended, skipped
        i += 2
    rr = []
    if flags & 0x10:
        rr = [v * 1000.0 / 1024.0 for v in struct.unpack_from(f"<{(len(data) - i) // 2}H", data, i)]
    return hr, rr, contact


def start_command(meas, rate, resolution, rng=None):
    """PMD 'start' command: op 0x02, type, then (setting id, count=1, uint16 value) triples."""
    cmd = [0x02, meas, 0x00, 0x01, *struct.pack("<H", rate), 0x01, 0x01, *struct.pack("<H", resolution)]
    if rng is not None:
        cmd += [0x02, 0x01, *struct.pack("<H", rng)]
    return bytearray(cmd)


def parse_pmd(data: bytes, acc_fs):
    """PMD data frame -> (type, [(sensor_ns, values...), ...], fs).
    Header: type (1 B), timestamp of the LAST sample in ns (uint64), frame type (1 B)."""
    meas, t_last, frame_type = data[0], struct.unpack_from("<Q", data, 1)[0], data[9]
    payload = data[10:]
    if frame_type & 0x80:
        raise ValueError(f"compressed frame type 0x{frame_type:02x} not supported")
    if meas == ECG and frame_type == 0x00:
        size, axes, fs = 3, 1, ECG_FS
    elif meas == ACC and frame_type in (0x00, 0x01, 0x02):
        size, axes, fs = frame_type + 1, 3, acc_fs     # bytes per axis
    else:
        raise ValueError(f"unexpected measurement 0x{meas:02x} frame 0x{frame_type:02x}")
    step = size * axes
    vals = [tuple(int.from_bytes(payload[i + k * size:i + (k + 1) * size], "little", signed=True)
                  for k in range(axes))
            for i in range(0, len(payload) - step + 1, step)]
    n = len(vals)
    # integer maths: 1e18-scale timestamps lose precision as floats
    return meas, [(t_last - round((n - 1 - j) * 1e9 / fs), *v) for j, v in enumerate(vals)], fs


# --------------------------------------------------------------------------
# Recorder
# --------------------------------------------------------------------------
class Writer:
    """Turns notifications into CSV rows and prints a status line every 5 s."""

    def __init__(self, session, streams, acc_fs):
        self.logs = {k: CsvLog(session / FILES[k], HEADERS[k]) for k in streams}
        self.acc_fs = acc_fs
        self.counts = dict.fromkeys(FILES, 0)
        self.hr = self.rr = self.contact = None
        self.t_report = time.time()
        self.cp_reply = None

    def on_hr(self, _, data):
        t = time.time()
        hr, rrs, contact = parse_hr(bytes(data))
        c = "" if contact is None else int(contact)
        for rr in rrs or [None]:
            self.logs["hr"].write(f"{t:.4f},{hr},{'' if rr is None else f'{rr:.2f}'},{c}")
        self.counts["hr"] += 1
        self.hr, self.contact = hr, contact
        self.rr = rrs[-1] if rrs else self.rr
        self._report(t)

    def on_pmd(self, _, data):
        t = time.time()
        try:
            meas, rows, fs = parse_pmd(bytes(data), self.acc_fs)
        except ValueError as e:
            log(f"  skipped frame: {e}")
            return
        out = self.logs.get(meas)
        if out is None:
            return
        n = len(rows)
        for j, (ns, *v) in enumerate(rows):
            out.write(f"{t - (n - 1 - j) / fs:.4f},{ns}," + ",".join(map(str, v)))  # packet arrives after its last sample
        self.counts[meas] += n
        self._report(t)

    def on_control(self, _, data):
        self.cp_reply = bytes(data)

    def _report(self, t):
        dt = t - self.t_report
        if dt < 5 or self.hr is None:
            return
        contact = {True: "yes", False: "NO - wet the electrodes", None: "?"}[self.contact]
        rr = f"{self.rr:.0f}" if self.rr else "-"
        log(f"  HR {self.hr} bpm  RR {rr} ms  contact {contact}  "
            f"ECG {self.counts[ECG] / dt:.0f}/s  ACC {self.counts[ACC] / dt:.0f}/s")
        self.counts = dict.fromkeys(FILES, 0)
        self.t_report = t

    def close(self):
        for f in self.logs.values():
            f.close()


def _remaining(stop_at):
    return None if stop_at is None else max(stop_at - time.time(), 0.0)


async def _find_strap(name, stop_at):
    from bleak import BleakScanner
    log("scanning for a Polar H10 (wear it so it wakes up)...")
    while stop_at is None or time.time() < stop_at:
        for d in await BleakScanner.discover(timeout=10):
            if d.name and d.name.startswith(name or "Polar H10"):
                log(f"  found {d.name}")
                return d
        log("  no strap found yet; check it is on and not connected to another app")
    return None


async def _start_stream(client, w, cmd, label):
    w.cp_reply = None
    await client.write_gatt_char(PMD_CONTROL, cmd, response=True)
    for _ in range(40):                       # reply is an indication on the control point
        if w.cp_reply is not None:
            break
        await asyncio.sleep(0.05)
    r = w.cp_reply
    ok = r is not None and len(r) >= 4 and r[3] == 0
    log(f"  {label} streaming" if ok else f"  {label} start failed (reply {r.hex() if r else 'none'})")


async def _record(session, stop_at, name, ecg, acc, acc_fs):
    from bleak import BleakClient
    streams = ["hr"] + [ECG] * ecg + [ACC] * acc
    w = Writer(session, streams, acc_fs)
    try:
        while stop_at is None or time.time() < stop_at:
            dev = await _find_strap(name, stop_at)
            if dev is None:
                return
            lost = asyncio.Event()
            try:
                async with BleakClient(dev, disconnected_callback=lambda _: lost.set()) as client:
                    log(f"connected to {dev.name}")
                    try:
                        log(f"  battery {(await client.read_gatt_char(BATTERY_LEVEL))[0]} %")
                    except Exception:
                        pass
                    await client.start_notify(HR_MEASUREMENT, w.on_hr)
                    if ecg or acc:
                        await client.start_notify(PMD_CONTROL, w.on_control)
                        await client.start_notify(PMD_DATA, w.on_pmd)
                    if ecg:
                        await _start_stream(client, w, start_command(ECG, ECG_FS, 14), "ECG")
                    if acc:
                        await _start_stream(client, w, start_command(ACC, acc_fs, 16, 8), "ACC")
                    try:
                        await asyncio.wait_for(lost.wait(), _remaining(stop_at))
                        log("connection lost; reconnecting")
                    except asyncio.TimeoutError:
                        return                                 # --minutes reached
            except Exception as e:  # bleak raises various errors on flaky links
                log(f"error: {e}; reconnecting")
                await asyncio.sleep(1)
    finally:
        w.close()


def main():
    ap = parser(__doc__, "python3 -m sensors.polar")
    ap.add_argument("--name", help="device name prefix, e.g. 'Polar H10 70EB7025' (default: first H10 found)")
    ap.add_argument("--acc-rate", type=int, default=200, choices=ACC_RATES)
    ap.add_argument("--no-ecg", action="store_true")
    ap.add_argument("--no-acc", action="store_true")
    a = ap.parse_args()
    run(a, lambda s, stop: asyncio.run(_record(s, stop, a.name, not a.no_ecg, not a.no_acc, a.acc_rate)),
        list(FILES.values()))


if __name__ == "__main__":
    main()
