"""
Record the ESP32 fNIRS headband -> headband.csv, then upload to S3.

The headband sends the same CSV lines over USB serial and over Bluetooth LE
(Nordic UART Service, device name "NOA-Headband"), so it can run on its battery.
Transport: USB if a board is plugged in, otherwise Bluetooth; force one with
`--port ble` or `--port /dev/cu.usbmodem1101`.

Each line is saved with the laptop's Unix time in front of it (`host_time`);
the board's own `t_ms` counter is kept for exact sample spacing, and `seq`
counts frames so gaps show lost Bluetooth packets.
Firmware: firmware/fnirs_log/fnirs_log.ino. Live readings: python3 -m sensors.fnirs

    python3 -m sensors.headband --subject S01 --activity desk --minutes 20
    python3 -m sensors.headband --session sessions/<id> --port ble

Stop with Ctrl-C. Reconnects if the cable is knocked or the Bluetooth link drops.
"""
import asyncio
import glob
import queue
import threading
import time

from .recording import CsvLog, log, parser, run

FILE = "headband.csv"
# Header printed by the firmware at boot; used if recording starts after it was sent
DEFAULT_HEADER = "t_ms,A_dark,A_740,A_850,B_dark,B_740,B_850"


def header_for(line):
    """Column names for a data line whose header was missed: current firmware adds a
    `seq` frame counter (8 values), older firmware sends 7."""
    cols = DEFAULT_HEADER.split(",")
    return cols + ["seq"] if line.count(",") + 1 == len(cols) + 1 else cols


def find_port():
    ports = sorted(glob.glob("/dev/cu.usbmodem*") + glob.glob("/dev/cu.usbserial*") +
                   glob.glob("/dev/ttyACM*") + glob.glob("/dev/ttyUSB*"))
    return ports[0] if ports else None


# Bluetooth LE: Nordic UART Service, TX characteristic (board -> laptop notifications)
BLE_NAME = "NOA-Headband"
NUS_TX = "6e400003-b5a3-f393-e0a9-e50e24dcca9e"


class LineBuffer:
    """Reassembles text lines from BLE notifications (a line may arrive split over several)."""

    def __init__(self):
        self.buf = ""

    def feed(self, data: bytes):
        self.buf += bytes(data).decode(errors="replace")
        lines = []
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            line = line.strip()
            if line:
                lines.append(line)
        if len(self.buf) > 1000:      # no newline for far too long: corrupt stream, start over
            self.buf = ""
        return lines


async def _ble_worker(out, stop, stop_at, name):
    from bleak import BleakClient, BleakScanner
    while not stop.is_set() and (stop_at is None or time.time() < stop_at):
        log(f"scanning for {name} over Bluetooth...")
        dev = await BleakScanner.find_device_by_name(name, timeout=10)
        if dev is None:
            log("  not found yet: is the headband switched on and charged, and not connected elsewhere?")
            continue
        lost, lines = asyncio.Event(), LineBuffer()

        def on_data(_, data):
            t = time.time()           # arrival of the chunk that completes the line
            for line in lines.feed(data):
                out.put((t, line))

        try:
            async with BleakClient(dev, disconnected_callback=lambda _: lost.set()) as client:
                log(f"connected to {name} over Bluetooth")
                await client.start_notify(NUS_TX, on_data)
                while not (lost.is_set() or stop.is_set() or (stop_at and time.time() >= stop_at)):
                    await asyncio.sleep(0.2)
                if lost.is_set():
                    log("Bluetooth link lost; reconnecting")
        except Exception as e:  # bleak raises various errors on flaky links
            log(f"Bluetooth error ({e}); retrying")
            await asyncio.sleep(1)


def ble_lines(stop_at=None, name=BLE_NAME):
    """Yield (host_time, line) from the headband over Bluetooth until stop_at; reconnects."""
    out, stop = queue.Queue(), threading.Event()
    worker = threading.Thread(target=lambda: asyncio.run(_ble_worker(out, stop, stop_at, name)), daemon=True)
    worker.start()
    try:
        while (stop_at is None or time.time() < stop_at) and worker.is_alive():
            try:
                yield out.get(timeout=0.5)
            except queue.Empty:
                continue
    finally:
        stop.set()


def serial_lines(port=None, baud=115200, stop_at=None):
    """Yield (host_time, line) from the board until stop_at; waits for it and reconnects.
    port: a serial device, "ble" for Bluetooth, or None = USB if a board is plugged in, else Bluetooth."""
    auto = port is None and find_port() is None
    if auto or (port and port.lower() == "ble"):
        log("no USB headband plugged in: using Bluetooth" if auto else "using Bluetooth")
        yield from ble_lines(stop_at)
        return
    import serial
    while stop_at is None or time.time() < stop_at:
        dev = port or find_port()
        if not dev:
            log("waiting for the headband to be plugged in...")
            time.sleep(1)
            continue
        try:
            with serial.Serial(dev, baud, timeout=1) as ser:
                log(f"connected to {dev}")
                while stop_at is None or time.time() < stop_at:
                    line = ser.readline().decode(errors="replace").strip()
                    if line:
                        yield time.time(), line
        except (serial.SerialException, OSError) as e:
            log(f"lost connection ({e}); retrying")
            time.sleep(1)


class Stream:
    """Reads the headband in a background thread. Every row is kept in memory with its
    laptop time and, if `path` is given, written straight to a CSV (host_time + board columns)."""

    def __init__(self, port=None, path=None, on_message=None):
        self.header, self.rows, self.host = DEFAULT_HEADER.split(","), [], []
        self.lock = threading.Lock()
        self.path = path
        self.on_message = on_message or (lambda msg: log(f"[headband] {msg}"))
        self._out = None
        threading.Thread(target=self._run, args=(port,), daemon=True).start()

    def _run(self, port):
        for t, line in serial_lines(port):
            if not line[0].isdigit():
                if line.startswith("t_ms,"):
                    self.header = line.split(",")
                elif line.startswith("#"):
                    self.on_message(line[1:].strip())
                continue
            try:
                row = [float(v) for v in line.split(",")]
            except ValueError:
                continue
            with self.lock:
                if len(self.header) != len(row):        # header missed: infer it from the line
                    self.header = header_for(line)
                if self.path and self._out is None:
                    self._out = CsvLog(self.path, "host_time," + ",".join(self.header))
                if self._out:
                    self._out.write(f"{t:.4f},{line}")
                self.rows.append(row)
                self.host.append(t)

    def __len__(self):
        return len(self.rows)

    def window(self, t0, t1=None):
        """Column arrays (see sensors.fnirs.to_arrays) for laptop times [t0, t1), or None if < 10 rows."""
        from .fnirs import to_arrays
        t1 = t1 or time.time()
        with self.lock:
            rows = [r for r, h in zip(self.rows, self.host) if t0 <= h < t1]
            header = self.header
        return to_arrays(header, rows) if len(rows) > 10 else None

    def close(self):
        with self.lock:
            if self._out:
                self._out.close()
                self._out = None


def record(session, stop_at, port=None, baud=115200):
    path = session / FILE
    has_header = path.exists() and path.stat().st_size > 0
    out = None
    n, t_report = 0, time.time()
    log(f"recording -> {path}")
    try:
        for t, line in serial_lines(port, baud, stop_at):
            if not line[0].isdigit():               # header or debug message
                if line.startswith("t_ms,") and out is None and not has_header:
                    out = CsvLog(path, "host_time," + line)
                continue
            out = out or CsvLog(path, "host_time," + ",".join(header_for(line)))
            out.write(f"{t:.4f},{line}")
            n += 1
            if t - t_report >= 5:
                log(f"  {n / (t - t_report):.1f} samples/s  last: {line}")
                n, t_report = 0, t
    finally:
        if out:
            out.close()


def main():
    ap = parser(__doc__, "python3 -m sensors.headband")
    ap.add_argument("--port", help="serial port, or 'ble' for Bluetooth (default: USB if plugged in, else Bluetooth)")
    ap.add_argument("--baud", type=int, default=115200)
    a = ap.parse_args()
    run(a, lambda s, stop: record(s, stop, a.port, a.baud), [FILE])


if __name__ == "__main__":
    main()
