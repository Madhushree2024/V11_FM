"""USB-serial link to the scanner controller (ESP32).

The controller prints machine-readable lines (``EVT:HOMED`` ...) and accepts
``CMD:GO`` / ``CMD:STOP``. This module owns the serial port, reconnects when
the cable is unplugged, and hands the events to the web app.

The port is opened with DTR/RTS held low so that connecting does not reset
the ESP32 (most dev boards reset on a DTR pulse).
"""
import collections
import logging
import threading
import time

try:
    import serial
    from serial.tools import list_ports
except ImportError:  # pyserial is optional; the app still runs without it
    serial = None
    list_ports = None

BAUD = 115200
# Typical USB-serial chips on ESP32 boards: Silicon Labs CP210x, WCH CH340,
# FTDI, and Espressif's native USB.
KNOWN_VENDOR_IDS = {0x10C4, 0x1A86, 0x0403, 0x303A}
COMMANDS = {"GO", "STOP"}
EVENT_TYPES = {"HELLO", "HOMED", "MOVING_UP", "UPPER", "DONE", "READY", "FAULT"}
REPLAY_WINDOW_SECONDS = 15


def parse_line(line):
    """Return (type, detail) for an ``EVT:`` line, or None for anything else."""
    line = line.strip()
    if not line.startswith("EVT:"):
        return None
    name, _, detail = line[4:].partition(":")
    name = name.strip().upper()
    if name not in EVENT_TYPES:
        return None
    return name, detail.strip()


def find_port():
    """Pick the most likely ESP32 serial port, or None."""
    if list_ports is None:
        return None
    candidates = [p for p in list_ports.comports() if p.vid in KNOWN_VENDOR_IDS]
    return candidates[0].device if candidates else None


class HardwareLink:
    def __init__(self, port=None, baud=BAUD):
        self.requested_port = None if port in (None, "", "auto") else port
        self.baud = baud
        self.enabled = serial is not None
        self.port = None
        self.connected = False
        self._serial = None
        self._write_lock = threading.Lock()
        self._write_failed = threading.Event()
        self._condition = threading.Condition()
        self._events = collections.deque(maxlen=200)
        self._seq = 0
        self._stop = threading.Event()
        self._thread = None

    # -- lifecycle ---------------------------------------------------------

    def start(self):
        if not self.enabled or self._thread:
            return
        self._thread = threading.Thread(target=self._run, name="hardware-link", daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        with self._condition:
            self._condition.notify_all()
        if self._thread:
            self._thread.join(timeout=2)
        self._close()

    # -- events ------------------------------------------------------------

    def _push(self, kind, detail=""):
        with self._condition:
            self._seq += 1
            self._events.append({"seq": self._seq, "type": kind, "detail": detail, "time": time.monotonic()})
            self._condition.notify_all()

    @property
    def last_seq(self):
        with self._condition:
            return self._seq

    def events_after(self, seq, max_age=None):
        now = time.monotonic()
        with self._condition:
            return [dict(e) for e in self._events
                    if e["seq"] > seq and (max_age is None or now - e["time"] <= max_age)]

    def wait_for_events(self, seq, timeout):
        """Block until an event newer than ``seq`` exists or ``timeout`` passes."""
        with self._condition:
            if self._seq <= seq and not self._stop.is_set():
                self._condition.wait(timeout)
        return self.events_after(seq)

    def status(self):
        return {"enabled": self.enabled, "connected": self.connected, "port": self.port}

    # -- commands ----------------------------------------------------------

    def send(self, command):
        """Send CMD:<command>. Returns True if it was written."""
        if command not in COMMANDS:
            raise ValueError(f"Unknown command: {command}")
        with self._write_lock:
            ser = self._serial
            if not self.connected or ser is None or self._write_failed.is_set() or self._stop.is_set():
                return False
            try:
                data = f"CMD:{command}\n".encode("ascii")
                # flush() can wait indefinitely for a stalled USB driver.
                # write() is bounded by write_timeout.
                if ser.write(data) != len(data):
                    raise OSError("Incomplete serial command write")
                return True
            except (OSError, serial.SerialException):
                self._write_failed.set()
                logging.exception("Could not write to the scanner controller")
                return False

    # -- serial thread -----------------------------------------------------

    def _open(self):
        port = self.requested_port or find_port()
        if not port:
            return False
        ser = serial.Serial()
        ser.port = port
        ser.baudrate = self.baud
        ser.timeout = 0.25
        ser.write_timeout = 1
        ser.dtr = False  # do not reset the ESP32 when the port opens
        ser.rts = False
        ser.open()
        with self._write_lock:
            self._write_failed.clear()
            self._serial = ser
            self.port = port
            self.connected = True
            self._push("LINK", f"connected:{port}")
        logging.info("Scanner controller connected on %s", port)
        return True

    def _close(self):
        with self._write_lock:
            ser, self._serial = self._serial, None
            was_connected, self.connected = self.connected, False
        if ser is not None:
            try:
                ser.close()
            except Exception:
                pass
        if was_connected:
            self._push("LINK", "disconnected")

    def _run(self):
        buffer = b""
        while not self._stop.is_set():
            if not self.connected:
                try:
                    if not self._open():
                        self._stop.wait(2)
                        continue
                except (OSError, serial.SerialException) as exc:
                    logging.debug("Scanner controller not available: %s", exc)
                    self._stop.wait(2)
                    continue
                buffer = b""
            try:
                ser = self._serial
                if ser is None:
                    break
                if self._write_failed.is_set():
                    self._close()
                    self._stop.wait(.25)
                    continue
                # Wait for one byte when idle, then take only buffered bytes.
                # Asking for a fixed 256 bytes stalls short events to timeout.
                chunk = ser.read(min(256, ser.in_waiting) or 1)
            except (OSError, serial.SerialException):
                logging.warning("Scanner controller disconnected")
                self._close()
                self._stop.wait(.25)
                continue
            if not chunk:
                continue
            buffer += chunk
            if len(buffer) > 4096:  # no newline for a long time: noise
                buffer = buffer[-256:]
            *lines, buffer = buffer.split(b"\n")
            for raw in lines:
                parsed = parse_line(raw.decode("ascii", errors="ignore"))
                if parsed:
                    self._push(*parsed)
        self._close()
