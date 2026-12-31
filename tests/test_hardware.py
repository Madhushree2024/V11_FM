import os
import threading
import time
import unittest
from unittest.mock import Mock, patch

try:
    import pty
except ImportError:
    pty = None

import app as web
import hardware
from hardware import HardwareLink, parse_line


class ParseLineTests(unittest.TestCase):
    def test_events_and_details(self):
        self.assertEqual(parse_line("EVT:HOMED\r\n"), ("HOMED", ""))
        self.assertEqual(parse_line("EVT:FAULT:NO_PC_ACK"), ("FAULT", "NO_PC_ACK"))
        self.assertEqual(parse_line("  EVT:upper "), ("UPPER", ""))

    def test_logs_and_unknown_lines_are_ignored(self):
        for line in ("[HOME] Bottom sensor detected.", "", "EVT:", "EVT:BOGUS", "garbage"):
            self.assertIsNone(parse_line(line))


@unittest.skipIf(hardware.serial is None or pty is None, "requires pyserial and a POSIX pseudo-terminal")
class SerialLinkTests(unittest.TestCase):
    def setUp(self):
        self.master, slave = pty.openpty()
        self.slave_path = os.ttyname(slave)
        self.slave = slave
        self.link = HardwareLink(port=self.slave_path)
        self.link.start()
        deadline = time.time() + 5
        while not self.link.connected and time.time() < deadline:
            time.sleep(.02)
        self.assertTrue(self.link.connected)

    def tearDown(self):
        self.link.stop()
        os.close(self.master)
        os.close(self.slave)

    def test_events_arrive_in_order_and_logs_are_skipped(self):
        start = self.link.last_seq
        os.write(self.master, b"[HOME] noise\nEVT:HOMED\nEVT:MOVING_UP\r\nEVT:UP")
        os.write(self.master, b"PER\nEVT:FAULT:BOTH_SENSORS\n")
        events = []
        deadline = time.time() + 5
        while len(events) < 4 and time.time() < deadline:
            events = self.link.wait_for_events(start, .5)
        self.assertEqual([(e["type"], e["detail"]) for e in events],
                         [("HOMED", ""), ("MOVING_UP", ""), ("UPPER", ""), ("FAULT", "BOTH_SENSORS")])

    def test_commands_reach_the_device(self):
        self.assertTrue(self.link.send("GO"))
        self.assertTrue(self.link.send("STOP"))
        received = b""
        deadline = time.time() + 5
        while b"STOP" not in received and time.time() < deadline:
            received += os.read(self.master, 100)
        # The pty converts \n to \r\n on its way to the master side.
        self.assertEqual(received.replace(b"\r\n", b"\n"), b"CMD:GO\nCMD:STOP\n")
        with self.assertRaises(ValueError):
            self.link.send("FORMAT")

    def test_a_new_listener_starts_after_old_events(self):
        os.write(self.master, b"EVT:HOMED\n")
        deadline = time.time() + 5
        while not any(e["type"] == "HOMED" for e in self.link.events_after(0)) and time.time() < deadline:
            time.sleep(.02)
        self.assertEqual(self.link.events_after(self.link.last_seq), [])

    def test_stream_delivers_only_new_events(self):
        saved, web.hardware_link = web.hardware_link, self.link
        try:
            os.write(self.master, b"EVT:HOMED\n")  # old: must not be delivered
            deadline = time.time() + 5
            while not any(e["type"] == "HOMED" for e in self.link.events_after(0)) and time.time() < deadline:
                time.sleep(.02)
            response = web.app.test_client().get("/api/hardware/stream", buffered=False)
            stream = iter(response.response)
            first = next(stream).decode()
            self.assertIn("event: status", first)
            threading.Timer(.2, lambda: os.write(self.master, b"EVT:UPPER\n")).start()
            second = next(stream).decode()
            self.assertIn("event: hw", second)
            self.assertIn('"type": "UPPER"', second)
            self.assertNotIn("HOMED", second)
            response.close()
        finally:
            web.hardware_link = saved


class HardwareRoutesTests(unittest.TestCase):
    def setUp(self):
        self.client = web.app.test_client()
        self.saved = web.hardware_link
        web.hardware_link = HardwareLink(port="/dev/null-does-not-exist")

    def tearDown(self):
        web.hardware_link = self.saved

    def test_command_validation(self):
        resp = self.client.post("/api/hardware/command", json={"cmd": "REFORMAT"})
        self.assertEqual(resp.status_code, 400)
        resp = self.client.post("/api/hardware/command", json={"cmd": "GO"})
        self.assertEqual(resp.status_code, 503)  # valid but controller not connected

    def test_status_reports_disconnected(self):
        data = self.client.get("/api/hardware/status").get_json()
        self.assertFalse(data["connected"])

    def test_remote_origin_is_rejected(self):
        resp = self.client.post("/api/hardware/command", json={"cmd": "STOP"},
                                headers={"Origin": "http://evil.example"})
        self.assertEqual(resp.status_code, 403)

    def test_stream_skips_expired_events_on_reconnect(self):
        link = web.hardware_link
        link.enabled = True
        with patch("hardware.time.monotonic", return_value=time.monotonic() - 60):
            link._push("HOMED")
        response = self.client.get("/api/hardware/stream", headers={"Last-Event-ID": "0"}, buffered=False)
        try:
            self.assertIn(b"event: status", next(response.response))
            link._push("UPPER")
            self.assertIn(b'"type": "UPPER"', next(response.response))
        finally:
            response.close()


@unittest.skipIf(hardware.serial is None, "pyserial not installed")
class PortableSerialTests(unittest.TestCase):
    def test_reads_one_byte_when_idle_then_reads_only_buffered_bytes(self):
        link = HardwareLink("COM99")
        port = Mock()
        link._serial, link.connected = port, True
        port.in_waiting = 0

        def read(size):
            if size == 1:
                port.in_waiting = 10
                return b"E"
            link._stop.set()
            return b"VT:HOMED\r\n"

        port.read.side_effect = read
        link._run()
        self.assertEqual([call.args[0] for call in port.read.call_args_list], [1, 10])
        self.assertEqual(link.events_after(0)[0]["type"], "HOMED")

    def test_commands_do_not_flush_and_short_write_retires_connection(self):
        link = HardwareLink("COM99")
        port = Mock()
        link._serial, link.connected = port, True
        port.write.side_effect = [7, 3]
        self.assertTrue(link.send("GO"))
        with self.assertLogs(level="ERROR"):
            self.assertFalse(link.send("STOP"))
        self.assertFalse(link.send("GO"))
        port.flush.assert_not_called()
        self.assertEqual(port.write.call_count, 2)


if __name__ == "__main__":
    unittest.main()
