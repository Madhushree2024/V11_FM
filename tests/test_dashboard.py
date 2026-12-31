import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import app as server


class DashboardTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        log = patch.object(server, "SCAN_LOG", Path(tmp.name) / "scan.csv")
        size = patch.object(server, "SIZE_FILE", Path(tmp.name) / "size.txt")
        size.start()
        self.addCleanup(size.stop)
        display = patch.object(server, "DISPLAY_BASE", Path(tmp.name) / "display.json")
        display.start()
        self.addCleanup(display.stop)
        log.start()
        self.addCleanup(log.stop)
        self.client = server.app.test_client()

    def test_live_counts_and_reset(self):
        with patch.dict(server.os.environ, PLATE_SIZE="10 inch"), patch.object(server, "job_directory", return_value=None):
            response = self.client.get("/stream", buffered=False)
            self.addCleanup(response.close)
            self.assertEqual(response.content_type, "text/event-stream")
            self.assertEqual(response.headers["Cache-Control"], "no-cache")
            self.assertEqual(response.headers["Connection"], "keep-alive")
            def event():
                data = next(response.response)
                self.assertTrue(data.startswith(b"data: ") and data.endswith(b"\n\n"))
                return json.loads(data[6:])
            first = event()
            self.assertEqual(first, dict(plate_size="10 inch", total_production=0,
                                        current_count=0, total_wrong=0, total_correct=0))
            server.record_scan("a", 25)
            server.record_scan("b", 24)
            server.record_scan("c", 26)
            self.assertEqual(event(), dict(first, total_production=75, current_count=26,
                                           total_wrong=2, total_correct=1))
            self.assertEqual(self.client.post("/api/scan-stats/reset").status_code, 200)
            self.assertEqual(event(), first)
            response.close()
            self.assertEqual(self.client.get("/api/scan-stats").status_code, 200)

    def test_lan_is_read_only(self):
        remote = {"REMOTE_ADDR": "192.168.1.42"}
        page = self.client.get("/dashboard", base_url="http://192.168.1.60:8765",
                               environ_overrides=remote)
        self.assertIn(b"new EventSource('/stream')", page.data)
        with self.client.get("/stream", environ_overrides=remote) as stream:
            self.assertEqual(stream.status_code, 200)
        for path in ("/", "/api/hardware/status", "/api/scan-stats", "/files/id/example.jpg"):
            self.assertEqual(self.client.get(path, environ_overrides=remote).status_code, 403)
        self.assertEqual(self.client.post("/api/scan-stats/reset", environ_overrides=remote).status_code, 403)


    def test_plate_size_local_only(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(server, 'SIZE_FILE', Path(tmp)/'size.txt'):
            self.assertEqual(self.client.post('/api/plate-size', json={'plate_size':'10 inch'}).status_code, 200)
            self.assertEqual(self.client.post('/api/plate-size', json={'plate_size':'bad'},
                             environ_overrides={'REMOTE_ADDR':'10.0.0.1'}).status_code, 403)
            self.assertEqual(server.production_snapshot()['plate_size'], '10 inch')
            self.assertEqual(server.SIZE_FILE.read_text(), '10 inch')
            self.assertEqual(self.client.post('/api/plate-size', json={'plate_size':'x'*49}).status_code, 400)

    def test_changes_wake_every_waiting_viewer(self):
        before = server._dashboard_change
        server.record_scan('sample', server.EXPECTED_PLATES)
        self.assertTrue(before.is_set())
        before = server._dashboard_change
        self.client.post('/api/plate-size', json={'plate_size':'5 inch'})
        self.assertTrue(before.is_set())
        before = server._dashboard_change
        self.client.post('/api/scan-stats/reset')
        self.assertTrue(before.is_set())
        self.assertFalse(server._dashboard_change.is_set())

    def test_shared_reset_preserves_scans(self):
        server.record_scan('one',25)
        original=server.SCAN_LOG.read_bytes()
        path='/api/dashboard/reset'
        self.assertEqual(self.client.post(path,json={},environ_overrides={'REMOTE_ADDR':'10.1.1.1'}).status_code,403)
        self.assertEqual(self.client.post(path,json={}).status_code,200)
        self.assertEqual(server.SCAN_LOG.read_bytes(),original)
        self.assertEqual(server.production_snapshot()['total_production'],25)
        self.assertEqual(server.shared_snapshot()['current_count'],0)
        server.record_scan('two',25)
        self.assertEqual(server.shared_snapshot()['total_production'],25)
        self.assertEqual(server.shared_snapshot()['total_correct'],1)
        self.assertEqual(server.production_snapshot()['total_production'],50)
