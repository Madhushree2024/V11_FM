import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

import os as _os
import tempfile as _tempfile
_os.environ.setdefault('ERRORS_DIR', _tempfile.mkdtemp())
_os.environ.setdefault('SCAN_LOG', _os.path.join(_os.environ['ERRORS_DIR'], 'scan_log.csv'))
import app as server
from test_counter import make_scan


def jpeg(frame):
    ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 94])
    if not ok:
        raise RuntimeError("Cannot encode fixture")
    return data.tobytes()


class LiveCameraTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.data_patch = patch.object(server, "DATA", self.root / "data")
        self.data_patch.start()
        self.jobs_patch = patch.dict(server.jobs, {}, clear=True)
        self.sessions_patch = patch.dict(server.live_sessions, {}, clear=True)
        self.jobs_patch.start()
        self.sessions_patch.start()
        self.client = server.app.test_client()

    def tearDown(self):
        for scan in server.live_sessions.values():
            scan.close()
        self.sessions_patch.stop()
        self.jobs_patch.stop()
        self.data_patch.stop()
        self.temp.cleanup()

    def start(self):
        response = self.client.post("/api/live/start", json={})
        self.assertEqual(response.status_code, 200, response.get_json())
        self.assertEqual(response.get_json()["target_fps"], 30)
        return response.get_json()["id"]

    def send(self, job, frame, timing=None):
        headers = {"X-Frame-Metadata": json.dumps(timing)} if timing is not None else {}
        return self.client.post(f"/api/live/{job}/frame", data=jpeg(frame), content_type="image/jpeg", headers=headers)

    def test_live_return_scan_counts_each_plate_once_and_finalizes(self):
        path = self.root / "known15.avi"
        make_scan(path)
        job = self.start()
        cap = cv2.VideoCapture(str(path))
        received, index = 0, 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if index % 2 == 0:
                    response = self.send(job, frame)
                    self.assertEqual(response.status_code, 200, response.get_json())
                    if response.get_json()["result"] is not None:
                        self.assertTrue(response.get_json()["result"]["provisional"])
                    received += 1
                index += 1
        finally:
            cap.release()
        response = self.client.post(f"/api/live/{job}/finish")
        self.assertEqual(response.status_code, 200, response.get_json())
        result = response.get_json()["result"]
        self.assertEqual(result["count"], 15)
        self.assertFalse(result["provisional"])
        self.assertEqual(result["sampled_frames"], received)
        self.assertEqual(len(result["frame_timestamps_seconds"]), received)
        self.assertEqual(result["capture_mode"], "live_camera")
        directory = server.DATA / job
        self.assertTrue((directory / "numbered.jpg").is_file())
        self.assertFalse((directory / "live_frames").exists())
        self.assertFalse(json.loads((directory / "result.json").read_text())["provisional"])
        recording = cv2.VideoCapture(str(directory / "live_scan.avi"))
        self.assertTrue(recording.isOpened())
        self.assertEqual(int(recording.get(cv2.CAP_PROP_FRAME_COUNT)), received)
        recording.release()
        self.assertNotIn(job, server.live_sessions)
        self.assertEqual(self.client.get(f"/api/jobs/{job}").get_json()["status"], "complete")

    def test_cancel_releases_session_and_new_scan_can_start(self):
        job = self.start()
        self.send(job, np.full((360, 640, 3), 35, np.uint8))
        self.assertEqual(self.client.post(f"/api/live/{job}/cancel").status_code, 200)
        self.assertFalse((server.DATA / job / "live_frames").exists())
        self.assertEqual(self.client.post(f"/api/live/{job}/finish").status_code, 404)
        self.assertNotEqual(self.start(), job)

    def test_busy_scan_blocks_second_scan_and_upload_count(self):
        self.start()
        self.assertEqual(self.client.post("/api/live/start", json={}).status_code, 409)
        server.jobs["ready-file"] = {"status": "ready", "path": self.root / "unused.mp4"}
        self.assertEqual(self.client.post("/api/jobs/ready-file/count", json={}).status_code, 409)

    def test_invalid_frame_can_be_retried_without_damaging_session(self):
        job = self.start()
        self.assertEqual(self.client.post(f"/api/live/{job}/frame", data=b"bad").status_code, 400)
        self.assertEqual(self.client.post(f"/api/live/{job}/frame", data=b"x"*(2*1024*1024+1)).status_code, 413)
        self.assertEqual(self.send(job, np.full((360, 640, 3), 35, np.uint8)).status_code, 200)

    def test_resolution_change_rejected(self):
        job = self.start()
        self.send(job, np.full((360, 640, 3), 35, np.uint8))
        self.assertEqual(self.send(job, np.full((400, 640, 3), 35, np.uint8)).status_code, 400)
        self.assertEqual(len(server.live_sessions[job].times), 1)

    def test_empty_finish_keeps_session_available(self):
        job = self.start()
        self.assertEqual(self.client.post(f"/api/live/{job}/finish").status_code, 400)
        self.assertEqual(server.jobs[job]["status"], "capturing")

    def test_browser_finish_returns_before_count_is_ready(self):
        job = self.start()
        frame = np.full((360, 640, 3), 35, np.uint8)
        self.send(job, frame)
        self.send(job, frame)
        scan = server.live_sessions[job]
        entered, release = threading.Event(), threading.Event()
        original = scan.finish

        def hold_finish(diagnostics):
            entered.set()
            if not release.wait(5):
                raise TimeoutError("Test did not release finalization")
            return original(diagnostics)

        with patch.object(scan, "finish", side_effect=hold_finish):
            try:
                response = self.client.post(f"/api/live/{job}/finish", headers={"Prefer": "respond-async"})
                self.assertEqual(response.status_code, 202)
                self.assertTrue(entered.wait(2))
                self.assertEqual(self.client.get(f"/api/jobs/{job}").get_json()["status"], "processing")
            finally:
                release.set()
                server.executor.submit(lambda: None).result(timeout=10)
        complete = self.client.get(f"/api/jobs/{job}").get_json()
        self.assertEqual(complete["status"], "complete")
        self.assertFalse(complete["result"]["provisional"])

    def test_disconnected_scan_is_expired(self):
        old = self.start()
        server.live_sessions[old].last_received -= 21
        new = self.start()
        self.assertNotEqual(old, new)
        self.assertNotIn(old, server.live_sessions)
        self.assertEqual(server.jobs[old]["status"], "error")

    def test_finishing_without_vertical_travel_returns_incomplete(self):
        job = self.start()
        frame = np.full((360, 640, 3), 35, np.uint8)
        self.send(job, frame)
        self.send(job, frame)
        response = self.client.post(f"/api/live/{job}/finish")
        self.assertEqual(response.status_code, 200)
        result = response.get_json()["result"]
        self.assertEqual(result["tracking_status"], "incomplete")
        self.assertTrue(any("Recount" in warning for warning in result["warnings"]))

    def test_finishing_with_uncovered_panorama_rows_returns_incomplete(self):
        rng = np.random.default_rng(33)
        world = rng.integers(20, 230, (510, 640, 3), dtype=np.uint8)
        with patch("live.time.monotonic", return_value=10), patch("live.estimate_motion", return_value=(150., True)):
            job = self.start()
            for offset in (150, 0):
                self.assertEqual(self.send(job, world[offset:offset+360]).status_code, 200)
            response = self.client.post(f"/api/live/{job}/finish")
        self.assertEqual(response.status_code, 200)
        result = response.get_json()["result"]
        self.assertEqual(result["tracking_status"], "incomplete")
        self.assertEqual(result["uncovered_panorama_rows"], 69)
        self.assertTrue(any("missing rows" in warning for warning in result["warnings"]))

    def test_live_report_keeps_browser_frames_separate_from_request_delays(self):
        world = np.random.default_rng(47).integers(20, 230, (415, 640, 3), dtype=np.uint8)
        diagnostics = {"method": "video_frame_callback", "requests": 4, "slow_requests": 1,
                       "max_request_ms": 320, "missed_presented_frames": 1, "repeated_frames": 0,
                       "skipped_while_busy": 1, "skipped_for_rate_limit": 0,
                       "long_source_gaps": 0, "max_source_gap_ms": 66,
                       "jpeg_encoding_ms": {"samples": 4, "mean": 5, "p95": 8, "max": 9},
                       "upload_queue_ms": {"samples": 4, "mean": 2, "p95": 3, "max": 3},
                       "request_round_trip_ms": {"samples": 4, "mean": 89, "p95": 275, "max": 320}}
        with patch("live.time.monotonic", return_value=10) as clock, patch("live.estimate_motion", return_value=(55., True)):
            job = self.start()
            first = {"id": 10, "clock": "camera_capture", "timestamp_ms": 1000, "presentation_ms": 1010}
            self.assertEqual(self.send(job, world[55:], first).status_code, 200)
            duplicate = self.send(job, world[55:], first).get_json()
            self.assertTrue(duplicate["duplicate_frame"])
            repeated = self.send(job, world[55:], {**first, "id": 11, "presentation_ms": 1043}).get_json()
            self.assertTrue(repeated["duplicate_frame"])
            self.assertEqual(repeated["received_frames"], 1)
            clock.return_value = 10.32
            last = {**first, "id": 14, "timestamp_ms": 1132, "presentation_ms": 1142}
            self.assertEqual(self.send(job, world[:360], last).status_code, 200)
            response = self.client.post(f"/api/live/{job}/finish", json={"capture_diagnostics": diagnostics})
        self.assertEqual(response.status_code, 200, response.get_json())
        result = response.get_json()["result"]
        self.assertEqual(result["tracking_status"], "tracking_ok")
        self.assertEqual(result["sampled_frames"], 2)
        self.assertEqual(result["browser_frames"], [first, last])
        self.assertEqual(result["duplicate_frame_requests"], 2)
        self.assertEqual(result["skipped_frame_ids"], 3)
        self.assertEqual(result["largest_browser_sample_interval_seconds"], .132)
        self.assertEqual(result["largest_frame_interval_seconds"], .32)
        self.assertEqual(result["capture_diagnostics"], diagnostics)
        timings = result["processing_timings_ms"]
        for stage in ("request_body_read", "server_frame_total", "jpeg_decode_and_resize", "avi_write"):
            self.assertEqual(timings[stage]["samples"], 2)
            self.assertGreaterEqual(timings[stage]["max"], timings[stage]["p95"])
        self.assertEqual(timings["motion_estimation"]["samples"], 1)
        saved = json.loads((server.DATA / job / "result.json").read_text())
        self.assertEqual(saved["browser_frames"], [first, last])
        self.assertEqual(saved["capture_diagnostics"], diagnostics)
        self.assertEqual(saved["processing_timings_ms"], timings)

    def test_browser_capture_gap_during_movement_is_unreliable(self):
        world = np.random.default_rng(48).integers(20, 230, (415, 640, 3), dtype=np.uint8)
        with patch("live.time.monotonic", return_value=10) as clock, patch("live.estimate_motion", return_value=(55., True)):
            job = self.start()
            first = {"id": 1, "clock": "media_time", "timestamp_ms": 3000, "presentation_ms": 1020}
            self.assertEqual(self.send(job, world[55:], first).status_code, 200)
            clock.return_value = 10.05
            last = {"id": 2, "clock": "presentation", "timestamp_ms": 1340, "presentation_ms": 1340}
            self.assertEqual(self.send(job, world[:360], last).status_code, 200)
            response = self.client.post(f"/api/live/{job}/finish")
        self.assertEqual(response.status_code, 200)
        result = response.get_json()["result"]
        self.assertEqual(result["tracking_status"], "unreliable")
        self.assertEqual(result["largest_browser_sample_interval_seconds"], .32)
        self.assertEqual(result["largest_frame_interval_seconds"], .05)

    def test_invalid_frame_timing_leaves_scan_available(self):
        job = self.start()
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        timing = {"id": 1, "clock": "media_time", "timestamp_ms": 1000, "presentation_ms": 1010}
        self.assertEqual(self.send(job, frame, {**timing, "timestamp_ms": float("inf")}).status_code, 400)
        self.assertEqual(self.send(job, frame, timing).status_code, 200)
        self.assertEqual(self.send(job, frame, {**timing, "id": 2, "timestamp_ms": 990}).status_code, 400)
        self.assertEqual(len(server.live_sessions[job].times), 1)

    def test_cross_origin_live_access_rejected(self):
        response = self.client.post("/api/live/start", json={}, headers={"Origin": "https://example.com"})
        self.assertEqual(response.status_code, 403)

    def test_finish_failure_releases_camera_session(self):
        job = self.start()
        frame = np.full((360, 640, 3), 35, np.uint8)
        self.send(job, frame)
        self.send(job, frame)
        scan = server.live_sessions[job]
        with patch.object(scan, "snapshot", side_effect=RuntimeError("simulated render failure")):
            with self.assertLogs(level="ERROR"):
                response = self.client.post(f"/api/live/{job}/finish")
        self.assertEqual(response.status_code, 500)
        self.assertTrue(scan.closed)
        self.assertNotIn(job, server.live_sessions)
        self.assertEqual(server.jobs[job]["status"], "error")
        self.start()


if __name__ == "__main__":
    unittest.main()
