"""Behavioral checks using generated videos with independently known rim counts."""
import io
import re
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import cv2
import numpy as np

import os as _os
import tempfile as _tempfile
_os.environ.setdefault('ERRORS_DIR', _tempfile.mkdtemp())
_os.environ.setdefault('SCAN_LOG', _os.path.join(_os.environ['ERRORS_DIR'], 'scan_log.csv'))
import app as server
from counter import Settings, count_video, detect_edges


def make_scan(path, return_scan=True, reverse=False, blank=False):
    rng = np.random.default_rng(21)
    # Exactly fifteen bright rims at known world coordinates, with dark texture
    # for tracking. Both ends fit within the union of the moving camera views.
    world = rng.integers(15, 110, (1000, 640), dtype=np.uint8)
    if blank:
        world[:] = 25
    else:
        for y in range(150, 851, 50):
            world[y:y+7, 180:460] = 255
    offsets = list(range(600, -1, -10))
    if reverse:
        offsets.reverse()
    if return_scan:
        offsets += offsets[-2::-1]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (640, 360))
    if not writer.isOpened():
        raise RuntimeError("MJPG encoder unavailable for test fixture")
    try:
        for offset in offsets:
            writer.write(cv2.cvtColor(world[offset:offset+360], cv2.COLOR_GRAY2BGR))
    finally:
        writer.release()


class CounterTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_scan_and_return_count_each_rim_once(self):
        path = self.root / "return.avi"
        make_scan(path)
        result = count_video(path, self.root / "out")
        self.assertEqual(result["count"], 15)
        self.assertTrue((self.root / "out" / "numbered.jpg").is_file())
        self.assertLess(result["scan_end_seconds"], result["video"]["duration"] * .7)

    def test_opposite_scan_direction(self):
        path = self.root / "opposite.avi"
        make_scan(path, reverse=True)
        self.assertEqual(count_video(path, self.root / "out")["count"], 15)

    def test_blank_video_reports_no_rims(self):
        path = self.root / "blank.avi"
        make_scan(path, blank=True)
        result = count_video(path, self.root / "out")
        self.assertEqual(result["count"], 0)
        self.assertTrue(any("No clear" in w for w in result["warnings"]))

    def test_invalid_crop_rejected(self):
        with self.assertRaises(ValueError):
            Settings(left=70, right=20).validate()

    def test_unreadable_input_rejected(self):
        with self.assertRaises(ValueError):
            count_video(self.root / "missing.mp4", self.root / "out")


class UploadTests(unittest.TestCase):
    def setUp(self):
        self.client = server.app.test_client()

    def test_home_and_assets(self):
        self.assertEqual(self.client.get("/").status_code, 200)
        with self.client.get("/static/app.js") as response:
            self.assertEqual(response.status_code, 200)

    def test_local_page_and_scripts_are_not_cached(self):
        for url in ('/', '/static/app.js', '/static/camera.js', '/static/hardware.js'):
            with self.client.get(url) as response:
                self.assertIn('no-store',response.headers['Cache-Control'])

    def test_script_url_changes_with_its_content(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'static').mkdir()
            for name in ('app.js','camera.js','hardware.js','zoom.js','viewers.js','style.css'):
                (root/'static'/name).write_text('first version')
            with patch.object(server,'ROOT',root):
                before=self.client.get('/').get_data(as_text=True)
                (root/'static'/'camera.js').write_text('fixed version')
                after=self.client.get('/').get_data(as_text=True)
            pattern=r'/static/camera\.js\?v=([a-f0-9]+)'
            self.assertNotEqual(re.search(pattern,before)[1],re.search(pattern,after)[1])

    def test_missing_or_unsupported_upload(self):
        self.assertEqual(self.client.post("/api/upload").status_code, 400)
        response = self.client.post("/api/upload", data={"video": (io.BytesIO(b"x"), "file.txt")})
        self.assertEqual(response.status_code, 400)

    def test_invalid_video_upload(self):
        response = self.client.post("/api/upload", data={"video": (io.BytesIO(b"not a video"), "clip.mp4")})
        self.assertEqual(response.status_code, 400)

    def test_invalid_image_upload(self):
        response = self.client.post("/api/upload", data={"image": (io.BytesIO(b"not an image"), "stack.png")})
        self.assertEqual(response.status_code, 400)

    def test_uploaded_image_can_be_cropped_recounted_and_saved_automatically(self):
        image = np.full((600, 1440, 3), 35, dtype=np.uint8)
        for row in (100, 210, 320, 430):
            image[row:row + 12, 290:1150] = 245
        image[500:512, :190] = 245
        ok, encoded = cv2.imencode(".png", image)
        self.assertTrue(ok)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            data.mkdir()
            errors = root / "errors"
            log = errors / "scan_log.csv"
            with (patch.object(server, "DATA", data), patch.object(server, "ERRORS", errors),
                  patch.object(server, "SCAN_LOG", log), patch.dict(server.jobs, clear=True),
                  patch.object(server.executor, "submit", side_effect=lambda fn, *args: fn(*args))):
                upload = self.client.post("/api/upload", data={
                    "image": (io.BytesIO(encoded.tobytes()), "preview.jpg"),
                })
                self.assertEqual(upload.status_code, 200, upload.get_json())
                body = upload.get_json()
                self.assertEqual(body["image"], {"width": 1440, "height": 600})
                with self.client.get(body["preview"]) as preview:
                    self.assertEqual(preview.status_code, 200)
                job = body["id"]
                for mode, expected in (
                    ({"rim_tracing": True, "binary_mode": False}, 4),
                    ({"rim_tracing": False, "binary_mode": True, "threshold": 250}, 0),
                ):
                    response = self.client.post(f"/api/jobs/{job}/count", json={"left": 20, "right": 80, **mode})
                    self.assertEqual(response.status_code, 200, response.get_json())
                    result = self.client.get(f"/api/jobs/{job}").get_json()["result"]
                    self.assertEqual(result["count"], expected)
                    self.assertEqual(result["capture_mode"], "still_image")
                    self.assertEqual(result["hires_scale"], 1.5)
                    self.assertTrue((errors / f"25- error {expected}.jpg").is_file())
                    self.assertTrue((errors / f"25- error {expected}.json").is_file())
                self.assertEqual(self.client.get("/api/scan-stats").get_json()["total"], 2)

    def test_cross_origin_submission_rejected(self):
        response = self.client.post("/api/upload", headers={"Origin": "https://example.com"})
        self.assertEqual(response.status_code, 403)

    def test_missing_session_and_unsafe_download(self):
        self.assertEqual(self.client.get("/api/jobs/missing").status_code, 404)
        self.assertEqual(self.client.get("/files/not-a-uuid/result.json").status_code, 404)


class RimDetectionTests(unittest.TestCase):
    def test_wide_one_sided_reflection_is_not_a_plate(self):
        for side in ("left", "right"):
            with self.subTest(side=side):
                image = np.full((220, 360, 3), 35, dtype=np.uint8)
                for row in (40, 110, 180):
                    image[row:row+7] = 255
                # Wide enough to pass the old 65% width test, but confined to
                # one side of a plate face rather than spanning the stack.
                columns = slice(90, 360) if side == "right" else slice(0, 270)
                image[74:82, columns] = 240
                peaks, _ = detect_edges(image, Settings(), .5)
                self.assertEqual(len(peaks), 3)
                self.assertFalse(any(70 <= row <= 85 for row in peaks))

    def test_dim_break_in_one_rim_preserves_the_plate(self):
        image = np.full((220, 360, 3), 35, dtype=np.uint8)
        for row in (40, 110, 180):
            image[row:row+7] = 255
        # One physical rim has a dim break, leaving two bright components
        # that are each too narrow to pass connected-band validation.
        image[110:117, 180:182] = 180
        peaks, _ = detect_edges(image, Settings(), .5)
        self.assertEqual(len(peaks), 3)
        self.assertTrue(any(110 <= row <= 117 for row in peaks))

    @staticmethod
    def textured_end_plate():
        image = np.full((430, 360, 3), 35, dtype=np.uint8)
        for x in range(360):
            bottom = 240 + round((180-x) * .1)
            image[25:bottom-7, x] = 170
            for y in range(50, 211, 25):
                image[y:y+5, x] = 235
            # Narrow bright bridges make the grain and rim one connected
            # component, as in video 4's illuminated top plate.
            if x % 40 < 3:
                image[50:bottom, x] = 235
            image[bottom-7:bottom, x] = 255
        for row in (310, 370):
            image[row:row+7] = 255
        return image

    def test_textured_top_surface_counts_outer_rim_once(self):
        peaks, _ = detect_edges(self.textured_end_plate(), Settings(), .5)
        self.assertEqual(len(peaks), 3)
        self.assertTrue(230 <= peaks[0] <= 245)
        self.assertFalse(any(40 < row < 215 for row in peaks))

    def test_textured_bottom_surface_counts_outer_rim_once(self):
        image = np.flipud(self.textured_end_plate()).copy()
        peaks, _ = detect_edges(image, Settings(), .5)
        self.assertEqual(len(peaks), 3)
        self.assertTrue(180 <= peaks[-1] <= 200)

    def test_connected_interior_rims_are_not_collapsed(self):
        image = np.full((400, 360, 3), 35, dtype=np.uint8)
        for row in (20, 60, 120, 180, 240, 350):
            image[row:row+7] = 255
        image[60:247, 180:183] = 255
        peaks, _ = detect_edges(image, Settings(), .5)
        self.assertEqual(len(peaks), 6)

    def test_bright_surface_patch_is_not_a_plate(self):
        image = np.full((220, 360, 3), 50, dtype=np.uint8)
        for row in (40, 110, 180):
            image[row:row+7] = 255
        # A glare patch is bright enough for the old central-profile detector,
        # but does not continue across the stack like a real rim.
        image[74:82, 120:240] = 240
        peaks, _ = detect_edges(image, Settings(), .5)
        self.assertEqual(len(peaks), 3)
        self.assertTrue(all(min(abs(peaks-row)) < 8 for row in (40, 110, 180)))

    def test_independent_curved_rims_survive_profile_overlap(self):
        image = np.full((180, 360, 3), 50, dtype=np.uint8)
        for x in range(360):
            curve = 65 + round(25 * ((x-180)/180)**2)
            for offset in (0, 14):
                image[curve+offset:curve+offset+5, x] = 255
        peaks, _ = detect_edges(image, Settings(), .5)
        self.assertEqual(len(peaks), 2)
        self.assertGreater(peaks[1]-peaks[0], 8)


if __name__ == "__main__":
    unittest.main()
