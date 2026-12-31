import tempfile
import unittest
from pathlib import Path

import cv2

import numpy as np

from counter import Settings, count_video, detect_edges, render_scan, rim_line_votes
from functools import partial
from live import LiveScan

# Grey-level recovery paths are tested in legacy mode; black/white mode is tested in test_binary_threshold.py.
Settings = partial(Settings, binary_mode=False, min_gap=35, line_ratio=0.0, left=31.25, right=68.75)


class AdaptiveRimTests(unittest.TestCase):
    @staticmethod
    def stack(kind):
        image = np.full((260, 360, 3), 40, np.uint8)
        centers = (50, 125, 200)
        for center in centers:
            for x in range(360):
                row = center
                value, thickness = 255, 7
                if kind == 'dim':
                    value, thickness = 70, 3
                elif kind == 'thin':
                    thickness = 1
                elif kind == 'irregular':
                    row += round(12 * np.sin(x / 35) + 10 * ((x-180)/180)**2)
                    value, thickness = 110, 2
                elif kind == 'glossy':
                    row += round(7 * np.sin(x / 45))
                    value, thickness = (65 if x % 90 < 65 else 245), 2
                elif kind == 'interrupted':
                    value, thickness = (40 if x % 45 < 3 else 95), 2
                image[row:row+thickness, x] = value
        return image, centers

    def check_stack(self, kind):
        image, centers = self.stack(kind)
        peaks, _ = detect_edges(image, Settings(), .5)
        self.assertEqual(len(peaks), len(centers), (kind, peaks))
        for peak, center in zip(peaks, centers):
            self.assertLess(abs(int(peak)-center), 16)

    def test_dim_rims_below_absolute_brightness_threshold(self):
        self.check_stack('dim')

    def test_single_pixel_rims(self):
        self.check_stack('thin')

    def test_irregular_curved_rims(self):
        self.check_stack('irregular')

    def test_glossy_rims_with_long_dim_sections(self):
        self.check_stack('glossy')

    def test_small_interruptions_in_dim_rim(self):
        self.check_stack('interrupted')

    def test_bright_rims_are_not_counted_twice(self):
        self.check_stack('bright')

    def test_local_and_one_sided_dim_reflections_are_rejected(self):
        for start, end in ((120, 240), (90, 360), (0, 270)):
            image, _ = self.stack('bright')
            image[85:88, start:end] = 100
            peaks, _ = detect_edges(image, Settings(), .5)
            self.assertEqual(len(peaks), 3, (start, end, peaks))

    def test_uniform_surface_and_vertical_highlight_are_rejected(self):
        image = np.full((260, 360, 3), 80, np.uint8)
        image[:, 165:195] = 180
        peaks, _ = detect_edges(image, Settings(), .5)
        self.assertEqual(len(peaks), 0)

    def test_dim_curved_rims_on_textured_background(self):
        for noise in (5, 15, 30):
            rng = np.random.default_rng(94)
            image = np.clip(rng.normal(45, noise, (260, 360, 3)), 0, 255).astype(np.uint8)
            for center in (50, 125, 200):
                for x in range(360):
                    row = center + round(7 * np.sin(x / 45))
                    image[row:row+3, x] = 100
            peaks, _ = detect_edges(image, Settings(), .5)
            self.assertEqual(len(peaks), 3, (noise, peaks))

    def test_texture_without_rims_does_not_create_plates(self):
        rng = np.random.default_rng(94)
        image = rng.integers(15, 110, (260, 360, 3), dtype=np.uint8)
        peaks, _ = detect_edges(image, Settings(), .5)
        self.assertEqual(len(peaks), 0)

    @staticmethod
    def moving_dim_stack():
        rng = np.random.default_rng(73)
        world = rng.integers(20, 70, (1000, 640), dtype=np.uint8)
        for center in range(150, 851, 50):
            for x in range(180, 460):
                row = center + round(5 * np.sin(x / 35))
                world[row:row+3, x] = 100 if x % 90 < 65 else 180
        offsets = list(range(600, -1, -20)) + list(range(20, 601, 20))
        return [cv2.cvtColor(world[y:y+360], cv2.COLOR_GRAY2BGR) for y in offsets]

    def test_upload_pipeline_counts_dim_glossy_irregular_rims(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'dim.avi'
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), 10, (640, 360))
            self.assertTrue(writer.isOpened())
            try:
                for frame in self.moving_dim_stack():
                    writer.write(frame)
            finally:
                writer.release()
            result = count_video(path, Path(directory) / 'out', Settings())
            self.assertEqual(result['count'], 15)
            self.assertEqual(result['detector_version'], '2.5')

    def test_live_pipeline_counts_dim_glossy_irregular_rims(self):
        with tempfile.TemporaryDirectory() as directory:
            scan = LiveScan(directory, Settings())
            try:
                for frame in self.moving_dim_stack()[::2]:
                    ok, encoded = cv2.imencode('.jpg', frame)
                    self.assertTrue(ok)
                    scan.add_frame(encoded.tobytes())
                self.assertEqual(scan.finish()['count'], 15)
            finally:
                scan.close()

    def test_live_tracing_rejects_grain_between_dim_rims(self):
        with tempfile.TemporaryDirectory() as directory:
            scan = LiveScan(directory, Settings(rim_tracing=True, min_gap=21, line_ratio=.2),
                            preview_enabled=False)
            try:
                for frame in self.moving_dim_stack()[::2]:
                    ok, encoded = cv2.imencode(".jpg", frame)
                    self.assertTrue(ok)
                    scan.add_frame(encoded.tobytes())
                result = scan.finish()
                self.assertEqual(result["count"], 15, result["edge_rows"])
                self.assertEqual(len(result["rim_paths"]), 15)
            finally:
                scan.close()

    def test_one_line_peak_cannot_support_two_candidates(self):
        image = np.full((120, 200, 3), 40, np.uint8)
        image[59:62] = 240
        settings = Settings(min_gap=21)
        self.assertEqual(rim_line_votes(image, [60, 66], 0., settings, .5), [10, 0])
        image[65:68] = 210
        self.assertEqual(rim_line_votes(image, [60, 66], 0., settings, .5), [10, 10])

    def test_final_count_recovers_dim_rim_and_ignores_bright_surface_split(self):
        background = np.full((240, 376, 3), 40, np.uint8)
        for row in (30, 65, 100, 135, 170):
            background[row:row + 8] = 245
        dim_rim = background.copy()
        dim_rim[100:108] = 115
        split_surface = background.copy()
        split_surface[100:119] = 245
        split_surface[107:112] = 210
        for image, fixed_count in ((dim_rim, 4), (split_surface, 5)):
            with self.subTest(fixed_count=fixed_count), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                info = {'width': 960, 'height': 240}
                for mode, expected in ((True, fixed_count), (False, 5)):
                    output = root / str(mode)
                    output.mkdir()
                    result = render_scan(root, [0.], [0.], [True], info,
                                         Settings(min_gap=21, line_ratio=.2, binary_mode=mode),
                                         output, 'synthetic', panorama=image.copy(), endpoint=0)
                    self.assertEqual(result['count'], expected, result['edge_rows'])

    def test_dim_irregular_rim_crossing_processing_boundary(self):
        image = np.full((1100, 360, 3), 40, np.uint8)
        for center in (100, 512, 900):
            for x in range(360):
                row = center + round(7 * np.sin(x / 45))
                image[row:row+2, x] = 90
        peaks, _ = detect_edges(image, Settings(), .5)
        self.assertEqual(len(peaks), 3)

    def test_unfilled_panorama_border_does_not_become_a_rim(self):
        rng = np.random.default_rng(23)
        for reverse in (False, True):
            image = rng.integers(25, 100, (300, 360, 3), dtype=np.uint8)
            image[-3:] = 0
            if reverse:
                image = image[::-1].copy()
            peaks, _ = detect_edges(image, Settings(), .5)
            self.assertEqual(len(peaks), 0, peaks)

    def test_higher_required_contrast_can_reject_weak_rims(self):
        image, _ = self.stack('dim')
        peaks, _ = detect_edges(image, Settings(prominence=.6), .5)
        self.assertEqual(len(peaks), 0)


if __name__ == '__main__':
    unittest.main()
