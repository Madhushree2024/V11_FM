import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from counter import Settings, count_video, detect_edges
from functools import partial
from live import LiveScan

# Grey-level recovery paths are tested in legacy mode; black/white mode is tested in test_binary_threshold.py.
Settings = partial(Settings, binary_mode=False, min_gap=35, line_ratio=0.0, left=31.25, right=68.75)


class ThickRimTests(unittest.TestCase):
    def detect(self, image, scale=.5):
        return detect_edges(image, Settings(), scale)[0]

    @staticmethod
    def broad_stack(dim=False, irregular=False):
        image = np.full((300, 360, 3), 35, np.uint8)
        for center in (55, 145, 235):
            for x in range(360):
                y = center + (round(9*np.sin(x/32)) if irregular else 0)
                image[y:y+24, x] = 105 if dim else 245
        return image

    def test_thick_dim_rims_are_recovered(self):
        self.assertEqual(len(self.detect(self.broad_stack(dim=True))), 3)

    def test_thick_wavy_rims_are_recovered(self):
        self.assertEqual(len(self.detect(self.broad_stack(dim=True, irregular=True))), 3)

    def test_surface_streaks_inside_one_thick_rim_are_not_extra_plates(self):
        image = np.full((220, 360, 3), 35, np.uint8)
        image[40:84] = 245
        image[52:72] = 160  # surface grain, not a dark separating gap
        image[140:147] = 255
        peaks = self.detect(image)
        self.assertEqual(len(peaks), 2, peaks)
        self.assertTrue(40 <= peaks[0] < 84)

    def test_very_broad_rim_with_internal_streaks_is_one_plate(self):
        image = np.full((220, 360, 3), 35, np.uint8)
        image[40:98] = 245
        image[53:82] = 160
        self.assertEqual(len(self.detect(image)), 1)

    def test_tiny_shallow_surface_groove_does_not_split_one_rim(self):
        image = np.full((220, 360, 3), 35, np.uint8)
        image[40:70] = 245
        image[55:56] = 70
        self.assertEqual(len(self.detect(image)), 1)

    def test_one_pixel_true_dark_gap_keeps_two_rims_separate(self):
        image = np.full((220, 360, 3), 35, np.uint8)
        image[40:46] = 245
        image[47:53] = 245
        self.assertEqual(len(self.detect(image)), 2)

    def test_two_rims_with_a_dark_gap_remain_separate(self):
        image = np.full((220, 360, 3), 35, np.uint8)
        image[50:57] = 245
        image[62:69] = 245
        self.assertEqual(len(self.detect(image)), 2)

    def test_two_rims_with_gray_gap_remain_separate(self):
        image = np.full((220, 360, 3), 35, np.uint8)
        image[50:57] = 245
        image[57:62] = 85
        image[62:69] = 245
        self.assertEqual(len(self.detect(image)), 2)

    def test_narrow_vertical_bridge_does_not_merge_two_real_rims(self):
        image = np.full((220, 360, 3), 35, np.uint8)
        image[50:57] = 245
        image[70:77] = 245
        image[57:70, 180:183] = 245
        self.assertEqual(len(self.detect(image)), 2)

    def test_broad_one_sided_reflection_is_not_recovered(self):
        image = self.broad_stack(dim=True)
        image[100:120, 90:360] = 150
        self.assertEqual(len(self.detect(image)), 3)

    def test_mixed_thin_and_thick_rims_are_not_duplicated(self):
        image = self.broad_stack(dim=True, irregular=True)
        image[105:107] = 255
        image[195:198] = 90
        self.assertEqual(len(self.detect(image)), 5)

    def test_broad_rim_crossing_processing_boundary_is_one_plate(self):
        image = np.full((1100, 360, 3), 35, np.uint8)
        image[500:526] = 100
        self.assertEqual(len(self.detect(image)), 1)

    @staticmethod
    def moving_stack():
        rng = np.random.default_rng(89)
        world = rng.integers(20, 65, (1000, 640), dtype=np.uint8)
        for center in range(150, 851, 50):
            for x in range(180, 460):
                y = center + round(4*np.sin(x/35))
                world[y:y+18, x] = 120
                world[y+6:y+10, x] = 85
        # Keep sampled jumps below half the rim spacing to isolate detection
        # from the separate repeated-pattern motion-aliasing limitation.
        offsets = list(range(600, -1, -10)) + list(range(10, 601, 10))
        return [cv2.cvtColor(world[y:y+360], cv2.COLOR_GRAY2BGR) for y in offsets]

    def test_file_scan_counts_thick_textured_rims_once(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'thick.avi'
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'),10,(640,360))
            self.assertTrue(writer.isOpened())
            try:
                for frame in self.moving_stack():
                    writer.write(frame)
            finally:
                writer.release()
            result = count_video(path, Path(directory)/'out', Settings())
            self.assertEqual(result['count'],15)
            self.assertEqual(result['detector_version'],'2.5')

    def test_live_scan_counts_thick_textured_rims_once(self):
        with tempfile.TemporaryDirectory() as directory:
            scan = LiveScan(directory, Settings())
            try:
                for frame in self.moving_stack()[::2]:
                    ok, encoded = cv2.imencode('.jpg',frame)
                    self.assertTrue(ok)
                    scan.add_frame(encoded.tobytes())
                self.assertEqual(scan.finish()['count'],15)
            finally:
                scan.close()


if __name__=='__main__':
    unittest.main()
