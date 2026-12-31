import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools' / 'stress'))

import counter
from counter import Settings, detect_edges, normalize_exposure
from functools import partial
from gen import make

# The synthetic stacks here were written for these settings (not the app defaults).
Settings = partial(Settings, threshold=128, min_gap=35, line_ratio=0.0)


class RobustnessTests(unittest.TestCase):
    def test_bright_image_is_not_changed_by_exposure_lift(self):
        image, _ = make(8, thick=14, pitch=36, bright=252, noise=0)
        self.assertTrue(np.array_equal(normalize_exposure(image), image))

    def test_dim_image_is_lifted(self):
        image, _ = make(8, thick=8, pitch=36, bright=90)
        lifted = normalize_exposure(image)
        self.assertGreater(float(lifted.max()), float(image.max()) * 2)

    def test_tilted_thin_and_tight_stacks_count_exactly(self):
        for kw in (dict(thick=4, pitch=36, tilt=.12), dict(thick=8, pitch=20, seam=4, tilt=.12),
                   dict(thick=3, pitch=30, bright=140, tilt=-.15), dict(thick=2, pitch=36)):
            for seed, n in enumerate((8, 15)):
                image, n = make(n, seed=seed, **kw)
                self.assertEqual(len(detect_edges(image, Settings(binary_mode=False), .5)[0]), n, kw)

    def test_retry_keeps_the_best_tracked_pass(self):
        def fake(path, output, settings, progress, info):
            reliability = {5.: .4, 10.: .8, 15.: .9}[settings.sample_fps]
            return {'count': int(settings.sample_fps), 'tracking_reliability': reliability}
        with mock.patch.object(counter, '_count_pass', fake), \
                mock.patch.object(counter, 'metadata', return_value=({'duration': 5, 'fps': 30.}, None)):
            import tempfile
            with tempfile.TemporaryDirectory() as d:
                result = counter.count_video('x.mp4', d)
        self.assertEqual(result['count'], 15)

    def test_good_tracking_does_not_retry(self):
        calls = []
        def fake(path, output, settings, progress, info):
            calls.append(settings.sample_fps)
            return {'count': 3, 'tracking_reliability': .95}
        with mock.patch.object(counter, '_count_pass', fake), \
                mock.patch.object(counter, 'metadata', return_value=({'duration': 5, 'fps': 30.}, None)):
            import tempfile
            with tempfile.TemporaryDirectory() as d:
                counter.count_video('x.mp4', d)
        self.assertEqual(calls, [5.])

    def test_merged_thick_band_and_close_rims_are_flagged(self):
        image, _ = make(8, thick=8, pitch=36)
        rows = (120 + np.arange(8) * 36).tolist()
        self.assertEqual(counter.rim_confidence(image, rows, 0., Settings(), .5), [])
        close = rows[:3] + [rows[3] + 14] + rows[4:]
        self.assertTrue({4, 5} <= set(counter.rim_confidence(image, close, 0., Settings(), .5)))

    def test_hires_view_matches_working_view_and_is_skipped_for_small_video(self):
        import tempfile, cv2
        image, n = make(8, thick=8, pitch=36)
        rows = (120 + np.arange(8) * 36).tolist()
        h, w = 1080, 1920
        # Build a small moving clip: a tall stack image scrolled past the camera.
        tall = cv2.resize(image, (w, int(image.shape[0] * w / image.shape[1])), interpolation=cv2.INTER_LINEAR)
        with tempfile.TemporaryDirectory() as d:
            path = str(Path(d) / 'scan.mp4')
            writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), 30, (w, h))
            for i in range(90):
                top = min(i * 6, tall.shape[0] - h)
                writer.write(tall[top:top + h])
            writer.release()
            result = counter.count_video(path, d)
            self.assertIsNotNone(result['hires_scale'])
            hi = cv2.imread(str(Path(d) / 'numbered_hires.jpg'))
            work = cv2.imread(str(Path(d) / 'numbered.jpg'))
            self.assertAlmostEqual(hi.shape[0] / work.shape[0], result['hires_scale'], delta=.05)
            small = str(Path(d) / 'small.mp4')
            writer = cv2.VideoWriter(small, cv2.VideoWriter_fourcc(*'mp4v'), 30, (640, 360))
            for i in range(30):
                writer.write(cv2.resize(tall[i * 6:i * 6 + h], (640, 360)))
            writer.release()
            small_result = counter.count_video(small, str(Path(d) / 'small'))
            self.assertIsNone(small_result['hires_scale'])
            self.assertFalse((Path(d) / 'small' / 'numbered_hires.jpg').exists())

    def test_live_scan_keeps_a_full_resolution_view_only_for_large_frames(self):
        import tempfile, cv2
        from live import LiveScan
        image, n = make(8, thick=8, pitch=36)
        tall = cv2.resize(image, (1920, int(image.shape[0] * 1920 / image.shape[1])), interpolation=cv2.INTER_LINEAR)
        for size, expect in (((1920, 1080), True), ((640, 360), False)):
            with tempfile.TemporaryDirectory() as d:
                scan = LiveScan(Path(d) / 'scan', replay=True)
                for i in range(80):
                    top = min(i * 6, tall.shape[0] - 1080)
                    frame = tall[top:top + 1080]
                    if size != (1920, 1080):
                        frame = cv2.resize(frame, size)
                    scan.add_frame(frame, None, received_at=i / 30)
                result = scan.finish()
                self.assertEqual(result['hires_scale'] is not None, expect)
                files = {p.name for p in (Path(d) / 'scan').iterdir()}
                self.assertEqual('numbered_hires.jpg' in files, expect)
                if expect:
                    hi = cv2.imread(str(Path(d) / 'scan' / 'numbered_hires.jpg'))
                    work = cv2.imread(str(Path(d) / 'scan' / 'numbered.jpg'))
                    self.assertAlmostEqual(hi.shape[0] / work.shape[0], result['hires_scale'], delta=.05)

    def test_dim_rim_next_to_bright_rims_is_accepted_by_ratio(self):
        image = np.full((420, 360, 3), 8, dtype=np.uint8)
        for row in (60, 120, 180, 240, 300, 360):
            image[row:row + 12] = 245
        image[148:162] = 170           # a dim rim between two bright ones, with seams either side
        for dim in (0, 1):
            with self.subTest(dim=dim):
                test = image.copy()
                if not dim:
                    test[148:162] = 8
                expected = 6 + dim
                self.assertEqual(len(detect_edges(test, Settings(), .5)[0]), expected)

    def test_ratio_rule_does_not_accept_a_faint_or_one_sided_band(self):
        image = np.full((420, 360, 3), 8, dtype=np.uint8)
        for row in (60, 120, 180, 240, 300, 360):
            image[row:row + 12] = 245
        image[148:162] = 70            # too faint relative to the stack
        image[208:222, 120:360] = 170  # bright enough but does not reach the left side
        self.assertEqual(len(detect_edges(image, Settings(), .5)[0]), 6)

    def test_real_dim_rims_beside_bright_rims_are_counted(self):
        import cv2
        image = cv2.imread(str(Path(__file__).parent / 'fixtures' / 'dim_rims_next_to_bright.png'))
        self.assertEqual(len(detect_edges(image, Settings(binary_mode=False), .5)[0]), 6)
        # Adaptive grayscale now gates dim candidates in raw intensity units.
        from adaptive_ridges import RIDGE_CONFIG
        with mock.patch.dict(RIDGE_CONFIG, min_raw_intensity=160):
            self.assertEqual(len(detect_edges(image, Settings(binary_mode=False), .5)[0]), 4)

    def test_line_votes_support_full_rims_and_doubt_partial_ones(self):
        image = np.full((420, 360, 3), 8, dtype=np.uint8)
        for row in (60, 120, 180, 240, 300, 360):
            image[row:row + 12] = 245
        image[180:192, 120:] = 8          # rim at 180 only exists on the left third
        rows = [66, 126, 186, 246, 306, 366]
        votes = counter.rim_line_votes(image, rows, 0., Settings(), .5)
        self.assertEqual([votes[i] for i in (0, 1, 3, 4, 5)], [10] * 5)
        self.assertLessEqual(votes[2], 4)

    def test_line_agreement_setting_is_validated_and_defaults_to_2_of_10(self):
        self.assertEqual(counter.Settings().line_ratio, .2)
        with self.assertRaises(ValueError):
            Settings(line_ratio=1.5).validate()

    def test_line_agreement_leaves_out_weak_rims_only_when_asked(self):
        import tempfile, cv2
        image = np.full((520, 360, 3), 8, dtype=np.uint8)
        for row in (80, 160, 240, 320, 400):
            image[row:row + 12] = 245
        image[240:252, 110:] = 8            # supported by only the first third of the lines
        tall = cv2.resize(image, (1920, int(image.shape[0] * 1920 / 360)), interpolation=cv2.INTER_NEAREST)
        with tempfile.TemporaryDirectory() as d:
            path = str(Path(d) / 'scan.mp4')
            writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), 30, (1920, 1080))
            for i in range(90):
                top = min(i * 20, tall.shape[0] - 1080)
                writer.write(tall[top:top + 1080])
            writer.release()
            off = counter.count_video(path, str(Path(d) / 'a'), Settings(left=0, right=100))
            on = counter.count_video(path, str(Path(d) / 'b'), Settings(left=0, right=100, line_ratio=.6))
        self.assertEqual(off['rejected_rims'], [])
        self.assertEqual(len(off['line_votes']), off['count'])
        self.assertEqual(on['count'], off['count'] - len(on['rejected_rims']))


if __name__ == '__main__':
    unittest.main()
