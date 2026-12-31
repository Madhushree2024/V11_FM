"""Regression cases for raw strip tracing. No camera or controller required."""
import unittest
import tempfile
from pathlib import Path

import numpy as np

from counter import Settings, render_scan
from adaptive_ridges import adaptive_ridges


def sample():
    rng = np.random.default_rng(19)
    strip = rng.integers(9, 46, size=(400, 320), dtype=np.uint8)
    strip[30:39] = 206
    strip[76:86] = 218
    strip[120:172] = rng.integers(194, 224, (52, 320))
    strip[120:126] = 243
    strip[165:172] = 240
    strip[212:220] = 211
    strip[260:] = rng.integers(120, 135, (140, 320))
    return strip


class RidgeCases(unittest.TestCase):
    def test_bright_close_rim_with_wide_shoulders(self):
        from types import SimpleNamespace
        from adaptive_ridges import _narrow_camera_rim, LANES, RIDGE_CONFIG
        profiles = np.zeros((100, LANES))
        upper = SimpleNamespace(curve=np.full(LANES, 20.))
        lower = SimpleNamespace(curve=np.full(LANES, 78.))
        def detect():
            return _narrow_camera_rim(upper, lower, profiles, np.arange(LANES)*16,
                                      18, dict(RIDGE_CONFIG, min_raw_intensity=110), .2)
        profiles[20:45] = 60
        profiles[32:45] = 220
        fit = detect()
        self.assertTrue(fit.recovered and fit.weak)
        self.assertTrue(np.all(fit.curve - upper.curve >= 18))
        profiles[20:32] = 170
        self.assertIsNone(detect())
        profiles[20:32] = 0
        profiles[32:45] = 105
        self.assertIsNone(detect())

    def test_dark_outer_texture_keeps_isolated_dim_rim(self):
        from adaptive_ridges import _Fit, _reject_dark_texture, LANES
        profiles = np.zeros((300, LANES))
        fits = []
        for row, brightness, drop in [(20, 60, 40), (60, 200, 190), (100, 220, 200),
                                      (140, 200, 180), (180, 75, 70), (220, 80, 30)]:
            profiles[row] = brightness
            fits.append(_Fit(dict.fromkeys(range(LANES)), 1, 10, drop, 0., np.full(LANES, row)))
        self.assertEqual(_reject_dark_texture(fits, profiles, {}), fits[1:5])
        self.assertEqual(_reject_dark_texture(fits[:3], profiles, {}), fits[:3])

    def test_offset_seam_must_continue_across_most_columns(self):
        from adaptive_ridges import _Fit, _offset_seam, RIDGE_CONFIG
        fit = _Fit({}, 3000, 60, 200, 0., np.full(20, 70.), weak=True)
        profiles = np.zeros((150, 20))
        profiles[40:100] = 180
        profiles[52:55, :15] = 20
        def split():
            return _offset_seam(fit, None, None, profiles, np.arange(20)*18.,
                                18, 30, dict(RIDGE_CONFIG, min_raw_intensity=110), .5)
        upper, lower = split()
        self.assertTrue(np.all(lower.curve-upper.curve >= 18))
        profiles[52:55, 8:] = 180
        self.assertIsNone(split())

    def test_porous_highlight_needs_a_separating_valley(self):
        from adaptive_ridges import _Fit, _attached_highlight
        thin = _Fit(dict.fromkeys(range(16)), 880, 8, 70, 0., np.full(20, 30.), weak=True)
        thick = _Fit({}, 3900, 30, 220, 0., np.full(20, 62.), recovered=True)
        profiles = np.full((100, 20), 135.)
        def attached():
            return _attached_highlight(thin, [thick], profiles, 18, 110)
        self.assertTrue(attached())
        profiles[40:44] = 5
        self.assertFalse(attached())
        profiles[40:44] = 135
        thin.weak = False
        self.assertFalse(attached())

    def test_narrow_camera_rim_requires_support_and_dark_valleys(self):
        from types import SimpleNamespace
        from adaptive_ridges import _narrow_camera_rim, LANES, RIDGE_CONFIG
        profiles = np.zeros((100, LANES), np.float32)
        profiles[36:42] = 105
        upper = SimpleNamespace(curve=np.full(LANES, 20.))
        lower = SimpleNamespace(curve=np.full(LANES, 74.))
        cfg = dict(RIDGE_CONFIG, min_raw_intensity=110)
        def recover():
            return _narrow_camera_rim(upper, lower, profiles, np.arange(LANES)*16, 18, cfg, .7)
        fit = recover()
        self.assertTrue(fit.weak and fit.recovered)
        self.assertTrue(np.all(fit.curve - upper.curve >= 18))
        profiles[36:42, :8] = 0
        self.assertIsNone(recover())
        profiles[36:] = 105
        self.assertIsNone(recover())

    def trace(self, image, **config):
        return adaptive_ridges(image, Settings(binary_mode=False), .5, config=config)

    def test_wide_porous_band_is_centered_once_and_flagged(self):
        result = self.trace(sample())
        np.testing.assert_allclose([t.row for t in result], [34, 80, 146, 216], atol=3)
        self.assertTrue(result[2].uncertain)

    def test_dark_ridges_and_single_step(self):
        strip = np.full((330, 300), 8, np.uint8)
        strip[25:35] = 52
        strip[80:] = 156
        strip[120:127] = 169
        self.assertEqual(self.trace(strip), [])
        self.assertEqual(len(self.trace(strip, min_raw_intensity=45)), 1)

    def test_stronger_neighbor_survives_suppression(self):
        strip = np.full((200, 320), 20, np.uint8)
        strip[31:40] = 130
        strip[46:54] = 245
        strip[85:93] = 201
        result = self.trace(strip, min_line_separation=20)
        np.testing.assert_allclose([t.row for t in result], [50, 89], atol=1)

    def test_sloped_neighbors_keep_clearance(self):
        strip = np.full((200, 320), 14, np.uint8)
        for x in range(320):
            y = 50 + round(x * .055)
            strip[y:y+6, x] = 211
            strip[85:91, x] = 214
        result = self.trace(strip, min_line_separation=22)
        self.assertEqual(len(result), 2)
        for (_, top), (_, bottom) in zip(result[0].points, result[1].points):
            self.assertGreaterEqual(bottom - top, 22)

    def test_only_adaptive_grayscale_uses_upgraded_detector(self):
        image = np.repeat(sample()[:, :, None], 3, axis=2)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for settings in (Settings(binary_mode=False), Settings(), Settings(rim_tracing=True)):
                result = render_scan(root, [0.], [0.], [True], dict(width=960, height=len(image)),
                                     settings, root, 'synthetic', panorama=image.copy(), endpoint=0)
                adaptive = not settings.binary_mode and not settings.rim_tracing
                self.assertEqual("ridge_details" in result, adaptive)
                if adaptive:
                    self.assertEqual(result["count"], 4)
                    self.assertIn(3, result["uncertain_rims"])
                    self.assertIn("Adaptive grayscale", result["method"])

    def test_terminal_seam_recovers_only_the_final_pair(self):
        import cv2
        from counter import panorama_tilt
        image = cv2.imread(str(Path(__file__).parent / "fixtures" / "terminal-seam.jpg"))
        settings = Settings(binary_mode=False)
        tilt = panorama_tilt(image)
        baseline = adaptive_ridges(image, settings, .5, tilt, {"recover_pairs": False})
        details = {}
        result = adaptive_ridges(image, settings, .5, tilt, diagnostics=details)
        self.assertEqual(len(baseline), 14)
        self.assertEqual(len(result), 15)
        self.assertEqual(result[:13], baseline[:13])
        self.assertTrue(details["last_pair_recovered"])
        self.assertTrue(all(t.uncertain for t in result[-2:]))
        for a, b in zip(result[-2].points, result[-1].points):
            self.assertGreaterEqual(b[1] - a[1], details["min_line_separation"])

    def test_wide_last_band_with_surface_streak_stays_single(self):
        image = np.full((320, 360), 24, np.uint8)
        for y in (30, 80, 130, 180):
            image[y:y+20] = 230
        image[228:284] = 240
        image[254:258] = 190
        before = self.trace(image, recover_pairs=False)
        self.assertEqual(len(before), 5)
        self.assertEqual(self.trace(image), before)

    def test_recovery_at_start_and_multiple_positions_preserves_other_traces(self):
        import cv2
        from counter import panorama_tilt
        image = cv2.imread(str(Path(__file__).parent / "fixtures" / "terminal-seam.jpg"))
        settings = Settings(binary_mode=False)
        for strip, expected in ((image[::-1].copy(), [1]), (np.vstack([image, image]), [14, 28])):
            with self.subTest(expected=expected):
                tilt = panorama_tilt(strip)
                before = adaptive_ridges(strip, settings, .5, tilt, {"recover_pairs": False})
                diagnostics = {}
                after = adaptive_ridges(strip, settings, .5, tilt, diagnostics=diagnostics)
                self.assertEqual(diagnostics["recovered_source_rims"], expected)
                self.assertEqual(len(after), len(before) + len(expected))
                index = 0
                for number, original in enumerate(before, 1):
                    if number in expected:
                        self.assertTrue(after[index].uncertain and after[index+1].uncertain)
                        index += 2
                    else:
                        self.assertEqual(after[index], original)
                        index += 1
                for upper, lower in zip(after, after[1:]):
                    top, bottom = dict(upper.points), dict(lower.points)
                    for x in top.keys() & bottom.keys():
                        self.assertGreaterEqual(bottom[x] - top[x], diagnostics["min_line_separation"])

    def test_bright_camera_profile_preserves_real_count_and_rejects_glints(self):
        from adaptive_ridges import camera_config
        for count in (6, 9):
            image = np.full((count * 60 + 40, 360, 3), 15, np.uint8)
            for y in range(30, count * 60, 60):
                image[y:y+18] = 240
            image[25:28] = 165
            image[55:65] = 88
            config = camera_config(image, 960)
            self.assertIsNotNone(config)
            self.assertIsNone(camera_config(image, 640))
            self.assertIsNone(camera_config(image // 2, 960))
            result = self.trace(image, **config)
            self.assertEqual(len(result), count)
            np.testing.assert_allclose([r.row for r in result], np.arange(count)*60+39, atol=2)

    def test_gap_recovery_requires_both_sides_and_clearance(self):
        from adaptive_ridges import _Fit, _isolated_camera_band, RIDGE_CONFIG
        centers = np.arange(20) * 20.
        upper = _Fit({}, 1, 20, 100, 0., np.full(20, 30.))
        lower = _Fit({}, 1, 20, 100, 0., np.full(20, 160.))
        cfg = dict(RIDGE_CONFIG, min_raw_intensity=110)
        profiles = np.full((200, 20), 20.)
        def check():
            return _isolated_camera_band(upper, lower, profiles, centers, 18, cfg, .2)
        profiles[90:99, :13] = 180
        self.assertIsNone(check())
        profiles[90:99, :] = 180
        profiles[70:90, 7:12] = 145
        recovered = check()
        self.assertTrue(recovered.weak)
        np.testing.assert_allclose(recovered.curve, 94, atol=1)
        profiles[60:130, :] = 20
        profiles[36:44, :] = 180
        self.assertIsNone(check())

    def test_camera_wide_seam_needs_corroboration_on_both_edges(self):
        from adaptive_ridges import _Fit, _recover_pair, RIDGE_CONFIG
        cfg = dict(RIDGE_CONFIG, camera_gap_check=True, max_band_thickness=96,
                   min_raw_intensity=110)
        band = _Fit({}, 1, 80, 220, 0., np.full(20, 80.), weak=True)
        profiles = np.full((160, 20), 20.)
        profiles[40:120] = 245
        profiles[68:71] = 185
        profiles[68:71, :4] = 140
        def check():
            return _recover_pair(band, None, None, [], profiles, np.arange(20)*20.,
                                 18, 35, cfg, 12, .2)
        self.assertIsNone(check())
        profiles[68:71, -4:] = 140
        pair = check()
        self.assertEqual(len(pair), 2)
        self.assertTrue(all(fit.weak for fit in pair))

    def test_partial_highlight_filter_preserves_full_thin_rim(self):
        from adaptive_ridges import _Fit, _partial_edge
        thick = _Fit({}, 1, 34, 180, 0., np.full(20, 80.), recovered=True)
        thin = _Fit(dict.fromkeys(range(3, 17)), 1, 6, 100, 0., np.full(20, 53.), weak=True)
        self.assertTrue(_partial_edge(thin, [thick], 18))
        thin.observed = dict.fromkeys(range(20))
        self.assertFalse(_partial_edge(thin, [thick], 18))
        thin.observed = dict.fromkeys(range(3, 17))
        thin.curve -= 42
        self.assertFalse(_partial_edge(thin, [thick], 18))

    def test_dim_pair_needs_dark_valleys_and_both_sides(self):
        from adaptive_ridges import _Fit, _dim_gap_tracks, RIDGE_CONFIG
        cfg = dict(RIDGE_CONFIG, min_raw_intensity=110)
        upper = _Fit({}, 1, 15, 200, 0., np.full(20, 25.))
        lower = _Fit({}, 1, 15, 200, 0., np.full(20, 160.))
        profiles = np.full((200, 20), 4.)
        def search():
            return _dim_gap_tracks(upper, lower, profiles, np.arange(20)*18., 18, cfg, .2)
        profiles[60:74] = 145
        profiles[106:114, :12] = 104
        self.assertEqual(search(), [])
        profiles[106:114] = 104
        result = search()
        self.assertEqual(len(result), 2)
        self.assertTrue(all(f.weak for f in result))
        profiles[:] = np.maximum(profiles, 70)
        self.assertEqual(search(), [])
