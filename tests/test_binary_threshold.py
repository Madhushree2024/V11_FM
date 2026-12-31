"""Black/white counting: 0-128 is dark, 129-255 is white, and only white is counted."""
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from functools import partial

from counter import Settings, binarize, detect_edges, render_scan, rim_line_votes

AppDefaults = Settings
# These tests use a 128 cutoff and no line-agreement filter; the app defaults are tested separately below.
Settings = partial(Settings, threshold=128, line_ratio=0.0, left=35, right=75)


def stack(value, rims=8, thick=8, pitch=40, height=360, width=360):
    """Flat grey rims of one exact value on a black background (no noise)."""
    image = np.zeros((height, width, 3), np.uint8)
    for k in range(rims):
        y = 40 + k * pitch
        image[y:y + thick] = value
    return image


class BinaryThresholdTests(unittest.TestCase):
    def test_cutoff_is_exactly_128_and_129(self):
        row = np.array([[0, 1, 127, 128, 129, 130, 254, 255]], np.uint8)
        self.assertEqual(binarize(row, 128).tolist(), [[0, 0, 0, 0, 255, 255, 255, 255]])

    def test_colour_images_are_judged_by_their_grey_value(self):
        image = np.full((2, 2, 3), 129, np.uint8)
        self.assertTrue((binarize(image, 128) == 255).all())
        image[:] = 128
        self.assertTrue((binarize(image, 128) == 0).all())

    def test_rims_at_129_count_and_rims_at_128_do_not(self):
        self.assertEqual(len(detect_edges(stack(129), Settings(), .5)[0]), 8)
        self.assertEqual(len(detect_edges(stack(128), Settings(), .5)[0]), 0)

    def test_grey_between_129_and_200_counts_without_the_old_brightness_setting(self):
        # The legacy bright-rim limit is 200; black/white mode ignores it.
        self.assertEqual(len(detect_edges(stack(150), Settings(), .5)[0]), 8)

    def test_everything_at_or_below_128_is_ignored_however_clear_the_rim(self):
        for value in (1, 60, 100, 128):
            self.assertEqual(len(detect_edges(stack(value), Settings(), .5)[0]), 0, value)

    def test_threshold_setting_moves_the_cutoff(self):
        self.assertEqual(len(detect_edges(stack(120), Settings(threshold=100), .5)[0]), 8)
        self.assertEqual(len(detect_edges(stack(120), Settings(threshold=128), .5)[0]), 0)

    def test_fixed_threshold_counts_one_rim_with_a_shallow_streak(self):
        settings = AppDefaults()
        background = stack(245, rims=5, thick=21)
        background[128:133] = 208
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            result = render_scan(output, [0.], [0.], [True], {"width": 960, "height": 360},
                                 settings, output, "shallow-streak",
                                 panorama=background, endpoint=0)
            self.assertEqual(result["count"], 5, result["edge_rows"])
            self.assertEqual(result["settings"]["threshold"], 221)
            self.assertEqual(result["detector_version"], "2.7")
            rendered = cv2.imread(str(output / "panorama.jpg"), cv2.IMREAD_GRAYSCALE)
            self.assertLess(int(rendered[130, 180]), 20)
            self.assertGreater(int(rendered[123, 180]), 235)

    def test_fixed_threshold_keeps_two_tilted_rims_with_a_dark_seam(self):
        settings = AppDefaults()
        for gap, expected in ((208, 1), (35, 2)):
            with self.subTest(gap=gap):
                image = np.full((200, 360, 3), 35, np.uint8)
                for x in range(360):
                    row = 90 + round(.1 * (x - 180))
                    image[row:row + 21, x] = 245
                    image[row + 8:row + 13, x] = gap
                rows, _ = detect_edges(image, settings, .5, slope=.1)
                self.assertEqual(len(rows), expected, rows)

    def test_fixed_threshold_keeps_a_real_seam_on_a_bright_background(self):
        image = np.full((160, 360, 3), 192, np.uint8)
        image[70:78] = 245
        image[83:91] = 245
        rows, _ = detect_edges(image, AppDefaults(), .5, slope=0.)
        self.assertEqual(len(rows), 2, rows)

    def test_fixed_agreement_includes_exact_match_and_records_rejection(self):
        image = stack(245)
        image[120:128, 324:] = 0
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for ratio, expected in ((0., 8), (.9, 8), (1., 7)):
                settings = AppDefaults(left=0, right=100, line_ratio=ratio)
                result = render_scan(root, [0.], [0.], [True], dict(width=360, height=360),
                                     settings, root / str(ratio), 'synthetic',
                                     panorama=image.copy(), endpoint=0)
                self.assertEqual(result['count'], expected)
                self.assertEqual(sorted(result['line_votes']), [9] * (expected - 7) + [10] * 7)
                self.assertEqual([r['votes'] for r in result['rejected_rims']],
                                 [9] if ratio == 1 else [])

    def test_fixed_votes_use_cutoff_even_with_a_dark_center(self):
        image = np.zeros((140, 360, 3), np.uint8)
        image[62:70] = 221
        image[62:70, :72] = 222
        settings = AppDefaults()
        for source in (image, cv2.cvtColor(binarize(image, 221), cv2.COLOR_GRAY2BGR)):
            self.assertEqual(rim_line_votes(source, [65], 0., settings, .5), [2])
        settings.threshold = 222
        self.assertEqual(rim_line_votes(image, [65], 0., settings, .5), [0])

    def test_one_white_peak_on_a_sample_line_cannot_vote_for_two_rims(self):
        image = np.zeros((140, 360, 3), np.uint8)
        image[62:70] = 255
        self.assertEqual(rim_line_votes(image, [65, 71], 0., AppDefaults(), .5), [10, 0])

    def test_face_reflection_connected_to_a_rim_cannot_inherit_its_width(self):
        image = stack(245, rims=4, pitch=70, height=320)
        image[146:154, 95:265] = 250
        image[116:154, 177:183] = 248
        rows, _ = detect_edges(image, AppDefaults(), .5, slope=0.)
        self.assertEqual(len(rows), 4, rows)
        self.assertFalse(any(146 <= row < 154 for row in rows))

    def test_broad_tapered_reflection_is_rejected_but_a_uniform_thick_rim_counts(self):
        image = stack(245, rims=4, pitch=70, height=350)
        glint = image.copy()
        cv2.ellipse(glint, (180, 150), (164, 18), 0, 0, 360, (250, 250, 250), -1)
        rows, _ = detect_edges(glint, AppDefaults(), .5, slope=0.)
        self.assertEqual(len(rows), 4, rows)
        image[132:169, 16:345] = 250
        rows, _ = detect_edges(image, AppDefaults(), .5, slope=0.)
        self.assertEqual(len(rows), 5, rows)

    def test_threshold_is_validated(self):
        for bad in (0, 255, -3):
            with self.assertRaises(ValueError):
                Settings(threshold=bad).validate()
        Settings(threshold=128).validate()

    def test_full_pipeline_has_no_exposure_lift_and_saves_a_black_white_image(self):
        info = {'width': 360, 'height': 360}
        outcomes = {}
        for value in (100, 129, 200):
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                frames = root / 'frames'
                frames.mkdir()
                defaults = Settings()
                x0, x1 = round(360 * defaults.left / 100), round(360 * defaults.right / 100)
                crop = stack(value)[:, x0:x1]
                cv2.imwrite(str(frames / '000000.png'), crop)
                result = render_scan(frames, [0.], [0.], [True], info, Settings(), root / 'out', 'synthetic')
                panorama = cv2.imread(str(root / 'out' / 'panorama.jpg'), cv2.IMREAD_GRAYSCALE)
                outcomes[value] = (result['count'], panorama, result['settings'])
        self.assertEqual(outcomes[100][0], 0)   # dim stack is not brightened into the count
        self.assertEqual(outcomes[129][0], 8)
        self.assertEqual(outcomes[200][0], 8)
        self.assertEqual(outcomes[129][2]['threshold'], 128)
        panorama = outcomes[129][1]
        extremes = np.mean((panorama < 40) | (panorama > 215))
        self.assertGreater(extremes, .97)       # only black and white (JPEG blur aside)

    def test_app_defaults(self):
        defaults = AppDefaults()
        self.assertEqual((defaults.left, defaults.right, defaults.threshold, defaults.min_gap, defaults.line_ratio),
                         (38.75, 78, 221, 21, .2))
        self.assertEqual(defaults.brightness, 200)
        defaults.validate()

    def test_default_cutoff_is_221_and_222(self):
        # Default threshold 221: grey 221 is black, grey 222 is white.
        self.assertEqual(len(detect_edges(stack(222), AppDefaults(), .5)[0]), 8)
        self.assertEqual(len(detect_edges(stack(221), AppDefaults(), .5)[0]), 0)

    def test_legacy_grey_level_mode_is_still_available(self):
        dim = stack(90)
        self.assertEqual(len(detect_edges(dim, Settings(), .5)[0]), 0)
        self.assertGreaterEqual(len(detect_edges(dim, Settings(binary_mode=False, brightness=80), .5)[0]), 1)


if __name__ == '__main__':
    unittest.main()
