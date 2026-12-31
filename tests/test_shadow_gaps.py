import unittest

import numpy as np

from counter import Settings, darken_shadow_gaps, detect_edges


class ShadowGapTests(unittest.TestCase):
    def test_dark_background_drops_but_dim_and_glossy_rims_are_preserved(self):
        image = np.full((160, 240, 3), 30, np.uint8)
        # Very dim, moderately lit, and glossy bright rims.
        for row, value in ((30, 48), (75, 140), (120, 245)):
            image[row:row+5] = value
        enhanced = darken_shadow_gaps(image)
        self.assertTrue(np.all(enhanced[10] < image[10]))
        for row in (30, 75, 120):
            np.testing.assert_array_equal(enhanced[row:row+5], image[row:row+5])
        self.assertTrue(np.all(enhanced <= image))

    def test_midtones_highlights_and_colored_bright_pixels_stay_unchanged(self):
        image = np.zeros((20, 160, 3), np.uint8)
        image[:] = np.arange(96, 256, dtype=np.uint8)[None, :, None]
        np.testing.assert_array_equal(darken_shadow_gaps(image), image)
        image[:] = (20, 30, 150)
        np.testing.assert_array_equal(darken_shadow_gaps(image), image)

    def test_disabled_returns_original_without_mutation(self):
        image = np.full((40, 80, 3), 35, np.uint8)
        original = image.copy()
        enhanced = darken_shadow_gaps(image, 0)
        np.testing.assert_array_equal(enhanced, original)
        self.assertIsNot(enhanced, image)
        darken_shadow_gaps(image)
        np.testing.assert_array_equal(image, original)

    def test_strength_does_not_change_detector_count(self):
        image = np.full((220, 360, 3), 35, np.uint8)
        for row in (40, 110, 180):
            image[row:row+7] = 255
        before, _ = detect_edges(image, Settings(shadow_strength=0), .5)
        after, _ = detect_edges(image, Settings(shadow_strength=1), .5)
        np.testing.assert_array_equal(after, before)
        self.assertEqual(len(after), 3)

    def test_faint_rim_crossing_processing_strip_boundary_is_preserved(self):
        image = np.full((1100, 240, 3), 30, np.uint8)
        image[509:516] = 48
        enhanced = darken_shadow_gaps(image)
        np.testing.assert_array_equal(enhanced[509:516], image[509:516])
        self.assertTrue(np.all(enhanced[500] < image[500]))

    def test_invalid_strength_rejected(self):
        for strength in (-.1, 1.1, float('nan')):
            with self.assertRaises(ValueError):
                Settings(shadow_strength=strength).validate()


if __name__ == '__main__':
    unittest.main()
