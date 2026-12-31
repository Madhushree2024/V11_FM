import unittest
from pathlib import Path

import cv2
import numpy as np

from counter import Settings, merge_split_rims, seam_fraction


def tilted_rims(centers, thickness, seam=0, slope=.1, width=360, height=240, value=225):
    """Bright tilted bands; `seam` rows of darkness are cut into the middle of each."""
    image = np.zeros((height, width), np.uint8)
    for x in range(width):
        shift = slope * (x - width / 2)
        for center in centers:
            top = int(round(center + shift - thickness / 2))
            image[top:top + thickness, x] = value
            if seam:
                middle = top + thickness // 2
                image[middle:middle + seam, x] = 15
    return image


class SplitRimTests(unittest.TestCase):
    settings = Settings()

    def test_two_rows_on_one_tilted_rim_in_a_real_scan_are_merged(self):
        crop = cv2.imread(str(Path(__file__).parent / 'fixtures' / 'tilted-single-rim.png'), cv2.IMREAD_GRAYSCALE)
        self.assertIsNotNone(crop)
        # Rows 56, 76 and 86 are rims; 76 and 86 sit on the same tilted rim.
        self.assertEqual(merge_split_rims([56, 76, 86], crop, self.settings, .5), [56, 81])

    def test_a_genuine_touching_pair_with_a_seam_is_kept(self):
        image = tilted_rims([80, 94], thickness=12, seam=0)  # two separate rims, dark between them
        self.assertEqual(merge_split_rims([80, 94], image, self.settings, .5), [80, 94])

    def test_one_thick_tilted_rim_split_into_two_rows_is_merged(self):
        image = tilted_rims([100], thickness=26)
        self.assertEqual(merge_split_rims([95, 105], image, self.settings, .5), [100])

    def test_rows_far_enough_apart_are_never_touched(self):
        image = tilted_rims([60, 120, 180], thickness=14)
        self.assertEqual(merge_split_rims([60, 120, 180], image, self.settings, .5), [60, 120, 180])

    def test_faint_rims_are_left_alone(self):
        image = tilted_rims([100], thickness=26, value=30)
        self.assertIsNone(seam_fraction(image, 95, 105, .1))
        self.assertEqual(merge_split_rims([95, 105], image, self.settings, .5), [95, 105])


if __name__ == '__main__':
    unittest.main()
