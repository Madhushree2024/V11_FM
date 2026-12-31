import unittest
from pathlib import Path
import cv2

import numpy as np

from counter import Settings, detect_edges
from functools import partial

# Grey-level recovery paths are tested in legacy mode; black/white mode is tested in test_binary_threshold.py.
Settings = partial(Settings, binary_mode=False, min_gap=35, line_ratio=0.0, left=31.25, right=68.75)


class DarkSpotTests(unittest.TestCase):
    def test_dim_rim_below_bright_rim_survives_horizontal_repair(self):
        image=cv2.imread(str(Path(__file__).parent/'fixtures'/'dim-rim-below-bright.png'))
        self.assertIsNotNone(image)
        # Pinned to 0.20: the v1.8 fix is verified at that sensitivity. The app default is 0.25,
        # which drops three of these dim rims (rows ~782, 803, 916).
        rows,_=detect_edges(image,Settings(prominence=.20),.5)
        self.assertEqual(len(rows),25,rows)
        self.assertTrue(910 <= rows[15] <= 925,rows)

    def test_dim_rim_interrupted_by_dark_spots_is_recovered(self):
        image=np.full((220,360,3),35,np.uint8)
        image[50:74]=110
        image[145:153]=245
        for x in (45,110,175,240,305):
            image[50:74,x:x+24]=35
        rows,_=detect_edges(image,Settings(),.5)
        self.assertEqual(len(rows),2,rows)
        self.assertTrue(50<=rows[0]<74,rows)

    def test_dark_spots_do_not_join_two_real_rims(self):
        image=np.full((220,360,3),35,np.uint8)
        image[50:66]=110
        image[70:86]=110
        for x in (45,110,175,240,305):
            image[50:86,x:x+24]=35
        rows,_=detect_edges(image,Settings(),.5)
        self.assertEqual(len(rows),2,rows)

    def test_one_sided_patch_is_not_extended_to_a_full_rim(self):
        image=np.full((220,360,3),35,np.uint8)
        image[50:74,90:]=110
        image[145:153]=245
        rows,_=detect_edges(image,Settings(),.5)
        self.assertEqual(len(rows),1,rows)


if __name__=='__main__':
    unittest.main()
