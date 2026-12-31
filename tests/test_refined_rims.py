import unittest

import cv2
import numpy as np

from counter import Settings, detect_edges
from functools import partial
from rim_bands import find_rim_bands

# Grey-level recovery paths are tested in legacy mode; black/white mode is tested in test_binary_threshold.py.
Settings = partial(Settings, binary_mode=False, min_gap=35, line_ratio=0.0, left=31.25, right=68.75)


class RefinedRimTests(unittest.TestCase):
    def test_weak_gap_with_dark_sections_keeps_two_rims(self):
        image=np.full((180,360,3),35,np.uint8)
        image[50:66]=245
        image[66:70]=140
        image[66:70,:110]=35
        image[70:86]=245
        rows,_=detect_edges(image,Settings(),.5)
        self.assertEqual(len(rows),2,rows)

    def test_sloping_rims_with_partially_filled_gap_have_no_duplicate(self):
        image=np.full((220,360,3),35,np.uint8)
        for x in range(360):
            y=50+round(x*.06)
            image[y:y+16,x]=245
            image[y+16:y+21,x]=35 if x<110 else 140
            image[y+21:y+37,x]=245
        image[150:158]=245
        rows,_=detect_edges(image,Settings(),.5)
        self.assertEqual(len(rows),3,rows)

    def test_partial_fine_trace_does_not_split_complete_broad_rim(self):
        image=np.full((180,360,3),35,np.uint8)
        for x in range(360):
            y=45+round(x*.05)
            image[y:y+35,x]=160
            image[y:y+10,x]=245
            image[y+25:y+35,x]=245
        rows,_=detect_edges(image,Settings(),.5)
        self.assertEqual(len(rows),1,rows)

    def test_wide_context_rejects_texture_band_in_plate_face(self):
        image=np.full((240,360,3),20,np.uint8)
        image[50:165]=110
        image[75:78]=40
        image[78:84]=90
        image[84:87]=40
        image[165:173]=245
        bands=find_rim_bands(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),Settings(),.5)
        self.assertFalse(any(75<=b['row']<87 for b in bands),[b['row'] for b in bands])
        self.assertTrue(any(165<=b['row']<173 for b in bands))

    def test_one_pixel_shallow_overlay_does_not_split_rim(self):
        image=np.full((180,360,3),35,np.uint8)
        image[50:78]=245
        image[64]=(40,65,240)
        rows,_=detect_edges(image,Settings(),.5)
        self.assertEqual(len(rows),1,rows)

    def test_dim_thin_rim_next_to_bright_rim_is_preserved(self):
        image=np.full((180,360,3),35,np.uint8)
        image[50:53]=75
        image[62:70]=245
        rows,_=detect_edges(image,Settings(),.5)
        self.assertEqual(len(rows),2,rows)


if __name__=='__main__':
    unittest.main()
