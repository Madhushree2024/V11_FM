import unittest

import numpy as np

from counter import Settings,detect_edges
from functools import partial

# Grey-level recovery paths are tested in legacy mode; black/white mode is tested in test_binary_threshold.py.
Settings = partial(Settings, binary_mode=False, min_gap=35, line_ratio=0.0, left=31.25, right=68.75)


class InteriorGapTests(unittest.TestCase):
    @staticmethod
    def pair(shape='flat',anchors=True):
        image=np.full((220,360,3),35,np.uint8)
        for x in range(360):
            offset=round(x*.04) if shape=='sloping' else round(9*((x-180)/180)**2) if shape=='curved' else 0
            y=50+offset
            image[y:y+50,x]=245
            image[y+23:y+27,x]=35 if anchors and x<110 else 225
        return image

    def test_faint_interior_gap_with_dark_corroboration_splits_two_rims(self):
        rows,_=detect_edges(self.pair(),Settings(),.5)
        self.assertEqual(len(rows),2,rows)

    def test_sloping_faint_interior_gap_splits_two_rims(self):
        rows,_=detect_edges(self.pair('sloping'),Settings(),.5)
        self.assertEqual(len(rows),2,rows)

    def test_curved_faint_interior_gap_splits_two_rims(self):
        rows,_=detect_edges(self.pair('curved'),Settings(),.5)
        self.assertEqual(len(rows),2,rows)

    def test_shallow_surface_streak_without_dark_corroboration_stays_one_rim(self):
        rows,_=detect_edges(self.pair(anchors=False),Settings(),.5)
        self.assertEqual(len(rows),1,rows)

    def test_deep_grain_marks_on_different_rows_do_not_form_a_new_rim(self):
        image=self.pair(anchors=False)
        image[66:69,:90]=60
        image[85:88,180:270]=60
        rows,_=detect_edges(image,Settings(),.5)
        self.assertEqual(len(rows),1,rows)

    def test_higher_required_contrast_can_reject_the_weak_gap(self):
        rows,_=detect_edges(self.pair(),Settings(prominence=.6),.5)
        self.assertEqual(len(rows),1,rows)


if __name__=='__main__':
    unittest.main()
