import unittest
import numpy as np
from rim_phase import phase_map
from adaptive_ridges import _Fit, RIDGE_CONFIG, _validate_neighbors
from rim_tracing import LANES


class PhaseTests(unittest.TestCase):
    def test_direction_and_lighting(self):
        light = np.linspace(0, 100, 200)
        for contrast in (15, 100, -35):
            image = np.tile(light+50, (180, 1)).astype(np.float32)
            image[70:90] += contrast
            pc = phase_map(image)
            self.assertGreater(pc[68:73].max(axis=0).mean(), .35)
            self.assertLess(phase_map(image.T)[10:-10].mean(), .08)

    def test_equal_luminance_colour(self):
        image = np.zeros((150, 200, 3),np.uint8)
        image[:] = (0,0,200)
        image[55:70] = (0,102,0)
        self.assertGreater(phase_map(image)[53:57].max(),.35)
        self.assertEqual(phase_map(np.zeros_like(image)).max(),0)

    def test_surface_vs_two_rims(self):
        raw = np.full((150,LANES),10.,np.float32)
        raw[40:82] = 205
        raw[56:63] = 185
        fits = [_Fit(dict.fromkeys(range(LANES),y),strength,20,170,0.,np.full(LANES,y))
                for y,strength in [(49,120),(71,100)]]
        def validate():
            return _validate_neighbors(fits,raw,phase_map(raw),18,RIDGE_CONFIG,{})
        self.assertEqual(validate(), fits[:1])
        raw[56:63] = 20
        self.assertEqual(validate(),fits)
        raw[56:63] = 130
        self.assertEqual(validate(),fits)
