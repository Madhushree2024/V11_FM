import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from counter import Settings, detect_edges, render_scan
from rim_tracing import trace_rims


def curved_stack(centers, seed=4):
    """Vary contrast and rim widths across each side of a tilted stack."""
    rng = np.random.default_rng(seed)
    width = 356
    columns = np.arange(width)
    x = (columns - width / 2) / (width / 2)
    gray = rng.normal(48 + 20 * x, 3., (500, width))
    for i, center in enumerate(centers):
        shape = 23 * x + (8 + (i % 3) * 5) * x ** 2 + 5 * np.sin(x * 4 + i)
        shape -= shape[width // 2]
        rows = np.rint(center + shape).astype(int)
        brightness = (36 if i % 3 == 1 else 126) + 20 * np.cos(x * 4 + i)
        if i == 3:
            brightness[147:173] = 0
        for dy in range(-(i % 3) - 2, (i % 3) + 3):
            gray[rows + dy, columns] += brightness
    return cv2.cvtColor(gray.clip(0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


class RimTracingTests(unittest.TestCase):
    settings = Settings(rim_tracing=True)

    def test_bundled_reference_images(self):
        fixtures = Path(__file__).parent / "fixtures"
        for name, count in (("dim-rim-below-bright.png", 25),
                            ("dim_rims_next_to_bright.png", 6),
                            ("tilted-single-rim.png", 3)):
            with self.subTest(fixture=name):
                image = cv2.imread(str(fixtures / name))
                rows, _ = detect_edges(image, self.settings, .5)
                self.assertEqual(len(rows), count, rows)

    def test_curved_dim_and_partly_interrupted_rims_with_uneven_spacing(self):
        for centers in ((52, 101, 123, 211, 265, 337), (61, 99, 162, 194, 240, 268, 297, 358, 416)):
            with self.subTest(centers=centers):
                image = curved_stack(centers)
                rows, _ = detect_edges(image, self.settings, .5)
                self.assertEqual(len(rows), len(centers), rows)
                np.testing.assert_allclose(rows, centers, atol=5)

    def test_shallow_streak_is_one_rim_but_a_coherent_dark_seam_is_two(self):
        gray = np.full((150, 360, 3), 36, np.uint8)
        gray[45:65] = 230
        gray[54:57] = 189
        gray[91:98] = 215
        gray[104:111] = 180
        rows, _ = detect_edges(gray, self.settings, .5, 0.)
        self.assertEqual(len(rows), 3, rows)
        np.testing.assert_allclose(rows, (55, 94, 107), atol=4)

    def test_one_sided_glare_and_texture_do_not_count(self):
        rng = np.random.default_rng(29)
        gray = rng.integers(13, 53, (300, 320), dtype=np.uint8)
        gray[51:60, :200] = 246
        gray[116:129, 120:] = 246
        gray[190:225, 110:155] = 246
        image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        self.assertEqual(trace_rims(image, self.settings, .5), [])

    def test_saved_result_has_visible_paths_and_large_gap_review(self):
        image = curved_stack((70, 106, 143, 218, 252, 288, 325))
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            result = render_scan(output, [0.], [0.], [True], {"width": 960, "height": 500},
                                 self.settings, output, "synthetic", panorama=image, endpoint=0)
            self.assertEqual(result["count"], 7)
            self.assertEqual(result["detector_version"], "3.0")
            self.assertEqual(result["gaps_to_review"], [3])
            self.assertEqual(len(result["rim_paths"]), result["count"])
            self.assertTrue(all(len(points) >= 11 for points in result["rim_paths"]))
            self.assertTrue((output / "numbered.jpg").is_file())
            self.assertTrue((output / "result.json").is_file())
