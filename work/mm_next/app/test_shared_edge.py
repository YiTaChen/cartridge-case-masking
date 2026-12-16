"""Exercise all shared-edge adjustments against synthetic 2-D geometry."""
import json
import unittest

import numpy as np

from mm_next.app.region_boundaries import refine_partition


class SharedEdgeTest(unittest.TestCase):
    def run_case(self, method, image, bounds):
        for radius in (48, 96):
            with self.subTest(radius=radius):
                y, x = np.ogrid[-4*radius:4*radius, -4*radius:4*radius]
                d = np.hypot(x, y) / radius
                gray = np.clip(image(d, x, y), 0, 255).astype(np.uint8)
                inner = d <= 1
                outer = (d <= 3.6) & ~inner
                result, rest, info = refine_partition(gray, inner, outer)
                self.assertIsNotNone(info)
                self.assertEqual(json.loads(json.dumps(info))['method'], method)
                self.assertLess(bounds[0], info['radiusAfter'] / radius)
                self.assertLess(info['radiusAfter'] / radius, bounds[1])
                self.assertEqual(info['movedPixels'], np.count_nonzero(result ^ inner))
                self.assertFalse((result & rest).any())
                self.assertTrue(np.array_equal(result | rest, d <= 3.6))
                self.assertTrue(np.array_equal(inner, d <= 1))

    def test_two_ridges(self):
        def image(d, x, y):
            return np.select([d < 1, d < 1.3, d < 2.6], [50, 110, 20], 130)
        self.run_case('enclosing_edge', image, (2.35, 2.65))

    def test_flat_extension(self):
        self.run_case('flat_margin', lambda d, x, y: np.where(d < 1.19, 20, 80),
                      (1.04, 1.13))

    def test_wide_bright_band(self):
        def image(d, x, y):
            slope = np.where(x > -.4 * np.hypot(x, y), .93, 1.04)
            return 20 + 75 * np.clip(np.minimum((d - slope) / .27, (1.42 - d) / .21), 0, 1)
        self.run_case('broad_ridge', image, (.89, .99))

    def test_hole_in_proposed_expansion(self):
        y, x = np.ogrid[-180:180, -180:180]
        d = np.hypot(x, y) / 48
        inner = d <= 1
        outer = (d <= 3.6) & ~inner
        outer[180, 230] = False
        gray = np.where(d < 1.19, 20, 80).astype(np.uint8)
        self.assertIsNone(refine_partition(gray, inner, outer)[2])


if __name__ == '__main__':
    unittest.main()
