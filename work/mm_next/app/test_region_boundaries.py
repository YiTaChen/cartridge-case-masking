"""Check conservative partition refinement on synthetic 2-D arrays."""

import unittest

import numpy as np

from mm_next.app.region_boundaries import refine_partition


class RegionBoundaryTest(unittest.TestCase):
    def setUp(self):
        # An off-centre origin and unequal dimensions catch transposed axes.
        y, x = np.indices((180, 216))
        self.x, self.y = x - 102, y - 93
        self.radius = np.hypot(self.x, self.y)
        self.inner = self.radius <= 40
        self.outer = (self.radius > 40) & (self.radius <= 72)
        self.gray = np.where(self.radius <= 44, 200, 60).astype(np.uint8)

    def checked_refinement(self, gray, inner, outer):
        arguments = (gray, inner, outer)
        before = tuple(array.copy() for array in arguments)
        result_inner, result_outer, diagnostics = refine_partition(*arguments)
        for actual, expected in zip(arguments, before):
            np.testing.assert_array_equal(actual, expected)
        for mask in (result_inner, result_outer):
            self.assertEqual(mask.shape, gray.shape)
            self.assertEqual(mask.dtype, np.bool_)
        changed = not (np.array_equal(result_inner, inner) and np.array_equal(result_outer, outer))
        if changed:
            self.assertIsInstance(diagnostics, dict)
            np.testing.assert_array_equal(result_inner | result_outer, inner | outer)
            self.assertFalse((result_inner & result_outer).any())
        else:
            self.assertIsNone(diagnostics)
        return changed

    def test_flat_image_does_not_move_boundary(self):
        gray = np.full_like(self.gray, 128)
        self.assertFalse(self.checked_refinement(gray, self.inner, self.outer))

    def test_elongated_rectangle_is_unchanged(self):
        inner = (np.abs(self.x) <= 52) & (np.abs(self.y) <= 18)
        outer = (np.abs(self.x) <= 74) & (np.abs(self.y) <= 46) & ~inner
        rectangle = (np.abs(self.x) <= 56) & (np.abs(self.y) <= 22)
        gray = np.where(rectangle, 200, 60).astype(np.uint8)
        self.assertFalse(self.checked_refinement(gray, inner, outer))

    def test_short_arc_is_insufficient_evidence(self):
        arc = (np.abs(self.radius - 44) <= 1) & (np.abs(np.arctan2(self.y, self.x)) < np.pi / 6)
        gray = np.where(arc, 230, 60).astype(np.uint8)
        self.assertFalse(self.checked_refinement(gray, self.inner, self.outer))

    def test_overlapping_inputs_are_left_intact(self):
        outer = self.outer | (self.radius == 40)
        self.assertTrue((self.inner & outer).any())
        self.assertFalse(self.checked_refinement(self.gray, self.inner, outer))

    def test_missing_regions_are_not_synthesized(self):
        empty = np.zeros_like(self.inner)
        for inner, outer in ((empty, self.outer), (self.inner, empty), (empty, empty.copy())):
            with self.subTest(inner_present=inner.any(), outer_present=outer.any()):
                self.assertFalse(self.checked_refinement(self.gray, inner, outer))

    def test_any_adjustment_preserves_partition_and_input_arrays(self):
        for gray in (self.gray, 255 - self.gray):
            with self.subTest(center=int(gray[93, 102])):
                self.checked_refinement(gray, self.inner, self.outer)


if __name__ == '__main__':
    unittest.main()
