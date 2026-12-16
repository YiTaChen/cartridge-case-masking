"""Synthetic coverage for mask overlap and unavailable comparisons."""

import json
import unittest

import numpy as np

from mm_next.app.mask_geometry import compare


class MaskGeometryTest(unittest.TestCase):
    def setUp(self):
        self.pred = np.array([[1, 1, 0], [0, 1, 0]], dtype=bool)
        self.ref = np.array([[0, 1, 0], [0, 0, 1]], dtype=bool)
        self.blank = np.zeros_like(self.pred)

    def test_partial_overlap(self):
        result = compare(self.pred, self.ref)
        self.assertEqual(result, dict(
            status='compared', predictedPixels=3, referencePixels=2, common=1,
            predictedOnly=2, referenceOnly=1, iou=1 / 4, dice=2 / 5))
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)

    def test_identical_views(self):
        view = self.pred[:, ::-1]
        result = compare(view, view.copy())
        self.assertEqual(result['common'], 3)
        self.assertEqual((result['iou'], result['dice']), (1, 1))

    def test_disjoint_or_one_blank_is_a_scored_mismatch(self):
        for pred, ref, counts in ((self.pred, ~self.pred, (3, 3)),
                                  (self.pred, self.blank, (3, 0)),
                                  (self.blank, self.ref, (0, 2))):
            with self.subTest(counts=counts):
                result = compare(pred, ref)
                self.assertEqual(result['status'], 'compared')
                self.assertEqual((result['predictedOnly'], result['referenceOnly']), counts)
                self.assertEqual((result['common'], result['iou'], result['dice']), (0, 0, 0))

    def test_both_blank_has_no_score(self):
        self.assertEqual(compare(self.blank, self.blank), dict(
            status='bothEmpty', predictedPixels=0, referencePixels=0, common=0,
            predictedOnly=0, referenceOnly=0, iou=None, dice=None))

    def test_no_comparison_for_missing_or_mismatched_grids(self):
        for pred, ref, status, p, r in (
            (None, None, 'neither', None, None),
            (None, self.blank, 'noPrediction', None, 0),
            (self.pred, None, 'noReference', 3, None),
            (self.pred, self.ref.T, 'differentShape', 3, 2),
            (self.pred, self.ref[:1], 'differentShape', 3, 1),
        ):
            with self.subTest(status=status, p=p, r=r):
                self.assertEqual(compare(pred, ref), dict(
                    status=status, predictedPixels=p, referencePixels=r, common=None,
                    predictedOnly=None, referenceOnly=None, iou=None, dice=None))

    def test_invalid_masks_are_never_silently_converted(self):
        for bad in (self.ref.astype(np.uint8), self.ref.tolist(),
                    np.ma.array(self.ref, mask=self.pred)):
            with self.assertRaises(TypeError):
                compare(bad, None)
        for bad in (self.pred.ravel(), self.pred[:, :, None], self.blank[:0]):
            with self.assertRaises(ValueError):
                compare(None, bad)


if __name__ == '__main__':
    unittest.main()
