import unittest

import cv2
import numpy as np

from scripts.diagnose_plate_stability import track_reference, summarize


class PlateStabilityTests(unittest.TestCase):
    def test_recovers_known_pixel_motion(self):
        rng = np.random.default_rng(21)
        image = rng.integers(0, 255, size=(400, 600), dtype=np.uint8)
        image = cv2.GaussianBlur(image, (5, 5), 1.)
        points = np.array([[x,y] for x in (100,200,300,400) for y in (100,160,220,280)], np.float32)
        moved = cv2.warpAffine(image, np.array([[1.,0,4.],[0,1.,-3.]]), (600,400))
        row = track_reference(image, moved, points)
        self.assertTrue(row['valid'])
        np.testing.assert_allclose(row['median_shift_xy_px'], [4.,-3.], atol=.15)

    def test_does_not_call_constant_reference_offset_jitter(self):
        rows = [dict(valid=True, median_shift_xy_px=[10.,5.]),
                dict(valid=True, median_shift_xy_px=[10.3,5.4]),
                dict(valid=False, median_shift_xy_px=None)]
        report = summarize(rows)
        self.assertEqual(report['usable_samples'], 2)
        self.assertEqual(report['status'], 'measured')
        self.assertAlmostEqual(report['max_median_shift_from_first_sample_px'], .5)
        self.assertIsNone(summarize([])['max_median_shift_from_first_sample_px'])
        self.assertEqual(summarize([])['status'], 'insufficient_reference_coverage')


if __name__ == '__main__':
    unittest.main()
