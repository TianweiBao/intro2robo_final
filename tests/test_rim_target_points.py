import unittest

import numpy as np

from scripts.record_rim_target_point import summarize


def point(raw, offset):
    return dict(camera_raw_rim_xy_mm=list(raw), true_minus_camera_mm=list(offset), overhead_registration_sha256="ab"*32)


class RimTargetSummaryTest(unittest.TestCase):
    def test_constant_offset_recovered(self):
        points = [point(r, (6.4, -0.9)) for r in [(280, 20), (310, 60), (330, -5)]]
        report = summarize(points)
        np.testing.assert_allclose(report["constant_offset_mm"], [6.4, -0.9])
        self.assertLess(max(report["constant_leave_one_out_mm"]), 1e-9)
        self.assertNotIn("affine_A", report)

    def test_affine_recovered_and_predicts_held_out(self):
        A, b = np.array([[1.01, .02], [-.05, 1.04]]), np.array([3., 20.])
        raw = np.array([[280, 20], [310, 60], [330, -5], [260, -30], [350, 40], [300, 0]], float)
        points = [point(r, A @ r+b-r) for r in raw]
        report = summarize(points)
        np.testing.assert_allclose(report["affine_A"], A, atol=1e-4)
        self.assertLess(max(report["affine_leave_one_out_mm"]), 1e-6)
        self.assertNotIn("affine_note", report)


if __name__ == "__main__":
    unittest.main()
