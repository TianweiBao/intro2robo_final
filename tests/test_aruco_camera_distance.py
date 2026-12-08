"""Distance reference and sampled reliability summaries must stay unambiguous."""
import unittest

import numpy as np

from scripts.sweep_aruco_camera_distance import adjacent_ids, aggregate_samples, camera_position_at_distance, farthest


class CameraDistanceTests(unittest.TestCase):
    def test_distance_is_from_rack_base_and_preserves_translation_line(self):
        base, original = np.array([.3, -.15, 0]), np.array([.85, -.25, .45])
        point = camera_position_at_distance(base, original, .5)
        self.assertAlmostEqual(float(np.linalg.norm(point - base)), .5)
        np.testing.assert_allclose(np.cross(point - base, original - base), 0, atol=1e-12)
        nominal = np.linalg.norm(original - base)
        np.testing.assert_allclose(camera_position_at_distance(base, original, nominal), original)

    def test_all_yaws_and_cardinal_yaws_are_summarized_separately(self):
        samples = [dict(yaw_deg=0, one_passed=True, two_passed=True),
                   dict(yaw_deg=0, one_passed=True, two_passed=True),
                   dict(yaw_deg=45, one_passed=True, two_passed=False),
                   dict(yaw_deg=45, one_passed=False, two_passed=False)]
        result = aggregate_samples(samples)
        self.assertEqual(result["one_rate"], .75)
        self.assertEqual(result["two_rate"], .5)
        self.assertEqual(result["cardinal_two_rate"], 1.)
        self.assertFalse(result["one_all"])
        self.assertFalse(result["two_all"])
        self.assertEqual(result["per_yaw"][1]["one_rate"], .5)

    def test_farthest_does_not_assume_monotonic_detection(self):
        rows = [dict(distance_m=.3, one_all=False), dict(distance_m=.4, one_all=True),
                dict(distance_m=.5, one_all=False), dict(distance_m=.6, one_all=True)]
        self.assertEqual(farthest(rows, lambda r: r["one_all"]), .6)
        self.assertIsNone(farthest(rows, lambda r: False))

    def test_raw_decodes_do_not_bypass_quality_gate(self):
        result = aggregate_samples([dict(yaw_deg=0, one_passed=True, two_passed=False,
                                         decoded_one_passed=True, decoded_two_passed=True)])
        self.assertEqual(result["decoded_two_rate"], 1.)
        self.assertEqual(result["two_rate"], 0.)
        self.assertFalse(result["two_all"])

    def test_dish_and_opposite_faces_cannot_count_as_adjacent_rack_pair(self):
        self.assertTrue(adjacent_ids([17, 13]))
        self.assertFalse(adjacent_ids([17, 11]))
        self.assertFalse(adjacent_ids([17, 14]))

    def test_orbit_preserves_range_and_height(self):
        base, camera = np.array([.3, -.15, 0]), np.array([.85, -.25, .45])
        original_ray = camera_position_at_distance(base, camera, .8)
        orbited = camera_position_at_distance(base, camera, .8, 27.)
        self.assertAlmostEqual(float(np.linalg.norm(orbited - base)), .8)
        self.assertAlmostEqual(orbited[2], original_ray[2])
        self.assertFalse(np.allclose(orbited[:2], original_ray[:2]))


if __name__ == "__main__":
    unittest.main()
