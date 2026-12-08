"""Synthetic checks for physical extrinsic fitting; no hardware claims."""
import unittest

import numpy as np

from pipette_sim.physical_extrinsics import (mean_transform, pose_diversity,
                                             solve_fixed_camera_extrinsic,
                                             transform_error)
from pipette_sim.transforms import make_transform_matrix


def rotation(vector):
    angle = np.linalg.norm(vector)
    if angle == 0:
        return np.eye(3)
    axis = np.asarray(vector, float) / angle
    cross = np.array([[0., -axis[2], axis[1]],
                      [axis[2], 0., -axis[0]],
                      [-axis[1], axis[0], 0.]])
    return np.eye(3) + np.sin(angle) * cross + (1. - np.cos(angle)) * (cross @ cross)


class PhysicalExtrinsicTests(unittest.TestCase):
    def setUp(self):
        self.base_from_camera = make_transform_matrix(
            rotation([.2, -.1, .05]), [.38, -.42, .71])
        camera_poses = [
            make_transform_matrix(rotation([0., 0., 0.]), [-.15, -.10, .55]),
            make_transform_matrix(rotation([.35, 0., .05]), [.08, -.04, .70]),
            make_transform_matrix(rotation([-.20, .30, -.1]), [-.02, .12, .62]),
            make_transform_matrix(rotation([.15, -.25, .2]), [.12, .05, .76]),
            make_transform_matrix(rotation([-.30, -.12, -.2]), [-.11, .08, .66])]
        self.cases = [dict(
            T_side_camera_from_board=pose,
            T_base_from_board=self.base_from_camera @ pose)
            for pose in camera_poses]

    def test_exact_fit_and_heldout_validation(self):
        estimate, report = solve_fixed_camera_extrinsic(self.cases[:3], self.cases[3:])
        np.testing.assert_allclose(estimate, self.base_from_camera, atol=1e-12)
        self.assertTrue(report["passed"], report)
        self.assertFalse(report["robot_motion_authorized"])

    def test_heldout_reference_error_rejects(self):
        changed = [dict(case) for case in self.cases[3:]]
        wrong = np.array(changed[0]["T_base_from_board"], copy=True)
        wrong[0, 3] += .02
        changed[0]["T_base_from_board"] = wrong
        _, report = solve_fixed_camera_extrinsic(self.cases[:3], changed)
        self.assertFalse(report["passed"])
        self.assertFalse(report["validation_passed"])

    def test_insufficient_cases_and_diversity_reject(self):
        with self.assertRaisesRegex(ValueError, "three fit"):
            solve_fixed_camera_extrinsic(self.cases[:2], self.cases[3:])
        repeated = [self.cases[0]] * 3
        _, report = solve_fixed_camera_extrinsic(repeated, self.cases[3:])
        self.assertFalse(report["passed"])
        self.assertFalse(report["diversity_passed"])

    def test_transform_utilities(self):
        self.assertAlmostEqual(transform_error(self.base_from_camera, self.base_from_camera)["position_error_m"], 0.)
        np.testing.assert_allclose(mean_transform([self.base_from_camera] * 3), self.base_from_camera, atol=1e-12)
        diversity = pose_diversity([case["T_side_camera_from_board"] for case in self.cases])
        self.assertGreater(diversity["translation_span_m"], .1)
        self.assertGreater(diversity["rotation_span_deg"], 15.)


if __name__ == "__main__":
    unittest.main()
