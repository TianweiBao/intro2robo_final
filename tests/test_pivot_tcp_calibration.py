"""Pivot TCP solver tests on synthetic poses; no hardware or network access."""
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.pivot_tcp_calibration import evaluate, kortex_tool_transform, rotation, solve_pivot


def euler_from_matrix(r):
    """Inverse of Rz @ Ry @ Rx (Kortex extrinsic XYZ), away from gimbal lock."""
    y = -math.asin(r[2, 0])
    x = math.atan2(r[2, 1], r[2, 2])
    z = math.atan2(r[1, 0], r[0, 0])
    return {"theta_x_deg": math.degrees(x), "theta_y_deg": math.degrees(y), "theta_z_deg": math.degrees(z)}


def synthetic_poses(tip, point, eulers, noise_m=0., seed=0):
    rng = np.random.default_rng(seed)
    poses = []
    for ex, ey, ez in eulers:
        angles = {"theta_x_deg": ex, "theta_y_deg": ey, "theta_z_deg": ez}
        r = rotation(angles)
        position = np.asarray(point)-r@np.asarray(tip)+rng.normal(0., noise_m, 3)
        poses.append(dict(zip(("x_m", "y_m", "z_m"), position.tolist()), **angles))
    return poses


TIP = [.028, -.004, .164]
POINT = [.40, .05, .02]
VARIED = [(180, 0, 90), (155, 10, 90), (200, -15, 80), (180, 25, 110), (170, -20, 60), (190, 15, 120)]


class PivotSolverTests(unittest.TestCase):
    def test_recovers_exact_tip_and_point(self):
        tip, point, residuals = solve_pivot(synthetic_poses(TIP, POINT, VARIED))
        np.testing.assert_allclose(tip, TIP, atol=1e-9)
        np.testing.assert_allclose(point, POINT, atol=1e-9)
        self.assertLess(max(residuals), 1e-9)

    def test_realistic_noise_passes_all_checks(self):
        result = evaluate(synthetic_poses(TIP, POINT, VARIED, noise_m=.0002))
        self.assertEqual(result["status"], "passed", result["checks"])
        self.assertLess(np.linalg.norm(np.asarray(result["tip_in_current_tool_frame_m"])-TIP), .002)

    def test_single_hinge_rotation_is_rejected(self):
        hinge = [(180, 0, z) for z in (60, 75, 90, 105, 120, 135)]  # only about base Z
        result = evaluate(synthetic_poses(TIP, POINT, hinge, noise_m=.0002))
        self.assertFalse(result["checks"]["rotations about several axes (not one hinge)"])
        self.assertEqual(result["status"], "failed")

    def test_bad_touch_is_reported_as_worst_pose(self):
        poses = synthetic_poses(TIP, POINT, VARIED)
        poses[3]["x_m"] += .006  # tip missed the point by 6 mm
        result = evaluate(poses)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["worst_pose_index"], 3)

    def test_too_few_poses_fail_the_count_check(self):
        result = evaluate(synthetic_poses(TIP, POINT, VARIED[:4]))
        self.assertFalse(result["checks"]["at least 5 poses"])

    def test_euler_round_trip_matches_kortex_convention(self):
        angles = {"theta_x_deg": 30., "theta_y_deg": -20., "theta_z_deg": 70.}
        back = euler_from_matrix(rotation(angles))
        for key in angles:
            self.assertAlmostEqual(back[key], angles[key], places=9)

    def test_tool_transform_composition(self):
        current = {"x_m": 0., "y_m": 0., "z_m": .13, "theta_x_deg": 0., "theta_y_deg": 0., "theta_z_deg": 0.}
        new = kortex_tool_transform(current, np.asarray([.01, 0., .05]))
        self.assertAlmostEqual(new["x_m"], .01)
        self.assertAlmostEqual(new["z_m"], .18)
        self.assertIsNone(kortex_tool_transform(None, np.zeros(3)))

    def test_solve_cli_round_trip(self):
        from scripts import pivot_tcp_calibration as module
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"poses.json"
            path.write_text(json.dumps({"poses": synthetic_poses(TIP, POINT, VARIED, noise_m=.0002)}))
            args = type("Args", (), {"poses": path, "exclude": [], "output": Path(folder)/"result.json"})()
            self.assertEqual(module.solve(args), 0)
            self.assertTrue((Path(folder)/"result.json").exists())


if __name__ == "__main__":
    unittest.main()
