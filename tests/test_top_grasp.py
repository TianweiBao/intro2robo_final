"""Offline tests: top-grasp geometry, tip calibration, target fusion, planner, executor guards."""
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np

from pipette_sim import top_grasp as tg
from pipette_sim.top_grasp_execution import execute_plan

SETTINGS = json.loads((ROOT/"config/top_grasp_hover.json").read_text())
# Last stopped pose from outputs/arm_bringup/post_continuous_height_stop_telemetry.json
START_DEG = np.degrees([0.14534121754274754, -0.3596268820176842, 1.374895262273104,
                        -1.5860748819686812, -1.2173714143237895, -1.2914333916066738]).tolist()


def pose(xyz, euler):
    return dict(zip(tg.POSE_KEYS, list(xyz)+[euler[k] for k in tg.POSE_KEYS[3:]]))


def touch(tip, reference, yaw, group, *, noise=None, known_xy=False, tilt=(180., 0.)):
    rotation = tg.rotation_xyz_extrinsic(tilt[0], tilt[1], yaw)
    tool = np.asarray(reference)-rotation @ np.asarray(tip)
    if noise is not None:
        tool = tool+noise
    return dict(group=group, tool_pose=pose(tool, tg.euler_from_rotation(rotation)), reference_z_m=reference[2],
                reference_xy_m=list(reference[:2]) if known_xy else None)


class OrientationTests(unittest.TestCase):
    def test_vertical_tool_points_down_and_yaw_round_trips(self):
        for yaw in (-170, -37, 0, 45, 179):
            rotation = tg.vertical_rotation(yaw)
            np.testing.assert_allclose(rotation[:, 2], [0, 0, -1], atol=1e-12)
            self.assertAlmostEqual(tg.tilt_from_vertical_deg(rotation), 0, places=6)
            self.assertAlmostEqual(tg.heading_yaw_deg(rotation), yaw, places=6)

    def test_equivalent_kortex_euler_triple_is_also_vertical(self):
        # Kortex may report (0, 180, yaw+180) for the same vertical orientation.
        self.assertLess(tg.tilt_from_vertical_deg(pose([0, 0, 0], dict(theta_x_deg=0, theta_y_deg=180, theta_z_deg=30))), 1e-6)
        euler = tg.euler_from_rotation(tg.vertical_rotation(30))
        np.testing.assert_allclose(tg.rotation_xyz_extrinsic(*euler.values()), tg.vertical_rotation(30), atol=1e-12)

    def test_rotation_log_near_180_degrees(self):
        rotation = tg.rotation_xyz_extrinsic(180, 0, 0)
        self.assertAlmostEqual(np.linalg.norm(tg.rotation_log(rotation)), np.pi, places=6)

    def test_tool_for_tip_round_trip(self):
        tip = [.001, -.002, .09]
        rotation = tg.vertical_rotation(65)
        tool = tg.tool_position_for_tip([.4, -.02, .21], rotation, tip)
        np.testing.assert_allclose(tg.tip_position(pose(tool, tg.vertical_orientation(65)), tip), [.4, -.02, .21], atol=1e-12)
        self.assertAlmostEqual(tool[2], .30, places=9)  # tool above tip by the tip length


class TipCalibrationTests(unittest.TestCase):
    TIP = np.array([.0015, -.0008, .095])

    def observations(self, noise=0., rng=None):
        rng = rng or np.random.default_rng(1)
        rows = [touch(self.TIP, [.40, -.02, 0.], yaw, "plate", noise=rng.normal(0, noise, 3))
                for yaw in (0, 90, 180, 270)]
        rows += [touch(self.TIP, [.36, .05, .0254], yaw, "block", noise=rng.normal(0, noise, 3))
                 for yaw in (-60, 60, 180)]
        return rows

    def test_recovers_tip_and_reference_exactly(self):
        result = tg.solve_tip_calibration(self.observations(), gates=SETTINGS["tip_calibration_gates"])
        np.testing.assert_allclose(result["tip_in_tool_m"], self.TIP, atol=1e-9)
        np.testing.assert_allclose(result["group_reference_xy_m"]["plate"], [.40, -.02], atol=1e-9)
        self.assertTrue(result["accepted"], result["checks"])

    def test_small_noise_is_accepted_with_submillimetre_error(self):
        result = tg.solve_tip_calibration(self.observations(noise=.0001), gates=SETTINGS["tip_calibration_gates"])
        self.assertTrue(result["accepted"], result["checks"])
        self.assertLess(np.linalg.norm(np.subtract(result["tip_in_tool_m"], self.TIP)), .0003)

    def test_single_yaw_cannot_separate_lateral_offset(self):
        rows = [touch(self.TIP, [.40, -.02, 0.], 0, "plate") for _ in range(4)]
        result = tg.solve_tip_calibration(rows, gates=SETTINGS["tip_calibration_gates"])
        self.assertFalse(result["checks"]["lateral_offset_observable"])
        self.assertFalse(result["accepted"])

    def test_known_reference_xy_makes_single_yaw_observable(self):
        rows = [touch(self.TIP, [.40, -.02, 0.], 0, "hole", known_xy=True) for _ in range(4)]
        result = tg.solve_tip_calibration(rows, gates=SETTINGS["tip_calibration_gates"])
        np.testing.assert_allclose(result["tip_in_tool_m"], self.TIP, atol=1e-9)
        self.assertTrue(result["checks"]["lateral_offset_observable"])

    def test_bad_touch_fails_residual_gate(self):
        rows = self.observations()
        rows[2]["tool_pose"]["x_m"] += .003  # tip 3 mm off the dot on one touch
        result = tg.solve_tip_calibration(rows, gates=SETTINGS["tip_calibration_gates"])
        self.assertFalse(result["accepted"])
        self.assertFalse(result["checks"]["residual_max_ok"])

    def test_height_scatter_has_its_own_gate(self):
        rows = self.observations()
        rows[2]["tool_pose"]["z_m"] += .002  # 2 mm height scatter: within the relaxed 3 mm Z gate
        result = tg.solve_tip_calibration(rows, gates=SETTINGS["tip_calibration_gates"])
        self.assertTrue(result["checks"]["residual_z_ok"])
        self.assertTrue(result["checks"]["residual_max_ok"])
        rows[2]["tool_pose"]["z_m"] += .006
        self.assertFalse(tg.solve_tip_calibration(rows, gates=SETTINGS["tip_calibration_gates"])["checks"]["residual_z_ok"])

    def test_tilted_poses_fail_vertical_gate(self):
        rows = [touch(self.TIP, [.40, -.02, 0.], yaw, "plate", tilt=(175., 0.)) for yaw in (0, 90, 180, 270)]
        self.assertFalse(tg.solve_tip_calibration(rows, gates=SETTINGS["tip_calibration_gates"])["checks"]["near_vertical_poses"])

    def test_verify_reports_independent_height_error(self):
        result = tg.solve_tip_calibration(self.observations(), gates=SETTINGS["tip_calibration_gates"])
        check = [touch(self.TIP+[0, 0, .0005], [.38, 0., .050], 30, "gauge", known_xy=True)]
        row = tg.verify_tip_calibration(result, check)[0]
        self.assertAlmostEqual(row["z_error_mm"], .5, places=6)

    def test_hover_only_profile_relaxes_lateral_gates_only(self):
        rows = self.observations()
        rows[2]["tool_pose"]["x_m"] += .003
        strict = tg.solve_tip_calibration(rows, gates=SETTINGS["tip_calibration_gates"])
        hover = tg.solve_tip_calibration(rows, gates={k: v for k, v in SETTINGS["tip_calibration_gates_hover_only"].items()
                                                       if k != "note"})
        self.assertFalse(strict["accepted"])
        self.assertTrue(hover["accepted"], hover["checks"])
        self.assertLessEqual(SETTINGS["tip_calibration_gates_hover_only"]["max_lateral_offset_mm"], 50)

    def nut_and_flat(self, tip, seat_z=.170, flat_z=.1723):
        """Rack-top procedure: tip seated in a glued nut (height unknown) at 3 yaws, plus flat touches."""
        rows = [dict(touch(tip, [.30, .05, seat_z], yaw, "nut"), reference_z_m=None) for yaw in (0, 90, 180)]
        rows += [touch(tip, [.32, .08, flat_z], yaw, "rack_top_flat") for yaw in (0, 90, 180)]
        return rows

    def test_nut_lateral_only_plus_flat_touches_recover_side_mounted_tip(self):
        tip = np.array([.0011, -.0298, .1901])
        result = tg.solve_tip_calibration(self.nut_and_flat(tip), gates=SETTINGS["tip_calibration_gates"])
        np.testing.assert_allclose(result["tip_in_tool_m"], tip, atol=1e-9)
        self.assertTrue(result["accepted"], result["checks"])
        self.assertIsNone(result["residuals_mm"][0][2])
        json.dumps(result, allow_nan=False)  # report stays valid JSON

    def test_nut_only_cannot_give_tip_length(self):
        rows = [r for r in self.nut_and_flat(self.TIP) if r["group"] == "nut"]
        result = tg.solve_tip_calibration(rows, gates=SETTINGS["tip_calibration_gates"])
        self.assertEqual(len(rows), 3)
        self.assertFalse(result["checks"]["tip_length_referenced"])
        self.assertFalse(result["accepted"])

    def test_wrong_flat_height_shifts_length_but_not_lateral(self):
        tip = np.array([.0011, -.0298, .1901])
        rows = self.nut_and_flat(tip)
        for r in rows[3:]:
            r["reference_z_m"] -= .010  # the earlier 171.45-vs-181.61 style mistake
        result = tg.solve_tip_calibration(rows, gates=SETTINGS["tip_calibration_gates"])
        np.testing.assert_allclose(result["tip_in_tool_m"][:2], tip[:2], atol=1e-9)
        self.assertAlmostEqual(result["tip_in_tool_m"][2]-tip[2], .010, places=9)

    def test_verify_skips_height_for_lateral_only_rows(self):
        result = tg.solve_tip_calibration(self.observations(), gates=SETTINGS["tip_calibration_gates"])
        check = [dict(touch(self.TIP, [.38, 0., .05], 30, "nut", known_xy=True), reference_z_m=None)]
        self.assertIsNone(tg.verify_tip_calibration(result, check)[0]["z_error_mm"])

    def test_execution_requires_accepted_calibration(self):
        result = tg.solve_tip_calibration([touch(self.TIP, [.40, -.02, 0.], 0, "p")], gates=SETTINGS["tip_calibration_gates"])
        with self.assertRaises(ValueError):
            tg.check_tip_calibration(result, require_accepted=True)


class FusionTests(unittest.TestCase):
    INTRINSICS = dict(camera_matrix=[[900, 0, 640], [0, 900, 360], [0, 0, 1]], distortion_coefficients=[0, 0, 0, 0, 0])
    CAMERA = np.array([[-1, 0, 0, .42], [0, 1, 0, 0], [0, 0, -1, .68], [0, 0, 0, 1.]])  # looking straight down
    OPENINGS = [[-.025, -.025, 0], [.025, -.025, 0], [-.025, .025, 0], [.025, .025, 0]]

    def pixel_for(self, point):
        return tg.project_base_points([point], self.INTRINSICS, self.CAMERA)[0]

    def rack(self, center_xyz):
        matrix = np.eye(4)
        matrix[:3, 3] = center_xyz
        return matrix

    def test_overhead_ray_at_fallback_height(self):
        opening = np.array([.40, -.03, .18])
        result = tg.fuse_opening_target(overhead_pixel=self.pixel_for(opening), overhead_intrinsics=self.INTRINSICS,
                                        T_base_from_overhead=self.CAMERA, fallback_rim_z_m=.18)
        np.testing.assert_allclose(result["rim_base_m"], opening, atol=1e-9)
        self.assertEqual(result["z_source"], "measured_fallback_rim_height")

    def test_empirical_xy_correction_shifts_rim_and_is_reported(self):
        opening = np.array([.40, -.03, .18])
        result = tg.fuse_opening_target(overhead_pixel=self.pixel_for(opening), overhead_intrinsics=self.INTRINSICS,
                                        T_base_from_overhead=self.CAMERA, fallback_rim_z_m=.18,
                                        xy_correction_m=(.0064, -.0009))
        np.testing.assert_allclose(result["rim_base_m"], opening+[.0064, -.0009, 0], atol=1e-9)
        np.testing.assert_allclose(result["overhead_ray_rim_base_m"], opening, atol=1e-9)
        np.testing.assert_allclose(result["xy_correction_mm"], [6.4, -.9])
        with self.assertRaises(ValueError):
            tg.fuse_opening_target(overhead_pixel=self.pixel_for(opening), overhead_intrinsics=self.INTRINSICS,
                                   T_base_from_overhead=self.CAMERA, fallback_rim_z_m=.18, xy_correction_m=(.03, 0))

    def test_affine_correction_applies_and_refuses_extrapolation(self):
        A, b = [[1.0, 0.0], [0.0, 1.1]], [2.0, -1.0]
        correction = tg.affine_xy_correction(A, b, [[380, -60], [420, 0]], 10.)
        opening = np.array([.40, -.03, .18])
        result = tg.fuse_opening_target(overhead_pixel=self.pixel_for(opening), overhead_intrinsics=self.INTRINSICS,
                                        T_base_from_overhead=self.CAMERA, fallback_rim_z_m=.18, xy_correction_m=correction)
        np.testing.assert_allclose(result["rim_base_m"], [.402, -.03*1.1-.001, .18], atol=1e-9)
        with self.assertRaises(ValueError):
            correction([.50, -.03])

    def test_accepted_side_supplies_height(self):
        rack = self.rack([.425, -.005, .17])
        opening = np.array([.40, -.03, .18])
        result = tg.fuse_opening_target(overhead_pixel=self.pixel_for(opening), overhead_intrinsics=self.INTRINSICS,
                                        T_base_from_overhead=self.CAMERA, fallback_rim_z_m=.19, side_rack_level=rack,
                                        side_accepted=True, openings_rack_xyz=self.OPENINGS, rim_above_rack_top_m=.01)
        self.assertEqual(result["z_source"], "side_camera_rack_frame")
        np.testing.assert_allclose(result["rim_base_m"], opening, atol=1e-9)
        self.assertEqual(result["side_nearest_opening_index"], 1)

    def test_accepted_side_disagreement_rejects(self):
        rack = self.rack([.435, -.005, .17])  # 10 mm away from the overhead opening
        with self.assertRaises(ValueError):
            tg.fuse_opening_target(overhead_pixel=self.pixel_for([.40, -.03, .18]), overhead_intrinsics=self.INTRINSICS,
                                   T_base_from_overhead=self.CAMERA, fallback_rim_z_m=.18, side_rack_level=rack,
                                   side_accepted=True, openings_rack_xyz=self.OPENINGS, rim_above_rack_top_m=.01)

    def test_provisional_side_is_reported_not_used(self):
        rack = self.rack([.435, -.005, .15])
        result = tg.fuse_opening_target(overhead_pixel=self.pixel_for([.40, -.03, .18]), overhead_intrinsics=self.INTRINSICS,
                                        T_base_from_overhead=self.CAMERA, fallback_rim_z_m=.18, side_rack_level=rack,
                                        side_accepted=False, openings_rack_xyz=self.OPENINGS, rim_above_rack_top_m=.01)
        self.assertFalse(result["side_used_for_z"])
        self.assertAlmostEqual(result["rim_z_m"], .18)
        self.assertAlmostEqual(result["overhead_side_disagreement_mm"], 10, places=6)

    def test_level_rack_rejects_large_tilt(self):
        tilted = np.eye(4)
        tilted[:3, :3] = tg.rotation_xyz_extrinsic(8, 0, 30)
        with self.assertRaises(ValueError):
            tg.level_rack(tilted)
        level, _ = tg.level_rack(np.r_[np.c_[tg.rotation_xyz_extrinsic(2, 0, 30), [.4, 0, .17]], [[0, 0, 0, 1]]])
        self.assertAlmostEqual(tg.heading_yaw_deg(level[:3, :3]), 30, places=1)
        self.assertAlmostEqual(level[2, 2], 1)

    def test_colour_selection_rejects_ambiguity(self):
        class Obs:
            def __init__(self, color, area, center):
                self.color, self.area_px, self.image_center_px, self.bbox_px = color, area, center, (0, 0, 1, 1)
        pixel, info = tg.select_color_pixel([Obs("red", 3000, (465, 365)), Obs("blue", 2900, (551, 359))], "red")
        self.assertEqual(pixel, [465., 365.])
        with self.assertRaises(ValueError):
            tg.select_color_pixel([Obs("red", 3000, (1, 1)), Obs("red", 2500, (9, 9))], "red")


class PlannerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = tg.ArmModel()
        cls.tip = [0, 0, .06]
        cls.rim = [.40, -.014, .1816]
        cls.plan, cls.summary = tg.plan_top_grasp_hover(cls.model, START_DEG, cls.rim, cls.tip, SETTINGS)

    def test_hover_puts_vertical_tip_at_clearance_above_rim(self):
        xyz, rotation = self.model.fk(self.plan["hover_joints_deg"])
        self.assertLess(tg.tilt_from_vertical_deg(rotation), .01)
        tip = xyz+rotation @ np.asarray(self.tip)
        np.testing.assert_allclose(tip, np.asarray(self.rim)+[0, 0, SETTINGS["hover"]["clearance_above_rim_mm"]/1000], atol=2e-4)

    def test_plan_respects_margins_and_singularity_limits(self):
        limits = SETTINGS["limits"]
        self.assertTrue(self.plan["passes"])
        self.assertGreaterEqual(self.plan["min_joint_margin_deg"], limits["min_joint_margin_deg"])
        self.assertGreaterEqual(self.plan["min_sigma"], limits["min_jacobian_sigma"])
        self.assertGreaterEqual(self.plan["min_wrist_bend_deg"], limits["min_wrist_bend_deg"])
        self.assertEqual([s["name"] for s in self.plan["stages"]][-2:],
                         ["joint_move_to_vertical_prehover", "vertical_descent_to_hover"])
        for stage in self.plan["stages"]:
            self.assertGreaterEqual(stage["worst_clearance"]["clearance_m"], 0)

    def test_descent_is_straight_down(self):
        transit, hover = np.asarray(self.plan["transit_tool_m"]), np.asarray(self.plan["hover_tool_m"])
        np.testing.assert_allclose(transit[:2], hover[:2], atol=1e-12)
        self.assertGreater(transit[2], hover[2])

    def test_out_of_reach_reports_vertical_reach(self):
        with self.assertRaises(tg.PlanningError) as caught:
            tg.plan_top_grasp_hover(self.model, START_DEG, [.468, -.014, .1816], [0, 0, .15], SETTINGS)
        self.assertIn("max reachable vertical tool Z", str(caught.exception))

    def test_rejects_clearance_below_minimum(self):
        settings = json.loads(json.dumps(SETTINGS))
        settings["hover"]["clearance_above_rim_mm"] = 5
        with self.assertRaises(ValueError):
            tg.plan_top_grasp_hover(self.model, START_DEG, self.rim, self.tip, settings)


class FakeRobot:
    """Kinematic fake: joint moves set joints, Cartesian moves solve model IK."""

    def __init__(self, model, joints, *, tool=None, ik_offset=0., tilt_during_descent=False):
        self.model, self.joints = model, list(joints)
        self.tool = tool or SETTINGS["tool"]["expected_kortex_tool_transform"]
        self.ik_offset, self.tilt_during_descent = ik_offset, tilt_during_descent
        self.moves, self.stopped = [], False

    def pose(self):
        xyz, rotation = self.model.fk(self.joints)
        return pose(xyz, tg.euler_from_rotation(rotation))

    def read_pair(self):
        return self.pose(), self.pose()

    def joints_deg(self):
        return list(self.joints)

    def check_faults(self):
        pass

    def tool_configuration(self):
        return dict(self.tool)

    def native_ik(self, target, guess):
        q, _ = self.model.ik(guess, tg.pose_xyz(target), tg.pose_rotation(target))
        return (q+[self.ik_offset, 0, 0, 0, 0, 0]).tolist()

    def reach_joints(self, goal, speed, monitor):
        self.moves.append(("joint", list(goal)))
        self.joints = list(goal)
        monitor()

    def move_cartesian(self, target, speed, monitor):
        self.moves.append(("cartesian", dict(target)))
        q, error = self.model.ik(self.joints, tg.pose_xyz(target), tg.pose_rotation(target))
        assert error < 1e-5
        self.joints = q.tolist()
        if self.tilt_during_descent:
            self.joints[4] += 3.  # wrist bends: pipette no longer vertical
        monitor()

    def stop(self):
        self.stopped = True


class ExecutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = tg.ArmModel()
        cls.tip_calibration = dict(scope="top_grasp_vertical_pipette_tip_calibration", tip_in_tool_m=[0, 0, .06],
                                   accepted=True, kortex_tool_transform=SETTINGS["tool"]["expected_kortex_tool_transform"])
        cls.plan, _ = tg.plan_top_grasp_hover(cls.model, START_DEG, [.40, -.014, .1816], [0, 0, .06], SETTINGS)

    def run_plan(self, robot, *, answer="HOVER", calibration=None):
        report, saves = {}, []
        execute_plan(robot, self.plan, SETTINGS, calibration or self.tip_calibration, report, lambda: saves.append(1),
                     settle=lambda check: (check(), robot.pose())[1], confirm=lambda _prompt: answer)
        return report

    def test_happy_path_reaches_hover_with_joint_then_vertical_moves(self):
        robot = FakeRobot(self.model, START_DEG)
        report = self.run_plan(robot)
        self.assertEqual(report["status"], "hover_reached_inspect_alignment")
        self.assertEqual([kind for kind, _ in robot.moves], ["joint", "cartesian"])
        self.assertLess(np.linalg.norm(report["final_tip_error_mm"]), .2)
        self.assertFalse(report["insertion_commanded"])

    def test_operator_cancel_sends_nothing(self):
        robot = FakeRobot(self.model, START_DEG)
        report = self.run_plan(robot, answer="no")
        self.assertEqual(report["status"], "cancelled_by_operator")
        self.assertEqual(robot.moves, [])
        self.assertFalse(report["motion_command_sent"])

    def test_unaccepted_tip_calibration_refused_before_motion(self):
        robot = FakeRobot(self.model, START_DEG)
        with self.assertRaises(ValueError):
            self.run_plan(robot, calibration=dict(self.tip_calibration, accepted=False))
        self.assertEqual(robot.moves, [])

    def test_moved_robot_refused(self):
        robot = FakeRobot(self.model, np.add(START_DEG, [3, 0, 0, 0, 0, 0]).tolist())
        with self.assertRaises(ValueError):
            self.run_plan(robot)
        self.assertEqual(robot.moves, [])

    def test_controller_ik_branch_mismatch_refused(self):
        robot = FakeRobot(self.model, START_DEG, ik_offset=10.)
        with self.assertRaises(ValueError):
            self.run_plan(robot)
        self.assertEqual(robot.moves, [])

    def test_wrong_tool_transform_refused(self):
        tool = dict(SETTINGS["tool"]["expected_kortex_tool_transform"], z_m=.15)
        robot = FakeRobot(self.model, START_DEG, tool=tool)
        with self.assertRaises(ValueError):
            self.run_plan(robot)
        self.assertEqual(robot.moves, [])

    def test_tilt_during_descent_stops_robot(self):
        robot = FakeRobot(self.model, START_DEG, tilt_during_descent=True)
        with self.assertRaises(ValueError):
            self.run_plan(robot)
        self.assertTrue(robot.stopped)


if __name__ == "__main__":
    unittest.main()
