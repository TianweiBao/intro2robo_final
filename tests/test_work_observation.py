"""WORK stops, estimate-only planning boundaries and robot execution guards."""
import copy
from contextlib import ExitStack
import inspect
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import mujoco
import numpy as np

from pipette_sim.ik import ARM_JOINTS
from pipette_sim.labware_pose import estimate_labware, load_pose_policy
from pipette_sim.object_frames import load_object_frames
from pipette_sim.sim import PipetteSim
from pipette_sim.transforms import make_transform_matrix
from pipette_sim.work_observation import (WorkMotionError, _retime, _start_blend, estimated_collision_model,
    execute_work_trajectory, fixture_estimates, load_work_settings, plan_work_trajectory, work_goal)
from scripts.build_vision_geometry import export_calibration
from scripts.move_to_work import WorkCameraViews, run, scene_settings


class WorkObservationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.settings = load_work_settings()
        cls.geometry = load_object_frames()
        sim = PipetteSim()
        try:
            calibration = export_calibration()
            cls.prediction = estimate_labware(sim.render("side", *calibration["image_size_px"]), calibration,
                                               cls.geometry, load_pose_policy())
            cls.rack, cls.dish = fixture_estimates(cls.prediction)
            cls.qpos = sim.data.qpos.copy()
            cls.trajectory = plan_work_trajectory(cls.geometry, cls.rack, cls.dish, cls.qpos, cls.settings)
        finally:
            sim.close()

    def simulation(self):
        sim = PipetteSim()
        self.addCleanup(sim.close)
        return sim

    def test_level_prior_keeps_estimated_xyz_and_yaw(self):
        yaw, tilt = .8, .025
        rz, _ = cv2.Rodrigues(np.array([0., 0., yaw]))
        rx, _ = cv2.Rodrigues(np.array([tilt, 0., 0.]))
        raw = make_transform_matrix(rz @ rx, [.28, -.15, .19])
        goal = work_goal(raw, self.settings)
        level = np.array(goal["T_base_from_rack_level"])
        np.testing.assert_allclose(level[:3, :3], rz, atol=1e-9)
        np.testing.assert_allclose(level[:3, 3], raw[:3, 3])
        tcp = np.array(goal["T_base_from_tcp_work"])
        np.testing.assert_allclose(tcp[:3, 2], [0., 0., -1.])
        np.testing.assert_allclose(tcp[:3, 3], [.28, -.15, .255])
        np.testing.assert_allclose(goal["T_base_from_rack_raw"], raw)

    def test_tilted_or_missing_fixture_estimates_reject(self):
        rotation, _ = cv2.Rodrigues(np.array([.2, 0., 0.]))
        with self.assertRaises(WorkMotionError):
            work_goal(make_transform_matrix(rotation, [.28, -.15, .185]), self.settings)
        for fixture in ("rack", "dish"):
            prediction = copy.deepcopy(self.prediction)
            prediction["objects"][fixture]["valid"] = False
            with self.assertRaisesRegex(WorkMotionError, fixture):
                fixture_estimates(prediction)
            prediction["objects"][fixture]["valid"] = True
            prediction["objects"][fixture]["T_base_from_object"] = None
            with self.assertRaises(WorkMotionError):
                fixture_estimates(prediction)

    def test_collision_scene_uses_supplied_estimates_and_known_geometry(self):
        rack = np.asarray(work_goal(self.rack, self.settings)["T_base_from_rack_level"])
        rack[0, 3] += .04
        model, data, world_from_base = estimated_collision_model(self.geometry, rack, self.dish, .02, self.qpos)
        for fixture, expected, proxy in (("rack", rack, "rack_base"), ("dish", self.dish, "dish_bottom")):
            definition = self.geometry["objects"][fixture]
            body = data.body(definition["model_body"])
            actual = make_transform_matrix(body.xmat.reshape(3, 3), body.xpos) @ definition["T_body_from_object"]
            np.testing.assert_allclose(actual, world_from_base @ expected, atol=1e-8)
            root, proxy_id = model.body(definition["model_body"]).id, model.geom(proxy).id
            for gid, body_id in enumerate(model.geom_bodyid):
                current = int(body_id)
                while current and current != root:
                    current = int(model.body_parentid[current])
                if current == root and gid != proxy_id:
                    self.assertEqual(model.geom_contype[gid], 0)
                    self.assertEqual(model.geom_conaffinity[gid], 0)
            self.assertEqual(model.geom_type[proxy_id], mujoco.mjtGeom.mjGEOM_BOX)

    def test_planner_cannot_read_live_fixture_truth(self):
        # The API has no live simulator/data argument. Mutating a live scene has
        # no effect on the path given identical estimates and observed joints.
        self.assertNotIn("sim", inspect.signature(plan_work_trajectory).parameters)
        sim = self.simulation()
        sim.model.body_pos[sim.model.body("tube_rack").id] += [.3, .2, .1]
        sim.model.body_pos[sim.model.body("dish").id] += [-.2, .1, .2]
        mujoco.mj_forward(sim.model, sim.data)
        planned = plan_work_trajectory(self.geometry, self.rack, self.dish, self.qpos, self.settings)
        self.assertEqual(planned["points"], self.trajectory["points"])
        self.assertEqual(planned["goal"], self.trajectory["goal"])

    def test_retiming_obeys_velocity_and_acceleration_limits(self):
        q = np.vstack((np.zeros(6), np.ones(6)*.01, np.ones(6)*.02, np.zeros(6)))
        times, joints, velocity, acceleration = _retime(q, .02, self.settings)
        self.assertLessEqual(velocity, self.settings["max_joint_velocity_rad_s"]*1.000001)
        self.assertLessEqual(acceleration, self.settings["max_joint_acceleration_rad_s2"]*1.000001)
        np.testing.assert_allclose(np.diff(times), .02)
        np.testing.assert_allclose(joints[[0, -1]], q[[0, -1]])

    def test_start_correction_is_smooth_and_respects_joint_acceleration(self):
        first = np.array([.001, -.002, .0015, .0005, -.001, .0002])
        blend = _start_blend(np.zeros(6), first, .02, self.settings)
        np.testing.assert_allclose(blend[-1], first)
        q = np.vstack((np.zeros(6), blend))
        velocities = np.diff(q, axis=0)/.02
        accelerations = np.diff(np.vstack((np.zeros((1, 6)), velocities, np.zeros((1, 6)))), axis=0)/.02
        self.assertLessEqual(np.max(abs(accelerations)), self.settings["max_joint_acceleration_rad_s2"])
        self.assertLessEqual(np.max(abs(velocities)), self.settings["max_joint_velocity_rad_s"])

    def test_start_blend_does_not_change_target_or_collision_checks(self):
        self.assertLessEqual(self.trajectory["start_blend_max_position_error_m"], .0002)
        self.assertIn("sampled checks", self.trajectory["collision_model"])

    def test_local_color_move_has_no_extra_upward_lift(self):
        qpos = self.qpos.copy()
        sim = self.simulation()
        qpos[sim.arm_qadr] = self.trajectory["points"][-1]["positions"]
        target = np.array(self.trajectory["goal"]["T_base_from_tcp_work"])
        target[0, 3] += .01
        target[2, 3] -= .03
        local = plan_work_trajectory(self.geometry, self.rack, self.dish, qpos, self.settings,
                                     T_base_from_tcp_target=target, goal_name="color_hover", path_mode="above_rack")
        vertices = np.array(local["path_vertices_base_m"])
        self.assertLessEqual(vertices[:, 2].max(), vertices[0, 2]+1e-9)
        self.assertAlmostEqual(vertices[-1, 2], target[2, 3])

    def test_free_space_speed_profile_is_about_fifty_percent_faster(self):
        previous = dict(self.settings, speed_multiplier=1., cartesian_speed_m_s=.04, heading_speed_rad_s=.5,
                        max_joint_velocity_rad_s=.6, max_joint_acceleration_rad_s2=1.5)
        slow = plan_work_trajectory(self.geometry, self.rack, self.dish, self.qpos, previous)
        ratio = slow["duration_s"]/self.trajectory["duration_s"]
        self.assertGreater(ratio, 1.35)
        self.assertLess(ratio, 1.65)

    def test_ik_failure_rejects_entire_plan_before_execution(self):
        with patch("pipette_sim.work_observation.VerticalIK.solve", return_value=(np.zeros(6), False)), \
             patch("pipette_sim.work_observation.VerticalIK.solve_robust", return_value=(np.zeros(6), False)):
            with self.assertRaisesRegex(WorkMotionError, "IK failed"):
                plan_work_trajectory(self.geometry, self.rack, self.dish, self.qpos, self.settings)

    def test_start_collision_rejects_before_execution(self):
        with patch("pipette_sim.work_observation.model_contacts", return_value=["synthetic collision"]):
            with self.assertRaisesRegex(WorkMotionError, "Start state"):
                plan_work_trajectory(self.geometry, self.rack, self.dish, self.qpos, self.settings)

    def test_execution_rejects_stale_start_names_and_timing_before_commands(self):
        sim = self.simulation()
        for mutation in ("start", "names", "time", "dt", "nonfinite", "limits"):
            trajectory = copy.deepcopy(self.trajectory)
            if mutation == "start":
                trajectory["points"][0]["positions"][0] += .1
            elif mutation == "names":
                trajectory["joint_names"] = list(reversed(ARM_JOINTS))
            elif mutation == "time":
                trajectory["points"][1]["time_from_start"]["sec"] = 1
            elif mutation == "dt":
                trajectory["dt_s"] = .01
            elif mutation == "nonfinite":
                trajectory["points"][-1]["positions"][0] = float("nan")
            else:
                trajectory["points"][-1]["positions"][0] = 100.
            with self.subTest(mutation=mutation), patch.object(sim, "set_arm_targets") as commands:
                with self.assertRaises(WorkMotionError):
                    execute_work_trajectory(sim, trajectory, self.settings)
                commands.assert_not_called()

    def test_tracking_failure_holds_without_advancing_remaining_path(self):
        sim = self.simulation()
        with patch.object(sim, "tcp", return_value=np.array([9., 9., 9.])), \
             patch.object(sim, "set_arm_targets", wraps=sim.set_arm_targets) as commands:
            with self.assertRaisesRegex(WorkMotionError, "tracking error"):
                execute_work_trajectory(sim, self.trajectory, self.settings)
            self.assertEqual(commands.call_count, 2)  # first sample, then hold
            np.testing.assert_allclose(commands.call_args.args[0], sim.arm_q)

    def test_rgb_to_work_integration_stops_without_transfer(self):
        sim = self.simulation()
        with tempfile.TemporaryDirectory() as directory:
            result = run(sim, seed=0, color="blue", settings=self.settings, output_dir=directory)
            self.assertEqual(result["status"], "reached_work")
            self.assertLessEqual(result["execution"]["arrival_error_to_command_m"], .002)
            self.assertLessEqual(result["execution"]["arrival_orientation_error_deg"], 1.)
            events = result["evaluation_only"]["events"]
            for key in ("aspirated_ul", "dispensed_ul", "robot_collision_steps", "self_collision_steps", "tip_contact_steps"):
                self.assertEqual(events[key], 0)
            self.assertGreater(result["evaluation_only"]["tip_height_above_actual_rim_m"], .05)
            self.assertTrue((Path(directory)/"wrist_work_rgb.png").exists())
            saved = json.loads((Path(directory)/"joint_trajectory.json").read_text())
            self.assertEqual(saved["joint_names"], list(ARM_JOINTS))
            self.assertNotIn("evaluation_only", saved)

    def test_failed_preflight_never_executes_and_truth_scoring_follows_decision(self):
        sim = self.simulation()
        order = []
        def fail(*args, **kwargs):
            order.append("plan_rejected")
            raise WorkMotionError("synthetic preflight rejection")
        def score(*args):
            order.append("oracle")
            return {}
        with tempfile.TemporaryDirectory() as directory, \
             patch("scripts.move_to_work.plan_work_trajectory", side_effect=fail), \
             patch("scripts.move_to_work.execute_work_trajectory") as execute, \
             patch("scripts.move_to_work.evaluate_prediction", side_effect=score):
            result = run(sim, seed=0, color="red", settings=self.settings, output_dir=directory)
            self.assertEqual(result["status"], "rejected_before_motion")
            execute.assert_not_called()
        self.assertEqual(order, ["plan_rejected", "oracle"])

    def test_plan_only_does_not_execute_or_generate_work_capture(self):
        sim = self.simulation()
        with tempfile.TemporaryDirectory() as directory, patch("scripts.move_to_work.execute_work_trajectory") as execute:
            result = run(sim, seed=0, color="green", settings=self.settings, output_dir=directory, plan_only=True)
            self.assertEqual(result["status"], "planned_only")
            execute.assert_not_called()
            self.assertFalse((Path(directory)/"wrist_work_rgb.png").exists())
        scene = scene_settings(self.settings)
        self.assertEqual((scene.side_cam_pos, scene.side_cam_rot_deg, scene.wrist_cam_pos, scene.wrist_cam_rot_deg), (0., 0., 0., 0.))


class WorkCameraViewsTests(unittest.TestCase):
    """Exercise real RGB detection/render annotations without opening GUI windows."""

    def gui(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        mocks = {}
        for name in ("namedWindow", "resizeWindow", "imshow", "waitKey", "pollKey", "getWindowProperty", "destroyWindow"):
            mocks[name] = stack.enter_context(patch(f"scripts.move_to_work.cv2.{name}"))
        mocks["waitKey"].return_value = -1
        mocks["pollKey"].return_value = -1
        mocks["getWindowProperty"].return_value = 1.
        return mocks

    def test_live_ids_use_fresh_rgb_and_wrist_colors_are_not_swapped(self):
        gui = self.gui()
        blank = np.full((720, 1280, 3), 255, np.uint8)
        side = blank.copy()
        marker = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), 10, 180)
        side[200:380, 400:580] = marker[:, :, None]
        wrist = np.full_like(blank, [11, 22, 33])
        frames = {"side": side, "wrist": wrist}
        # Deliberately expose only render(): no robot or labware truth available.
        sim = SimpleNamespace(render=Mock(side_effect=lambda camera, *_: frames[camera].copy()))
        with WorkCameraViews(sim) as views, patch("scripts.move_to_work.cv2.aruco.drawDetectedMarkers", wraps=cv2.aruco.drawDetectedMarkers) as draw:
            self.assertTrue(views.update(force=True))
            np.testing.assert_array_equal(draw.call_args.args[2], [[10]])
            np.testing.assert_array_equal(gui["imshow"].call_args.args[1], cv2.cvtColor(wrist, cv2.COLOR_RGB2BGR))
            draw.reset_mock()
            frames["side"] = blank
            self.assertTrue(views.update(force=True))
            draw.assert_not_called()  # Lost tags are not drawn from cached poses.
        self.assertEqual(sim.render.call_count, 4)

    def test_throttle_still_processes_quit_and_closing_does_not_reopen_windows(self):
        gui = self.gui()
        sim = SimpleNamespace(render=Mock(return_value=np.full((720, 1280, 3), 255, np.uint8)))
        with patch("scripts.move_to_work.time.monotonic", return_value=0.) as now, WorkCameraViews(sim, fps=10.) as views:
            self.assertTrue(views.update())
            self.assertTrue(views.update())
            self.assertEqual(sim.render.call_count, 2)
            self.assertEqual(gui["pollKey"].call_count, 1)
            now.return_value = .05
            gui["pollKey"].return_value = ord("q")
            self.assertFalse(views.update())
            self.assertFalse(views.update(force=True))
            self.assertEqual(sim.render.call_count, 2)
        self.assertEqual(gui["destroyWindow"].call_count, 2)
        self.assertEqual(gui["namedWindow"].call_count, 2)

    def test_window_close_is_checked_before_imshow_can_recreate_it(self):
        gui = self.gui()
        sim = SimpleNamespace(render=Mock(return_value=np.full((720, 1280, 3), 255, np.uint8)))
        with WorkCameraViews(sim) as views:
            self.assertTrue(views.update(force=True))
            gui["getWindowProperty"].return_value = 0.
            self.assertFalse(views.update(force=True))
            self.assertEqual(gui["imshow"].call_count, 2)
            self.assertEqual(sim.render.call_count, 2)


if __name__ == "__main__":
    unittest.main()
