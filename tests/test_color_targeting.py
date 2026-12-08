"""Pixel-only centroid reconstruction, ambiguity guards and seed-40 motion."""
import inspect
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from pipette_sim.color_targeting import find_color_ring, load_alignment_settings, pixel_to_rim_point
from pipette_sim import specs as S
from pipette_sim.color_alignment import settle_robot
from pipette_sim.labware_pose import project
from pipette_sim.sim import PipetteSim
from pipette_sim.transforms import invert_transform_matrix, make_transform_matrix, transform_points_matrix
from pipette_sim.vision_config import load_vision_config, SIM_CONFIG_PATH
from pipette_sim.work_observation import WorkMotionError, load_work_settings
from scripts.move_to_work import run


class ColorTargetingTests(unittest.TestCase):
    def setUp(self):
        self.settings = load_alignment_settings()
        self.vision = load_vision_config(SIM_CONFIG_PATH)
        self.matrix = np.array([[900., 0., 639.5], [0., 900., 359.5], [0., 0., 1.]])
        self.camera = make_transform_matrix(np.diag([1., -1., -1.]), [.28, -.15, .42])
        yaw, _ = cv2.Rodrigues(np.array([0., 0., .6]))
        self.rack = make_transform_matrix(yaw, [.28, -.15, .185])
        self.rgb = np.full((720, 1280, 3), 235, np.uint8)
        self.wrist_from_rack = invert_transform_matrix(self.camera) @ self.rack

    def ring(self, xy=(-.0238, -.025), color=(210, 25, 30), filled=False, bore_color=(60, 60, 60)):
        angles = np.linspace(0, 2*np.pi, 180, endpoint=False)
        for radius, rgb in ((S.TUBE_LIP_RADIUS, color), (S.SOURCE_TUBE.radius, bore_color)):
            if filled and radius < S.TUBE_LIP_RADIUS:
                continue
            local = np.column_stack((xy[0]+radius*np.cos(angles), xy[1]+radius*np.sin(angles), np.full_like(angles, S.TUBE_LIP_HEIGHT)))
            pixels = project(local, self.wrist_from_rack, self.matrix, np.zeros(5))
            cv2.fillPoly(self.rgb, [np.rint(pixels).astype(np.int32)], rgb)

    def detect(self, color="red"):
        return find_color_ring(self.rgb, color, self.matrix, np.zeros(5), self.camera, self.rack, S.TUBE_LIP_HEIGHT, self.vision, self.settings)

    def test_subpixel_ring_centroid_reconstructs_without_snapping_to_slot(self):
        self.ring()
        result = self.detect()
        self.assertTrue(result["valid"], result)
        point = np.array(result["selected"]["position_rack_m"])
        np.testing.assert_allclose(point, [-.0238, -.025, S.TUBE_LIP_HEIGHT], atol=.0005)
        self.assertGreater(np.linalg.norm(point[:2]-[-.025, -.025]), .0007)
        base_point = transform_points_matrix(self.rack, point)
        np.testing.assert_allclose(result["selected"]["position_base_m"], base_point, atol=1e-9)
        pose = np.array(result["selected"]["T_base_from_centroid"]["matrix"])
        np.testing.assert_allclose(pose[:3, :3], self.rack[:3, :3])
        camera_pose = result["selected"]["T_wrist_camera_from_centroid"]["matrix"]
        np.testing.assert_allclose(camera_pose, invert_transform_matrix(self.camera) @ pose)

    def test_blank_wrong_color_and_filled_liquid_blob_are_rejected(self):
        self.assertFalse(self.detect()["valid"])
        self.ring(filled=True)
        self.assertFalse(self.detect()["valid"])
        self.rgb[:] = 235
        self.ring(color=(30, 70, 220))
        self.assertFalse(self.detect("red")["valid"])
        self.assertTrue(self.detect("blue")["valid"])

    def test_multiple_same_color_rings_are_ambiguous(self):
        self.ring(xy=(-.025, -.025))
        self.ring(xy=(.025, .025))
        result = self.detect()
        self.assertFalse(result["valid"])
        self.assertEqual(result["reason"], "ambiguous_same_color_rings")

    def test_same_hue_bore_requires_visible_brightness_contrast(self):
        self.ring(color=(30, 70, 220), bore_color=(12, 30, 100))
        result = self.detect("blue")
        self.assertTrue(result["valid"], result)
        self.assertGreater(result["selected"]["inner_fill_fraction"], .9)
        self.assertGreater(result["selected"]["dark_bore_fraction"], .9)
        self.rgb[:] = 235
        self.ring(color=(30, 70, 220), bore_color=(30, 70, 220))
        self.assertFalse(self.detect("blue")["valid"])

    def test_ring_clutter_away_from_openings_is_rejected(self):
        self.ring(xy=(0., 0.))
        self.assertFalse(self.detect()["valid"])

    def test_ray_plane_roundtrip_parallel_and_behind_camera_guards(self):
        point = transform_points_matrix(self.rack, [-.025, .025, S.TUBE_LIP_HEIGHT])
        pixel = project([point], invert_transform_matrix(self.camera), self.matrix, np.zeros(5))[0]
        actual = pixel_to_rim_point(pixel, self.matrix, np.zeros(5), self.camera, S.TUBE_RIM_Z)
        np.testing.assert_allclose(actual, point, atol=1e-9)
        with self.assertRaisesRegex(ValueError, "behind"):
            pixel_to_rim_point(pixel, self.matrix, np.zeros(5), self.camera, .5)
        rotation, _ = cv2.Rodrigues(np.array([0., np.pi/2, 0.]))
        with self.assertRaisesRegex(ValueError, "parallel"):
            pixel_to_rim_point([639.5, 359.5], self.matrix, np.zeros(5), make_transform_matrix(rotation, [0, 0, .4]), S.TUBE_RIM_Z)

    def test_perception_has_no_simulator_input_or_import(self):
        parameters = inspect.signature(find_color_ring).parameters
        self.assertFalse({"sim", "model", "data", "depth", "tube_colors", "tube_slots"} & set(parameters))
        import pipette_sim.color_targeting as module
        self.assertNotIn("import mujoco", inspect.getsource(module))
        self.assertNotIn("from .sim", inspect.getsource(module))


class ColorAlignmentIntegrationTests(unittest.TestCase):
    def simulation(self):
        sim = PipetteSim()
        self.addCleanup(sim.close)
        return sim

    def test_seed40_blue_actual_color_target_and_oracle_order(self):
        sim = self.simulation()
        from scripts.move_to_work import align_over_color as real_align, evaluate_prediction as real_score
        order = []
        def align(*args, **kwargs):
            result = real_align(*args, **kwargs)
            order.append("targeting_complete")
            return result
        def score(*args, **kwargs):
            order.append("oracle")
            return real_score(*args, **kwargs)
        with tempfile.TemporaryDirectory() as directory, \
             patch("scripts.move_to_work.align_over_color", side_effect=align), \
             patch("scripts.move_to_work.evaluate_prediction", side_effect=score):
            result = run(sim, seed=40, color="blue", settings=load_work_settings(), output_dir=directory, align_color=True)
            self.assertEqual(result["status"], "aligned_over_color", result.get("reason"))
            self.assertEqual(result["evaluation_only"]["color_target"]["outcome"], "correct_valid")
            self.assertLessEqual(result["evaluation_only"]["color_target"]["lateral_error_to_actual_color_m"], .002)
            self.assertGreater(result["evaluation_only"]["color_target"]["tip_clearance_above_actual_color_rim_m"], .02)
            target = result["color_alignment"]["final_target"]
            self.assertEqual(target["T_tcp_from_centroid"]["to_frame"], "tcp")
            self.assertLess(np.linalg.norm(np.array(target["T_tcp_from_centroid"]["matrix"])[:2, 3]), .002)
            self.assertTrue((Path(directory)/"alignment/color_alignment.json").exists())
            for key in ("aspirated_ul", "dispensed_ul", "robot_collision_steps", "self_collision_steps", "tip_contact_steps"):
                self.assertEqual(result["evaluation_only"]["events"][key], 0)
        self.assertEqual(order, ["targeting_complete", "oracle"])

    def test_missing_ring_scans_then_rejects_without_color_hover(self):
        sim = self.simulation()
        settings = load_alignment_settings()
        # Keep this rejection test focused: two observation offsets, no RGB ring.
        settings["scan_offsets_rack_xy_m"] = [[0, 0], [.02, .02]]
        invalid = dict(valid=False, reason="no_qualified_ring", candidates=[], selected=None)
        with tempfile.TemporaryDirectory() as directory, \
             patch("pipette_sim.color_alignment.find_color_ring", return_value=invalid):
            result = run(sim, seed=40, color="red", settings=load_work_settings(), output_dir=directory,
                         align_color=True, alignment_settings=settings)
            alignment = result["color_alignment"]
            self.assertEqual(result["status"], "alignment_rejected")
            self.assertTrue(any(m["name"].startswith("scan_") for m in alignment["motions"]))
            self.assertFalse(any(m["name"].startswith("color_hover") for m in alignment["motions"]))
            self.assertEqual(result["evaluation_only"]["events"]["aspirated_ul"], 0)

    def test_seed0_green_uses_reachable_vertical_tool_heading(self):
        sim = self.simulation()
        with tempfile.TemporaryDirectory() as directory:
            result = run(sim, seed=0, color="green", settings=load_work_settings(), output_dir=directory, align_color=True)
            self.assertEqual(result["status"], "aligned_over_color", result.get("reason"))
            self.assertEqual(result["evaluation_only"]["color_target"]["outcome"], "correct_valid")
            np.testing.assert_allclose(sim.tool_frame()[:, 2], [0, 0, -1], atol=.003)

    def test_settling_timeout_holds_robot_and_plan_only_is_incompatible(self):
        sim = self.simulation()
        settings = load_alignment_settings()
        settings["settle_joint_speed_rad_s"] = 1e-30
        settings["settle_timeout_s"] = .04
        with patch.object(sim, "set_arm_targets", wraps=sim.set_arm_targets) as hold:
            with self.assertRaisesRegex(WorkMotionError, "settle"):
                settle_robot(sim, settings)
            hold.assert_called_once()
        with self.assertRaisesRegex(ValueError, "plan-only"):
            run(sim, seed=40, color="red", settings=load_work_settings(), output_dir="unused", align_color=True, plan_only=True)


if __name__ == "__main__":
    unittest.main()
