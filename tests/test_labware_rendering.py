"""Actual RGB-to-frame regression with simulator state reserved for scoring."""
import unittest

import mujoco
import numpy as np

from pipette_sim.labware_pose import estimate_labware, load_calibration
from pipette_sim.object_frames import load_object_frames
from pipette_sim.sim import PipetteSim
from pipette_sim.randomization import randomize
from pipette_sim.work_observation import load_work_settings
from scripts.move_to_work import scene_settings
from scripts.estimate_labware_frames import evaluate_prediction, set_render_camera


class LabwareRenderingTests(unittest.TestCase):
    def test_seed300_red_shallow_dish_initial_frame_is_accepted_from_rgb(self):
        sim = PipetteSim()
        self.addCleanup(sim.close)
        randomize(sim, np.random.default_rng(300), scene_settings(load_work_settings()), target_color="red")
        calibration = load_calibration("config/camera_side_sim.json")
        rgb = sim.render("side", *calibration["image_size_px"])
        result = estimate_labware(rgb, calibration, load_object_frames())
        self.assertIn(14, result["detected_ids"])
        self.assertTrue(result["objects"]["dish"]["valid"], result["objects"]["dish"]["status"])
        self.assertEqual(result["objects"]["dish"]["contributing_ids"], [14])

    def test_default_single_tag_and_shifted_multi_tag_pose_from_pixels(self):
        geometry = load_object_frames()
        sim = PipetteSim()
        self.addCleanup(sim.close)
        for config, expected_mode, max_rack_error in (
            ("config/camera_side_sim.json", "ok_single_tag", 7.),
            ("config/camera_side_balanced_sim.json", "ok_multi_tag", 2.),
        ):
            sim.reset()
            calibration = load_calibration(config)
            # Move the rack away from nominal placement. A world-pose shortcut would fail.
            sim.model.body_pos[sim.model.body("tube_rack").id, :2] += [.01, -.012]
            mujoco.mj_forward(sim.model, sim.data)
            set_render_camera(sim, calibration)
            try:
                pixels = sim.render("side", 1280, 720)
            except Exception as error:
                self.skipTest(f"Offscreen renderer unavailable: {error}")
            prediction = estimate_labware(pixels, calibration, geometry)
            self.assertEqual(prediction["objects"]["rack"]["status"], expected_mode)
            self.assertTrue(prediction["objects"]["dish"]["valid"])
            scoring = evaluate_prediction(sim, prediction, geometry)
            self.assertLess(scoring["rack"]["origin_error_mm"], max_rack_error)
            self.assertLess(scoring["rack"]["rotation_error_deg"], 3.)
            self.assertLess(scoring["dish"]["origin_error_mm"], 20.)
            self.assertEqual(len(prediction["objects"]["rack"]["slots"]), 4)


if __name__ == "__main__":
    unittest.main()
