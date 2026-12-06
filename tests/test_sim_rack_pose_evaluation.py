"""Single-tag evidence, exact target composition, oracle order and scene constraints."""
import copy
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from pipette_sim.coordinate_frames import camera_mount_transform, rack_opening_transforms
from pipette_sim.labware_pose import load_calibration, load_pose_policy, project
from pipette_sim.object_frames import load_object_frames
from pipette_sim.rack_pose_evaluation import load_rack_tolerances
from pipette_sim.sim import PipetteSim
from pipette_sim.single_tag_rack import estimate_single_tag_rack
from pipette_sim.transforms import make_transform_matrix
from scripts.evaluate_sim_rack_pose import aggregate, apply_scene, assess_rgb, check_placement, make_scenes


def environment():
    return dict(camera_world_m=np.array([.85, -.25, .45]), base_world_m=np.zeros(3),
                rack_nominal_m=np.array([.282543, -.150231, 0.]), dish_nominal_m=np.array([.282543, .150231, 0.]),
                rack_nominal_yaw_rad=np.radians(62), dish_nominal_yaw_rad=np.radians(118),
                rack_origin_local_m=np.array([0., 0., .185]), dish_origin_local_m=np.array([0., 0., .003]),
                bench_min_xy=np.array([-.4, -.75]), bench_max_xy=np.array([.7, .75]), max_distance_m=.9)


class SingleTagRackEvaluatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.geometry = load_object_frames()
        cls.calibration = load_calibration("config/camera_side_sim.json")
        cls.policy, cls.thresholds = load_pose_policy(), load_rack_tolerances()
        rx, _ = cv2.Rodrigues(np.array([2., 0., 0.]))
        rz, _ = cv2.Rodrigues(np.array([0., 0., -.5]))
        cls.camera_truth = make_transform_matrix(rx @ rz, [-.1, -.02, .65])
        cls.base_truth = camera_mount_transform(cls.calibration).matrix @ cls.camera_truth
        cls.rgb = np.full((720, 1280, 3), 255, np.uint8)

    def detection(self, identifier):
        marker = next(m for obj in self.geometry["objects"].values() for m in obj["markers"] if m["id"] == identifier)
        pixels = project(marker["corners_object_m"], self.camera_truth,
                         np.array(self.calibration["camera_matrix"]), np.array(self.calibration["distortion_coefficients"]))
        return dict(id=identifier, corners_px=pixels.tolist(), min_cell_px=8., contrast_gray_levels=200.,
                    checks=dict(full_tile_inside_image=True, sufficient_cell_pixels=True, sufficient_contrast=True,
                                canonical_cells_match=True, upright=True))

    def run_assessment(self, detections, calibration=None):
        with patch("pipette_sim.single_tag_rack.detect_tags", return_value=dict(detections=detections)):
            return assess_rgb(self.rgb, calibration or self.calibration, self.geometry, self.policy, self.thresholds,
                              truth_provider=lambda: (self.camera_truth, self.base_truth), sequence=0)[0]

    def test_tag_rack_base_chain_and_four_measured_openings(self):
        row = self.run_assessment([self.detection(17)])
        self.assertEqual(row["outcome"], "correct_valid")
        self.assertEqual(row["tag_used"], 17)
        self.assertEqual(row["estimate"]["contributing_ids"], [17])
        np.testing.assert_allclose(row["estimate"]["T_base_from_rack"]["matrix"], self.base_truth, atol=1e-7)
        for i, fixed in enumerate(rack_opening_transforms().values(), 1):
            actual = row["estimate"]["openings"][f"tube_{i}"][f"T_base_from_tube_{i}"]["matrix"]
            np.testing.assert_allclose(actual, self.base_truth @ fixed.matrix, atol=1e-7)
            self.assertEqual(fixed.matrix[2, 3], 0.)
            self.assertLess(row[f"tube_{i}_error_m"], 1e-7)

    def test_no_configured_tag_rejects_with_null_errors(self):
        row = self.run_assessment([])
        self.assertEqual(row["outcome"], "safe_rejected")
        self.assertEqual(row["reason"], "no_configured_rack_tag")
        self.assertFalse(row["valid"])
        self.assertIsNone(row["tag_used"])
        self.assertIsNone(row["rack_translation_error_m"])

    def test_retired_front_tag_10_is_not_rack_evidence(self):
        retired = self.detection(17)
        retired["id"] = 10
        row = self.run_assessment([retired])
        self.assertEqual(row["outcome"], "safe_rejected")
        self.assertEqual(row["reason"], "no_configured_rack_tag")
        self.assertEqual(row["ignored_non_rack_ids"], [10])
        self.assertIsNone(row["tag_used"])

    def test_unreadable_configured_tag_does_not_attempt_a_pose(self):
        detection = self.detection(17)
        detection["checks"]["sufficient_cell_pixels"] = False
        row = self.run_assessment([detection])
        self.assertEqual(row["outcome"], "safe_rejected")
        self.assertEqual(row["reason"], "no_readable_configured_rack_tag")
        self.assertIsNone(row["tag_used"])

    def test_real_blank_pixels_cannot_turn_model_geometry_into_observations(self):
        prediction, selection = estimate_single_tag_rack(self.rgb, self.calibration, self.geometry, self.policy)
        self.assertEqual(selection["detected_rack_ids"], [])
        self.assertIsNone(selection["selected_tag_id"])
        self.assertFalse(prediction["objects"]["rack"]["valid"])

    def test_dish_is_not_rack_evidence_even_when_its_pixels_are_larger(self):
        dish = self.detection(14)
        dish["min_cell_px"] = 100.
        only_dish = self.run_assessment([dish])
        self.assertEqual(only_dish["ignored_non_rack_ids"], [14])
        self.assertEqual(only_dish["outcome"], "safe_rejected")
        together = self.run_assessment([dish, self.detection(17)])
        self.assertEqual(together["tag_used"], 17)
        self.assertEqual(together["detected_rack_ids"], [17])

    def test_two_readable_tags_still_produce_strict_single_tag_fit(self):
        first, second = self.detection(17), self.detection(13)
        second["min_cell_px"] = 10.
        row = self.run_assessment([first, second])
        self.assertEqual(row["detected_rack_ids"], [13, 17])
        self.assertEqual(row["tag_used"], 13)
        self.assertEqual(row["estimate"]["contributing_ids"], [13])
        self.assertEqual(row["estimator_status"], "ok_single_tag")

    def test_wrong_valid_pose_is_exposed_instead_of_truth_rejecting_it(self):
        calibration = copy.deepcopy(self.calibration)
        calibration["T_base_from_camera"][0][3] += .01
        row = self.run_assessment([self.detection(17)], calibration)
        self.assertTrue(row["valid"])
        self.assertFalse(row["passed"])
        self.assertEqual(row["outcome"], "wrong_valid")
        self.assertAlmostEqual(row["tube_4_error_m"], .01, places=5)

    def test_rejection_only_summary_has_explicit_zero_categories_and_no_zero_error(self):
        row = self.run_assessment([])
        row.update(mode="deterministic", sampling_attempts=1, sampling_rejections={})
        summary = aggregate([row], self.thresholds, {})
        self.assertEqual(summary["outcome_by_mode"]["deterministic"],
                         dict(correct_valid=0, safe_rejected=1, wrong_valid=0))
        self.assertIsNone(summary["metrics_over_valid_estimates"]["rack_translation_error_m"])

    def test_truth_callback_runs_after_perception_and_publication_and_is_never_forwarded(self):
        events = []
        from pipette_sim.rack_pose import rack_pose_publication

        def perceive(rgb, calibration, geometry, policy):
            self.assertIs(rgb, self.rgb)
            self.assertIs(calibration, self.calibration)
            self.assertIs(geometry, self.geometry)
            events.append("perception")
            return estimate_single_tag_rack(rgb, calibration, geometry, policy)

        def publish(*args, **kwargs):
            result = rack_pose_publication(*args, **kwargs)
            events.append("publication")
            return result

        def truth():
            self.assertEqual(events, ["perception", "publication"])
            events.append("truth")
            return self.camera_truth, self.base_truth

        with patch("pipette_sim.single_tag_rack.detect_tags", return_value=dict(detections=[self.detection(17)])), \
             patch("scripts.evaluate_sim_rack_pose.estimate_single_tag_rack", side_effect=perceive), \
             patch("scripts.evaluate_sim_rack_pose.rack_pose_publication", side_effect=publish):
            assess_rgb(self.rgb, self.calibration, self.geometry, self.policy, self.thresholds, truth_provider=truth, sequence=0)
        self.assertEqual(events, ["perception", "publication", "truth"])


class RackSceneGenerationTests(unittest.TestCase):
    def test_deterministic_grid_has_five_translations_and_all_cardinal_yaws(self):
        cases = make_scenes(environment(), "deterministic", 0, 0, True)
        self.assertEqual(len(cases), 20)
        self.assertEqual({c["rack_yaw_offset_deg"] for c in cases}, {0., 90., 180., 270.})
        self.assertEqual(len({tuple(c["rack_position_world_m"]) for c in cases}), 5)
        self.assertTrue(all(c["dish_position_world_m"] == cases[0]["dish_position_world_m"] for c in cases))

    def test_random_scenes_are_reproducible_in_range_and_nonoverlapping(self):
        env = environment()
        first = make_scenes(env, "randomized", 40, 17, True)
        self.assertEqual(first, make_scenes(env, "randomized", 40, 17, True))
        self.assertNotEqual(first, make_scenes(env, "randomized", 40, 18, True))
        self.assertGreater(len({tuple(c["dish_position_world_m"]) for c in first}), 1)
        for case in first:
            reasons, distances = check_placement(case, env)
            self.assertEqual(reasons, [])
            self.assertTrue(all(distance <= .9 for distance in distances.values()))

    def test_collision_check_rejects_overlapping_fixture_footprints(self):
        env = environment()
        case = make_scenes(env, "deterministic", 0, 0, False)[0]
        case["dish_position_world_m"] = case["rack_position_world_m"]
        self.assertIn("rack_dish_overlap_or_clearance", check_placement(case, env)[0])

    def test_camera_distance_includes_vertical_component(self):
        env = environment()
        case = make_scenes(env, "deterministic", 0, 0, False)[0]
        case["dish_position_world_m"] = [.05, -.25, 0.]
        self.assertLess(np.linalg.norm(np.array(case["dish_position_world_m"][:2]) - env["camera_world_m"][:2]), .9)
        self.assertIn("dish_beyond_camera_range", check_placement(case, env)[0])

    def test_scene_setup_does_not_move_camera_robot_or_change_lights(self):
        sim = PipetteSim()
        self.addCleanup(sim.close)
        before = {key: getattr(sim.model, key).copy() for key in ("cam_pos", "cam_quat", "cam_fovy", "light_pos", "light_diffuse")}
        qpos = sim.data.qpos.copy()
        for case in make_scenes(environment(), "randomized", 3, 7, True):
            apply_scene(sim, case)
            for key, value in before.items():
                np.testing.assert_array_equal(getattr(sim.model, key), value)
            np.testing.assert_array_equal(sim.data.qpos, qpos)


if __name__ == "__main__":
    unittest.main()
