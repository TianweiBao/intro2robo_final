"""Rack publication chain, 6DOF retention, and agreed base-frame accuracy gates."""
import copy
import unittest

import cv2
import numpy as np

from pipette_sim.coordinate_frames import camera_mount_transform, rack_opening_transforms
from pipette_sim.labware_pose import estimate_from_detections, load_calibration, load_pose_policy, project
from pipette_sim.object_frames import load_object_frames
from pipette_sim.rack_pose import describe_pose, rack_pose_publication
from pipette_sim.rack_pose_evaluation import evaluate_rack_publication
from pipette_sim.transforms import RigidTransform, make_transform_matrix
from scripts.validate_rack_pose import calibration_cases, summarize


class RackPoseValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.geometry = load_object_frames()
        cls.calibration = load_calibration("config/camera_side_sim.json")
        cls.policy = load_pose_policy()
        rx, _ = cv2.Rodrigues(np.array([2., 0., 0.]))
        rz, _ = cv2.Rodrigues(np.array([0., 0., -.5]))
        cls.camera_truth = make_transform_matrix(rx @ rz, [-.1, -.02, .65])
        cls.base_truth = camera_mount_transform(cls.calibration).matrix @ cls.camera_truth

    def prediction(self):
        matrix, distortion = np.array(self.calibration["camera_matrix"]), np.array(self.calibration["distortion_coefficients"])
        detections = []
        for marker in self.geometry["objects"]["rack"]["markers"]:
            if marker["id"] not in (17, 13):
                continue
            detections.append(dict(id=marker["id"], corners_px=project(marker["corners_object_m"], self.camera_truth, matrix, distortion).tolist(),
                                   min_cell_px=8., checks=dict(full_tile_inside_image=True, sufficient_cell_pixels=True,
                                                              sufficient_contrast=True, canonical_cells_match=True, upright=True)))
        result = estimate_from_detections(detections, self.calibration, self.geometry, self.policy)
        result["pixel_detection"] = dict(detections=detections)
        return result

    def publication(self):
        return rack_pose_publication(self.prediction(), self.calibration, self.geometry, sequence=3, timestamp_s=12.5)

    def score(self, publication):
        return evaluate_rack_publication(publication, T_side_camera_from_rack_truth=self.camera_truth,
                                         T_base_from_rack_truth=self.base_truth)

    def alter_base(self, publication, matrix):
        publication = copy.deepcopy(publication)
        pose = RigidTransform("base", "rack", matrix)
        publication["T_base_from_rack"] = describe_pose(pose)
        for opening in rack_opening_transforms().values():
            entry = pose @ opening
            publication["openings"][opening.from_frame][entry.name] = describe_pose(entry)
        return publication

    def test_full_chain_keeps_six_dof_and_ignores_legacy_base_or_truth_fields(self):
        prediction = self.prediction()
        prediction["objects"]["rack"]["T_base_from_object"] = make_transform_matrix(translation=[999, 999, 999]).tolist()
        prediction["evaluation_only"] = {"rack": {"T_camera_from_object_truth": np.eye(4).tolist()}}
        publication = rack_pose_publication(prediction, self.calibration, self.geometry, sequence=3, timestamp_s=12.5)
        self.assertEqual(publication["publication_status"], "published")
        self.assertEqual(publication["accuracy_status"], "not_evaluated")
        self.assertEqual(publication["sequence"], 3)
        np.testing.assert_allclose(publication["T_side_camera_from_rack"]["matrix"], self.camera_truth, atol=1e-7)
        np.testing.assert_allclose(publication["T_base_from_rack"]["matrix"], self.base_truth, atol=1e-7)
        self.assertGreater(np.linalg.norm(np.array(publication["T_base_from_rack"]["axes_in_parent"]["z"]) - [0, 0, 1]), .01)
        self.assertAlmostEqual(np.linalg.norm(publication["T_base_from_rack"]["quaternion_xyzw"]), 1.)
        self.assertNotIn("evaluation_only", publication)

    def test_raw_branches_and_reconstructed_tag_poses_remain_distinct(self):
        publication = self.publication()
        tag = publication["per_tag"]["17"]
        self.assertGreaterEqual(len(tag["raw_branches"]), 2)
        self.assertTrue(tag["independent_single_tag_fit"]["valid"])
        raw = tag["raw_branches"][1]["T_side_camera_from_tag"]["matrix"]
        reconstructed = publication["reconstructed_tags_from_final_fit"]["17"]["T_side_camera_from_tag"]["matrix"]
        self.assertFalse(np.allclose(raw, reconstructed, atol=1e-4))
        for branch in tag["raw_branches"]:
            cam_tag = RigidTransform("side_camera", "tag_17", branch["T_side_camera_from_tag"]["matrix"])
            rack_tag = RigidTransform("rack", "tag_17", tag["T_rack_from_tag"]["matrix"])
            np.testing.assert_allclose((cam_tag @ rack_tag.inverse()).matrix, branch["T_side_camera_from_rack"]["matrix"], atol=1e-12)

    def test_missing_mount_publishes_only_camera_pose(self):
        calibration = copy.deepcopy(self.calibration)
        calibration.pop("T_base_from_camera")
        publication = rack_pose_publication(self.prediction(), calibration, self.geometry, sequence=0, timestamp_s=1.)
        self.assertEqual(publication["publication_status"], "camera_pose_only")
        self.assertEqual(publication["frame_id"], "side_camera")
        self.assertIsNone(publication["T_base_from_rack"])
        self.assertEqual(self.score(publication)["status"], "UNAVAILABLE")
        self.assertFalse(self.score(publication)["passed"])

    def test_ambiguous_observation_does_not_export_final_pose_or_openings(self):
        prediction = self.prediction()
        prediction["objects"]["rack"].update(valid=False, status="ambiguous", contributing_ids=[])
        publication = rack_pose_publication(prediction, self.calibration, self.geometry, sequence=0, timestamp_s=1.)
        self.assertEqual(publication["publication_status"], "ambiguous")
        self.assertIsNone(publication["frame_id"])
        self.assertIsNone(publication["T_base_from_rack"])
        self.assertEqual(publication["openings"], {})
        self.assertFalse(self.score(publication)["passed"])

    def test_ideal_prediction_passes_every_opening_and_orientation(self):
        evaluation = self.score(self.publication())
        self.assertTrue(evaluation["passed"])
        self.assertEqual(len(evaluation["base"]["openings"]), 4)
        self.assertLess(evaluation["base"]["max_opening_error_mm"], 1e-4)

    def test_origin_and_rotation_below_limits_can_still_fail_at_one_opening(self):
        rotation, _ = cv2.Rodrigues(np.array([0., 0., np.radians(1.9)]))
        wrong = self.base_truth @ make_transform_matrix(rotation, [.0045, 0, 0])
        evaluation = self.score(self.alter_base(self.publication(), wrong))
        self.assertLess(evaluation["base"]["origin_error_mm"], 5)
        self.assertLess(evaluation["base"]["rotation_error_deg"], 2)
        self.assertGreater(evaluation["base"]["max_opening_error_mm"], 5)
        self.assertFalse(evaluation["passed"])

    def test_rotation_gate_fails_even_when_opening_error_is_small(self):
        rotation, _ = cv2.Rodrigues(np.array([0., 0., np.radians(3.)]))
        evaluation = self.score(self.alter_base(self.publication(), self.base_truth @ make_transform_matrix(rotation)))
        self.assertLess(evaluation["base"]["max_opening_error_mm"], 5)
        self.assertFalse(evaluation["passed"])
        self.assertIn("rack_rotation_error_exceeds_limit", evaluation["reasons"])

    def test_validator_scores_actual_published_openings_not_just_recomposed_pose(self):
        publication = self.publication()
        publication["openings"]["tube_4"]["T_base_from_tube_4"]["matrix"][0][3] += .006
        evaluation = self.score(publication)
        self.assertGreater(evaluation["base"]["max_opening_error_mm"], 5)
        self.assertFalse(evaluation["passed"])
        publication["openings"].pop("tube_4")
        evaluation = self.score(publication)
        self.assertFalse(evaluation["passed"])
        self.assertIn("missing_published_openings", evaluation["reasons"])

    def test_exact_5mm_boundary_is_inclusive(self):
        matrix = self.base_truth.copy()
        matrix[0, 3] += .005
        evaluation = self.score(self.alter_base(self.publication(), matrix))
        self.assertTrue(evaluation["passed"])

    def test_bad_calibration_changes_base_error_without_changing_camera_fit(self):
        prediction = self.prediction()
        cases = calibration_cases(self.calibration)
        shifted = rack_pose_publication(prediction, cases["base_x_plus_10mm"], self.geometry, sequence=0, timestamp_s=1.)
        evaluation = self.score(shifted)
        self.assertLess(evaluation["camera"]["max_opening_error_mm"], 1e-4)
        self.assertAlmostEqual(evaluation["base"]["max_opening_error_mm"], 10., places=3)
        self.assertFalse(evaluation["passed"])
        self.assertEqual(shifted["reprojection_rmse_px"], prediction["objects"]["rack"]["reprojection_rmse_px"])

    def test_summary_denominator_includes_unavailable_views(self):
        available = dict(camera="test", calibration_case="nominal", publication_status="published",
                         estimator_status="ok_single_tag", evaluation=self.score(self.publication()))
        unavailable = copy.deepcopy(available)
        unavailable.update(publication_status="unavailable", estimator_status="no_usable_tags",
                           evaluation=dict(status="UNAVAILABLE", passed=False, base=None))
        group = summarize([available, unavailable])["test/nominal"]
        self.assertEqual((group["passed"], group["total"], group["unavailable"]), (1, 2, 1))

    def test_saved_image_does_not_invent_exposure_time(self):
        result = rack_pose_publication(self.prediction(), self.calibration, self.geometry, sequence=0, timestamp_s=None)
        self.assertIsNone(result["timestamp_s"])
        self.assertEqual(result["accuracy_status"], "not_evaluated")


if __name__ == "__main__":
    unittest.main()
