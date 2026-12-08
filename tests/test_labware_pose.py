"""Independent synthetic corner tests for transform direction, fitting and rejection."""
import copy
import unittest

import cv2
import numpy as np

from pipette_sim.labware_pose import (annotate_frames, estimate_from_detections, estimate_labware,
                                      load_calibration, load_pose_policy, project, validate_transform)
from pipette_sim.object_frames import apply, load_object_frames, transform


class LabwarePoseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.geometry = load_object_frames()
        cls.calibration = load_calibration("config/camera_side_sim.json")
        cls.policy = load_pose_policy()
        rx, _ = cv2.Rodrigues(np.array([2., 0., 0.]))
        rz, _ = cv2.Rodrigues(np.array([0., 0., -.5]))
        cls.pose = transform(rx @ rz, [-.1, -.02, .65])

    def detections(self, ids, pose=None):
        pose = self.pose if pose is None else pose
        matrix = np.array(self.calibration["camera_matrix"])
        distortion = np.array(self.calibration["distortion_coefficients"])
        markers = [m for obj in self.geometry["objects"].values() for m in obj["markers"]]
        return [dict(id=m["id"], corners_px=project(m["corners_object_m"], pose, matrix, distortion).tolist(),
                     min_cell_px=8., checks=dict(full_tile_inside_image=True, sufficient_cell_pixels=True,
                                                 sufficient_contrast=True, canonical_cells_match=True, upright=True))
                for m in markers if m["id"] in ids]

    def test_model_defines_top_and_dish_floor_without_scene_placements(self):
        rack = self.geometry["objects"]["rack"]
        np.testing.assert_allclose(np.array(rack["T_body_from_object"])[:3, 3], [0, 0, .185], atol=1e-8)
        np.testing.assert_allclose(np.array(rack["T_body_from_object"])[:3, :3], np.eye(3))
        np.testing.assert_allclose(np.array(self.geometry["objects"]["dish"]["T_body_from_object"])[:3, 3], [0, 0, .003])
        for slot in rack["slots"].values():
            self.assertAlmostEqual(slot["opening_center_object_m"][2], 0.)
            self.assertEqual(slot["occupancy"], "unknown")
        markers = {m["id"]: np.array(m["T_object_from_marker"]) for m in rack["markers"]}
        self.assertGreater(markers[11][1, 3], 0.)
        np.testing.assert_allclose(markers[11][:3, 2], [0, 1, 0])

    def test_single_tag_recovers_object_with_offset_origin(self):
        for identifier in (17, 13):
            result = estimate_from_detections(self.detections([identifier]), self.calibration, self.geometry, self.policy)
            rack = result["objects"]["rack"]
            self.assertEqual(rack["status"], "ok_single_tag")
            np.testing.assert_allclose(rack["T_camera_from_object"], self.pose, atol=1e-6)
            self.assertIn("single_tag_lower_constraint", rack["flags"])

    def test_joint_pose_uses_both_non_coplanar_marker_planes(self):
        result = estimate_from_detections(self.detections([17, 13]), self.calibration, self.geometry, self.policy)
        rack = result["objects"]["rack"]
        self.assertEqual(rack["status"], "ok_multi_tag")
        self.assertEqual(rack["contributing_ids"], [13, 17])
        np.testing.assert_allclose(rack["T_camera_from_object"], self.pose, atol=1e-7)

    def test_camera_to_base_transform_applied_in_correct_direction(self):
        calibration = copy.deepcopy(self.calibration)
        rotation, _ = cv2.Rodrigues(np.array([0., 0., np.pi / 2]))
        base_from_camera = transform(rotation, [.2, -.1, .3])
        calibration["T_base_from_camera"] = base_from_camera.tolist()
        result = estimate_from_detections(self.detections([17, 13]), calibration, self.geometry, self.policy)
        rack = result["objects"]["rack"]
        np.testing.assert_allclose(rack["T_base_from_object"], base_from_camera @ self.pose, atol=1e-7)
        for slot, entry in rack["slots"].items():
            local = self.geometry["objects"]["rack"]["slots"][slot]["rim_center_object_m"]
            np.testing.assert_allclose(entry["candidate_rim_center_base_m"], apply(base_from_camera @ self.pose, local), atol=1e-7)
            self.assertEqual(entry["occupancy"], "unknown")
            self.assertIsNone(entry["color"])

    def test_missing_extrinsics_does_not_invent_base_positions(self):
        calibration = copy.deepcopy(self.calibration)
        calibration.pop("T_base_from_camera")
        result = estimate_from_detections(self.detections([17]), calibration, self.geometry, self.policy)
        rack = result["objects"]["rack"]
        self.assertTrue(rack["valid"])
        self.assertIsNone(rack["T_base_from_object"])
        self.assertTrue(all(s["candidate_rim_center_base_m"] is None for s in rack["slots"].values()))

    def test_duplicate_id_rejects_object_instead_of_arbitrary_selection(self):
        detections = self.detections([17]) * 2
        result = estimate_from_detections(detections, self.calibration, self.geometry, self.policy)
        self.assertEqual(result["objects"]["rack"]["status"], "duplicate_id")
        self.assertFalse(result["objects"]["rack"]["valid"])

    def test_inconsistent_marker_corners_do_not_silently_fall_back_to_one(self):
        detections = self.detections([17, 13])
        detections[1]["corners_px"] = (np.array(detections[1]["corners_px"]) + [65, 30]).tolist()
        result = estimate_from_detections(detections, self.calibration, self.geometry, self.policy)
        self.assertFalse(result["objects"]["rack"]["valid"])
        self.assertEqual(result["objects"]["rack"]["slots"], {})

    def test_close_distinct_pose_hypotheses_are_flagged_ambiguous(self):
        policy = dict(self.policy, ambiguity_gap_px=10.)
        result = estimate_from_detections(self.detections([17]), self.calibration, self.geometry, policy)
        rack = result["objects"]["rack"]
        self.assertEqual(rack["status"], "ambiguous")
        self.assertIsNone(rack["T_camera_from_object"])
        self.assertEqual(len(rack["ambiguity_candidates"]), 2)

    def test_blank_pixels_do_not_produce_geometry_derived_poses(self):
        rgb = np.full((720, 1280, 3), 255, np.uint8)
        result = estimate_labware(rgb, self.calibration, self.geometry, self.policy)
        self.assertEqual(result["detected_ids"], [])
        self.assertTrue(all(not obj["valid"] for obj in result["objects"].values()))
        annotated = annotate_frames(rgb, result, self.calibration)
        np.testing.assert_array_equal(annotated[:720], rgb)

    def test_calibration_rejects_reflection_and_wrong_image_size(self):
        with self.assertRaises(ValueError):
            validate_transform(np.diag([1., -1., 1., 1.]))
        with self.assertRaises(ValueError):
            estimate_labware(np.zeros((360, 640, 3), np.uint8), self.calibration, self.geometry, self.policy)

    def test_dish_frame_is_independent_of_missing_rack(self):
        # Dish +Z must face camera for this independent synthetic planar target.
        rotation, _ = cv2.Rodrigues(np.array([2.4, .3, 0.]))
        pose = transform(rotation, [.05, .02, .6])
        result = estimate_from_detections(self.detections([14], pose), self.calibration, self.geometry, self.policy)
        self.assertFalse(result["objects"]["rack"]["valid"])
        self.assertTrue(result["objects"]["dish"]["valid"])
        np.testing.assert_allclose(result["objects"]["dish"]["T_camera_from_object"], pose, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
