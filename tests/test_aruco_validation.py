"""Pixel-only checks must reject inverted, clipped, faint, or undersampled tags."""
import unittest

import cv2
import numpy as np

from pipette_sim.aruco_validation import detect_tags, dictionary_named, tag_quality
from scripts.check_aruco_side_camera import score_view


class ArucoPixelValidationTests(unittest.TestCase):
    def setUp(self):
        self.dictionary = dictionary_named("DICT_4X4_50")
        self.gray = np.full((360, 360), 255, np.uint8)
        self.gray[60:300, 60:300] = cv2.aruco.generateImageMarker(self.dictionary, 10, 240)
        self.corners = np.array([[60, 60], [299, 60], [299, 299], [60, 299]], np.float32)

    def detect(self, gray):
        return detect_tags(cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB))

    def test_clean_tag_is_identified_without_any_pose_or_expected_ids(self):
        result = self.detect(self.gray)
        self.assertEqual([d["id"] for d in result["detections"]], [10])
        self.assertTrue(result["detections"][0]["passed"])

    def test_inverted_tag_decodes_but_fails_upright_check(self):
        result = self.detect(cv2.rotate(self.gray, cv2.ROTATE_180))
        self.assertEqual([d["id"] for d in result["detections"]], [10])
        self.assertFalse(result["detections"][0]["checks"]["upright"])

    def test_mirror_recovery_is_separate_and_does_not_count_as_detection(self):
        result = self.detect(cv2.flip(self.gray, 1))
        self.assertNotIn(10, [d["id"] for d in result["detections"]])
        self.assertIn(10, [d["id"] for d in result["mirrored_diagnostic_candidates"]])

    def test_clipped_white_buffer_fails_even_when_black_square_decodes(self):
        result = self.detect(self.gray[:, 45:])
        self.assertEqual([d["id"] for d in result["detections"]], [10])
        self.assertFalse(result["detections"][0]["checks"]["full_tile_inside_image"])

    def test_low_contrast_cells_fail(self):
        faint = (self.gray.astype(float) / 255 * 25 + 100).astype(np.uint8)
        result = tag_quality(faint, self.corners, 10, self.dictionary)
        self.assertFalse(result["checks"]["sufficient_contrast"])

    def test_wrong_cell_fails_even_with_known_corners(self):
        damaged = self.gray.copy()
        damaged[100:140, 100:140] = 255 - damaged[100:140, 100:140]
        result = tag_quality(damaged, self.corners, 10, self.dictionary)
        self.assertFalse(result["checks"]["canonical_cells_match"])

    def test_foreshortened_cell_size_fails(self):
        narrow = np.array([[170, 60], [182, 60], [182, 299], [170, 299]], np.float32)
        result = tag_quality(self.gray, narrow, 10, self.dictionary)
        self.assertLess(result["min_cell_px"], 4)
        self.assertFalse(result["checks"]["sufficient_cell_pixels"])

    def test_ground_truth_cannot_supply_a_missing_image_detection(self):
        pixels = self.detect(np.full_like(self.gray, 255))
        truth = [dict(id=10, body="tube_rack", visible=True, state="visible",
                      black_corners_px=self.corners.tolist(), full_tile_inside_image=True,
                      unoccluded_tile_fraction=1.)]
        scored = score_view(pixels, truth)
        self.assertFalse(scored["coverage_passed"])
        self.assertEqual(scored["detected_ids"], [])
        self.assertIsNone(scored["markers"][0]["measurements"])

    def test_right_id_at_wrong_image_location_fails_scoring(self):
        pixels = self.detect(self.gray)
        truth = [dict(id=10, body="tube_rack", visible=True, state="visible",
                      black_corners_px=(self.corners + 300).tolist(), full_tile_inside_image=True,
                      unoccluded_tile_fraction=1.)]
        scored = score_view(pixels, truth)
        self.assertFalse(scored["coverage_passed"])
        self.assertEqual(scored["unexpected_ids"], [10])

    def test_geometry_overlap_is_scored_separately_from_successful_detection(self):
        pixels = self.detect(self.gray)
        truth = [dict(id=10, body="tube_rack", visible=True, state="visible",
                      black_corners_px=self.corners.tolist(), full_tile_inside_image=True,
                      unoccluded_tile_fraction=.7)]
        scored = score_view(pixels, truth)
        self.assertEqual(scored["detected_ids"], [10])
        self.assertFalse(scored["markers"][0]["checks"]["no_geometry_overlap"])
        self.assertFalse(scored["coverage_passed"])


if __name__ == "__main__":
    unittest.main()
