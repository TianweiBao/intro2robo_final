"""Offline servo checks; no cameras, network connections, or robot motion."""
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.center_wrist_target import correction_xy, select_target, check_pose, check_feedback
from pipette_sim.vision_config import load_vision_config


class WristAutoCenterTests(unittest.TestCase):
    def setUp(self):
        local = json.loads(Path("config/wrist_local_xy_red_02_candidate.json").read_text())
        self.matrix = np.asarray(local["pixel_to_base_xy_m_per_px"])
        self.reference = np.array([640., 360.])

    def test_feedback_converges_with_scale_error_and_pixel_noise(self):
        # Independently generate the image from camera displacement: the saved
        # local fit maps observed centroid to robot XY for a stationary target.
        rng = np.random.default_rng(24)
        for scale in (0.8, 1.0, 1.2):
            real_matrix = self.matrix * scale
            position = np.zeros(2)
            initial_pixel = np.array([480., 550.])
            for _ in range(60):
                centroid = initial_pixel + np.linalg.solve(real_matrix, position)
                centroid += rng.normal(0, 0.4, 2)
                if np.linalg.norm(self.reference - centroid) <= 5:
                    break
                step = correction_xy(self.matrix, centroid, self.reference)
                self.assertLessEqual(np.linalg.norm(step), 0.003000001)
                position += step
            else:
                self.fail(f"Feedback failed to converge for scale {scale}")
            actual_pixel = initial_pixel + np.linalg.solve(real_matrix, position)
            self.assertLess(np.linalg.norm(actual_pixel - self.reference), 6)

    def test_first_probe_is_bounded_and_exact_center_does_not_move(self):
        step = correction_xy(self.matrix, (200, 600), self.reference, max_step_m=0.001)
        self.assertAlmostEqual(np.linalg.norm(step), 0.001)
        np.testing.assert_array_equal(correction_xy(self.matrix, self.reference, self.reference), [0, 0])

    def test_rejects_ambiguous_clipped_and_low_quality_targets(self):
        target = SimpleNamespace(color="red", confidence=.99, bbox_px=(600, 320, 80, 80),
                                 area_px=5000., image_center_px=(640, 360))
        self.assertIs(select_target([target], "red", (1280, 720)), target)
        for detections in ([], [target, target]):
            with self.assertRaises(ValueError):
                select_target(detections, "red", (1280, 720))
        target.bbox_px = (0, 320, 80, 80)
        with self.assertRaises(ValueError):
            select_target([target], "red", (1280, 720))
        target.bbox_px = (600, 320, 80, 80)
        target.confidence = .3
        with self.assertRaises(ValueError):
            select_target([target], "red", (1280, 720))

    def test_tiny_and_clipped_fragments_do_not_make_a_valid_target_ambiguous(self):
        target = SimpleNamespace(color="red", confidence=.99, bbox_px=(600, 320, 80, 80),
                                 area_px=5000., image_center_px=(640, 360))
        fragments = [SimpleNamespace(color="red", confidence=.99,
                     bbox_px=(20 + i * 10, 20, 5, 5), area_px=25., image_center_px=(22 + i*10, 22))
                     for i in range(7)]
        edge = SimpleNamespace(color="red", confidence=.99, bbox_px=(1260, 300, 20, 50),
                               area_px=800., image_center_px=(1270, 325))
        self.assertIs(select_target([target, edge] + fragments, "red", (1280, 720)), target)

    def test_click_selects_one_tube_and_tracking_does_not_jump_to_other_red_object(self):
        target = SimpleNamespace(color="red", confidence=.99, bbox_px=(600, 320, 80, 80),
                                 area_px=5000., image_center_px=(640, 360))
        other = SimpleNamespace(color="red", confidence=.99, bbox_px=(900, 320, 80, 80),
                                area_px=8000., image_center_px=(940, 360))
        self.assertIs(select_target([target, other], "red", (1280, 720), click=(650, 350)), target)
        self.assertIs(select_target([target, other], "red", (1280, 720),
                                    expected=np.array([645, 365]), expected_area=5100), target)
        with self.assertRaises(ValueError):
            select_target([other], "red", (1280, 720), expected=np.array([645, 365]), expected_area=5100)

    def test_current_profile_uses_exact_previously_tested_hsv_segmentation(self):
        uploaded = load_vision_config("config/hsv_wrist_candidate_v2.json")
        current = load_vision_config("config/hsv_wrist_c920_current_profile_candidate.json")
        self.assertEqual(uploaded.hsv_ranges, current.hsv_ranges)
        self.assertEqual(uploaded.kernel_size, current.kernel_size)
        self.assertEqual(uploaded.min_area_px, current.min_area_px)

    def test_rejects_height_or_orientation_drift(self):
        pose = dict(z_m=.354, theta_x_deg=92., theta_y_deg=178., theta_z_deg=80.)
        check_pose(pose, pose)
        with self.assertRaises(ValueError):
            check_pose(dict(pose, z_m=.350), pose)
        with self.assertRaises(ValueError):
            check_pose(dict(pose, theta_x_deg=94.), pose)

    def test_feedback_accepts_expected_motion_and_rejects_stale_or_reversed_image(self):
        before = np.array([640., 460.])
        after = np.array([640., 450.])
        delta = self.matrix @ (after - before)
        check_feedback(self.matrix, self.reference, before, after, delta)
        with self.assertRaises(ValueError):
            check_feedback(self.matrix, self.reference, before, before, delta)
        with self.assertRaises(ValueError):
            check_feedback(self.matrix, self.reference, before, np.array([640., 470.]), delta)


if __name__ == "__main__":
    unittest.main()
