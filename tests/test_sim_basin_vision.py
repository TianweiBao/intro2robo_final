"""Integration checks for HSV perception on MuJoCo camera renders.

These tests automatically skip only when the active machine has no usable offscreen OpenGL backend.
They run normally on the Linux/EGL environment used for the project's existing scene verification.
"""
from __future__ import annotations

import unittest

import numpy as np

from pipette_sim.basin_vision import observe_rgb_frame
from pipette_sim.randomization import randomize
from pipette_sim.sim import COLORS, PipetteSim
from pipette_sim.tube_association import associate_tubes
from pipette_sim.vision_evaluation import evaluate_episode
from pipette_sim.vision_config import SIM_CONFIG_PATH, load_vision_config


class SimBasinVisionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.sim = PipetteSim()

    def tearDown(self) -> None:
        self.sim.close()

    def _side_observations_or_skip(self):
        try:
            image_rgb = self.sim.render("side", 640, 360)
        except Exception as error:  # backend availability is platform/display dependent
            self.skipTest(f"MuJoCo offscreen rendering unavailable: {error}")
        return observe_rgb_frame(image_rgb, camera="side", timestamp_s=self.sim.data.time, min_area_px=20.0)

    def test_nominal_side_camera_observes_all_ring_colors(self) -> None:
        observations = self._side_observations_or_skip()
        self.assertTrue(set(COLORS).issubset({observation.color for observation in observations}))
        self.assertTrue(all(observation.camera == "side" for observation in observations))
        self.assertTrue(all(0.0 <= observation.confidence <= 1.0 for observation in observations))

    def test_randomized_side_camera_observations_have_known_colors(self) -> None:
        randomize(self.sim, np.random.default_rng(7))
        observations = self._side_observations_or_skip()
        self.assertTrue(observations)
        self.assertTrue({observation.color for observation in observations}.issubset(set(COLORS)))

    def test_grid_scene_rejects_legacy_row_association(self) -> None:
        result = associate_tubes(self._side_observations_or_skip(), rack_layout=self.sim.rack_layout)
        self.assertFalse(result.valid)
        self.assertEqual(result.tube_colors, {})
        self.assertIn("2x2", result.reason)

    def test_randomized_grid_scene_requires_calibrated_association(self) -> None:
        randomize(self.sim, np.random.default_rng(7))
        result = associate_tubes(self._side_observations_or_skip(), rack_layout=self.sim.rack_layout)
        self.assertFalse(result.valid)
        self.assertEqual(result.tube_colors, {})

    def test_full_color_body_blobs_are_scored_separately_from_openings(self):
        self._side_observations_or_skip()
        before, _, _, _ = evaluate_episode(self.sim, 0, 0, config=load_vision_config())
        after, _, _, association = evaluate_episode(self.sim, 0, 0, config=load_vision_config(SIM_CONFIG_PATH))
        self.assertEqual(before.visible_rings, 3)
        # Actual current-scene baseline: full-color shafts merge into side-view
        # HSV blobs, so one blob centroid misses its visible opening. The legacy
        # blob detector must not turn these into a valid tube assignment.
        self.assertEqual(before.matched_rings, 2)
        self.assertEqual(after.matched_rings, 2)
        self.assertFalse(after.association_supported)
        self.assertFalse(association.valid)
        self.assertEqual(after.predicted_tube_colors, {})
