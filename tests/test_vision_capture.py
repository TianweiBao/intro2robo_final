"""Simulation label geometry checks, independent of HSV predictions."""
from __future__ import annotations

import unittest

import mujoco
import numpy as np

from pipette_sim.sim import PipetteSim
from scripts.capture_sim_vision_dataset import geom_mask, project, segmentation


class VisionCaptureTests(unittest.TestCase):
    def setUp(self):
        self.sim = PipetteSim()
        self.addCleanup(self.sim.close)

    def test_projection_uses_camera_minus_z_and_top_left_coordinates(self):
        sim = self.sim
        camera = sim.model.camera("wrist").id
        position = sim.data.cam_xpos[camera]
        rotation = sim.data.cam_xmat[camera].reshape(3, 3)
        np.testing.assert_allclose(project(sim, "wrist", position - rotation[:, 2], 640, 360), [320, 180])
        right_up = project(sim, "wrist", position - rotation[:, 2] + 0.1 * rotation[:, 0] + 0.1 * rotation[:, 1], 640, 360)
        self.assertGreater(right_up[0], 320)
        self.assertLess(right_up[1], 180)
        self.assertIsNone(project(sim, "wrist", position + rotation[:, 2], 640, 360))

    def test_isolated_ring_segmentation_restores_model_and_excludes_other_objects(self):
        try:
            renderer = mujoco.Renderer(self.sim.model, height=180, width=320)
        except Exception as error:
            self.skipTest(f"Offscreen renderer unavailable: {error}")
        self.addCleanup(renderer.close)
        original = self.sim.model.geom_group.copy()
        gid = self.sim.model.geom("tube_2_target_ring").id
        seg = segmentation(self.sim, renderer, "side", gid)
        np.testing.assert_array_equal(self.sim.model.geom_group, original)
        self.assertGreater(int(geom_mask(seg, gid).sum()), 0)
        object_pixels = seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
        self.assertTrue(np.all(seg[:, :, 0][object_pixels] == gid))
        with self.assertRaises(Exception):
            segmentation(self.sim, renderer, "no_such_camera", gid)
        np.testing.assert_array_equal(self.sim.model.geom_group, original)
        self.assertEqual(self.sim.render("side", 320, 180).shape, (180, 320, 3))

    def test_cached_renderer_modes_do_not_leak_into_rgb_frames(self):
        try:
            rgb = self.sim.render("side", 320, 180)
        except Exception as error:
            self.skipTest(f"Offscreen renderer unavailable: {error}")
        labels = self.sim.render("side", 320, 180, segmentation=True)
        self.assertEqual(labels.shape, (180, 320, 2))
        self.assertEqual(labels.dtype, np.int32)
        with self.assertRaises(Exception):
            self.sim.render("not_a_camera", 320, 180, segmentation=True)
        np.testing.assert_array_equal(self.sim.render("side", 320, 180), rgb)
        self.assertEqual(self.sim.render("side", 320, 180, depth=True).shape, (180, 320))
        np.testing.assert_array_equal(self.sim.render("side", 320, 180), rgb)
        with self.assertRaises(ValueError):
            self.sim.render("side", depth=True, segmentation=True)


if __name__ == "__main__":
    unittest.main()
