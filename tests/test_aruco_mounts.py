"""Approved marker poses, rendered identity/orientation, and randomization attachment."""
from __future__ import annotations

import unittest

import cv2
import mujoco
import numpy as np

from pipette_sim.aruco_markers import MARKERS, MARKER_LENGTH_M, WHITE_MARGIN_M, TILE_SIZE_M, marker_axes
from pipette_sim.randomization import randomize
from pipette_sim.scene_builder import look_at
from pipette_sim.sim import PipetteSim


class ArucoMountTests(unittest.TestCase):
    def setUp(self):
        self.sim = PipetteSim()
        self.addCleanup(self.sim.close)

    def test_approved_ids_dimensions_and_noncolliding_visuals(self):
        self.assertEqual([m["id"] for m in MARKERS], [17, 11, 12, 13, 14])
        self.assertEqual((MARKER_LENGTH_M, WHITE_MARGIN_M, TILE_SIZE_M), (.03, .005, .04))
        for marker in MARKERS:
            geom = self.sim.model.geom(f"aruco_tag_{marker['id']}")
            self.assertEqual(int(self.sim.model.geom_bodyid[geom.id]), self.sim.model.body(marker["body"]).id)
            self.assertEqual(int(self.sim.model.geom_contype[geom.id]), 0)
            self.assertEqual(int(self.sim.model.geom_conaffinity[geom.id]), 0)

    def test_centers_and_image_orientation_follow_randomized_labware(self):
        for seed in (0, 4, 9):
            randomize(self.sim, np.random.default_rng(seed))
            for marker in MARKERS:
                body = self.sim.data.body(marker["body"])
                rotation = body.xmat.reshape(3, 3)
                site = self.sim.data.site(f"aruco_{marker['id']}_frame")
                np.testing.assert_allclose(site.xpos, body.xpos + rotation @ marker["position_m"], atol=1e-10)
                np.testing.assert_allclose(site.xmat.reshape(3, 3), rotation @ marker_axes(marker), atol=1e-9)
        self.sim.reset()
        np.testing.assert_allclose(self.sim.model.geom("aruco_tag_14").pos, [0, 0, .0032], atol=1e-10)

    def test_all_approved_markers_decode_in_full_model_inspection_views(self):
        detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
        views = [("tube_rack", [.27, -.38, .25], [0, 0, .098], {17, 13}),
                 ("tube_rack", [-.27, .38, .25], [0, 0, .098], {11, 12}),
                 ("dish", [0, -.012, .22], [0, 0, .005], {14})]
        for body_name, offset, target, expected in views:
            body = self.sim.data.body(body_name)
            rotation, position = body.xmat.reshape(3, 3), body.xpos.copy()
            camera_position = position + rotation @ offset
            camera_target = position + rotation @ target
            axes = np.fromstring(look_at(camera_position, camera_target), sep=" ")
            camera_rotation = np.column_stack((axes[:3], axes[3:], np.cross(axes[:3], axes[3:])))
            quat = np.empty(4)
            mujoco.mju_mat2Quat(quat, camera_rotation.ravel())
            cid = self.sim.model.camera("overview").id
            self.sim.model.cam_pos[cid] = camera_position
            self.sim.model.cam_quat[cid] = quat
            self.sim.model.cam_fovy[cid] = 27 if body_name == "dish" else 30
            mujoco.mj_forward(self.sim.model, self.sim.data)
            try:
                image = self.sim.render("overview", 1000, 1000)
            except Exception as error:
                self.skipTest(f"Offscreen renderer unavailable: {error}")
            _, ids, _ = detector.detectMarkers(image)
            self.assertIsNotNone(ids)
            self.assertTrue(expected.issubset(set(ids.ravel().tolist())))


if __name__ == "__main__":
    unittest.main()
