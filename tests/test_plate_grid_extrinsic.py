from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from scripts.annotate_plate_grid import display_size, load_grid_spec, parse_roi
from scripts.calibrate_plate_grid_extrinsic import solve_plate_pose

import cv2
import numpy as np


class PlateGridAnnotationTests(unittest.TestCase):
    def test_current_spec_has_diverse_fit_and_validation_points(self):
        spec = load_grid_spec('config/plate_grid_points_01.json')
        self.assertEqual(len(spec['points']), 16)
        self.assertEqual(spec['grid_pitch_m'], .025)

    def test_rejects_collinear_split_and_bad_roi(self):
        spec = json.loads(Path('config/plate_grid_points_01.json').read_text())
        validation_index = 0
        for point in spec['points']:
            if point['split'] == 'validation':
                point['grid_steps_xy'] = [-6, validation_index]
                validation_index += 1
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'spec.json'
            path.write_text(json.dumps(spec))
            with self.assertRaisesRegex(ValueError, 'non-collinear'):
                load_grid_spec(path)
        with self.assertRaisesRegex(ValueError, 'outside'):
            parse_roi('700,0,1300,500', 1920, 1080)

    def test_display_and_roi_mapping_inputs(self):
        self.assertEqual(parse_roi('700,0,800,500', 1920, 1080), (700, 0, 800, 500))
        self.assertEqual(display_size(800, 500), (1280, 800))

    def test_synthetic_plate_pose_fit_and_heldout_intersection(self):
        matrix = np.array([[900., 0, 639.5], [0, 895., 359.5], [0, 0, 1.]])
        distortion = np.array([-.05, .02, .001, -.001, -.003])
        rotation, _ = cv2.Rodrigues(np.array([2.4, -.4, .7]))
        rvec, _ = cv2.Rodrigues(rotation)
        tvec = np.array([.04, -.10, .65])
        xy = [(-.10,.10),(-.10,.05),(-.10,0),(-.10,-.05),(-.05,.10),(-.05,.05),(-.05,0),(-.05,-.05)]
        objects = np.array([[x,y,0.] for x,y in xy])
        pixels = cv2.projectPoints(objects, rvec, tvec, matrix, distortion)[0].reshape(-1,2)
        points = [dict(label=i+1, point_plate_m=objects[i].tolist(), pixel_xy=pixels[i].tolist()) for i in range(8)]
        calibration = dict(camera_matrix=matrix.tolist(), distortion_coefficients=distortion.tolist())
        estimate, rows = solve_plate_pose(points, calibration, [1,4,5,8], [2,3,6,7])
        expected = np.eye(4)
        expected[:3,:3] = rotation
        expected[:3,3] = tvec
        np.testing.assert_allclose(estimate, np.linalg.inv(expected), atol=1e-5)
        self.assertLess(max(row['plane_position_error_m'] for row in rows), 1e-5)


if __name__ == '__main__':
    unittest.main()
