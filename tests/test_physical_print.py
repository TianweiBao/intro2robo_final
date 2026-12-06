"""Uniform print correction changes metric tag size, not the rack's layout."""
import copy
import unittest

import cv2
import numpy as np

from pipette_sim.camera_calibration import load_board, rescale_board_definition
from pipette_sim.labware_pose import estimate_from_detections, load_pose_policy, project
from pipette_sim.object_frames import apply, inverse, load_object_frames, square_corners, transform
from pipette_sim.physical_print import (load_physical_object_frames, load_print_measurements,
                                        scale_physical_markers)


class PhysicalPrintTests(unittest.TestCase):
    def test_confirmed_batch_scale_and_physical_default(self):
        _,factors = load_print_measurements()
        self.assertAlmostEqual(factors['charuco'],.94)
        self.assertAlmostEqual(factors['labware_tags'],.94)
        geometry = load_physical_object_frames()
        self.assertEqual(geometry['scope'],'physical_print_geometry')
        nominal = load_object_frames()
        for frames in (nominal, geometry):
            self.assertEqual({m['id'] for m in frames['objects']['rack']['markers']}, {17,11,12,13})
        front = next(m for m in geometry['objects']['rack']['markers'] if m['id']==17)
        original_front = next(m for m in nominal['objects']['rack']['markers'] if m['id']==17)
        self.assertEqual(front['T_object_from_marker'], original_front['T_object_from_marker'])
        self.assertTrue(all(abs(m['marker_length_m']-.0282)<1e-10
            for obj in geometry['objects'].values() for m in obj['markers']))

    def test_only_marker_corners_and_sizes_change(self):
        nominal = load_object_frames()
        original = copy.deepcopy(nominal)
        physical = scale_physical_markers(nominal,.94)
        self.assertEqual(nominal,original)
        for name,obj in nominal['objects'].items():
            corrected = physical['objects'][name]
            self.assertEqual(corrected['T_body_from_object'],obj['T_body_from_object'])
            self.assertEqual(corrected.get('slots'),obj.get('slots'))
            for old,new in zip(obj['markers'],corrected['markers']):
                self.assertEqual(old['T_object_from_marker'],new['T_object_from_marker'])
                np.testing.assert_allclose(new['corners_object_m'],apply(new['T_object_from_marker'],square_corners(.0282)))
        self.assertTrue(all(m['marker_length_m']==.03 for obj in nominal['objects'].values() for m in obj['markers']))

    def test_board_scale_is_uniform_and_reapplying_measured_pitch_is_idempotent(self):
        nominal,_ = load_board()
        corrected = rescale_board_definition(nominal,28.2)
        self.assertAlmostEqual(corrected['square_length_m'],.0282)
        self.assertAlmostEqual(corrected['marker_length_m'],.02068)
        np.testing.assert_allclose(corrected['chessboard_corners_m'],np.asarray(nominal['chessboard_corners_m'])*.94)
        twice = rescale_board_definition(corrected,28.2)
        np.testing.assert_allclose(twice['chessboard_corners_m'],corrected['chessboard_corners_m'])
        self.assertAlmostEqual(nominal['square_length_m'],.03)
        for pitch in (0,-1,float('nan')):
            with self.assertRaises(ValueError):
                rescale_board_definition(nominal,pitch)
        with self.assertRaisesRegex(ValueError,'already'):
            scale_physical_markers(scale_physical_markers(load_object_frames(),.94),.94)

    def test_correct_marker_size_recovers_metric_camera_pose(self):
        physical = load_physical_object_frames()
        nominal = load_object_frames()
        matrix = np.array([[900.,0,639.5],[0,900.,359.5],[0,0,1.]])
        calibration = dict(schema_version=1,camera='side',image_size_px=[1280,720],camera_matrix=matrix.tolist(),distortion_coefficients=[0.]*5)
        rotation,_ = cv2.Rodrigues(np.array([2.7,.15,.2]))
        camera_from_marker = transform(rotation,[.02,-.03,.6])
        marker = physical['objects']['dish']['markers'][0]
        camera_from_dish = camera_from_marker @ inverse(marker['T_object_from_marker'])
        detection = dict(id=14,corners_px=project(marker['corners_object_m'],camera_from_dish,matrix,np.zeros(5)).tolist(),min_cell_px=8.,
            checks=dict(full_tile_inside_image=True,sufficient_cell_pixels=True,sufficient_contrast=True,canonical_cells_match=True,upright=True))
        corrected = estimate_from_detections([detection],calibration,physical,load_pose_policy())['objects']['dish']
        self.assertTrue(corrected['valid'],corrected)
        np.testing.assert_allclose(corrected['T_camera_from_object'],camera_from_dish,atol=1e-7)
        wrong = estimate_from_detections([detection],calibration,nominal,load_pose_policy())['objects']['dish']
        self.assertTrue(wrong['valid'],wrong)
        self.assertGreater(np.linalg.norm(np.asarray(wrong['T_camera_from_object'])[:3,3]-camera_from_dish[:3,3]),.03)


if __name__ == '__main__':
    unittest.main()
