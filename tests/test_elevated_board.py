"""Synthetic fixture handedness, reference consistency and excluded-point solve."""
import copy
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from pipette_sim.camera_calibration import load_board, rescale_board_definition, board_from_definition
from pipette_sim.elevated_board import backing_corner_anchors, measured_board_points, fit_and_score
from pipette_sim.physical_camera import load_profile
from scripts import check_overhead_height

ROOT = Path(__file__).resolve().parent.parent


class ElevatedBoardTests(unittest.TestCase):
    def test_unaccepted_candidate_requires_explicit_diagnostic_and_matching_height(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'tmp') as directory:
            intrinsics=Path(directory)/'intrinsics.json'
            profile=load_profile(ROOT/'config/camera_overhead_c920.json')
            calibration=dict(scope='physical_intrinsics',distortion_model='opencv_brown_conrady_5',
                             distortion_coefficients=[0]*5,device_profile=profile,review=dict(passes_pixel_review=True))
            intrinsics.write_text(json.dumps(calibration))
            registration=Path(directory)/'registration.json'
            registration.write_text(json.dumps(dict(scope='measured_noncoplanar_registration_candidate',
                camera='overhead',accepted_for_hardware=False,passed_plate_plane_review=False,
                measurement_review=dict(height_above_plate_mm=180),intrinsics=str(intrinsics),
                grid_spec=str(ROOT/'config/plate_grid_points_1inch_candidate.json'),grid_pitch_m=.0254)))
            common=['check','--intrinsics',str(intrinsics),'--registration',str(registration),
                    '--hole','9','--plan']
            for extra,passed in [(['--height-mm','180','--diagnostic-candidate'],True),
                                 (['--height-mm','0','--diagnostic-candidate'],False),
                                 (['--height-mm','180'],False)]:
                with self.subTest(extra=extra),patch('sys.argv',common+extra),contextlib.redirect_stdout(io.StringIO()):
                    if passed:
                        check_overhead_height.main()
                    else:
                        with self.assertRaises(ValueError):
                            check_overhead_height.main()

    def test_backing_corner_parallel_edge_uses_measured_distances_and_signs(self):
        reference=dict(origin_plate_hole=1,corner_plumb_aligned=True,edge_parallel_checked=True,
                       edge_direction='toward_9',board_interior_direction='toward_14_10',
                       intersections=[dict(corner_id=0,along_edge_mm=10,perpendicular_inward_mm=20,height_above_plate_mm=180),
                                      dict(corner_id=23,along_edge_mm=151,perpendicular_inward_mm=104.6,height_above_plate_mm=180)])
        anchors=backing_corner_anchors(reference)
        np.testing.assert_allclose(anchors[0]['offset_plate_xy_mm'],[20,-10])
        np.testing.assert_allclose(anchors[1]['offset_plate_xy_mm'],[104.6,-151])
        self.assertEqual(anchors[0]['plate_hole'],1)
        reference['edge_parallel_checked']=False
        with self.assertRaisesRegex(ValueError,'parallelism'):
            backing_corner_anchors(reference)

    def setUp(self):
        definition,_ = load_board()
        self.corners = board_from_definition(rescale_board_definition(definition,28.2)).getChessboardCorners()
        self.grid = json.loads((ROOT/'config/plate_grid_points_1inch_candidate.json').read_text())
        self.references = [dict(corner_id=0,plate_hole=1,offset_plate_xy_mm=[0,0],height_above_plate_mm=180),
                           dict(corner_id=23,plate_hole=9,offset_plate_xy_mm=[84.6,62.2],height_above_plate_mm=180)]

    def test_face_up_mapping_preserves_scale_and_correct_reflection(self):
        points,review = measured_board_points(self.corners,self.references,self.grid,True,.5)
        np.testing.assert_allclose(points[0],[-.127,.1016,.18],atol=1e-8)
        np.testing.assert_allclose(points[23],[-.0424,-.0394,.18],atol=1e-8)
        self.assertAlmostEqual(review['XY_basis_determinant'],-1)
        # ID 3 is to the print's right; ID 20 down the print, opposite plate +Y.
        self.assertGreater(points[3,0],points[0,0])
        self.assertLess(points[20,1],points[0,1])
        self.assertAlmostEqual(np.linalg.norm(points[23]-points[0]),
                               np.linalg.norm(self.corners[23]-self.corners[0]),places=7)

    def test_incomplete_or_inconsistent_metrology_rejected(self):
        for level,uncertainty in [(False,.5),(True,None),(True,0)]:
            with self.subTest(level=level,uncertainty=uncertainty),self.assertRaises(ValueError):
                measured_board_points(self.corners,self.references,self.grid,level,uncertainty)
        references = copy.deepcopy(self.references)
        references[1]['offset_plate_xy_mm'][0] += 15
        with self.assertRaisesRegex(ValueError,'spacing'):
            measured_board_points(self.corners,references,self.grid,True,.5)
        references = copy.deepcopy(self.references)
        references[1]['height_above_plate_mm'] += 3
        with self.assertRaisesRegex(ValueError,'level'):
            measured_board_points(self.corners,references,self.grid,True,.5)

    def test_noncoplanar_fit_recovers_pose_and_scores_excluded_pixels(self):
        fixture,_ = measured_board_points(self.corners,self.references,self.grid,True,.5)
        base = np.diag([-1.,-1.,1.,1.])
        camera = np.eye(4)
        camera[:3,:3] = np.diag([1.,-1.,-1.])
        camera[:3,3] = [.4,0,.8]
        inverse = np.linalg.inv(camera)
        matrix = np.array([[1040.,0,640],[0,1040.,360],[0,0,1.]])
        calibration = dict(camera_matrix=matrix.tolist(),distortion_coefficients=[0]*5)
        points = []
        for item in self.grid['points']:
            xyz = (base@np.r_[np.array(item['grid_steps_xy'])*.0254,0,1])[:3]
            points.append(dict(base_m=xyz.tolist(),label='p'+str(item['label']),group='plate',
                               split='fit' if item['split']=='fit' else 'check'))
        for identifier,corner in enumerate(fixture):
            xyz = (base@np.r_[corner,1])[:3]
            points.append(dict(base_m=xyz.tolist(),label='b'+str(identifier),group='elevated_board',
                               split='check' if identifier in {0,3,20,23} else 'fit'))
        objects = np.array([p['base_m'] for p in points])
        projected = cv2.projectPoints(objects,cv2.Rodrigues(inverse[:3,:3])[0],inverse[:3,3],matrix,np.zeros(5))[0].reshape(-1,2)
        for point,pixel in zip(points,projected):
            point['pixel_xy'] = pixel.tolist()
        wrong = camera.copy()
        wrong[0,3] += .01
        result = fit_and_score(points,calibration,wrong)
        self.assertLess(result['check_max_mm'],1e-4)
        self.assertTrue(result['passes_saved_point_review'])
        self.assertFalse(result['accepted_for_hardware'])
        np.testing.assert_allclose(result['T_base_from_overhead_camera'],camera,atol=1e-6)
        # An erroneous check pixel must not be silently used in the fit.
        points[-1]['pixel_xy'][0] += 20
        failed = fit_and_score(points,calibration,wrong)
        self.assertFalse(failed['passes_saved_point_review'])
        np.testing.assert_allclose(failed['T_base_from_overhead_camera'],camera,atol=1e-6)


if __name__=='__main__':
    unittest.main()
