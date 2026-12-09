"""Offline physical-camera workflow tests; synthetic data never certifies hardware."""
from __future__ import annotations

import copy
import hashlib
import inspect
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from contextlib import redirect_stdout
import io

import cv2
import numpy as np

from pipette_sim.camera_calibration import (board_from_definition, board_observation, board_pose,
    fit_intrinsics, load_board, matched_points, read_calibration_dataset, score_reference)
from pipette_sim.labware_pose import project
from pipette_sim.object_frames import load_object_frames, square_corners
from pipette_sim.physical_camera import (PhysicalCamera, autofocus_enabled, load_profile,
                                         validate_session_match, write_json)
from pipette_sim.physical_perception import observe_physical_frame
from pipette_sim.transforms import make_transform_matrix
from pipette_sim.vision_config import load_vision_config
from scripts.preview_physical_vision import fitted_display_size


class CalibrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.definition, cls.board = load_board()
        cls.matrix = np.array([[910., 0, 639.5], [0, 895., 359.5], [0, 0, 1.]])
        cls.distortion = np.array([-.06, .025, .001, -.001, -.005])
        cls.profile = load_profile('config/camera_wrist_c920.json')

    def calibration(self):
        return dict(schema_version=1, scope='physical_intrinsics', camera='wrist',
            image_size_px=[1280,720], camera_matrix=self.matrix.tolist(), distortion_coefficients=self.distortion.tolist(),
            distortion_model='opencv_brown_conrady_5',
            device_profile=copy.deepcopy(self.profile), board_definition=self.definition,
            T_base_from_camera=None, review={'passes_pixel_review':True})

    def test_autofocus_readback_understands_directshow_mode_flags(self):
        self.assertTrue(autofocus_enabled(1, 'DSHOW'))
        self.assertFalse(autofocus_enabled(2, 'DSHOW'))
        self.assertFalse(autofocus_enabled(0, 'DSHOW'))
        self.assertTrue(autofocus_enabled(1, 'MSMF'))
        self.assertFalse(autofocus_enabled(-1, 'MSMF'))

    def test_pose_preview_display_size_preserves_complete_frame_aspect(self):
        self.assertEqual(fitted_display_size(np.zeros((1080, 1920, 3), np.uint8)), (1280, 720))
        self.assertEqual(fitted_display_size(np.zeros((1260, 1920, 3), np.uint8)), (1097, 720))
        self.assertEqual(fitted_display_size(np.zeros((360, 640, 3), np.uint8)), (640, 360))

    def views(self, count, seed=0, noise=0.):
        rng = np.random.default_rng(seed)
        rows = []
        for i in range(count):
            rvec = rng.uniform([-.6, -.6, -.3], [.6, .6, .3])
            rotation, _ = cv2.Rodrigues(rvec)
            pose = make_transform_matrix(rotation, [rng.uniform(-.20,.08), rng.uniform(-.18,.03), rng.uniform(.43,.85)])
            pixels = project(self.board.getChessboardCorners(), pose, self.matrix, self.distortion)
            pixels += rng.normal(0, noise, pixels.shape)
            rows.append(dict(valid=True, reason='ok', charuco_ids=list(range(24)), corners_px=pixels.tolist(),
                center_fraction_xy=(pixels.mean(axis=0)/[1280,720]).tolist(),
                span_fraction_xy=(np.ptp(pixels,axis=0)/[1280,720]).tolist()))
        return rows

    def test_board_explicit_ids_and_meter_scale(self):
        np.testing.assert_array_equal(self.board.getIds().ravel(), np.arange(18,35))
        self.assertAlmostEqual(self.board.getSquareLength(), .03, places=7)
        self.assertAlmostEqual(self.board.getMarkerLength(), .022, places=7)
        wrong = copy.deepcopy(self.definition)
        wrong['square_length_m'] = .3
        with self.assertRaisesRegex(ValueError, 'disagrees'):
            board_from_definition(wrong)

    def test_printed_asset_detects_and_blank_rejects(self):
        image = cv2.imread('aruco/calibration/charuco_board.png')
        observation = board_observation(image, self.board)
        self.assertTrue(observation['valid'], observation)
        self.assertEqual(observation['corner_count'],24)
        self.assertEqual(sorted(observation['marker_ids']),list(range(18,35)))
        self.assertFalse(board_observation(np.full((720,1280,3),230,np.uint8), self.board)['valid'])

    def test_fit_known_intrinsics_and_distortion_with_independent_views(self):
        matrix, distortion, report = fit_intrinsics(self.views(25), self.views(8,42), self.board, [1280,720])
        np.testing.assert_allclose(matrix,self.matrix,atol=.05)
        np.testing.assert_allclose(distortion,self.distortion,atol=.002)
        self.assertTrue(report['passes_pixel_review'])
        self.assertFalse(report['metric_accuracy_validated'])

    def test_heldout_errors_do_not_refit_intrinsics(self):
        train = self.views(20)
        first, _, before = fit_intrinsics(train,self.views(6,7),self.board,[1280,720])
        second, _, after = fit_intrinsics(train,self.views(6,7,noise=2),self.board,[1280,720])
        np.testing.assert_allclose(first,second,rtol=0,atol=1e-6)
        self.assertTrue(before['passes_pixel_review'])
        self.assertFalse(after['passes_pixel_review'])

    def test_insufficient_and_repeated_views_reject(self):
        with self.assertRaisesRegex(ValueError,'at least'):
            fit_intrinsics(self.views(3),self.views(6),self.board,[1280,720])
        with self.assertRaisesRegex(ValueError,'diversity'):
            fit_intrinsics(self.views(1)*20,self.views(6),self.board,[1280,720])

    def test_board_range_is_to_center_not_top_left_or_forward_depth(self):
        view = self.views(1,3)[0]
        pose = board_pose(view,self.board,self.calibration(),self.definition)
        self.assertTrue(pose['valid'],pose)
        matrix = np.asarray(pose['T_camera_from_object'])
        expected = matrix[:3,:3] @ [.075,.105,0]+matrix[:3,3]
        np.testing.assert_allclose(pose['position_camera_m'],expected)
        self.assertAlmostEqual(pose['range_m'],np.linalg.norm(expected))
        self.assertNotAlmostEqual(pose['range_m'],pose['forward_depth_m'],places=4)

    def test_range_only_and_wrong_valid_scoring(self):
        prediction = dict(valid=True,position_camera_m=[.3,0,.4])
        score = score_reference(prediction,{'range_m':.5})
        self.assertEqual(score['outcome'],'correct_valid')
        self.assertIsNone(score['position_error_m'])
        self.assertEqual(score['validation_scope'],'range_only')
        self.assertEqual(score_reference(prediction,{'range_m':.6})['outcome'],'wrong_valid')
        self.assertAlmostEqual(score_reference(prediction,{'position_camera_m':[.3,.001,.4]})['position_error_m'],.001)
        self.assertEqual(score_reference({'valid':False,'reason':'ambiguous'},{'range_m':.5})['outcome'],'safe_rejected')
        rotation,_ = cv2.Rodrigues(np.array([0.,0.,.2]))
        estimate = dict(prediction,T_camera_from_object=make_transform_matrix(rotation,[.3,0,.4]).tolist())
        score = score_reference(estimate,{'range_m':.5,'rotation_camera_from_target':np.eye(3).tolist()})
        self.assertEqual(score['outcome'],'wrong_valid')
        self.assertAlmostEqual(score['orientation_error_deg'],np.degrees(.2))
        self.assertAlmostEqual(score['range_bias_m'],0)

    def test_correspondences_and_reference_validation(self):
        row = self.views(1)[0]
        row['charuco_ids'][0] = row['charuco_ids'][1]
        with self.assertRaisesRegex(ValueError,'correspondence'):
            matched_points(row,self.board)
        for reference in ({},{'range_m':float('nan')},{'position_camera_m':[1,2,-1]}):
            with self.assertRaises(ValueError):
                score_reference(dict(valid=True,position_camera_m=[0,0,1]),reference)

    def test_simulation_wrong_role_resolution_and_base_calibration_reject(self):
        for key,value in [('scope','simulation_only'),('device_profile',{**self.profile,'camera':'side'}),
                          ('distortion_model','sdk_inverse_brown_conrady'),
                          ('T_base_from_camera',np.eye(4).tolist())]:
            calibration = self.calibration()
            calibration[key] = value
            with self.assertRaises(ValueError):
                validate_session_match(calibration,self.profile)
        wrong = copy.deepcopy(self.profile)
        wrong['image_size_px'] = [640,480]
        with self.assertRaisesRegex(ValueError,'image_size'):
            validate_session_match(self.calibration(),wrong)

    def test_changed_focus_rejects(self):
        calibration = self.calibration()
        calibration['capture_metadata'] = {'reported_controls':dict(focus=25,autofocus=0,zoom=100)}
        with self.assertRaisesRegex(ValueError,'focus'):
            validate_session_match(calibration,self.profile,{'reported_controls':dict(focus=50,autofocus=0,zoom=100)})

    def test_side_webcam_replacement_needs_its_own_calibration_even_at_same_resolution(self):
        profile = load_profile('config/camera_side_webcam.json')
        calibration = self.calibration()
        calibration.update(camera='side', device_profile=copy.deepcopy(profile))
        validate_session_match(calibration,profile)
        replacement = copy.deepcopy(profile)
        replacement['device_label'] = 'replacement_side_camera'
        self.assertEqual(profile['image_size_px'],replacement['image_size_px'])
        with self.assertRaisesRegex(ValueError,'device_label'):
            validate_session_match(calibration,replacement)
        calibration['device_profile'] = copy.deepcopy(replacement)
        validate_session_match(calibration,replacement)

    def test_preview_color_regions_no_pose_no_base(self):
        image = np.full((720,1280,3),230,np.uint8)
        cv2.rectangle(image,(100,100),(180,180),(0,0,220),-1)
        cv2.rectangle(image,(300,100),(380,180),(220,50,20),-1)
        result, annotated = observe_physical_frame(image,self.calibration(),load_object_frames(),load_vision_config())
        self.assertEqual(result['observed_colors'],['blue','red'])
        self.assertFalse(result['base_positions_available'])
        self.assertFalse(result['robot_motion_authorized'])
        self.assertTrue(all(not v['valid'] for v in result['objects'].values()))
        self.assertGreater(annotated.shape[0],image.shape[0])
        self.assertTrue(all(v['tube_name'] is None for v in result['colors']))

    def test_rack_and_dish_frames_from_rendered_tag_pixels_only(self):
        geometry = load_object_frames()
        calibration = self.calibration()
        rotation,_ = cv2.Rodrigues(np.array([2.7,.15,.2]))
        camera_from_marker = make_transform_matrix(rotation,[0,0,.45])
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        for name,identifier in [('rack',17),('dish',14)]:
            with self.subTest(name=name):
                image = np.full((720,1280),255,np.uint8)
                marker = cv2.aruco.generateImageMarker(dictionary,identifier,600)
                # Zero distortion here so a planar image homography is exact.
                calibration['distortion_coefficients'] = [0.]*5
                pixels = project(square_corners(.03),camera_from_marker,self.matrix,np.zeros(5)).astype(np.float32)
                h = cv2.getPerspectiveTransform(np.float32([[0,0],[599,0],[599,599],[0,599]]),pixels)
                image = cv2.warpPerspective(marker,h,(1280,720),borderValue=255)
                result,_ = observe_physical_frame(cv2.cvtColor(image,cv2.COLOR_GRAY2BGR),calibration,geometry,load_vision_config())
                estimated = result['objects'][name]
                self.assertTrue(estimated['valid'],estimated)
                self.assertFalse(result['objects']['dish' if name=='rack' else 'rack']['valid'])
                self.assertIsNone(result['labware']['objects'][name]['T_base_from_object'])
                model = next(m for m in geometry['objects'][name]['markers'] if m['id']==identifier)
                expected = camera_from_marker @ np.linalg.inv(model['T_object_from_marker'])
                np.testing.assert_allclose(estimated['position_camera_m'],expected[:3,3],atol=.01)

    def test_preview_rejects_failed_pixel_review_and_wrong_image_size(self):
        image = np.zeros((360,640,3),np.uint8)
        with self.assertRaisesRegex(ValueError,'resolution'):
            observe_physical_frame(image,self.calibration(),{},load_vision_config())
        failed = self.calibration()
        failed['review']['passes_pixel_review'] = False
        with self.assertRaisesRegex(ValueError,'pixel review'):
            observe_physical_frame(image,failed,{},load_vision_config())
        diagnostic_image = np.zeros((failed['image_size_px'][1], failed['image_size_px'][0], 3), np.uint8)
        diagnostic, _ = observe_physical_frame(
            diagnostic_image, failed, load_object_frames(), load_vision_config(), diagnostic_only=True)
        self.assertTrue(diagnostic['diagnostic_only'])
        self.assertFalse(diagnostic['intrinsic_pixel_review_passed'])
        self.assertFalse(diagnostic['robot_motion_authorized'])

    def test_modules_and_perception_interface_have_no_robot_or_truth_input(self):
        import pipette_sim.physical_perception as module
        self.assertFalse({'sim','model','data','reference','expected_colors','depth'} & set(inspect.signature(observe_physical_frame).parameters))
        for word in ('import mujoco','from .sim import','rclpy','set_arm_targets'):
            self.assertNotIn(word,inspect.getsource(module))

    def test_duplicate_capture_and_path_escape_reject(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            write_json(directory/'board_definition.json',self.definition)
            raw = Path('aruco/calibration/charuco_board.png').read_bytes()
            (directory/'image.png').write_bytes(raw)
            manifest = dict(schema_version=1,purpose='physical_camera_intrinsics_capture',device_profile=self.profile,
                board_definition_sha256=hashlib.sha256((directory/'board_definition.json').read_bytes()).hexdigest(),
                images=[dict(image='image.png',split='train',sha256=hashlib.sha256(raw).hexdigest())]*2)
            # Match actual asset size to reach duplicate-byte check, not size guard.
            manifest['device_profile'] = {**self.profile,'image_size_px':[3400,4600]}
            write_json(directory/'manifest.json',manifest)
            with self.assertRaisesRegex(ValueError,'Duplicate'):
                read_calibration_dataset(directory)
            manifest['images'] = [{'image':'../outside.png','split':'train'}]
            write_json(directory/'manifest.json',manifest)
            with self.assertRaisesRegex(ValueError,'escapes'):
                read_calibration_dataset(directory)

    def test_offline_cli_capture_dataset_fit_preview_and_metric_report(self):
        from scripts.calibrate_camera import main as calibrate_main
        from scripts.preview_physical_vision import main as preview_main
        from scripts.validate_camera_pose import main as validate_main
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            dataset = root/'capture'
            dataset.mkdir()
            (dataset/'images').mkdir()
            write_json(dataset/'board_definition.json',self.definition)
            manifest = dict(schema_version=1,purpose='physical_camera_intrinsics_capture',device_profile=self.profile,
                capture_metadata={'reported_controls':{'autofocus':0,'focus':25,'zoom':100},
                    'note':'SYNTHETIC TEST FIXTURE ONLY - not a physical camera calibration'},
                board_definition_sha256=hashlib.sha256((dataset/'board_definition.json').read_bytes()).hexdigest(),images=[])
            texture = self.board.generateImage((1500,2100),marginSize=0,borderBits=1)
            rng = np.random.default_rng(91)
            expected = []
            for attempt in range(120):
                rotation,_ = cv2.Rodrigues(rng.uniform([-.6,-.6,-.2],[.6,.6,.2]))
                pose = make_transform_matrix(rotation,[rng.uniform(-.20,.08),rng.uniform(-.18,.03),rng.uniform(.43,.80)])
                points = project([[0,0,0],[.15,0,0],[.15,.21,0],[0,.21,0]],pose,self.matrix,np.zeros(5)).astype(np.float32)
                h = cv2.getPerspectiveTransform(np.float32([[0,0],[1499,0],[1499,2099],[0,2099]]),points)
                image = cv2.cvtColor(cv2.warpPerspective(texture,h,(1280,720),borderValue=255),cv2.COLOR_GRAY2BGR)
                obs = board_observation(image,self.board)
                if not obs['valid']:
                    continue
                index = len(manifest['images'])
                filename = f'images/{index:03d}.png'
                cv2.imwrite(str(dataset/filename),image)
                manifest['images'].append(dict(image=filename,split='train' if index<24 else 'validation',
                    sha256=hashlib.sha256((dataset/filename).read_bytes()).hexdigest(),camera_metadata=manifest['capture_metadata']))
                expected.append(rotation @ [.075,.105,0]+pose[:3,3])
                if len(manifest['images']) == 32:
                    break
            self.assertEqual(len(manifest['images']),32)
            write_json(dataset/'manifest.json',manifest)
            calibration_path = root/'candidate.json'
            with redirect_stdout(io.StringIO()), patch('sys.argv',['calibrate_camera',str(dataset),
                    '--output-calibration',str(calibration_path),'--output-dir',str(root/'fit')]):
                self.assertEqual(calibrate_main(),0)
            with redirect_stdout(io.StringIO()), patch('sys.argv',['preview','--calibration',str(calibration_path),
                    '--profile','config/camera_wrist_c920.json','--image',str(dataset/'images/000.png'),
                    '--target','board','--output-dir',str(root/'preview')]):
                self.assertEqual(preview_main(),0)
            prediction = json.loads((root/'preview/frame_00000.json').read_text())
            self.assertFalse(prediction['robot_motion_authorized'])
            self.assertTrue(prediction['objects']['board']['valid'],prediction['objects']['board'])
            write_json(dataset/'measurements.json',dict(schema_version=1,cases=[dict(image='images/000.png',target='board',
                reference={'position_camera_m':expected[0].tolist()},reference_notes='synthetic independent projection, test only')]))
            with redirect_stdout(io.StringIO()), patch('sys.argv',['validate',str(dataset/'measurements.json'),
                    '--calibration',str(calibration_path),'--profile','config/camera_wrist_c920.json',
                    '--output-dir',str(root/'metric')]):
                self.assertEqual(validate_main(),0)
            score = json.loads((root/'metric/summary.json').read_text())
            self.assertEqual(score['outcomes'],{'correct_valid':1})
            original_board = (dataset/'board_definition.json').read_bytes()
            with redirect_stdout(io.StringIO()),patch('sys.argv',['calibrate_camera',str(dataset),
                    '--measured-square-mm','28.2','--output-calibration',str(root/'scaled94.json'),
                    '--output-dir',str(root/'fit_scaled94')]):
                self.assertEqual(calibrate_main(),0)
            scaled = json.loads((root/'scaled94.json').read_text())
            nominal = json.loads(calibration_path.read_text())
            self.assertEqual((dataset/'board_definition.json').read_bytes(),original_board)
            self.assertAlmostEqual(scaled['board_definition']['square_length_m'],.0282)
            self.assertAlmostEqual(scaled['board_definition']['marker_length_m'],.02068)
            np.testing.assert_allclose(scaled['camera_matrix'],nominal['camera_matrix'],atol=.05)


class CameraAdapterTests(unittest.TestCase):
    def test_autofocus_enabled_on_first_frame_is_restored_before_return(self):
        from pipette_sim.physical_camera import CONTROLS
        profile = load_profile('config/camera_overhead_c920.json')
        values = {cv2.CAP_PROP_FRAME_WIDTH:1280.,cv2.CAP_PROP_FRAME_HEIGHT:720.,
                  cv2.CAP_PROP_FOURCC:float(cv2.VideoWriter_fourcc(*'MJPG')),cv2.CAP_PROP_FPS:30.}
        values.update({CONTROLS[name]:float(value) for name,value in profile['controls'].items()})
        values[cv2.CAP_PROP_AUTOFOCUS]=2.
        fake = unittest.mock.Mock()
        fake.isOpened.return_value=True
        fake.getBackendName.return_value='DSHOW'
        fake.get.side_effect=lambda prop: values[prop]
        def setter(prop,value):
            values[prop]=2. if prop==cv2.CAP_PROP_AUTOFOCUS and value==0 else value
            return True
        fake.set.side_effect=setter
        reads=[]
        def reader():
            if not reads:
                values[cv2.CAP_PROP_AUTOFOCUS]=1.
            frame=np.full((720,1280,3),len(reads),np.uint8)
            reads.append(frame)
            return True,frame
        fake.read.side_effect=reader
        with patch('pipette_sim.physical_camera.cv2.VideoCapture',return_value=fake), \
                patch('pipette_sim.physical_camera.time.sleep'):
            camera=PhysicalCamera(0,profile,backend='dshow')
            try:
                frame,_=camera.read()
                self.assertEqual(len(reads),4)
                self.assertIs(frame,reads[-1])
                self.assertEqual(values[cv2.CAP_PROP_AUTOFOCUS],2.)
                fake.set.assert_any_call(cv2.CAP_PROP_AUTOFOCUS,0.)
                fake.set.assert_any_call(cv2.CAP_PROP_FOCUS,0.)
                self.assertTrue(camera.control_requests['autofocus']['startup_reapplied'])
            finally:
                camera.close()

    def test_working_region_requires_training_corner_hull_not_just_bounds(self):
        from scripts.capture_camera_calibration import coverage_roi_missing
        roi = [860,160,1150,530]
        left_only = [{'corners_px': [[253,101],[806,101],[806,665],[253,665]]}]
        self.assertEqual(len(coverage_roi_missing(left_only,roi)),4)
        self.assertEqual(coverage_roi_missing([{'corners_px': [[850,150],[1160,150],[1160,540],[850,540]]}],roi),[])
        # A diagonal triangle can span the bounding box without covering its corners.
        missing = coverage_roi_missing([{'corners_px': [[850,150],[1160,150],[850,540]]}],roi)
        self.assertIn((1150,530), missing)
        self.assertEqual(coverage_roi_missing([],None),[])

    def test_configuration_exception_releases_camera(self):
        fake = unittest.mock.Mock()
        fake.isOpened.return_value = True
        fake.set.side_effect = RuntimeError('driver setter failed')
        with patch('pipette_sim.physical_camera.cv2.VideoCapture', return_value=fake):
            with self.assertRaisesRegex(RuntimeError, 'driver setter'):
                PhysicalCamera(0, load_profile('config/camera_overhead_c920.json'), backend='dshow')
        fake.release.assert_called_once()

    def test_matching_directshow_settings_do_not_rebuild_graph(self):
        profile = load_profile('config/camera_overhead_c920.json')
        values = {cv2.CAP_PROP_FRAME_HEIGHT: 720., cv2.CAP_PROP_FRAME_WIDTH: 1280.,
                  cv2.CAP_PROP_FOURCC: float(cv2.VideoWriter_fourcc(*'MJPG')),
                  cv2.CAP_PROP_FPS: 30.}
        from pipette_sim.physical_camera import CONTROLS
        values.update({CONTROLS[k]: float(v) for k, v in profile['controls'].items()})
        values[cv2.CAP_PROP_AUTOFOCUS] = 2.  # DirectShow manual flag, not boolean True
        fake = unittest.mock.Mock()
        fake.isOpened.return_value = True
        fake.getBackendName.return_value = 'DSHOW'
        fake.get.side_effect = lambda prop: values[prop]
        with patch('pipette_sim.physical_camera.cv2.VideoCapture', return_value=fake), \
                patch('pipette_sim.physical_camera.time.sleep'):
            camera = PhysicalCamera(0, profile, backend='dshow')
            fake.set.assert_not_called()
            camera.close()
            camera.close()
        fake.release.assert_called_once()

    def test_startup_empty_samples_retry_but_running_dropout_does_not(self):
        fake = unittest.mock.Mock()
        fake.isOpened.return_value = True
        fake.get.return_value = -1.
        pixels = np.zeros((720, 1280, 3), np.uint8)
        fake.read.side_effect = [(False, None), (True, pixels), (False, None)]
        with patch('pipette_sim.physical_camera.cv2.VideoCapture', return_value=fake), \
                patch('pipette_sim.physical_camera.time.sleep'):
            camera = PhysicalCamera(0, load_profile('config/camera_overhead_c920.json'), backend='dshow')
            try:
                frame, _ = camera.read()
                self.assertIs(frame, pixels)
                with self.assertRaisesRegex(ValueError, 'frame read failed'):
                    camera.read()
                self.assertEqual(fake.read.call_count, 3)
            finally:
                camera.close()

    def test_capture_window_scales_complete_full_hd_frame(self):
        from scripts.capture_camera_calibration import main as capture_main
        camera = unittest.mock.Mock()
        camera.read.return_value = (np.zeros((1080, 1920, 3), np.uint8), {'frame_number': 1})
        camera.metadata.return_value = {
            'backend': 'DSHOW',
            'reported_controls': {'autofocus': -1., 'focus': -1., 'zoom': -1.},
            'warnings': [],
        }
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)/'capture'
            argv = ['capture_camera_calibration', '--profile', 'config/camera_side_innomaker_u20cam.json',
                    '--source', '2', '--backend', 'dshow', '--measured-square-mm', '28.2',
                    '--output-dir', str(output)]
            with (patch('sys.argv', argv),
                  patch('scripts.capture_camera_calibration.PhysicalCamera', return_value=camera),
                  patch('scripts.capture_camera_calibration.cv2.namedWindow'),
                  patch('scripts.capture_camera_calibration.cv2.resizeWindow') as resize,
                  patch('scripts.capture_camera_calibration.cv2.imshow'),
                  patch('scripts.capture_camera_calibration.cv2.waitKey', return_value=ord('q')),
                  patch('scripts.capture_camera_calibration.cv2.destroyAllWindows')):
                self.assertEqual(capture_main(), 0)
            resize.assert_called_once_with('Physical camera calibration capture', 1100, 900)
            self.assertTrue((output/'manifest.json').is_file())

    def test_focus_assist_loads_board_and_exits_without_dataset(self):
        from scripts.capture_camera_calibration import main as capture_main
        camera = unittest.mock.Mock()
        camera.read.return_value = (np.zeros((1080, 1920, 3), np.uint8), {'frame_number': 1})
        camera.metadata.return_value = {
            'backend': 'DSHOW',
            'reported_controls': {'autofocus': -1., 'focus': -1., 'zoom': -1.},
            'warnings': [],
        }
        argv = ['capture_camera_calibration', '--profile', 'config/camera_side_innomaker_u20cam.json',
                '--source', '2', '--backend', 'dshow', '--focus-assist']
        with (patch('sys.argv', argv),
              patch('scripts.capture_camera_calibration.PhysicalCamera', return_value=camera),
              patch('scripts.capture_camera_calibration.cv2.namedWindow'),
              patch('scripts.capture_camera_calibration.cv2.resizeWindow'),
              patch('scripts.capture_camera_calibration.cv2.imshow'),
              patch('scripts.capture_camera_calibration.cv2.waitKey', return_value=ord('q')),
              patch('scripts.capture_camera_calibration.cv2.destroyAllWindows')):
            self.assertEqual(capture_main(), 0)
        camera.close.assert_called_once()

    def test_stream_mode_profile_validation_and_requests(self):
        with tempfile.TemporaryDirectory() as directory:
            profile_path = Path(directory)/'camera.json'
            profile = copy.deepcopy(load_profile('config/camera_wrist_c920.json'))
            profile.update(fourcc='MJPG', fps=30)
            write_json(profile_path, profile)
            loaded = load_profile(profile_path)
            fake = unittest.mock.Mock()
            fake.isOpened.return_value = True
            fake.set.return_value = True
            with patch('pipette_sim.physical_camera.cv2.VideoCapture', return_value=fake):
                camera = PhysicalCamera(2, loaded, backend='dshow')
                fake.set.assert_any_call(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
                fake.set.assert_any_call(cv2.CAP_PROP_FPS, 30)
                self.assertEqual(camera.stream_requests['fps']['requested'], 30.)
                camera.close()
            for invalid in ('MJPEG', '', 1234):
                profile['fourcc'] = invalid
                write_json(profile_path, profile)
                with self.assertRaisesRegex(ValueError, 'fourcc'):
                    load_profile(profile_path)
            profile['fourcc'] = 'MJPG'
            profile['fps'] = 0
            write_json(profile_path, profile)
            with self.assertRaisesRegex(ValueError, 'fps'):
                load_profile(profile_path)

    def test_network_open_is_bounded_and_credentials_are_not_recorded(self):
        fake = unittest.mock.Mock()
        fake.isOpened.return_value = True
        fake.get.return_value = 0.
        fake.getBackendName.return_value = 'FFMPEG'
        secret_source = 'rtsp://example_user:example_password@camera.invalid/stream?token=private'
        with patch('pipette_sim.physical_camera.cv2.VideoCapture',return_value=fake) as constructor:
            camera = PhysicalCamera(secret_source,load_profile('config/camera_side_webcam.json'))
            self.assertEqual(constructor.call_args.args[1],cv2.CAP_FFMPEG)
            self.assertIn(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,constructor.call_args.args[2])
            metadata = json.dumps(camera.metadata())
            self.assertNotIn('example_password',metadata)
            self.assertNotIn('token=private',metadata)
            camera.close()

    def test_unexpected_source_resolution_rejects_without_resizing(self):
        fake = unittest.mock.Mock()
        fake.isOpened.return_value = True
        fake.read.return_value = (True,np.zeros((480,640,3),np.uint8))
        with patch('pipette_sim.physical_camera.cv2.VideoCapture',return_value=fake):
            camera = PhysicalCamera(0,load_profile('config/camera_wrist_c920.json'))
            with self.assertRaisesRegex(ValueError,'Actual image size'):
                camera.read()
            camera.close()
            fake.release.assert_called_once()


if __name__ == '__main__':
    unittest.main()
