"""Synthetic stationary-camera geometry and offline workflow invariants."""
import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from pipette_sim.coordinate_frames import camera_mount_transform
from pipette_sim.physical_camera import load_profile, resolve_source, validate_session_match
from pipette_sim.realsense_camera import RealSenseRGBCamera, open_calibration_camera
from pipette_sim.stationary_targeting import pixel_to_base_plane
from scripts import calibration_workflow as workflow
from scripts.diagnose_wrist_hand_eye import lm_fit, pnp_uncertainty, project_points


class StationaryCalibrationTests(unittest.TestCase):
    def setUp(self):
        self.k = np.array([[1000., 0, 640], [0, 1000., 360], [0, 0, 1.]])
        self.calibration = dict(camera="overhead", image_size_px=[1280, 720],
                                camera_matrix=self.k.tolist(), distortion_coefficients=[0.]*5)
        self.camera = np.diag([1., -1., -1., 1.])
        self.camera[2, 3] = .6
        self.plate = json.loads((workflow.ROOT/"config/physical_plate_frame.json").read_text())
        self.selection = json.loads((workflow.ROOT/"config/plate_grid_extrinsic_selection_01.json").read_text())
        spec = json.loads((workflow.ROOT/"config/plate_grid_points_01.json").read_text())
        self.points = []
        for p in spec['points']:
            xyz = [p['grid_steps_xy'][0]*.025, p['grid_steps_xy'][1]*.025, 0.]
            pixel = project_points(np.asarray([xyz], float), np.linalg.inv(self.camera), self.k, np.zeros(5))[0]
            self.points.append(dict(label=p['label'], point_plate_m=xyz, pixel_xy=pixel.tolist()))

    def test_overhead_registration_preserves_native_base_axis_correction(self):
        result = workflow.register(dict(points=self.points, image_size_px=[1280,720]),
                                   self.calibration, self.plate, self.selection, "overhead")
        expected = np.asarray(self.plate['base_mount']['T_base_from_plate']['matrix']) @ self.camera
        np.testing.assert_allclose(result['T_base_from_overhead_camera'], expected, atol=1e-6)
        self.assertTrue(result['passed_plate_plane_review'])
        self.assertFalse(result['working_height_accuracy_validated'])
        self.assertFalse(result['robot_motion_authorized'])
        self.assertEqual(result['heldout_plane_limit_mm'], 2.)

    def test_unseen_check_points_reject_wrong_clicks(self):
        points = copy.deepcopy(self.points)
        for p in points:
            if p['label'] in self.selection['validation_labels']:
                p['pixel_xy'][0] += 20.
        result = workflow.register(dict(points=points, image_size_px=[1280,720]),
                                   self.calibration, self.plate, self.selection, "overhead")
        self.assertFalse(result['passed_plate_plane_review'])

    def test_diagnostic_plate_pass_never_overrides_failed_intrinsic_review(self):
        result = dict(passed_plate_plane_review=True, scope='candidate', robot_motion_authorized=False)
        failed = dict(review=dict(passes_pixel_review=False))
        reviewed = workflow.combined_review(result, failed, diagnostic_only=True)
        self.assertTrue(reviewed['passed_plate_plane_review'])
        self.assertFalse(reviewed['intrinsic_pixel_review_passed'])
        self.assertFalse(reviewed['passed_combined_review'])
        self.assertFalse(reviewed['robot_motion_authorized'])
        good = dict(review=dict(passes_pixel_review=True))
        self.assertFalse(workflow.combined_review(result, good, diagnostic_only=True)['passed_combined_review'])
        self.assertTrue(workflow.combined_review(result, good)['passed_combined_review'])

    def test_skipping_hidden_points_keeps_frozen_splits_and_requires_coverage(self):
        points = [p for p in self.points if p['label'] != 17]
        result = workflow.register(dict(points=points, image_size_px=[1280,720]),
                                   self.calibration, self.plate, self.selection, "overhead")
        self.assertNotIn(17, result['check_labels'])
        self.assertFalse(set(result['fit_labels']) & set(result['check_labels']))
        points = [p for p in self.points if p['label'] in (1,2,3,4,5,6,7,8,9)]
        with self.assertRaises(ValueError):
            workflow.register(dict(points=points, image_size_px=[1280,720]),
                              self.calibration, self.plate, self.selection, "overhead")

    def test_rim_height_intersection_does_not_reuse_plate_homography(self):
        target = np.array([.10, .06, .18])
        pixels = project_points(target.reshape(1,3), np.linalg.inv(self.camera), self.k, np.zeros(5))[0]
        actual = pixel_to_base_plane(pixels, self.calibration, self.camera, .18)
        wrong = pixel_to_base_plane(pixels, self.calibration, self.camera, 0.)
        np.testing.assert_allclose(actual, target, atol=1e-10)
        self.assertGreater(np.linalg.norm(wrong[:2]-target[:2]), .01)
        with self.assertRaises(ValueError):
            pixel_to_base_plane(pixels, self.calibration, self.camera, 1.)

    def test_overhead_profiles_and_named_camera_edge(self):
        for name in ('camera_overhead_c920.json', 'camera_overhead_d435.json'):
            self.assertEqual(load_profile(workflow.ROOT/'config'/name)['camera'], 'overhead')
        calibration = dict(self.calibration, T_base_from_overhead_camera=self.camera.tolist())
        self.assertEqual(camera_mount_transform(calibration).from_frame, 'overhead_camera')
        calibration['T_base_from_side_camera'] = np.eye(4).tolist()
        with self.assertRaises(ValueError): camera_mount_transform(calibration)

    def test_plan_mode_never_opens_camera_or_creates_output(self):
        for setup in workflow.SETUPS:
            with self.subTest(setup=setup), tempfile.TemporaryDirectory(dir=workflow.ROOT/'tmp') as folder:
                output = Path(folder)/'new_session'
                with patch('sys.argv', ['workflow', '--setup', setup, '--plan', '--session-dir', str(output)]), \
                     patch.object(workflow, 'open_calibration_camera', side_effect=AssertionError('camera opened')), \
                     contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(workflow.main(), 0)
                self.assertFalse(output.exists())

    def test_plan_forwards_capture_coverage_and_measured_grid(self):
        with tempfile.TemporaryDirectory(dir=workflow.ROOT/'tmp') as folder:
            grid_path = Path(folder)/'grid.json'
            grid = json.loads((workflow.ROOT/'config/plate_grid_points_01.json').read_text())
            grid['grid_pitch_m'] = .0254
            grid_path.write_text(json.dumps(grid))
            stdout = io.StringIO()
            with patch('sys.argv', ['workflow','--setup','overhead-c920','--plan',
                       '--grid-spec',str(grid_path),'--train-views','36','--check-views','12',
                       '--coverage-roi','860','160','1150','530']), contextlib.redirect_stdout(stdout):
                self.assertEqual(workflow.main(),0)
            command = json.loads(stdout.getvalue())['commands'][0]
            self.assertEqual(command[command.index('--train-views')+1],'36')
            self.assertEqual(command[command.index('--check-views')+1],'12')
            self.assertEqual(command[command.index('--coverage-roi')+1:],['860','160','1150','530'])

    def test_diagnostic_optimizer_and_pixel_noise_uncertainty(self):
        design = np.array([[1., 0.], [0., 1.], [1., 1.], [2., -1.]])
        truth = np.array([.3, -.2])
        parameters, accepted = lm_fit(lambda p: design @ (p-truth), np.zeros(2), [.1,.1],
                                     (np.full(2,-1.),np.full(2,1.)), iterations=25)
        np.testing.assert_allclose(parameters, truth, atol=1e-6)
        self.assertGreater(accepted, 0)
        objects = np.array([[x,y,0] for y in np.linspace(0,.15,6) for x in np.linspace(0,.12,5)])
        pose = np.eye(4); pose[:3,3] = [-.05,-.05,.45]
        a = pnp_uncertainty(objects, pose, self.k, np.zeros(5), .3)
        b = pnp_uncertainty(objects, pose, self.k, np.zeros(5), .6)
        self.assertAlmostEqual(b['rotation_sigma_norm_deg']/a['rotation_sigma_norm_deg'], 2.)


class RealSenseCalibrationTests(unittest.TestCase):
    """Exercise optional SDK boundaries without importing a real driver/device."""
    def fake_sdk(self, serials=('001234',)):
        sensor = Mock()
        sensor.supports.return_value = True
        sensor.get_option.return_value = 0.
        devices = []
        for serial in serials:
            device = Mock()
            device.get_info.side_effect = lambda key, serial=serial: serial if key == 'serial' else 'Intel RealSense D435'
            device.first_color_sensor.return_value = sensor
            devices.append(device)
        context = Mock()
        context.query_devices.return_value = devices
        frame = Mock()
        frame.get_data.return_value = np.zeros((1080, 1920, 3), np.uint8)
        frame.get_frame_number.return_value = 31
        frame.get_timestamp.return_value = 1000.
        frame.get_frame_timestamp_domain.return_value = 'hardware_clock'
        frames = Mock()
        frames.get_color_frame.return_value = frame
        active = Mock()
        if devices: active.get_device.return_value = devices[0]
        active.get_stream.return_value.as_video_stream_profile.return_value.get_intrinsics.return_value = SimpleNamespace(
            fx=1000., fy=1000., ppx=960., ppy=540., model='inverse_brown_conrady', coeffs=[0.]*5)
        pipeline = Mock()
        pipeline.start.return_value = active
        pipeline.wait_for_frames.return_value = frames
        rs = SimpleNamespace(context=Mock(return_value=context), pipeline=Mock(return_value=pipeline),
                             config=Mock(return_value=Mock()), camera_info=SimpleNamespace(serial_number='serial', name='name'),
                             stream=SimpleNamespace(color='color'), format=SimpleNamespace(bgr8='bgr8'),
                             option=SimpleNamespace(enable_auto_exposure='ae', enable_auto_white_balance='awb',
                                                    exposure='exposure', white_balance='wb'))
        return rs, pipeline, sensor

    def test_rgb_only_mode_identity_photometry_and_cleanup(self):
        rs, pipeline, sensor = self.fake_sdk()
        profile = load_profile(workflow.ROOT/'config/camera_overhead_d435.json')
        with patch.dict('sys.modules', {'pyrealsense2': rs}):
            camera = RealSenseRGBCamera('auto', profile)
            pixels, stamp = camera.read()
            metadata = camera.metadata()
            camera.close(); camera.close()
        rs.config.return_value.enable_device.assert_called_once_with('001234')
        rs.config.return_value.enable_stream.assert_called_once_with('color', 1920, 1080, 'bgr8', 30)
        self.assertEqual(pipeline.wait_for_frames.call_count, 31)
        sensor.set_option.assert_any_call('ae', 0.)
        sensor.set_option.assert_any_call('awb', 0.)
        self.assertEqual(pixels.shape, (1080, 1920, 3))
        self.assertEqual(metadata['serial_number'], '001234')
        self.assertEqual(metadata['factory_intrinsics']['distortion_model'], 'inverse_brown_conrady')
        self.assertFalse(stamp['source_freshness_verified'])
        self.assertEqual(stamp['frame_number'], 31)
        pipeline.stop.assert_called_once()

    def test_ambiguous_device_and_failed_warmup(self):
        profile = load_profile(workflow.ROOT/'config/camera_overhead_d435.json')
        rs, pipeline, _ = self.fake_sdk(('001234', '005678'))
        with patch.dict('sys.modules', {'pyrealsense2': rs}):
            with self.assertRaisesRegex(ValueError, 'serial explicitly'):
                RealSenseRGBCamera('auto', profile)
        rs.pipeline.assert_not_called()
        rs, pipeline, _ = self.fake_sdk()
        pipeline.wait_for_frames.side_effect = RuntimeError('USB timeout')
        with patch.dict('sys.modules', {'pyrealsense2': rs}):
            with self.assertRaisesRegex(RuntimeError, 'USB timeout'):
                RealSenseRGBCamera('001234', profile)
        pipeline.stop.assert_called_once()

    def test_serial_source_preserved_and_wrong_device_reuse_rejected(self):
        args = SimpleNamespace(source_env=None, source='001234', backend='realsense')
        self.assertEqual(resolve_source(args), '001234')
        with self.assertRaisesRegex(ValueError, 'focus is fixed'):
            open_calibration_camera('auto', {}, backend='realsense', focus=0)
        profile = load_profile(workflow.ROOT/'config/camera_overhead_d435.json')
        calibration = dict(scope='physical_intrinsics', device_profile=profile,
                           distortion_model='opencv_brown_conrady_5', distortion_coefficients=[0.]*5,
                           capture_metadata=dict(serial_number='001234', reported_controls={}))
        validate_session_match(calibration, profile, dict(serial_number='001234', reported_controls={}))
        with self.assertRaisesRegex(ValueError, 'serial differs'):
            validate_session_match(calibration, profile, dict(serial_number='005678', reported_controls={}))


if __name__ == '__main__':
    unittest.main()
