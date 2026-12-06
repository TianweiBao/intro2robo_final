"""Physical HSV workflow with synthetic color images and mocked desktop/camera IO."""
from __future__ import annotations

import copy
from contextlib import ExitStack, redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from pipette_sim.hsv_calibration import (apply_sliders, development_items, fit_hsv, hue_intervals,
                                         slider_values, validate_hsv_profile)
from pipette_sim.hsv_tuning_ui import interactive_adjust
from pipette_sim.physical_camera import load_profile, write_json
from pipette_sim.vision_config import load_vision_config, vision_config_from_dict
from pipette_sim.vision_dataset import evaluate_labeled_image, load_dataset, summarize_labeled


class HSVCalibrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.profile = load_profile('config/camera_side_webcam.json')
        self.profile['image_size_px'] = [260,180]
        self.base = json.loads(Path('config/hsv_baseline.json').read_text())
        self.items = []
        for index,split in enumerate(('development','development','validation','test')):
            self.add_image(split,index)
        self.manifest = self.root/'manifest.json'
        self.save()

    def save(self):
        write_json(self.manifest,dict(schema_version=1,images=self.items))

    def add_image(self, split, index, negative=False):
        hsv = np.zeros((180,260,3),np.uint8)
        hsv[:,:,2] = 180
        hsv[0,0,2] = 100+index  # Distinct pixels in separate sessions/splits.
        targets = []
        if not negative:
            for slot,(color,hue) in enumerate((('red',178 if index%2 else 2),('green',55),('blue',115))):
                x = 12+slot*82
                hsv[40:140,x:x+55] = [hue,75,170]
                mask = np.zeros(hsv.shape[:2],np.uint8)
                mask[40:140,x:x+55] = 255
                path = f'{index}_{color}.png'
                cv2.imwrite(str(self.root/path),mask)
                targets.append(dict(id=f'region_{slot+1}',color=color,visibility='visible',mask=path,opening_center_px=None))
        image = f'image_{index}.png'
        cv2.imwrite(str(self.root/image),cv2.cvtColor(hsv,cv2.COLOR_HSV2BGR))
        item = dict(id=f'frame_{index}',image=image,image_size_px=[260,180],source='physical',camera='side',
            session_id=f'session_{split}',scene_id=f'scene_{split}',pose_id='table',split=split,
            target_type='tube_color_region',annotation_status='reviewed',all_targets_labeled=True,targets=targets,
            metadata=dict(device_profile=copy.deepcopy(self.profile),lighting='test_fixture',
                capture={'reported_controls':dict(focus=-1,autofocus=-1,zoom=100,auto_white_balance=-1)}))
        self.items.append(item)
        return item

    def fitted(self):
        return fit_hsv(self.manifest,'physical','side',self.base)

    def test_fit_red_wraparound_and_capture_provenance(self):
        data = self.fitted()
        config = vision_config_from_dict(data)
        self.assertEqual(config.target_type,'tube_color_region')
        self.assertEqual(len(data['hsv_ranges']['red']),2)
        hues = slider_values(data['hsv_ranges']['red'])
        self.assertGreater(hues[0],hues[1])
        self.assertEqual(data['fit_provenance']['image_ids'],['frame_0','frame_1'])
        self.assertEqual(data['camera_binding']['fixed_controls'],{'zoom':100.})
        for item in self.items[:2]:
            image = cv2.imread(str(self.root/item['image']))
            self.assertEqual({o.color for o in config.observe(image,'side')},{'red','green','blue'})

    def test_heldout_pixels_do_not_change_fitted_ranges(self):
        original = self.fitted()['hsv_ranges']
        image = cv2.imread(str(self.root/self.items[2]['image']))
        image[40:140,12:67] = (0,255,255)
        cv2.imwrite(str(self.root/self.items[2]['image']),image)
        self.assertEqual(self.fitted()['hsv_ranges'],original)

    def test_missing_color_or_all_pending_development_refuses_fit(self):
        for item in self.items[:2]:
            item['targets'] = item['targets'][:2]
        self.save()
        with self.assertRaisesRegex(ValueError,'blue'):
            self.fitted()
        for item in self.items[:2]:
            item['annotation_status'] = 'pending'
        self.save()
        with self.assertRaisesRegex(ValueError,'reviewed development'):
            self.fitted()

    def test_split_session_and_duplicate_pixel_leakage_reject(self):
        self.items[2]['session_id'] = self.items[0]['session_id']
        self.save()
        with self.assertRaisesRegex(ValueError,'Split leakage'):
            load_dataset(self.manifest)
        self.items[2]['session_id'] = 'independent'
        (self.root/self.items[2]['image']).write_bytes((self.root/self.items[0]['image']).read_bytes())
        self.save()
        with self.assertRaisesRegex(ValueError,'identical'):
            load_dataset(self.manifest)

    def test_profile_role_model_resolution_and_settings_guard(self):
        config = vision_config_from_dict(self.fitted())
        self.assertTrue(validate_hsv_profile(config,self.profile,{'reported_controls':{'zoom':100,'focus':-1}}))
        for key,value in [('camera','wrist'),('model','another webcam'),('device_label','replacement'),('image_size_px',[640,480])]:
            profile = {**self.profile,key:value}
            with self.assertRaisesRegex(ValueError,'mismatch'):
                validate_hsv_profile(config,profile)
        with self.assertRaisesRegex(ValueError,'zoom'):
            validate_hsv_profile(config,self.profile,{'reported_controls':{'zoom':150}})
        self.assertFalse(validate_hsv_profile(load_vision_config(),self.profile))

    def test_mixed_devices_and_ring_whole_labels_refuse_fit(self):
        self.items[1]['metadata']['device_profile']['device_label'] = 'other'
        self.save()
        with self.assertRaisesRegex(ValueError,'Mixed camera'):
            self.fitted()
        self.items[1]['metadata']['device_profile'] = copy.deepcopy(self.profile)
        self.items[1]['target_type'] = 'ring'
        self.save()
        with self.assertRaisesRegex(ValueError,'mix ring'):
            self.fitted()

    def test_color_masks_cannot_claim_opening_centers_or_tube_identity(self):
        self.items[0]['targets'][0]['opening_center_px'] = [30,80]
        self.save()
        with self.assertRaisesRegex(ValueError,'opening centers'):
            load_dataset(self.manifest)

    def test_hue_sliders_validation_and_immutable_inputs(self):
        ranges = hue_intervals(172,7,40,255,30,230)
        self.assertEqual(slider_values(ranges),[172,7,40,255,30,230])
        with self.assertRaises(ValueError):
            hue_intervals(180,7,40,255,30,230)
        with self.assertRaises(ValueError):
            hue_intervals(172,7,200,100,30,230)
        data = self.fitted()
        edited = apply_sliders(data,'red',[174,4,45,250,25,250],0,700)
        self.assertEqual(edited['kernel_size'],1)
        self.assertEqual(edited['min_area_px'],700)
        self.assertNotEqual(data['hsv_ranges']['red'],edited['hsv_ranges']['red'])

    def test_negative_frames_and_baseline_candidate_pixel_scores(self):
        candidate = vision_config_from_dict(self.fitted())
        self.add_image('validation',4,negative=True)
        self.save()
        root,_ = load_dataset(self.manifest)
        results = [evaluate_labeled_image(root,item,candidate)[0] for item in self.items if item['split']=='validation']
        summary = summarize_labeled(results)
        self.assertEqual(summary['negative_images'],1)
        self.assertEqual(summary['negatives_with_false_detections'],0)
        self.assertGreater(summary['pixels']['red']['f1'],.95)
        self.assertEqual(summary['pixels']['red']['background_false_positive_rate'],0)
        baseline = evaluate_labeled_image(root,self.items[2],load_vision_config())[0]
        self.assertLess(baseline['matched_rings'],results[0]['matched_regions'])
        negative = self.items[-1]
        image = cv2.imread(str(self.root/negative['image']))
        image[40:100,40:100] = cv2.cvtColor(np.uint8([[[2,75,170]]]),cv2.COLOR_HSV2BGR)[0,0]
        cv2.imwrite(str(self.root/negative['image']),image)
        clutter = summarize_labeled([evaluate_labeled_image(root,negative,candidate)[0]])
        self.assertEqual(clutter['negatives_with_false_detections'],1)
        self.assertGreater(clutter['pixels']['red']['background_false_positive_rate'],0)

    def gui_mock(self):
        stack = ExitStack()
        for name in ('namedWindow','resizeWindow','imshow','destroyAllWindows'):
            stack.enter_context(patch('cv2.'+name))
        stack.enter_context(patch('cv2.getWindowProperty',return_value=1.))
        return stack

    def test_slider_ui_save_cancel_and_preserve_development_only(self):
        data = self.fitted()
        root,items,_ = development_items(self.manifest,'physical','side')
        sliders = {}
        with self.gui_mock(), redirect_stdout(io.StringIO()), \
             patch('cv2.createTrackbar',side_effect=lambda name,window,value,maximum,cb:sliders.update({name:value})), \
             patch('cv2.getTrackbarPos',side_effect=lambda name,window:sliders[name]), \
             patch('cv2.waitKey',return_value=ord('s')):
            saved = interactive_adjust(data,root,items)
        self.assertEqual(saved['manual_adjustment']['image_ids'],['frame_0','frame_1'])
        with self.gui_mock(), redirect_stdout(io.StringIO()), \
             patch('cv2.createTrackbar',side_effect=lambda name,window,value,maximum,cb:sliders.update({name:value})), \
             patch('cv2.getTrackbarPos',side_effect=lambda name,window:sliders[name]), \
             patch('cv2.waitKey',return_value=ord('q')):
            self.assertIsNone(interactive_adjust(data,root,items))

    def test_cli_fit_evaluate_and_compare_on_identical_heldout_images(self):
        from scripts.tune_vision_hsv import main as tune_main
        from scripts.evaluate_vision_dataset import main as evaluate_main
        output = self.root/'hsv_candidate.json'
        with redirect_stdout(io.StringIO()), patch('sys.argv',['tune',str(self.manifest),'--source','physical','--camera','side','--output-config',str(output)]):
            self.assertEqual(tune_main(),0)
        with redirect_stdout(io.StringIO()), patch('sys.argv',['evaluate',str(self.manifest),'--source','physical','--camera','side',
                '--hsv-config',str(output),'--compare-config','config/hsv_baseline.json','--output-dir',str(self.root/'report')]):
            evaluate_main()
        report = json.loads((self.root/'report/summary.json').read_text())
        self.assertEqual(report['target_type'],'tube_color_region')
        self.assertEqual(report['sources']['physical']['images'],1)
        self.assertEqual(report['comparison']['baseline_sources']['physical']['images'],1)
        self.assertGreater(report['sources']['physical']['pixels']['red']['f1'],report['comparison']['baseline_sources']['physical']['pixels']['red']['f1'] or 0)

    def test_color_annotation_negative_has_no_invented_tube_or_opening(self):
        from scripts.annotate_vision_dataset import main
        for item in self.items:
            item.update(annotation_status='pending',targets=[])
        self.save()
        with self.gui_mock(), redirect_stdout(io.StringIO()), patch('cv2.setMouseCallback'), \
                patch('cv2.waitKey',side_effect=[ord('s'),ord('q')]),patch('sys.argv',['annotate',str(self.manifest)]):
            main()
        _,dataset = load_dataset(self.manifest)
        item = dataset['images'][0]
        self.assertTrue(item['all_targets_labeled'])
        self.assertNotIn('truth_tube_colors',item)
        self.assertTrue(all(t.get('tube_name') is None and t['opening_center_px'] is None for t in item['targets']))

    def test_profiled_capture_records_explicit_split_and_raw_pixels(self):
        from scripts.webcam_basin_demo import main
        image = cv2.imread(str(self.root/self.items[0]['image']))
        profile_path = self.root/'profile.json'
        write_json(profile_path,self.profile)
        capture_dir = self.root/'new_capture'
        class FakeCapture:
            def __init__(self): self.released=False
            def isOpened(self): return True
            def set(self,*args): return False
            def read(self): return True,image.copy()
            def get(self,prop): return 100. if prop==cv2.CAP_PROP_ZOOM else -1.
            def getBackendName(self): return 'MOCK'
            def release(self): self.released=True
        device = FakeCapture()
        with self.gui_mock(),redirect_stdout(io.StringIO()),patch('cv2.VideoCapture',return_value=device), \
             patch('cv2.waitKey',side_effect=[ord('s'),ord('q')]),patch('sys.argv',['capture',
                '--profile',str(profile_path),'--target-type','tube_color_region','--split','development',
                '--capture-dir',str(capture_dir),'--session-id','one','--scene-id','scene_one']):
            main()
        _,captured = load_dataset(capture_dir/'manifest.json')
        item = captured['images'][0]
        self.assertEqual(item['split'],'development')
        self.assertEqual(item['metadata']['device_profile']['device_label'],self.profile['device_label'])
        np.testing.assert_array_equal(cv2.imread(str(capture_dir/item['image'])),image)
        self.assertTrue(device.released)

    def test_polygon_annotation_saves_material_mask_without_center(self):
        from scripts.annotate_vision_dataset import main
        for item in self.items:
            item.update(annotation_status='pending',targets=[])
        self.save()
        callbacks = {}
        keys = iter((ord('g'),13,ord('s'),ord('q')))
        def press(_):
            key = next(keys)
            if key == 13:
                for x,y in ((12,40),(66,40),(66,139),(12,139)):
                    callbacks['mouse'](cv2.EVENT_LBUTTONDOWN,x,y,0,None)
            return key
        with self.gui_mock(), redirect_stdout(io.StringIO()), \
             patch('cv2.setMouseCallback',side_effect=lambda window,callback:callbacks.update(mouse=callback)), \
             patch('cv2.waitKey',side_effect=press),patch('sys.argv',['annotate',str(self.manifest)]):
            main()
        root,dataset = load_dataset(self.manifest)
        target = dataset['images'][0]['targets'][0]
        self.assertEqual(target['visibility'],'visible')
        self.assertIsNone(target['opening_center_px'])
        self.assertGreater(np.count_nonzero(cv2.imread(str(root/target['mask']),cv2.IMREAD_GRAYSCALE)),5000)

    def test_physical_preview_honors_saved_minimum_area(self):
        from scripts.preview_physical_vision import main
        data = self.fitted()
        data['min_area_px'] = 7000  # All three 55x100-pixel regions must reject.
        hsv_path,profile_path,cal_path = (self.root/n for n in ('hsv.json','camera_profile.json','intrinsics.json'))
        write_json(hsv_path,data)
        write_json(profile_path,self.profile)
        write_json(cal_path,dict(schema_version=1,scope='physical_intrinsics',camera='side',image_size_px=[260,180],
            camera_matrix=[[200.,0,129.5],[0,200.,89.5],[0,0,1.]],distortion_coefficients=[0.]*5,
            distortion_model='opencv_brown_conrady_5',device_profile=self.profile,T_base_from_camera=None,
            review={'passes_pixel_review':True},board_definition=json.loads(Path('aruco/calibration/board_definition.json').read_text())))
        with redirect_stdout(io.StringIO()),patch('sys.argv',['preview','--calibration',str(cal_path),'--profile',str(profile_path),
                '--image',str(self.root/self.items[0]['image']),'--hsv-config',str(hsv_path),'--output-dir',str(self.root/'preview')]):
            self.assertEqual(main(),0)
        result = json.loads((self.root/'preview/frame_00000.json').read_text())
        self.assertEqual(result['colors'],[])
        self.assertTrue(result['hsv_camera_binding_present'])


if __name__ == '__main__':
    unittest.main()
