"""Injected robot tests; no Kortex SDK, network or physical movement."""
import copy
from datetime import datetime,timezone,timedelta
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import cv2
import numpy as np
from pipette_sim.overhead_execution import run_hover
from scripts.overhead_hover_trial import pose,make_teach
from scripts.execute_overhead_hover import TargetGuard,validate_inputs
from scripts.overhead_hover_trial import CONFIG,read
from scripts.preview_overhead_hover import hover_preview


class FakeRobot:
    def __init__(self):
        self.measured=pose([150,-100,370,90,0,0])
        self.commanded=dict(self.measured,x_m=self.measured['x_m']+.001)
        self.moves=[]
        self.stops=0
        self.fail=False
    def read_pair(self):return dict(self.commanded),dict(self.measured)
    def preflight(self,targets):return [{'reachable':True} for _ in targets]
    def move(self,target,monitor,speed):
        monitor()
        self.moves.append(dict(target))
        if self.fail:raise RuntimeError('controller abort')
        for key in ('x_m','y_m','z_m'):
            self.measured[key]+=target[key]-self.commanded[key]
        self.commanded=dict(target)
        monitor()
    def stop(self):self.stops+=1


class ExecutionTests(unittest.TestCase):
    def setUp(self):
        self.robot=FakeRobot()
        self.teach=make_teach([.127,-.1016,.20],self.robot.measured,'mounted_01')
        self.preview=dict(scope='overhead_manual_selected_opening_hover_preview',
                          clearance_above_rim_mm=20,estimated_rim_base_mm=[137,-96.6,180])
        self.settings=dict(max_orientation_difference_deg=.5,max_local_xy_mm=30,max_step_mm=5)
        self.report={}
    def run_trial(self,execute=False,answer='HOVER',monitor=lambda:None):
        return run_hover(self.robot,self.preview,self.teach,'mounted_01',self.settings,monitor,
                         lambda guard:(guard(),dict(self.robot.measured))[1],self.report,lambda:None,
                         execute=execute,confirm=lambda _:answer)
    def test_default_preflight_and_cancel_send_no_action(self):
        self.assertEqual(self.run_trial()['status'],'preview_ready')
        self.assertEqual(self.robot.moves,[])
        self.assertEqual(self.run_trial(True,'NO')['status'],'cancelled')
        self.assertEqual(self.robot.moves,[])
    def test_execution_offsets_commanded_reference_without_z_or_rotation_change(self):
        result=self.run_trial(True)
        self.assertEqual(result['status'],'hover_complete_inspect_tip')
        self.assertEqual(len(self.robot.moves),3)
        self.assertAlmostEqual(self.robot.measured['x_m'],.160)
        self.assertAlmostEqual(self.robot.measured['y_m'],-.095)
        for target in self.robot.moves:
            self.assertAlmostEqual(target['z_m'],.370)
            self.assertAlmostEqual(target['theta_x_deg'],90)
        self.assertFalse(result['insertion_commanded'])
    def test_higher_hover_preserves_height_and_locks_taught_flat_angles(self):
        self.robot.measured.update(z_m=.470,theta_x_deg=90.2)
        self.robot.commanded.update(z_m=.470,theta_x_deg=90.2)
        result=self.run_trial(True)
        self.assertAlmostEqual(result['plan']['tip_clearance_above_rim_mm'],120)
        self.assertTrue(result['taught_level_gripper_confirmed_for_trial'])
        for target in self.robot.moves:
            self.assertAlmostEqual(target['z_m'],.470)
            self.assertEqual(target['theta_x_deg'],90)
            self.assertEqual(target['theta_y_deg'],0)
    def test_robot_drift_while_confirming_blocks_first_move(self):
        def confirm(_):
            self.robot.measured['x_m']+=.002
            return 'HOVER'
        with self.assertRaisesRegex(ValueError,'moved outside'):
            run_hover(self.robot,self.preview,self.teach,'mounted_01',self.settings,lambda:None,
                      lambda guard:dict(self.robot.measured),self.report,lambda:None,True,confirm)
        self.assertEqual(self.robot.moves,[])
    def test_abort_stops_and_never_sends_next_segment(self):
        self.robot.fail=True
        with self.assertRaisesRegex(RuntimeError,'controller abort'):
            self.run_trial(True)
        self.assertEqual(len(self.robot.moves),1)
        self.assertEqual(self.robot.stops,1)
        self.assertEqual(self.report['status'],'failed')
    def test_camera_failure_after_action_stops(self):
        def monitor():
            if self.robot.moves:raise ValueError('Camera frames stopped arriving')
        with self.assertRaisesRegex(ValueError,'Camera frames'):
            self.run_trial(True,monitor=monitor)
        self.assertEqual(len(self.robot.moves),1)
        self.assertEqual(self.robot.stops,1)
    def test_native_ik_failure_prevents_execution(self):
        def failed(_):raise ValueError('IK unreachable')
        self.robot.preflight=failed
        with self.assertRaisesRegex(ValueError,'IK unreachable'):
            self.run_trial(True)
        self.assertEqual(self.robot.moves,[])
    def test_commanded_orientation_gap_rejected_before_motion(self):
        self.robot.commanded['theta_x_deg']+=1
        with self.assertRaisesRegex(ValueError,'Commanded/measured'):
            self.run_trial(True)
        self.assertEqual(self.robot.moves,[])
    def test_bad_settled_endpoint_stops_without_correction(self):
        original=self.robot.move
        def inaccurate(target,monitor,speed):
            original(target,monitor,speed)
            self.robot.measured['x_m']+=.0015
        self.robot.move=inaccurate
        with self.assertRaisesRegex(ValueError,'Settled endpoint'):
            self.run_trial(True)
        self.assertEqual(len(self.robot.moves),1)
        self.assertEqual(self.robot.stops,1)
    def test_stable_point_seven_five_mm_z_drop_already_fits_overhead_tolerance(self):
        original=self.robot.move
        def sagged(target,monitor,speed):
            original(target,monitor,speed)
            self.robot.measured['z_m']=.370-.00075
        self.robot.move=sagged
        result=self.run_trial(True)
        self.assertEqual(result['status'],'hover_complete_inspect_tip')
        self.assertEqual(self.robot.stops,0)
        for target in self.robot.moves:self.assertAlmostEqual(target['z_m'],.370)


class VisionGuardTests(unittest.TestCase):
    def test_stable_features_pass_and_shifted_region_rejects(self):
        frame=np.zeros((200,200,3),np.uint8)
        for x in range(45,156,15):
            for y in range(45,156,15):cv2.rectangle(frame,(x,y),(x+5,y+5),(255,255,255),-1)
        guard=TargetGuard(frame,[100,100],False)
        guard.check(frame)
        shifted=cv2.warpAffine(frame,np.float32([[1,0,5],[0,1,0]]),(200,200))
        with self.assertRaises(ValueError):guard.check(shifted)


class PreviewIntegrityTests(unittest.TestCase):
    def test_fresh_live_input_passes_and_stale_offline_or_changed_image_rejects(self):
        from pipette_sim.artifact_paths import ROOT,repo_artifact_path
        settings=read(CONFIG)
        with tempfile.TemporaryDirectory(dir=ROOT/'tmp') as directory:
            folder=Path(directory)
            frame=np.zeros((720,1280,3),np.uint8)
            cv2.imwrite(str(folder/'raw.png'),frame)
            now=datetime.now(timezone.utc)
            original=hover_preview([640,360],read(settings['intrinsics']),read(settings['registration']),181.61,20)
            original.update(source='live_camera',captured_utc=now.isoformat(),
                            image_sha256=hashlib.sha256((folder/'raw.png').read_bytes()).hexdigest())
            for key in ('intrinsics','registration'):
                original[key]=settings[key]
                original[key+'_sha256']=hashlib.sha256(repo_artifact_path(settings[key]).read_bytes()).hexdigest()
            teach=folder/'teach.json'
            teach.write_text('{}')
            preview=folder/'preview.json'
            for changes,passed in [({},True),({'source':'saved_image'},False),
                                   ({'captured_utc':(now-timedelta(minutes=6)).isoformat()},False),
                                   ({'image_sha256':'changed'},False),
                                   ({'estimated_rim_base_mm':[0,0,181.61]},False)]:
                preview.write_text(json.dumps(dict(original,**changes)))
                with self.subTest(changes=changes):
                    if passed:validate_inputs(preview,teach,settings,now=now)
                    else:
                        with self.assertRaises(ValueError):validate_inputs(preview,teach,settings,now=now)


if __name__=='__main__':unittest.main()
