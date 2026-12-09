"""Supervised Kortex local XY hover using calibrated overhead target + NEW tip teach.

Default: live telemetry/vision/IK preflight, no movement. --execute plus typed
HOVER sends finite Cartesian actions <=5 mm at 2 mm/s, holding current Z and
orientation taught with gripper level. Start within 30 mm XY and at least 20 mm above the rim. No
homing, mode changes, fault clearing, descent, insertion, motor or gripper calls.
"""
import argparse
from datetime import datetime,timezone
import getpass
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
import cv2
import numpy as np
from pipette_sim.artifact_paths import repo_artifact_path
from pipette_sim.hardware_work import POSE_KEYS
from pipette_sim.overhead_execution import run_hover,active_limits
from pipette_sim.physical_camera import validate_session_match,write_json
from pipette_sim.realsense_camera import open_calibration_camera
from scripts.check_finite_z_move import read_pair,execute_action_once
from scripts.center_wrist_target import CameraFeed
from scripts.kinova_feedback_z import settled_pose
from scripts.overhead_hover_trial import CONFIG,read
from scripts.preview_overhead_hover import hover_preview


def validate_inputs(preview_path,teach_path,settings,now=None):
    preview,teach=read(preview_path),read(teach_path)
    bundle=repo_artifact_path(settings['bundle'])
    for filename,expected in read(bundle/'manifest.json')['files'].items():
        if hashlib.sha256((bundle/filename).read_bytes()).hexdigest()!=expected:
            raise ValueError('Bundle changed: '+filename)
    for name in ('intrinsics','registration'):
        actual=repo_artifact_path(preview.get(name,''))
        if actual.resolve()!=repo_artifact_path(settings[name]).resolve():
            raise ValueError('Preview uses a different trial bundle; capture a new preview')
        if hashlib.sha256(actual.read_bytes()).hexdigest()!=preview.get(name+'_sha256'):
            raise ValueError('Preview calibration hash differs')
    if preview.get('source')!='live_camera' or not preview.get('captured_utc'):
        raise ValueError('Capture a NEW live preview with updated preview_overhead_hover.py')
    captured=datetime.fromisoformat(preview['captured_utc'])
    age=((now or datetime.now(timezone.utc))-captured).total_seconds()
    if not 0<=age<=300:
        raise ValueError('Opening preview must be captured within the last five minutes')
    image_path=repo_artifact_path(preview_path).parent/'raw.png'
    if hashlib.sha256(image_path.read_bytes()).hexdigest()!=preview.get('image_sha256'):
        raise ValueError('Preview raw image changed')
    calibration=read(settings['intrinsics'])
    frame=cv2.imread(str(image_path))
    if frame is None or list(frame.shape[1::-1])!=calibration['image_size_px']:
        raise ValueError('Preview frame mode differs from calibration')
    registration=read(settings['registration'])
    if abs(preview.get('rim_height_above_plate_mm',float('inf'))-
           registration.get('measurement_review',{}).get('height_above_plate_mm',float('-inf')))>5:
        raise ValueError('First hover trial requires rim within 5 mm of the measured fixture plane')
    pixel=preview['selected_pixel_xy']
    if len(pixel)!=2 or not (0<=pixel[0]<frame.shape[1] and 0<=pixel[1]<frame.shape[0]):
        raise ValueError('Opening pixel is outside image')
    recomputed=hover_preview(pixel,calibration,registration,preview['rim_height_above_plate_mm'],preview['clearance_above_rim_mm'])
    if not np.allclose(recomputed['estimated_rim_base_mm'],preview['estimated_rim_base_mm'],rtol=0,atol=.01):
        raise ValueError('Preview target does not match calibrated selected pixel; recapture preview')
    return preview,teach,calibration,frame


class TargetGuard:
    """Conservative local feature motion check, NOT obstacle detection."""
    def __init__(self,reference,pixel,show=True):
        self.reference=cv2.cvtColor(reference,cv2.COLOR_BGR2GRAY)
        self.show=show
        self.window='Overhead hover | Q stops | target region must remain fixed'
        mask=np.zeros_like(self.reference)
        center=tuple(np.round(pixel).astype(int))
        cv2.circle(mask,center,65,255,-1)
        cv2.circle(mask,center,12,0,-1)
        self.points=cv2.goodFeaturesToTrack(self.reference,40,.02,5,mask=mask)
        if self.points is None or len(self.points)<8:
            raise ValueError('Not enough local rack/tube features for motion monitoring; use a clearer preview')
        if show:
            cv2.namedWindow(self.window,cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.window,960,540)

    def check(self,frame):
        gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        if gray.shape!=self.reference.shape:
            raise ValueError('Live camera resolution changed')
        following,status,_=cv2.calcOpticalFlowPyrLK(self.reference,gray,self.points,None)
        if following is None:
            raise ValueError('Target-region tracking lost')
        backward,back_status,_=cv2.calcOpticalFlowPyrLK(gray,self.reference,following,None)
        if backward is None:
            raise ValueError('Target-region reverse tracking lost')
        valid=(status.ravel()!=0)&(back_status.ravel()!=0)&(np.linalg.norm(backward-self.points,axis=2).ravel()<.75)
        if np.sum(valid)<8:
            raise ValueError('Target region obscured or tracking lost; stopping')
        shifts=np.linalg.norm(following-self.points,axis=2).ravel()[valid]
        if np.max(shifts)>2.5:
            raise ValueError('Rack/tube or camera image shifted >2.5 pixels; capture a new preview')
        if self.show:
            view=frame.copy()
            for point in following.reshape(-1,2)[valid]:
                cv2.circle(view,tuple(np.round(point).astype(int)),2,(0,255,0),-1)
            cv2.imshow(self.window,view)
            if cv2.waitKey(1)&255 in (27,ord('q'),ord('Q')) or cv2.getWindowProperty(self.window,cv2.WND_PROP_VISIBLE)<1:
                raise KeyboardInterrupt('Operator stopped in camera window')


class KortexRobot:
    def __init__(self,ip,username):
        try:
            from kortex_api import RouterClient,SessionManager,TCPTransport
            from kortex_api.autogen.client_stubs.BaseClientRpc import BaseClient
            from kortex_api.autogen.client_stubs.BaseCyclicClientRpc import BaseCyclicClient
            from kortex_api.autogen.messages import Session_pb2,Base_pb2
        except ImportError as exc:
            raise ValueError('Kortex SDK missing: run in your robot-control environment with the matching official kortex_api installed') from exc
        self.pb=Base_pb2
        self.transport=TCPTransport.TCPTransport()
        router=RouterClient.RouterClient(self.transport,lambda error: print('Kortex:',error,file=sys.stderr))
        self.sessions=SessionManager.SessionManager(router)
        self.session_open=False
        try:
            password=os.environ.get('KINOVA_PASSWORD')
            if password is None:
                password=getpass.getpass(f'Password for {username}@{ip}: ')
            self.transport.connect(ip,10000)
            info=Session_pb2.CreateSessionInfo()
            info.username,info.password=username,password
            info.session_inactivity_timeout,info.connection_inactivity_timeout=600_000,2_000
            self.sessions.CreateSession(info)
            self.session_open=True
            self.base,self.cyclic=BaseClient(router),BaseCyclicClient(router)
            if self.base.GetProductConfiguration().degree_of_freedom!=6:
                raise ValueError('Expected six-axis Gen3 lite')
            if self.base.GetServoingMode().servoing_mode!=Base_pb2.SINGLE_LEVEL_SERVOING:
                raise ValueError('Expected existing SINGLE_LEVEL_SERVOING; no mode change is made')
        except BaseException:
            self.close()
            raise

    def read_pair(self):
        return read_pair(self.cyclic)

    def preflight(self,targets):
        guess=self.base.GetMeasuredJointAngles()
        rows=[]
        for target in targets:
            old={a.joint_identifier:a.value for a in guess.joint_angles}
            if sorted(old)!=list(range(6)) or not np.isfinite(list(old.values())).all():
                raise ValueError('Expected six finite native joint readings')
            request=self.pb.IKData()
            for name,key in zip(('x','y','z','theta_x','theta_y','theta_z'),POSE_KEYS):
                setattr(request.cartesian_pose,name,target[key])
            request.guess.CopyFrom(guess)
            solution=self.base.ComputeInverseKinematics(request)
            new={a.joint_identifier:a.value for a in solution.joint_angles}
            if sorted(old)!=list(range(6)) or sorted(new)!=list(range(6)):
                raise ValueError('Unexpected native joint identifiers')
            delta=max(abs((new[k]-old[k]+180)%360-180) for k in old)
            if not np.isfinite(list(new.values())).all() or delta>5:
                raise ValueError('IK requires >5 degree joint change for a local segment; reposition manually')
            rows.append(dict(max_joint_change_deg=delta,joints_deg=[new[k] for k in range(6)]))
            guess=solution
        return rows

    def move(self,target,monitor,speed):
        execute_action_once(self.base,target,timeout_s=20,monitor=monitor,translation_speed_m_s=speed)

    def stop(self):
        self.base.Stop()

    def close(self):
        if self.session_open:
            try:self.sessions.CloseSession()
            except Exception:pass
        try:self.transport.disconnect()
        except Exception:pass


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preview',type=Path,required=True)
    parser.add_argument('--teach',type=Path,required=True)
    parser.add_argument('--mount-id',required=True)
    parser.add_argument('--config',type=Path,default=CONFIG)
    parser.add_argument('--source',type=int,default=0)
    parser.add_argument('--camera-backend',choices=['dshow','msmf','auto'],default='dshow')
    parser.add_argument('--ip',default='192.168.1.10')
    parser.add_argument('--username',default='admin')
    parser.add_argument('--no-view',action='store_true')
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--confirm-route-clear',action='store_true')
    parser.add_argument('--output-dir',type=Path)
    args=parser.parse_args()
    if args.execute and not args.confirm_route_clear:
        parser.error('--execute requires --confirm-route-clear for the complete tool/cable sweep')
    settings=read(args.config)
    print('Controller:',Path(__file__).name,flush=True)
    print('Active limits:',json.dumps(active_limits()),flush=True)
    if (settings['max_local_xy_mm']>30 or settings['max_step_mm']>5
            or settings['max_orientation_difference_deg']>.5):
        parser.error('Trial config exceeds fixed execution limits')
    preview,teach,calibration,reference=validate_inputs(args.preview,args.teach,settings)
    output=(args.output_dir or ROOT/'outputs'/('overhead_hover_execution_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))).resolve()
    if ROOT not in output.parents or output.exists():
        parser.error('Choose a new report directory inside this repository')
    output.mkdir(parents=True)
    report=dict(status='opening',motion_command_sent=False,preview=str(args.preview),teach=str(args.teach),
                mount_id=args.mount_id,registration_accepted=False,insertion_commanded=False)
    printed=False
    def save():
        nonlocal printed
        write_json(output/'report.json',report)
        if report['status']=='preview_ready' and not printed:
            print(json.dumps(dict(plan=report['plan'],commanded_targets=report['commanded_targets'],
                                  kinematics=report['kinematics']),indent=2),flush=True)
            printed=True
    camera=feed=robot=None
    try:
        camera=open_calibration_camera(args.source,calibration['device_profile'],backend=args.camera_backend)
        frame,_=camera.read()
        validate_session_match(calibration,calibration['device_profile'],camera.metadata())
        guard=TargetGuard(reference,preview['selected_pixel_xy'],not args.no_view)
        guard.check(frame)
        feed=CameraFeed(camera)
        def monitor():
            sample=feed.read()
            if sample is None:
                raise ValueError('No live camera frame available')
            guard.check(sample[0])
        deadline=time.monotonic()+3
        while feed.read() is None and time.monotonic()<deadline:
            time.sleep(.05)
        monitor()
        robot=KortexRobot(args.ip,args.username)
        def settle(check):
            return settled_pose(lambda:robot.read_pair()[1],lambda _:check(),timeout_s=12)
        run_hover(robot,preview,teach,args.mount_id,settings,monitor,settle,report,save,execute=args.execute)
        print('Result:',report['status'],'| Report:',output/'report.json')
        return 0
    except (KeyboardInterrupt,EOFError):
        report['status']='operator_stopped'
        return 1
    except Exception as exc:
        report.update(status='failed',reason=str(exc))
        print('Hover stopped:',exc,file=sys.stderr)
        return 1
    finally:
        save()
        if robot is not None:robot.close()
        if feed is not None:feed.close()
        elif camera is not None:camera.close()
        cv2.destroyAllWindows()


if __name__=='__main__':
    raise SystemExit(main())
