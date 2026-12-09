"""One-command continuous waypoint hover trial, preview by default.

Empty stock gripper, fixed nominal tool Z/orientation, no insertion. Uses three
finite Cartesian actions, not repeated millimeter jogs. Requires operator-reviewed
full-arm clearance and emergency-stop attendance. Stops without retries on any
fault, camera, tracking or endpoint failure; this is not collision avoidance.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import getpass
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import cv2
import numpy as np
from pipette_sim.artifact_paths import repo_artifact_path
from pipette_sim.hardware_work import orientation_error_deg
from scripts.check_finite_xy_move import corridor_violation
from scripts.check_finite_z_move import execute_action_once, read_pair
from scripts.check_start_move import Arm, track_route
from scripts.kinova_feedback_z import settled_pose
from scripts.kinova_pose_bridge import rotation_xyz_extrinsic


def route_points(start, rim_mm):
    values=[start[k+'_m'] for k in ('x','y','z')]
    if not np.isfinite(values).all() or not np.isfinite(rim_mm).all():
        raise ValueError('Nonfinite start or target')
    if not .130<=values[0]<=.205 or not -.075<=values[1]<=-.060 or not .230<=values[2]<=.245:
        raise ValueError('Start outside the reviewed approach region; review a new route')
    if np.linalg.norm(np.asarray(rim_mm)-[468.2725455,-14.0950406,180.])>.001:
        raise ValueError('Selection differs from this reviewed overhead target')
    x,y,z=values
    tx,ty=np.asarray(rim_mm)[:2]/1000
    return [[x,y,z],[.200,y,z],[.200,float(ty),z],[float(tx),float(ty),z]]


def route_violation(pose, anchor, previous, expected):
    invalid=[k for k,v in pose.items() if not math.isfinite(v)]
    if invalid:
        return dict(kind='invalid_pose',fields=invalid)
    if abs(pose['z_m']-anchor['z_m'])>.00075:
        return dict(kind='global_height',axis='z',measured_m=pose['z_m'],
                    lower_bound_m=anchor['z_m']-.00075,upper_bound_m=anchor['z_m']+.00075)
    angle=orientation_error_deg(pose,anchor)
    if angle>.5:
        return dict(kind='global_orientation',error_deg=angle,limit_deg=.5)
    violation=corridor_violation(pose,previous,expected)
    return dict(kind='stage_corridor',**violation) if violation else None


def resume_points(start, rim_mm, previous_report):
    if previous_report.get('scope')!='supervised_continuous_empty_gripper_hover_attempt' or previous_report.get('status')!='stopped' or not previous_report.get('motion_command_sent'):
        raise ValueError('Resume requires a stopped hardware report')
    if not any(word in previous_report.get('reason','').lower() for word in ('rack','camera')):
        raise ValueError('Resume is restricted to a camera-guard stop, not a motion/fault stop')
    stages=previous_report.get('stages',[])
    if len(stages)!=3 or any(s.get('status')!='settled' for s in stages[:2]):
        raise ValueError('Resume requires two completed stages and an interrupted final approach')
    old=previous_report['last_guard_pose']
    current=np.array([start[k+'_m'] for k in ('x','y','z')])
    if np.linalg.norm(current-[old[k+'_m'] for k in ('x','y','z')])>.002 or orientation_error_deg(start,old)>.5:
        raise ValueError('Arm changed from stopped pose; review a new route')
    target=np.asarray(rim_mm,float)/1000
    old_target=stages[2]['expected_endpoint']
    if np.linalg.norm(target[:2]-[old_target[k+'_m'] for k in ('x','y')])>.000001:
        raise ValueError('Target changed from stopped route')
    if not .230<=current[2]<=.245 or not .200<=current[0]<target[0] or abs(current[1]-target[1])>.0015:
        raise ValueError('Stopped pose outside final-approach corridor')
    return [current.tolist(),[float(target[0]),float(target[1]),float(current[2])]]


class RackCamera:
    def __init__(self, reference, folder, max_shift_px=2, drift_metric=None):
        if max_shift_px not in (2,3,4) or (max_shift_px>2 and drift_metric is None):
            raise ValueError('Hover camera tolerance limited to 2..4px, with metric drift check for overrides')
        self.max_shift_px=max_shift_px
        self.drift_metric=drift_metric
        name=Path('/sys/class/video4linux/video6/name')
        if not name.exists() or 'C920' not in name.read_text():
            raise ValueError('Source 6 is not the calibrated C920; identify the device')
        self.reference=reference
        self.template=cv2.cvtColor(reference,cv2.COLOR_BGR2GRAY)[420:490,430:590]
        self.folder=folder
        self.latest=None
        self.rejected_snapshot=None
        self.failure=None
        self.done=threading.Event()
        self.capture=cv2.VideoCapture(6,cv2.CAP_V4L2)
        if not self.capture.isOpened():
            self.capture.release()
            raise ValueError('C920 cannot open; close other camera applications')
        try:
            self.capture.set(cv2.CAP_PROP_FOURCC,cv2.VideoWriter_fourcc(*'MJPG'))
            self.capture.set(cv2.CAP_PROP_FRAME_WIDTH,1280)
            self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT,720)
            if self.capture.get(cv2.CAP_PROP_FOCUS)!=0 or self.capture.get(cv2.CAP_PROP_AUTOFOCUS)!=0 or self.capture.get(cv2.CAP_PROP_ZOOM)!=100:
                raise ValueError('C920 focus/autofocus/zoom differ from calibration; restore settings')
        except BaseException:
            self.capture.release()
            raise
        self.thread=threading.Thread(target=self.run,daemon=True)
        self.thread.start()

    def run(self):
        try:
            last_check=0.
            while not self.done.is_set():
                ok,frame=self.capture.read()
                if not ok or frame.shape!=self.reference.shape:
                    raise ValueError('C920 frame missing or resolution changed')
                now=time.monotonic()
                if now-last_check<.2:
                    continue
                last_check=now
                gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
                scores=cv2.matchTemplate(gray[380:530,390:630],self.template,cv2.TM_CCOEFF_NORMED)
                _,score,_,xy=cv2.minMaxLoc(scores)
                shift=[xy[0]-40,xy[1]-40]
                latest=dict(time=now,score=float(score),shift_px=shift)
                if self.drift_metric is not None:
                    latest['equivalent_target_drift_mm']=self.drift_metric(shift)
                self.latest=latest
                if not cv2.imwrite(str(self.folder/'latest_scene.png'),frame):
                    raise ValueError('Could not save scene image')
        except Exception as exc:
            self.failure=str(exc)

    def check(self):
        if self.failure:
            raise ValueError('Camera failed: '+self.failure)
        latest=self.latest
        if latest is None or time.monotonic()-latest['time']>1:
            raise ValueError('No fresh rack image within one second')
        limit=getattr(self,'max_shift_px',2)
        if latest['score']<.95 or max(abs(v) for v in latest['shift_px'])>limit or latest.get('equivalent_target_drift_mm',0)>2.5:
            self.rejected_snapshot=dict(latest)
            raise ValueError(f'Rack image guard: match={latest["score"]:.4f}, '
                             f'shift_px={latest["shift_px"]}; require match>=0.95, '
                             f'shift <={limit} px per axis and equivalent target drift <=2.5mm. '
                             'Check camera/rack stability or occlusion.')
        return dict(latest)

    def close(self):
        self.done.set()
        self.thread.join(timeout=1)
        if not self.thread.is_alive():
            self.capture.release()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true',help='execute complete reviewed fixed-height route')
    parser.add_argument('--ip',default='192.168.1.10')
    parser.add_argument('--max-rack-shift-px',type=int,choices=(2,3,4),default=2,
                        help='hover-only image tolerance; metric drift is also capped at 2.5mm')
    parser.add_argument('--resume-report',type=Path,help='reviewed prior camera-stop report; hold current Z and finish final approach only')
    args=parser.parse_args()
    from kortex_api import RouterClient,SessionManager,TCPTransport
    from kortex_api.autogen.client_stubs.BaseClientRpc import BaseClient
    from kortex_api.autogen.client_stubs.BaseCyclicClientRpc import BaseCyclicClient
    from kortex_api.autogen.client_stubs.ControlConfigClientRpc import ControlConfigClient
    from kortex_api.autogen.messages import Base_pb2,Session_pb2
    from google.protobuf.json_format import MessageToDict

    selection=ROOT/'outputs/overhead_hover_preview_20261209T041251654157Z'
    preview=json.loads((selection/'preview.json').read_text())
    bundle=ROOT/'outputs/overhead_c920_hover_trial_2026-12-08'
    manifest=json.loads((bundle/'manifest.json').read_text())
    for name,digest in manifest['files'].items():
        if hashlib.sha256((bundle/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('Calibration bundle changed: '+name)
    for key in ('intrinsics','registration'):
        if hashlib.sha256(repo_artifact_path(preview[key]).read_bytes()).hexdigest()!=preview[key+'_sha256']:
            raise ValueError('Selected-opening calibration changed')
    from pipette_sim.stationary_targeting import pixel_to_base_plane
    intrinsic=json.loads(repo_artifact_path(preview['intrinsics']).read_text())
    registration=json.loads(repo_artifact_path(preview['registration']).read_text())
    pixel=np.asarray(preview['selected_pixel_xy'],float)
    plane=preview['rim_height_above_plate_mm']/1000
    transform=registration['T_base_from_overhead_camera']
    origin=pixel_to_base_plane(pixel,intrinsic,transform,plane)
    def drift_metric(shift):
        point=pixel_to_base_plane(pixel+np.asarray(shift),intrinsic,transform,plane)
        return float(np.linalg.norm(point-origin)*1000)
    resume=json.loads(args.resume_report.read_text()) if args.resume_report else None
    if resume is not None:
        for key in ('intrinsics','registration'):
            old_preview=json.loads(Path(resume.get('preview',selection/'preview.json')).read_text())
            if old_preview[key+'_sha256']!=preview[key+'_sha256']:
                raise ValueError('Resume calibration differs from stopped trial')
    password=os.environ.get('KINOVA_PASSWORD')
    if password is None:
        password=getpass.getpass('Robot password: ')
    folder=ROOT/'outputs'/('overhead_continuous_hover_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    folder.mkdir()
    report=dict(scope='supervised_continuous_empty_gripper_hover_attempt',status='opened',
        reference='nominal configured stock-gripper tool origin; not a physically taught pipette tip',
        motion_command_sent=False,automatic_execution_ready=False,insertion_commanded=False,
        speed_m_s=.002,stages=[],samples=[],
        max_rack_shift_px=args.max_rack_shift_px,max_equivalent_target_drift_mm=2.5,
        preview=str(selection/'preview.json'),resume_report=str(args.resume_report) if args.resume_report else None,
        limitation='Prior corridor-stop cause remains unknown. Live guards retained; no retries. Not insertion-qualified or collision avoidance.')
    def save():
        def safe(value):
            if isinstance(value,float) and not math.isfinite(value):return None
            if isinstance(value,dict):return {k:safe(v) for k,v in value.items()}
            if isinstance(value,(list,tuple)):return [safe(v) for v in value]
            return value
        (folder/'report.json').write_text(json.dumps(safe(report),indent=2,allow_nan=False)+'\n')
    transport=TCPTransport.TCPTransport()
    router=RouterClient.RouterClient(transport,lambda error:print('Kortex:',error,file=sys.stderr,flush=True))
    sessions=SessionManager.SessionManager(router)
    opened=False
    base=None
    camera=None
    try:
        print('Log:',folder/'report.json',flush=True)
        camera=RackCamera(cv2.imread(str(selection/'raw.png')),folder,args.max_rack_shift_px,drift_metric)
        deadline=time.monotonic()+5
        while camera.latest is None and not camera.failure and time.monotonic()<deadline:
            time.sleep(.05)
        report['initial_scene']=camera.check()
        transport.connect(args.ip,10000)
        info=Session_pb2.CreateSessionInfo()
        info.username,info.password='admin',password
        info.session_inactivity_timeout,info.connection_inactivity_timeout=600000,2000
        sessions.CreateSession(info)
        opened=True
        base,cyclic=BaseClient(router),BaseCyclicClient(router)
        if base.GetProductConfiguration().degree_of_freedom!=6 or base.GetServoingMode().servoing_mode!=Base_pb2.SINGLE_LEVEL_SERVOING:
            raise ValueError('Expected six-axis single-level servoing; no mode change made')
        config=ControlConfigClient(router)
        tool=config.GetToolConfiguration()
        t=tool.tool_transform
        if abs(t.x)>.00001 or abs(t.y)>.00001 or abs(t.z-.130)>.00001 or abs(t.theta_x)>.01 or abs(t.theta_y)>.01 or abs(t.theta_z-90)>.01 or tool.tool_mass!=0 or config.GetPayloadInformation().payload_mass!=0:
            raise ValueError('Tool/payload configuration differs from reviewed empty gripper')
        report['active_tool']=MessageToDict(tool,preserving_proto_field_name=True)
        def feedback():
            camera.check()
            fb=cyclic.RefreshFeedback()
            if any(getattr(fb.base,k) for k in ('fault_bank_a','fault_bank_b','warning_bank_a','warning_bank_b')) or any(j.fault_bank_a or j.fault_bank_b for j in fb.actuators):
                raise ValueError('Robot fault/warning; no clearing attempted')
            return fb
        def stable(phase,guard):
            def read():
                feedback()
                return read_pair(cyclic)[1]
            return settled_pose(read,guard,timeout_s=15,on_sample=lambda elapsed,p:report['samples'].append(dict(phase=phase,elapsed_s=elapsed,pose=p)))
        start=stable('before',lambda p:None)
        commanded,current=read_pair(cyclic)
        if math.dist([start[k+'_m'] for k in ('x','y','z')],[current[k+'_m'] for k in ('x','y','z')])>.0002:
            raise ValueError('Starting pose changed after settling')
        if math.dist([start[k+'_m'] for k in ('x','y','z')],[commanded[k+'_m'] for k in ('x','y','z')])>.0015 or orientation_error_deg(start,commanded)>.5:
            raise ValueError('Commanded/measured references differ by >1.5 mm or >0.5 degrees')
        if resume is None:
            qualification=json.loads((ROOT/'outputs/arm_bringup/finite_xy_20261209T044953889978Z.json').read_text())
            if qualification.get('status')!='passed_single_trial' or not any(s['phase']=='moving' for s in qualification.get('samples',[])):
                raise ValueError('Instrumented local qualification missing')
            if math.dist([start[k+'_m'] for k in ('x','y','z')],[qualification['after'][k+'_m'] for k in ('x','y','z')])>.001 or orientation_error_deg(start,qualification['after'])>.5:
                raise ValueError('Robot moved outside reviewed qualification endpoint; replan instead of replay')
            points=route_points(start,preview['estimated_rim_base_mm'])
        else:
            points=resume_points(start,preview['estimated_rim_base_mm'],resume)
        angles=[start['theta_'+k+'_deg'] for k in ('x','y','z')]
        fb=feedback()
        joints=[((j.position+180)%360)-180 for j in fb.actuators]
        _,margin,detail=track_route(Arm(),joints,points,np.asarray(rotation_xyz_extrinsic(*angles)),step_m=.001)
        if margin<3:
            raise ValueError('Full-route IK/joint-margin rejection: '+detail)
        report.update(start=start,commanded_anchor=commanded,waypoints_tool_base_m=points,
            fixed_orientation_deg=angles,minimum_model_joint_margin_deg=margin,
            automatic_execution_ready=True,readiness_scope='supervised guarded attempt only; no accuracy/collision certification')
        save()
        print(json.dumps({k:report[k] for k in ('start','waypoints_tool_base_m','minimum_model_joint_margin_deg')},indent=2),flush=True)
        print(f'{len(points)-1} continuous finite Cartesian stage(s) at 2 mm/s; fixed Z/orientation. No descent.',flush=True)
        if not args.execute:
            report['status']='preflight_passed_no_motion'
            print('PREFLIGHT PASSED. No motion sent. Add --execute to attempt this route.',flush=True)
            return 0
        expected_command=dict(commanded)
        previous=dict(start)
        for index,point in enumerate(points[1:],1):
            feedback()
            cmd,measured=read_pair(cyclic)
            if math.dist([cmd[k+'_m'] for k in ('x','y','z')],[expected_command[k+'_m'] for k in ('x','y','z')])>.0005 or orientation_error_deg(cmd,expected_command)>.3:
                raise ValueError('Commanded pose changed outside this trial')
            expected=dict(start,**dict(zip(('x_m','y_m','z_m'),point)))
            target=dict(commanded)
            for key in ('x_m','y_m','z_m'):
                target[key]+=expected[key]-start[key]
            stage=dict(index=index,start=measured,expected_endpoint=expected,commanded_target=target,status='moving')
            report['stages'].append(stage)
            def guard(p):
                report['last_guard_pose']=dict(p)
                violation=route_violation(p,start,previous,expected)
                if violation:
                    report['corridor_violation']=violation
                    raise ValueError('Motion corridor violation: '+json.dumps(violation))
            guard(measured)
            distance=math.dist([measured[k+'_m'] for k in ('x','y','z')],point)
            if distance<=.00075:
                stage['status']='already_within_tolerance'
                previous=measured
                continue
            report.update(status='moving',motion_command_sent=True)
            save()
            print(f'STAGE {index}/{len(points)-1}: continuous move to XYZ mm {[round(v*1000,3) for v in point]}',flush=True)
            began=time.monotonic()
            last_save=[began]
            def monitor():
                feedback()
                cmd_sample,p=read_pair(cyclic)
                report['samples'].append(dict(phase=f'stage_{index}_moving',elapsed_s=time.monotonic()-began,pose=p,commanded_pose=cmd_sample,scene=camera.check()))
                guard(p)
                if time.monotonic()-last_save[0]>=1:
                    save();last_save[0]=time.monotonic()
            execute_action_once(base,target,timeout_s=distance/.002+20,monitor=monitor,translation_speed_m_s=.002)
            after=stable(f'stage_{index}_after',guard)
            errors={k:(after[k+'_m']-expected[k+'_m'])*1000 for k in ('x','y','z')}
            stage.update(after=after,endpoint_error_mm=errors,status='settled')
            if math.hypot(errors['x'],errors['y'])>1 or abs(errors['z'])>.75:
                raise ValueError('Endpoint outside 1 mm XY / 0.75 mm Z; no correction sent')
            previous,expected_command=after,target
            print('STAGE PASSED, error mm:',errors,flush=True)
            save()
        report.update(status='reached_estimated_nominal_tool_hover',final_pose=previous)
        print('HOVER REACHED by robot telemetry. Independently inspect actual alignment. No descent/insertion.',flush=True)
        return 0
    except (Exception,KeyboardInterrupt) as exc:
        report.update(status='stopped',automatic_execution_ready=False,reason=str(exc))
        if camera is not None:
            report['last_camera_sample']=camera.latest
            report['camera_guard_failure']=camera.rejected_snapshot
        print('STOPPED:',exc,file=sys.stderr,flush=True)
        return 1
    finally:
        if report['motion_command_sent'] and report['status']!='reached_estimated_nominal_tool_hover' and base is not None:
            try:base.Stop()
            except Exception as exc:
                report['stop_error']=str(exc)
                print('STOP RPC FAILED: use physical emergency stop.',file=sys.stderr,flush=True)
        save()
        if camera is not None:camera.close()
        if opened:
            try:sessions.CloseSession()
            except Exception:pass
        try:transport.disconnect()
        except Exception:pass


if __name__=='__main__':
    raise SystemExit(main())
