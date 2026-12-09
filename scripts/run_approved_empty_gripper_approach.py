"""Run only the specifically approved fixed-height empty-gripper approach.

No insertion or tool-tip accuracy claim. Requires an operator at the emergency
stop and explicit review of full-arm clearance. Every small step uses the finite
XY trial's live guards. Stops without retry on any failed check.
"""
from datetime import datetime, timezone
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import cv2
from pipette_sim.hardware_work import orientation_error_deg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute-approved-route', action='store_true', required=True)
    args = parser.parse_args()
    folder = ROOT/'outputs/arm_bringup'
    selection = ROOT/'outputs/overhead_hover_preview_20261209T041251654157Z'
    preview = json.loads((selection/'preview.json').read_text())
    for key in ('intrinsics','registration'):
        if hashlib.sha256(Path(preview[key]).read_bytes()).hexdigest() != preview[key+'_sha256']:
            raise ValueError('Preview calibration changed')
    targetx,targety = [v/1000 for v in preview['estimated_rim_base_mm'][:2]]
    if abs(targetx-.4682725455)>.000001 or abs(targety+.0140950406)>.000001:
        raise ValueError('Target differs from specifically approved route')
    reference = cv2.imread(str(selection/'raw.png'))
    template = cv2.cvtColor(reference,cv2.COLOR_BGR2GRAY)[420:490,430:590]
    output = folder/('automatic_empty_gripper_approach_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')+'.json')
    report = dict(scope='specifically_approved_nominal_empty_gripper_approach',status='opened',
        approval='User explicitly approved waypoints, 2 mm/s, <=10 mm steps, fixed Z/orientation, confirmed full sweep clear and emergency-stop attendance',
        preview=str(selection/'preview.json'),motion_command_sent=False,moves=[],scene_checks=[],
        insertion_commanded=False,tip_alignment_validated=False)
    def save():
        output.write_text(json.dumps(report,indent=2)+'\n')
    def scene_check():
        camera = cv2.VideoCapture(6,cv2.CAP_V4L2)
        try:
            camera.set(cv2.CAP_PROP_FOURCC,cv2.VideoWriter_fourcc(*'MJPG'))
            camera.set(cv2.CAP_PROP_FRAME_WIDTH,1280)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT,720)
            frame = None
            for _ in range(6):
                ok,img = camera.read()
                if ok: frame=img
            if frame is None or frame.shape != reference.shape:
                raise RuntimeError('Camera unavailable or wrong image shape')
            gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
            scores=cv2.matchTemplate(gray[380:530,390:630],template,cv2.TM_CCOEFF_NORMED)
            _,score,_,xy=cv2.minMaxLoc(scores)
            shift=[xy[0]-40,xy[1]-40]
            report['scene_checks'].append(dict(score=score,shift_px=shift))
            if not cv2.imwrite(str(folder/'latest_auto_approach_scene.png'),frame):
                raise RuntimeError('Scene image could not be saved')
            save()
            if score < .95 or max(abs(v) for v in shift)>2:
                raise RuntimeError('Rack appearance/position check failed or became occluded')
        finally:
            camera.release()
    def step(axis,mm,execute):
        before=set(folder.glob('finite_xy_*.json'))
        command=[sys.executable,str(ROOT/'scripts/check_finite_xy_move.py'),'--axis',axis,'--mm',str(mm)]
        if execute: command.append('--execute')
        report['status'] = 'executing_finite_step' if execute else 'checking_start'
        save()
        result=subprocess.run(command,capture_output=True,text=True,timeout=60,cwd=ROOT)
        created=set(folder.glob('finite_xy_*.json'))-before
        if len(created)!=1:
            raise RuntimeError('Expected one step report: '+result.stderr)
        path=created.pop()
        data=json.loads(path.read_text())
        report['moves'].append(dict(file=str(path),execute=execute,status=data['status']))
        report['motion_command_sent'] |= bool(data['motion_command_sent'])
        save()
        if result.returncode != 0:
            raise RuntimeError('Finite step stopped: '+data.get('reason',data['status']))
        return data.get('after',data['start'])
    try:
        print('Approach report:',output,flush=True)
        save();scene_check()
        current=step('x',.1,False)
        anchor=dict(current)
        if math.dist([current[k+'_m'] for k in ('x','y','z')],[.1348,-.0684,.2359])>.003:
            raise RuntimeError('Robot is outside the specifically reviewed start region')
        waypoints=[(.200,current['y_m']),(.200,targety),(.440,targety),(targetx,targety)]
        report.update(start=current,waypoints_xy_m=waypoints,fixed_z_m=anchor['z_m'])
        save()
        count=0
        def global_guard():
            if abs(current['z_m']-anchor['z_m'])>.00075:
                raise RuntimeError('Cumulative height drift exceeded tolerance')
            if orientation_error_deg(current,anchor)>.5:
                raise RuntimeError('Cumulative orientation drift exceeded tolerance')
        for stage,(tx,ty) in enumerate(waypoints,1):
            for axis,target in [('x',tx),('y',ty)]:
                while abs((target-current[axis+'_m'])*1000)>1:
                    if count>=45:
                        raise RuntimeError('Move-count bound reached')
                    global_guard()
                    if count%3==0: scene_check()
                    delta=(target-current[axis+'_m'])*1000
                    mm=math.copysign(min(10,abs(delta)),delta)
                    print(f'Stage {stage}: {axis.upper()} {mm:+.3f} mm at 2 mm/s',flush=True)
                    current=step(axis,mm,True)
                    count+=1
                    report['last_stopped_pose']=current
                    save();global_guard()
                    print('Stopped tool XYZ mm:',[round(current[k+'_m']*1000,3) for k in ('x','y','z')],flush=True)
            print('Completed waypoint',stage,flush=True)
        scene_check()
        report.update(status='reached_estimated_nominal_tool_hover',final_pose=current)
        return 0
    except (Exception,KeyboardInterrupt) as exc:
        report.update(status='stopped',reason=str(exc))
        print('APPROACH STOPPED:',exc,flush=True)
        return 1
    finally:
        save()
        print('Saved',output,flush=True)


if __name__=='__main__':
    raise SystemExit(main())
