"""One bounded, fixed-height Cartesian XY hardware trial; preview by default.

No homing, fault clearing, mode changes, insertion, retries or automatic return.
Operator must review local full-arm clearance and attend the emergency stop.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import getpass
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipette_sim.hardware_work import orientation_error_deg
from scripts.check_finite_z_move import execute_action_once, read_pair
from scripts.kinova_feedback_z import settled_pose


def plan_xy(commanded, measured, axis, distance_mm):
    if axis not in ('x', 'y') or not math.isfinite(distance_mm) or not 0 < abs(distance_mm) <= 10:
        raise ValueError('Require X/Y and nonzero distance at most 10 mm')
    if not all(math.isfinite(v) for p in (commanded, measured) for v in p.values()):
        raise ValueError('Nonfinite pose')
    if measured['z_m'] < .230:
        raise ValueError('This empty-gripper trial requires measured tool Z >= 230 mm')
    gap = math.sqrt(sum((commanded[k+'_m']-measured[k+'_m'])**2 for k in ('x','y','z')))
    if gap > .0015 or orientation_error_deg(commanded, measured) > .5:
        raise ValueError('Starting commanded/measured gap exceeds 1.5 mm / 0.5 degrees')
    target, expected = dict(commanded), dict(measured)
    target[axis+'_m'] += distance_mm/1000
    expected[axis+'_m'] += distance_mm/1000
    return target, expected


def corridor_violation(pose, start, expected):
    for axis in ('x','y','z'):
        low,high = sorted((start[axis+'_m'],expected[axis+'_m']))
        allowance = .00075 if axis == 'z' else .0015
        if not low-allowance <= pose[axis+'_m'] <= high+allowance:
            return dict(axis=axis, measured_m=pose[axis+'_m'],
                        lower_bound_m=low-allowance, upper_bound_m=high+allowance)
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--axis', choices=('x','y'), required=True)
    parser.add_argument('--mm', type=float, required=True)
    parser.add_argument('--ip', default='192.168.1.10')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if not math.isfinite(args.mm) or not 0 < abs(args.mm) <= 10:
        parser.error('Nonzero displacement limited to 10 mm')
    from kortex_api import RouterClient, SessionManager, TCPTransport
    from kortex_api.autogen.client_stubs.BaseClientRpc import BaseClient
    from kortex_api.autogen.client_stubs.BaseCyclicClientRpc import BaseCyclicClient
    from kortex_api.autogen.messages import Base_pb2, Session_pb2
    import numpy as np
    from scripts.check_start_move import Arm, track_route
    from scripts.kinova_pose_bridge import rotation_xyz_extrinsic

    password = os.environ.get('KINOVA_PASSWORD')
    if password is None:
        password = getpass.getpass('Robot password: ')
    output = ROOT/'outputs'/'arm_bringup'/('finite_xy_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')+'.json')
    report = dict(status='opened', motion_command_sent=False, samples=[], axis=args.axis,
                  requested_mm=args.mm, speed_m_s=.002, actual_collision_clearance_validated=False)
    def save():
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    transport = TCPTransport.TCPTransport()
    router = RouterClient.RouterClient(transport, lambda error: print(f'Kortex: {error}', file=sys.stderr))
    sessions = SessionManager.SessionManager(router)
    opened, base = False, None
    try:
        transport.connect(args.ip,10000)
        info = Session_pb2.CreateSessionInfo()
        info.username, info.password = 'admin', password
        info.session_inactivity_timeout, info.connection_inactivity_timeout = 60000,2000
        sessions.CreateSession(info); opened = True
        base, cyclic = BaseClient(router), BaseCyclicClient(router)
        if base.GetProductConfiguration().degree_of_freedom != 6:
            raise ValueError('Expected six-axis robot')
        if base.GetServoingMode().servoing_mode != Base_pb2.SINGLE_LEVEL_SERVOING:
            raise ValueError('Expected existing single-level servoing')
        def feedback():
            fb = cyclic.RefreshFeedback()
            if any(getattr(fb.base,k) for k in ('fault_bank_a','fault_bank_b','warning_bank_a','warning_bank_b')):
                raise ValueError('Base reports a fault or warning')
            if any(j.fault_bank_a or j.fault_bank_b for j in fb.actuators):
                raise ValueError('Joint fault reported')
            return fb
        feedback()
        def stable(phase, guard):
            def read():
                feedback()
                return read_pair(cyclic)[1]
            return settled_pose(read, guard, timeout_s=12,
                on_sample=lambda elapsed,p: report['samples'].append(dict(phase=phase,elapsed_s=elapsed,pose=p)))
        start = stable('before', lambda p: None)
        commanded, current = read_pair(cyclic)
        if math.dist([start[k+'_m'] for k in ('x','y','z')],[current[k+'_m'] for k in ('x','y','z')]) > .0002:
            raise ValueError('Start changed after settling')
        target, expected = plan_xy(commanded,start,args.axis,args.mm)
        fb = feedback()
        arm = Arm()
        joints = [((j.position+180)%360)-180 for j in fb.actuators]
        points = [[p[k+'_m'] for k in ('x','y','z')] for p in (start,expected)]
        angles = [start['theta_'+k+'_deg'] for k in ('x','y','z')]
        _,margin,detail = track_route(arm,joints,points,np.asarray(rotation_xyz_extrinsic(*angles)),step_m=.001)
        if margin < 3:
            raise ValueError('Offline local route IK/joint-margin rejection: '+detail)
        report.update(start=start,commanded_start=commanded,commanded_target=target,
                      expected_endpoint=expected,model_joint_margin_deg=margin)
        def guard(p):
            report['last_guard_pose'] = dict(p)
            if orientation_error_deg(p,start) > 1:
                raise ValueError('Orientation drift exceeded 1 degree')
            violation = corridor_violation(p,start,expected)
            if violation:
                report['corridor_violation'] = violation
                raise ValueError(f'Measured {violation["axis"].upper()}={violation["measured_m"]*1000:.3f} mm '
                                 f'left [{violation["lower_bound_m"]*1000:.3f}, '
                                 f'{violation["upper_bound_m"]*1000:.3f}] mm corridor')
        print('Log:',output,flush=True)
        print(json.dumps({k:report[k] for k in ('start','expected_endpoint','model_joint_margin_deg')},indent=2),flush=True)
        if not args.execute:
            report['status']='preview_only'
            return 0
        cmd,now=read_pair(cyclic)
        if math.dist([now[k+'_m'] for k in ('x','y','z')],points[0])>.0002 or orientation_error_deg(now,start)>.2:
            raise ValueError('Measured start changed during planning')
        if math.dist([cmd[k+'_m'] for k in ('x','y','z')],[commanded[k+'_m'] for k in ('x','y','z')])>.0002 or orientation_error_deg(cmd,commanded)>.2:
            raise ValueError('Commanded pose changed during planning')
        feedback()
        report.update(status='moving',motion_command_sent=True);save()
        print(f'Sending one finite {args.axis.upper()} move of {args.mm:+g} mm '
              f'at 2 mm/s to {args.ip}:10000', flush=True)
        print('Commanded target:', json.dumps(target), flush=True)
        motion_started = time.monotonic()
        def monitor():
            feedback()
            commanded_sample,measured_sample = read_pair(cyclic)
            report['samples'].append(dict(phase='moving',elapsed_s=time.monotonic()-motion_started,
                pose=measured_sample,commanded_pose=commanded_sample))
            guard(measured_sample)
        execute_action_once(base,target,timeout_s=30,monitor=monitor,translation_speed_m_s=.002)
        print('Controller reported ACTION_END; verifying settled measured endpoint...', flush=True)
        after=stable('after',guard)
        errors={k:(after[k+'_m']-expected[k+'_m'])*1000 for k in ('x','y','z')}
        passed=math.hypot(errors['x'],errors['y'])<=1 and abs(errors['z'])<=.75
        report.update(status='passed_single_trial' if passed else 'endpoint_outside_tolerance',
                      after=after,endpoint_error_mm=errors,
                      actual_displacement_mm=(after[args.axis+'_m']-start[args.axis+'_m'])*1000)
        print(json.dumps({k:report[k] for k in ('status','actual_displacement_mm','endpoint_error_mm')},indent=2),flush=True)
        return 0 if passed else 2
    except (Exception,KeyboardInterrupt) as exc:
        report.update(status='stopped',reason=str(exc))
        print('Stopped:',exc,file=sys.stderr,flush=True)
        return 1
    finally:
        if report['motion_command_sent'] and base is not None:
            try: base.Stop()
            except Exception as exc:
                report['stop_error']=str(exc)
                print('Stop RPC failed; use physical emergency stop.',file=sys.stderr,flush=True)
        save()
        if opened:
            try: sessions.CloseSession()
            except Exception: pass
        try: transport.disconnect()
        except Exception: pass


if __name__ == '__main__':
    raise SystemExit(main())
