"""Supervised finite local XY hover orchestration; injected robot/vision I/O."""
import numpy as np
from .hardware_work import POSE_KEYS,orientation_error_deg,pose_xyz,translated_command
from scripts.overhead_hover_trial import make_plan


def active_limits():
    return dict(controller='overhead_local_XY_hover',minimum_clearance_mm=20,
                maximum_start_clearance_mm=None,z_drift_stop_mm=2,
                settled_xy_error_mm=1,settled_z_error_mm=1,
                level_orientation_error_deg=.5,maximum_local_xy_mm=30,
                maximum_segment_mm=5,speed_mm_s=2,
                orientation_reference='physically level gripper pose from fresh tip teach')


def unchanged(first,second,position_limit=.0003,angle_limit=.2):
    position=float(np.linalg.norm(pose_xyz(first)-pose_xyz(second)))
    angle=orientation_error_deg(first,second)
    if position>position_limit or angle>angle_limit:
        raise ValueError(f'Robot moved outside this plan: {position*1000:.3f} mm / {angle:.3f} degrees '
                         f'(limits {position_limit*1000:.3f} mm / {angle_limit:.3f} degrees); acquire a new preview/start pose')


def run_hover(robot,preview,teach,mount_id,settings,monitor,settle,report,save,
              execute=False,confirm=input):
    """No motion unless all preflights and explicit execution confirmation pass."""
    report.update(status='preflight',motion_command_sent=False,pipette_actuated=False,
                  insertion_commanded=False,steps=[],active_limits=active_limits())
    try:
        measured=settle(monitor)
        commanded,current=robot.read_pair()
        report.update(commanded_start=commanded,measured_start=measured)
        unchanged(measured,current)
        if (np.linalg.norm(pose_xyz(commanded)-pose_xyz(measured))>.002
                or orientation_error_deg(commanded,measured)>.2):
            raise ValueError('Commanded/measured references differ by over 2 mm / 0.2 degrees; no hover sent')
        if orientation_error_deg(measured,teach['taught_tool_pose'])>.5:
            raise ValueError('Current orientation is over 0.5 degrees from fresh tip teach')
        plan=make_plan(preview,teach,measured,mount_id,settings)
        # Never let a hand-edited configuration relax this first-trial envelope.
        if (plan['xy_distance_mm']>30 or len(plan['steps'])>7
                or plan['tip_clearance_above_rim_mm']<20):
            raise ValueError('Plan exceeds local 30 mm XY envelope or is below 20 mm hover clearance')
        targets=[]
        previous=pose_xyz(measured)
        for step in plan['steps']:
            desired=np.asarray(step['tool_xyz_mm'],float)/1000
            if abs(desired[2]-measured['z_m'])>1e-9 or np.linalg.norm(desired-previous)>.005001:
                raise ValueError('Execution supports only <=5 mm XY segments at fixed Z')
            target=translated_command(commanded,measured,desired)
            target.update({key:teach['taught_tool_pose'][key] for key in POSE_KEYS[3:]})
            targets.append(target)
            previous=desired
        monitor()
        report.update(plan=plan,commanded_start=commanded,measured_start=measured,
                      commanded_targets=targets,kinematics=robot.preflight(targets),
                      level_gripper_orientation_reference={key:teach['taught_tool_pose'][key] for key in POSE_KEYS[3:]},
                      gripper_level_at_teach_confirmed=teach.get('gripper_level_at_teach_confirmed',False))
        report['status']='preview_ready'
        save()
        if not execute:
            return report
        if confirm('Confirm the taught gripper orientation is LEVEL to the table and printed tool/cable route is clear. Type HOVER: ').strip()!='HOVER':
            report['status']='cancelled'
            save()
            return report
        report['taught_level_gripper_confirmed_for_trial']=True
        monitor()
        new_commanded,new_measured=robot.read_pair()
        unchanged(commanded,new_commanded)
        unchanged(measured,new_measured)
        expected_command=commanded
        previous_measured=measured
        for step,target in zip(plan['steps'],targets):
            monitor()
            current_command,current=robot.read_pair()
            unchanged(expected_command,current_command,.0005,.3)
            unchanged(previous_measured,current,.001,.3)
            desired=np.asarray(step['tool_xyz_mm'])/1000
            start=pose_xyz(current)
            direction=desired-start
            def guard():
                monitor()
                actual=robot.read_pair()[1]
                z_error_mm=abs(actual['z_m']-measured['z_m'])*1000
                tilt_error=orientation_error_deg(actual,teach['taught_tool_pose'])
                report['latest_guard_measurement']=dict(tool_pose=actual,z_drift_mm=z_error_mm,
                                                        level_reference_error_deg=tilt_error)
                if z_error_mm>2:
                    raise ValueError(f'Z drift {z_error_mm:.3f} mm exceeds 2 mm during XY hover; stopping')
                if tilt_error>.5:
                    raise ValueError(f'Orientation differs {tilt_error:.3f} degrees from taught level-gripper pose (0.5 degree limit); stopping')
                position=pose_xyz(actual)
                denominator=float(np.dot(direction,direction))
                fraction=0 if denominator<1e-12 else np.clip(np.dot(position-start,direction)/denominator,0,1)
                if np.linalg.norm(position-(start+fraction*direction))>.002:
                    raise ValueError('Robot deviated from local segment; stopping')
            record=dict(step=step['step'],desired_measured_xyz_m=desired.tolist())
            report['steps'].append(record)
            if np.linalg.norm(desired-start)>.0005:
                report.update(status='moving',motion_command_sent=True)
                save()
                robot.move(target,guard,speed=.002)
            after=settle(guard)
            error=pose_xyz(after)-desired
            record.update(measured=after,error_mm=(error*1000).tolist())
            if np.linalg.norm(error[:2])>.001 or abs(error[2])>.001:
                raise ValueError('Settled endpoint outside 1 mm XY/Z; no correction or next move sent')
            previous_measured=after
            expected_command=target
            save()
        monitor()
        report.update(status='hover_complete_inspect_tip',measured_end=previous_measured,
                      actual_tip_alignment_validated=False)
        save()
        return report
    except BaseException as exc:
        report.update(status='stopped' if isinstance(exc,(KeyboardInterrupt,EOFError)) else 'failed',reason=str(exc))
        if report['motion_command_sent']:
            try:
                robot.stop()
            except Exception as stop_error:
                report['stop_error']=str(stop_error)
        save()
        raise
