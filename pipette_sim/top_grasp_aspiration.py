"""Approval-gated hover -> insert -> full-stroke aspirate -> original hover.

Robot, motor factory, settling, confirmation and route checking are injected.
No hardware imports or connections occur when this module is imported/planned.
No recovery motion, retries, dispense or reset on a failure.
"""
from __future__ import annotations

import math
import time
import json
import hashlib
from pathlib import Path
import numpy as np

from .top_grasp import (POSE_KEYS, ArmModel, check_cartesian_move, check_tip_calibration,
                        pose_rotation, pose_xyz, tilt_from_vertical_deg, tip_position)
from .top_grasp_execution import check_tool_configuration, max_joint_difference, orientation_error_deg


def validate_options(options):
    if options.get('scope')!='permission_based_top_grasp_aspiration' or options.get('schema_version')!=1:
        raise ValueError('Wrong aspiration candidate configuration')
    if options.get('motor_firmware') not in ('legacy','poc'):
        raise ValueError('Choose the actual legacy or poc actuator firmware')
    if options.get('alignment_verification','calibrated') not in ('calibrated','operator_at_hover'):
        raise ValueError('Unknown alignment verification mode')
    # Ceilings relaxed 2026-12-09 (operator request) for the vibrating 0.4 kg end effector:
    # still well inside the ~7 mm radial clearance of a 17 mm bore around a ~3 mm tip.
    bounds={'insert_speed_m_s':.003,'withdraw_speed_m_s':.003,'max_tip_xy_error_mm':1.,
            'max_tip_lateral_drift_mm':2.,'max_tilt_deg':1.,'max_orientation_drift_deg':1.,
            'max_depth_overshoot_mm':1.,'endpoint_xy_tolerance_mm':2.,'endpoint_z_tolerance_mm':1.5,
            'max_start_change_mm':1.,'max_start_angle_change_deg':.5,
            'max_commanded_measured_gap_mm':1.5,'max_tip_calibration_rms_mm':.5,
            'max_tip_calibration_error_mm':1.,'max_tip_calibration_z_error_mm':1.,
            'settle_position_range_mm':1.,'settle_angle_range_deg':.3}
    for key,ceiling in bounds.items():
        value=options.get(key)
        if not isinstance(value,(int,float)) or not math.isfinite(value) or not 0<value<=ceiling:
            raise ValueError(f'{key} must be positive and <= {ceiling}')
    for key,low,high in [('aspiration_dwell_s',0.,30.),('minimum_hover_clearance_mm',5.,50.),
                         ('maximum_hover_clearance_mm',5.,50.),
                         ('insertion_depth_below_rim_mm',.1,20.),('maximum_insertion_depth_mm',.1,20.)]:
        value=options.get(key)
        if not isinstance(value,(int,float)) or not math.isfinite(value) or not low<=value<=high:
            raise ValueError(f'{key} must lie in [{low}, {high}]')


def operator_path(options):
    """Use explicit physical confirmations only for the same approved tip model."""
    if options.get('alignment_verification')!='operator_at_hover':return None
    path=options.get('operator_verified_path')
    if not path:return None
    if not path.get('tip_calibration_sha256') or path['tip_calibration_sha256']!=options.get('_tip_calibration_sha256'):
        raise ValueError('Operator path confirmation belongs to a different tip calibration; re-confirm after changing/regripping the tip')
    for key in ('safe_depth_below_rim_mm','hover_clearance_mm'):
        value=path.get(key)
        if not isinstance(value,(int,float)) or not math.isfinite(value) or value<=0:
            raise ValueError('Operator path lacks finite positive '+key)
    if path['safe_depth_below_rim_mm']<options['insertion_depth_below_rim_mm']:
        raise ValueError('Requested depth exceeds operator-confirmed clear path')
    if path.get('tip_fit_at_depth_confirmed') is not True or path.get('bottom_clearance_at_depth_confirmed') is not True or not isinstance(path.get('evidence'),str) or not path['evidence'].strip():
        raise ValueError('Explicit tip-fit and bottom-clearance confirmations required')
    return path


def qualification_blockers(calibration, options):
    """Do not promote an existing hover-only calibration/config to insertion."""
    validate_options(options)
    blockers=[]
    try:
        check_tip_calibration(calibration, require_accepted=True)
    except ValueError as exc:
        blockers.append(str(exc))
    manual=options.get('alignment_verification')=='operator_at_hover'
    path=operator_path(options)
    if not manual and (calibration.get('grade')!='standard' or calibration.get('insertion_qualified') is not True):
        blockers.append('Fresh standard-grade insertion-qualified tip calibration required; hover_only/hover_test is refused')
    for field,limit in [('residual_rms_mm','max_tip_calibration_rms_mm'),
                        ('residual_max_mm','max_tip_calibration_error_mm'),
                        ('residual_max_z_mm','max_tip_calibration_z_error_mm')]:
        if manual and field in ('residual_rms_mm','residual_max_mm'):
            continue
        if path and field=='residual_max_z_mm':
            continue  # Depth uses measured tool displacement from confirmed hover clearance.
        value=calibration.get(field)
        if not isinstance(value,(int,float)) or not math.isfinite(value) or not 0<=value<=options[limit]:
            blockers.append(f'Tip {field} must be measured and <= {options[limit]} mm')
    hardware=options.get('hardware_measurements',{})
    def positive(key):
        value=hardware.get(key)
        return isinstance(value,(int,float)) and math.isfinite(value) and value>0
    if not positive('maximum_payload_kg') or not positive('payload_kg') or hardware['payload_kg']>min(hardware['maximum_payload_kg'],.5):
        blockers.append('Measured payload must be within the Gen3 lite 0.5 kg limit; fix overloaded/slipping assembly')
    for key in ('tube_inner_diameter_mm','tip_diameter_at_rim_mm','verified_safe_insertion_depth_mm'):
        if not path and not positive(key):blockers.append(f'Measure hardware_measurements.{key}')
    if not path and positive('tube_inner_diameter_mm') and positive('tip_diameter_at_rim_mm'):
        clearance=(hardware['tube_inner_diameter_mm']-hardware['tip_diameter_at_rim_mm'])/2
        margin=hardware.get('minimum_radial_clearance_mm',2.)
        if not isinstance(margin,(int,float)) or not math.isfinite(margin) or margin<2:
            blockers.append('Minimum radial clearance reserve must be finite and >=2 mm')
            margin=2.
        required=margin+options['max_tip_xy_error_mm']+options['max_tip_lateral_drift_mm']
        if clearance<required:blockers.append(f'Radial clearance {clearance:g} mm is below required {required:g} mm')
    if not path and positive('verified_safe_insertion_depth_mm') and hardware['verified_safe_insertion_depth_mm']<options['insertion_depth_below_rim_mm']:
        blockers.append('Requested depth exceeds independently checked safe tip insertion depth')
    height_error=hardware.get('independent_rim_height_error_mm')
    if not path and (not isinstance(height_error,(int,float)) or not math.isfinite(height_error) or not 0<=height_error<=1):
        blockers.append('Independent tube-rim height check with <=1 mm error required')
    if not isinstance(hardware.get('full_stroke_bench_test_evidence'),str) or not hardware['full_stroke_bench_test_evidence'].strip():
        blockers.append('Record a successful full-stroke actuator bench test before wet operation')
    return blockers


def cycle_plan(hover_pose, rim_base_m, tip_in_tool_m, options):
    validate_options(options)
    depth=float(options['insertion_depth_below_rim_mm'])
    if not math.isfinite(depth) or not 0<depth<=min(float(options['maximum_insertion_depth_mm']),20.):
        raise ValueError('Insertion must be positive and no deeper than 20 mm below rim')
    rim=np.asarray(rim_base_m,float)
    if rim.shape!=(3,) or not np.isfinite(rim).all() or not all(math.isfinite(hover_pose[k]) for k in POSE_KEYS):
        raise ValueError('Finite hover and rim coordinates required')
    tip=tip_position(hover_pose,tip_in_tool_m)
    reference_rim=rim.copy()
    calibrated_clearance=float((tip[2]-rim[2])*1000)
    path=operator_path(options)
    clearance=path['hover_clearance_mm'] if path else calibrated_clearance
    if path:
        # The user-confirmed clearance establishes the RELATIVE depth. No exact
        # absolute tip/rim Z claim is inferred from a hover-only calibration.
        rim=rim.copy();rim[2]=tip[2]-clearance/1000
    if clearance<options['minimum_hover_clearance_mm']:
        raise ValueError('Starting tip is not at a clear hover above the rim')
    if clearance>options['maximum_hover_clearance_mm']:
        raise ValueError('Starting tip is too high for this local insertion cycle')
    if tilt_from_vertical_deg(hover_pose)>options['max_tilt_deg']:
        raise ValueError('Starting pipette is not sufficiently vertical for insertion')
    manual=options.get('alignment_verification')=='operator_at_hover'
    xy_error=float(np.linalg.norm(tip[:2]-rim[:2])*1000)
    if not manual and xy_error>options['max_tip_xy_error_mm']:
        raise ValueError('Hover is not aligned to the opening; insertion does not perform lateral correction')
    bottom=tip.copy();bottom[2]=rim[2]-depth/1000
    tool_bottom=pose_xyz(hover_pose)+(bottom-tip)
    return dict(scope='top_grasp_approved_aspiration_cycle',hover_tool_pose=dict(hover_pose),
                hover_tip_m=tip.tolist(),rim_base_m=rim.tolist(),inserted_tip_m=bottom.tolist(),
                inserted_tool_xyz_m=tool_bottom.tolist(),depth_below_rim_mm=depth,
                hover_clearance_mm=float(clearance),downward_travel_mm=float((tip[2]-bottom[2])*1000),
                return_tool_pose=dict(hover_pose),volume_verified=False,
                alignment_verification=options.get('alignment_verification','calibrated'),
                model_tip_vs_rim_xy_mm=xy_error,reference_rim_base_m=reference_rim.tolist(),
                depth_reference='operator_confirmed_hover_clearance' if path else 'calibrated_rim_height',
                calibrated_hover_clearance_mm=calibrated_clearance,
                operator_path_evidence=path)


def validate_vertical_paths(robot, plan, tip, hover_settings, options, model=None):
    model=model or ArmModel()
    start=plan['hover_tool_pose'];rotation=pose_rotation(start)
    q=np.asarray(robot.joints_deg(),float)
    xyz,_=model.fk(q)
    if np.linalg.norm(xyz-pose_xyz(start))>.001:
        raise ValueError('Model/live hover references disagree by >1 mm')
    limits=hover_settings['limits']
    if model.margin(q)[0]<limits['min_joint_margin_deg'] or model.sigma_min(q)<limits['min_jacobian_sigma'] or abs(q[4])<limits['min_wrist_bend_deg']:
        raise ValueError('Current hover is outside insertion joint/singularity limits')
    # The selected tube lumen is the only intentional below-rim region. Non-tip
    # proxy points must remain above the rim; floor protection is retained.
    zones=dict(floor_z_m=hover_settings['plate_top_base_z_m']+hover_settings['collision']['floor_margin_m'],keep_above=[])
    result={}
    points=[pose_xyz(start),np.asarray(plan['inserted_tool_xyz_m']),pose_xyz(start)]
    for name,a,b in zip(('insert','withdraw'),points,points[1:]):
        checked=check_cartesian_move(model,q,a,b,rotation,tip,zones,step_m=.001)
        limits=hover_settings['limits']
        if (not checked['ok'] or checked['min_joint_margin_deg']<limits['min_joint_margin_deg']
                or checked['min_sigma']<limits['min_jacobian_sigma'] or checked['worst_clearance']['clearance_m']<0):
            raise ValueError(f'{name} route IK/margin/floor check failed')
        # Check the returned branch and the complete sampled shaft/arm path too.
        count=max(2,math.ceil(np.linalg.norm(b-a)/.001))
        for fraction in np.linspace(0,1,count+1):
            q,error=model.ik(q,a+fraction*(b-a),rotation,iterations=100)
            if error>1e-4 or abs(q[4])<limits['min_wrist_bend_deg']:
                raise ValueError('Insertion route lost IK/wrist margin')
            p,r=model.fk(q)
            shaft=[p,p+r@np.r_[tip[:2],0.],p+r@np.r_[tip[:2],tip[2]/2]]
            if min(v[2] for v in shaft)<=plan['rim_base_m'][2]+.001:
                raise ValueError('Pipette body/gripper proxy would enter the rim plane')
            if min(model.body_heights())<zones['floor_z_m']:
                raise ValueError('Arm-link floor clearance failed')
        native=robot.native_ik(dict(start,**dict(zip(POSE_KEYS[:3],b))),q)
        if max_joint_difference(native,q)>hover_settings['execution']['max_native_model_joint_difference_deg']:
            raise ValueError('Controller/model insertion IK branch mismatch')
        result[name]=dict(model=checked,native_joints_deg=list(map(float,native)))
    return result


def execute_aspiration_cycle(robot, rim_base_m, tip_calibration, hover_settings, options,
                             report, save, *, settle, motor_factory, confirm=input,
                             route_validator=validate_vertical_paths, claim=lambda:None, clock=time.monotonic):
    """At an already reached hover, ask once; cancellation opens no motor port."""
    report.update(status='cycle_preflight',motion_command_sent=False,insertion_commanded=False,
                  pipette_actuated=False,aspiration_command_completed=False,actual_volume_verified=False,
                  gripper_commanded=False,actions=[],samples=[],approval_granted=False)
    motor=None
    active_phase=['hover']
    try:
        blockers=qualification_blockers(tip_calibration,options)
        report['qualification_blockers']=blockers
        if blockers:raise ValueError('Insertion refused: '+'; '.join(blockers))
        tip=check_tip_calibration(tip_calibration,require_accepted=True)
        robot.check_faults()
        expected_tool=tip_calibration.get('kortex_tool_transform') or hover_settings['tool']['expected_kortex_tool_transform']
        check_tool_configuration(robot.tool_configuration(),expected_tool)
        check_tool_configuration(robot.tool_configuration(),hover_settings['tool']['expected_kortex_tool_transform'])
        commanded,initial=robot.read_pair()
        initial_joints=robot.joints_deg()
        if np.linalg.norm(pose_xyz(commanded)-pose_xyz(initial))*1000>options['max_commanded_measured_gap_mm'] or orientation_error_deg(commanded,initial)>options['max_orientation_drift_deg']:
            raise ValueError('Commanded/measured hover gap is too large')
        plan=cycle_plan(initial,rim_base_m,tip,options)
        report['plan']=plan
        report['initial_joints_deg']=list(map(float,initial_joints))
        def monitor():
            robot.check_faults()
            measured=robot.read_pair()[1]
            if not all(math.isfinite(measured[k]) for k in POSE_KEYS):raise ValueError('Nonfinite robot feedback')
            actual=tip_position(measured,tip)
            report['samples'].append(dict(phase=active_phase[0],time_monotonic=clock(),tool_pose=measured,tip_m=actual.tolist()))
            lateral=np.linalg.norm(actual[:2]-np.asarray(plan['hover_tip_m'])[:2])*1000
            if lateral>options['max_tip_lateral_drift_mm']:
                raise ValueError('Tip left the approved vertical insertion corridor')
            if tilt_from_vertical_deg(measured)>options['max_tilt_deg'] or orientation_error_deg(measured,initial)>options['max_orientation_drift_deg']:
                raise ValueError('Tip tilt/orientation guard failed')
            floor=plan['inserted_tip_m'][2]-options['max_depth_overshoot_mm']/1000
            ceiling=plan['hover_tip_m'][2]+options['endpoint_z_tolerance_mm']/1000
            if not floor<=actual[2]<=ceiling:raise ValueError('Tip passed the cycle depth/hover bounds')
            if active_phase[0]=='hover' and abs(actual[2]-plan['hover_tip_m'][2])*1000>options['max_start_change_mm']:
                raise ValueError('Hover moved before insertion')
            if active_phase[0] in ('aspirating','inserted') and abs(actual[2]-plan['inserted_tip_m'][2])*1000>options['endpoint_z_tolerance_mm']:
                raise ValueError('Inserted endpoint changed during aspiration')
        stable=settle(monitor)
        if np.linalg.norm(pose_xyz(stable)-pose_xyz(initial))*1000>options['max_start_change_mm']:
            raise ValueError('Hover changed during preflight')
        report['checked_routes']=route_validator(robot,plan,tip,hover_settings,options)
        report.update(status='awaiting_aspiration_approval',motor_firmware=options['motor_firmware'],
                      actuator_stop_supported=options['motor_firmware']=='poc')
        save()
        legacy=options['motor_firmware']=='legacy'
        prompt=(f"HOVER REACHED. Confirm empty tip centred, adequate liquid and clear vertical path. "
                f"Insert {plan['depth_below_rim_mm']:g} mm BELOW RIM ({plan['downward_travel_mm']:.2f} mm down from this hover), "
                "run one FULL press/release aspiration cycle, then return to this hover. "
                +("Legacy cycle presses while immersed and cannot stop midway. " if legacy else "")
                +("OPERATOR ALIGNMENT: visually verify the ACTUAL tip over the ACTUAL opening; automatic XY accuracy is not qualified. "
                  if options.get('alignment_verification')=='operator_at_hover' else "")
                +"Type ASPIRATE to approve, anything else cancels: ")
        try:answer=confirm(prompt)
        except (EOFError,KeyboardInterrupt):answer=''
        if answer.strip()!='ASPIRATE':
            report['status']='cycle_cancelled_at_hover';save();return report
        report['approval_granted']=True
        report['operator_alignment_confirmed']=options.get('alignment_verification')=='operator_at_hover'
        robot.check_faults()
        check_tool_configuration(robot.tool_configuration(),expected_tool)
        if max_joint_difference(robot.joints_deg(),initial_joints)>.5:
            raise ValueError('Robot joint branch changed while awaiting approval')
        cmd,now=robot.read_pair()
        for first,last in ((commanded,cmd),(initial,now)):
            if np.linalg.norm(pose_xyz(first)-pose_xyz(last))*1000>options['max_start_change_mm'] or orientation_error_deg(first,last)>options['max_start_angle_change_deg']:
                raise ValueError('Robot moved while awaiting approval; no insertion sent')
        monitor()
        claim()
        report['cycle_claimed']=True
        # Connecting a Nano can reset its servo. Defer even the connection until
        # after approval and keep the tip in air through initialization.
        report.update(status='connecting_actuator_at_hover',actuator_may_move_on_connect=True);save()
        motor=motor_factory(monitor)
        expected_protocol='LEGACY_SERVO_READER_CYCLE' if legacy else 'PIPETTE_POC_V1'
        if motor.protocol!=expected_protocol:raise ValueError('Motor adapter/firmware mismatch')
        if not legacy:
            report['pipette_actuated']=True
            motor.prepare()
        report['legacy_in_liquid_press_release']=legacy
        monitor()
        insert_target=dict(commanded,z_m=commanded['z_m']+(plan['inserted_tip_m'][2]-plan['hover_tip_m'][2]))
        report['commanded_hover_anchor']=dict(commanded)
        def move(name,target,speed):
            entry=dict(name=name,commanded_target=dict(target),status='moving')
            report['actions'].append(entry)
            report.update(status=name,motion_command_sent=True)
            if name=='inserting':report['insertion_commanded']=True
            active_phase[0]=name;save()
            robot.move_cartesian(target,speed,monitor)
            measured=settle(monitor)
            desired=plan['inserted_tip_m'] if name=='inserting' else plan['hover_tip_m']
            error=tip_position(measured,tip)-np.asarray(desired)
            entry.update(measured_after=measured,tip_error_mm=(error*1000).tolist(),status='settled')
            if np.linalg.norm(error[:2])*1000>options['endpoint_xy_tolerance_mm'] or abs(error[2])*1000>options['endpoint_z_tolerance_mm']:
                raise ValueError(f'{name} endpoint outside tolerance; no corrective move')
            save()

            return measured
        move('inserting',insert_target,options['insert_speed_m_s'])
        active_phase[0]='inserted';monitor()
        report.update(status='aspirating_full_stroke',pipette_actuated=True);save()
        active_phase[0]='aspirating'
        motor.aspirate()  # Legacy adapter sends exactly one b'1', never a retry.
        report['aspiration_command_completed']=True
        report['motor_commands']=list(motor.commands);save()
        motor.wait(options['aspiration_dwell_s'])
        final=move('withdrawing',commanded,options['withdraw_speed_m_s'])
        report.update(status='aspiration_command_completed_at_hover',final_tool_pose=final,
                      final_tip_m=tip_position(final,tip).tolist(),return_to_initial_hover=True,
                      full_stroke_command_completed=True,actual_volume_verified=False)
        save()
        return report
    except BaseException as exc:
        report.update(status='cycle_stopped',reason=f'{type(exc).__name__}: {exc}',
                      recovery_motion_sent=False,return_to_initial_hover=False)
        if report['motion_command_sent'] or motor is not None:
            try:robot.stop()
            except Exception as stop_error:report['robot_stop_error']=str(stop_error)
        if motor is not None:
            try:motor.stop()
            except Exception as stop_error:report['motor_stop_error']=str(stop_error)
            if options['motor_firmware']=='legacy' and report['pipette_actuated'] and not report['aspiration_command_completed']:
                report['legacy_cycle_may_continue']=True
        save()
        raise
    finally:
        if motor is not None:
            report['motor_commands']=list(motor.commands)
            try:motor.close()
            except Exception as close_error:report['motor_close_error']=str(close_error)
            save()


def open_motor(port, firmware, monitor, *, pause=time.sleep, clock=time.monotonic, serial_factory=None):
    """Called only AFTER approval; a Nano reset can move the servo on connect."""
    if firmware not in ('legacy','poc') or not port:
        raise ValueError('Explicit actuator port and matching firmware required')
    from .serial_pipette import LegacyCyclePipette, SerialPipette
    if serial_factory is None:
        import serial
        serial_factory=serial.Serial
    connection=serial_factory(port,9600,timeout=.1,write_timeout=1.)
    try:
        deadline=clock()+2.5
        while clock()<deadline:
            monitor();pause(min(.05,max(0.,deadline-clock())))
        connection.reset_input_buffer()
        adapter=LegacyCyclePipette if firmware=='legacy' else SerialPipette
        return adapter(connection,monitor=monitor,pause=pause,clock=clock)
    except BaseException:
        connection.close()
        raise


def claim_hover_cycle(root, hover_path, cycle_report_path):
    """An approved attempt consumes this hover session, even if it later fails."""
    root=Path(root).resolve()
    hover_path=Path(hover_path).resolve()
    report_path=Path(cycle_report_path).resolve()
    if root not in hover_path.parents or root not in report_path.parents:
        raise ValueError('Hover/cycle artifacts must stay in the project')
    directory=root/'outputs'/'aspiration_cycle_claims'
    directory.mkdir(parents=True,exist_ok=True)
    key=hashlib.sha256(str(hover_path.relative_to(root)).encode()).hexdigest()
    path=directory/(key+'.json')
    try:
        with path.open('x',encoding='utf-8') as stream:
            json.dump(dict(hover=str(hover_path),cycle_report=str(report_path),
                           note='Approved single attempt; no automatic replay'),stream,indent=2)
            stream.write('\n')
    except FileExistsError as exc:
        raise ValueError('This hover session already has an approved aspiration attempt; do not replay it') from exc
    return str(path)
