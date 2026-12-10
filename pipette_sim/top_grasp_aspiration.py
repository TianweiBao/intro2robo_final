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
    """Check the aspiration config: right file type, known firmware, and every speed/tolerance
    within its safety ceiling."""
    # Refuse a config file meant for something else.
    if options.get('scope')!='permission_based_top_grasp_aspiration' or options.get('schema_version')!=1:
        raise ValueError('Wrong aspiration candidate configuration')
    # The plunger firmware must be named explicitly.
    if options.get('motor_firmware') not in ('legacy','poc'):
        raise ValueError('Choose the actual legacy or poc actuator firmware')
    # Alignment is either trusted from calibration or confirmed by the operator at the hover.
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
    # Each limit must be a positive finite number no larger than its ceiling.
    for key,ceiling in bounds.items():
        value=options.get(key)
        if not isinstance(value,(int,float)) or not math.isfinite(value) or not 0<value<=ceiling:
            raise ValueError(f'{key} must be positive and <= {ceiling}')
    # Dwell time, hover clearance and insertion depth must lie within fixed ranges.
    for key,low,high in [('aspiration_dwell_s',0.,30.),('minimum_hover_clearance_mm',5.,50.),
                         ('maximum_hover_clearance_mm',5.,50.),
                         ('insertion_depth_below_rim_mm',.1,20.),('maximum_insertion_depth_mm',.1,20.)]:
        value=options.get(key)
        if not isinstance(value,(int,float)) or not math.isfinite(value) or not low<=value<=high:
            raise ValueError(f'{key} must lie in [{low}, {high}]')


def operator_path(options):
    """Use explicit physical confirmations only for the same approved tip model."""
    # Only applies when the operator confirms alignment at the hover.
    if options.get('alignment_verification')!='operator_at_hover':return None
    path=options.get('operator_verified_path')
    # No confirmation recorded: fall back to the calibrated checks.
    if not path:return None
    # The confirmation is tied to one tip calibration (by file hash); a recalibration voids it.
    if not path.get('tip_calibration_sha256') or path['tip_calibration_sha256']!=options.get('_tip_calibration_sha256'):
        raise ValueError('Operator path confirmation belongs to a different tip calibration; re-confirm after changing/regripping the tip')
    # The confirmed safe depth and hover clearance must be real positive numbers.
    for key in ('safe_depth_below_rim_mm','hover_clearance_mm'):
        value=path.get(key)
        if not isinstance(value,(int,float)) or not math.isfinite(value) or value<=0:
            raise ValueError('Operator path lacks finite positive '+key)
    # Never insert deeper than the operator confirmed is clear.
    if path['safe_depth_below_rim_mm']<options['insertion_depth_below_rim_mm']:
        raise ValueError('Requested depth exceeds operator-confirmed clear path')
    # Both physical confirmations and a written evidence note are required.
    if path.get('tip_fit_at_depth_confirmed') is not True or path.get('bottom_clearance_at_depth_confirmed') is not True or not isinstance(path.get('evidence'),str) or not path['evidence'].strip():
        raise ValueError('Explicit tip-fit and bottom-clearance confirmations required')
    return path


def qualification_blockers(calibration, options):
    """Do not promote an existing hover-only calibration/config to insertion.

    Returns a list of reasons insertion is not allowed (empty list = allowed)."""
    validate_options(options)
    blockers=[]
    # The tip calibration must be accepted.
    try:
        check_tip_calibration(calibration, require_accepted=True)
    except ValueError as exc:
        blockers.append(str(exc))
    manual=options.get('alignment_verification')=='operator_at_hover'
    path=operator_path(options)
    # Without operator confirmation, only a full-grade calibration qualifies for insertion.
    if not manual and (calibration.get('grade')!='standard' or calibration.get('insertion_qualified') is not True):
        blockers.append('Fresh standard-grade insertion-qualified tip calibration required; hover_only/hover_test is refused')
    # Check the calibration's residual errors against the config limits.
    for field,limit in [('residual_rms_mm','max_tip_calibration_rms_mm'),
                        ('residual_max_mm','max_tip_calibration_error_mm'),
                        ('residual_max_z_mm','max_tip_calibration_z_error_mm')]:
        # With operator alignment, the sideways error is checked by eye instead.
        if manual and field in ('residual_rms_mm','residual_max_mm'):
            continue
        if path and field=='residual_max_z_mm':
            continue  # Depth uses measured tool displacement from confirmed hover clearance.
        value=calibration.get(field)
        if not isinstance(value,(int,float)) or not math.isfinite(value) or not 0<=value<=options[limit]:
            blockers.append(f'Tip {field} must be measured and <= {options[limit]} mm')
    hardware=options.get('hardware_measurements',{})
    def positive(key):
        """True if a hardware measurement is recorded as a positive finite number."""
        value=hardware.get(key)
        return isinstance(value,(int,float)) and math.isfinite(value) and value>0
    # The measured payload must be within the arm's 0.5 kg limit.
    if not positive('maximum_payload_kg') or not positive('payload_kg') or hardware['payload_kg']>min(hardware['maximum_payload_kg'],.5):
        blockers.append('Measured payload must be within the Gen3 lite 0.5 kg limit; fix overloaded/slipping assembly')
    # Without operator confirmation, the tube and tip dimensions must be measured.
    for key in ('tube_inner_diameter_mm','tip_diameter_at_rim_mm','verified_safe_insertion_depth_mm'):
        if not path and not positive(key):blockers.append(f'Measure hardware_measurements.{key}')
    # Check there is enough room around the tip in the tube for the allowed position errors.
    if not path and positive('tube_inner_diameter_mm') and positive('tip_diameter_at_rim_mm'):
        clearance=(hardware['tube_inner_diameter_mm']-hardware['tip_diameter_at_rim_mm'])/2
        margin=hardware.get('minimum_radial_clearance_mm',2.)
        # Never accept a safety reserve below 2 mm.
        if not isinstance(margin,(int,float)) or not math.isfinite(margin) or margin<2:
            blockers.append('Minimum radial clearance reserve must be finite and >=2 mm')
            margin=2.
        required=margin+options['max_tip_xy_error_mm']+options['max_tip_lateral_drift_mm']
        if clearance<required:blockers.append(f'Radial clearance {clearance:g} mm is below required {required:g} mm')
    # The requested depth must not exceed the independently checked safe depth.
    if not path and positive('verified_safe_insertion_depth_mm') and hardware['verified_safe_insertion_depth_mm']<options['insertion_depth_below_rim_mm']:
        blockers.append('Requested depth exceeds independently checked safe tip insertion depth')
    height_error=hardware.get('independent_rim_height_error_mm')
    # Without operator confirmation, the rim height must have been checked to within 1 mm.
    if not path and (not isinstance(height_error,(int,float)) or not math.isfinite(height_error) or not 0<=height_error<=1):
        blockers.append('Independent tube-rim height check with <=1 mm error required')
    # A successful bench test of the plunger must be recorded before any wet run.
    if not isinstance(hardware.get('full_stroke_bench_test_evidence'),str) or not hardware['full_stroke_bench_test_evidence'].strip():
        blockers.append('Record a successful full-stroke actuator bench test before wet operation')
    return blockers


def cycle_plan(hover_pose, rim_base_m, tip_in_tool_m, options):
    """Plan the straight-down insertion from the current hover: where the tip is now, where it
    stops below the rim, and the matching tool position."""
    validate_options(options)
    depth=float(options['insertion_depth_below_rim_mm'])
    # Depth must be positive and never more than 20 mm below the rim.
    if not math.isfinite(depth) or not 0<depth<=min(float(options['maximum_insertion_depth_mm']),20.):
        raise ValueError('Insertion must be positive and no deeper than 20 mm below rim')
    rim=np.asarray(rim_base_m,float)
    # Refuse malformed or non-finite coordinates.
    if rim.shape!=(3,) or not np.isfinite(rim).all() or not all(math.isfinite(hover_pose[k]) for k in POSE_KEYS):
        raise ValueError('Finite hover and rim coordinates required')
    tip=tip_position(hover_pose,tip_in_tool_m)
    reference_rim=rim.copy()
    calibrated_clearance=float((tip[2]-rim[2])*1000)
    path=operator_path(options)
    # Use the operator-confirmed hover clearance if available, otherwise the calibrated one.
    clearance=path['hover_clearance_mm'] if path else calibrated_clearance
    if path:
        # The user-confirmed clearance establishes the RELATIVE depth. No exact
        # absolute tip/rim Z claim is inferred from a hover-only calibration.
        rim=rim.copy();rim[2]=tip[2]-clearance/1000
    # The tip must start clearly above the rim ...
    if clearance<options['minimum_hover_clearance_mm']:
        raise ValueError('Starting tip is not at a clear hover above the rim')
    # ... but not so high that the insertion becomes a long blind move.
    if clearance>options['maximum_hover_clearance_mm']:
        raise ValueError('Starting tip is too high for this local insertion cycle')
    # The pipette must be vertical before going into the tube.
    if tilt_from_vertical_deg(hover_pose)>options['max_tilt_deg']:
        raise ValueError('Starting pipette is not sufficiently vertical for insertion')
    manual=options.get('alignment_verification')=='operator_at_hover'
    xy_error=float(np.linalg.norm(tip[:2]-rim[:2])*1000)
    # Without operator alignment, the calibrated tip must already be over the opening.
    if not manual and xy_error>options['max_tip_xy_error_mm']:
        raise ValueError('Hover is not aligned to the opening; insertion does not perform lateral correction')
    # Bottom of the stroke: straight below the current tip, at the requested depth below the rim.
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
    """Check the insert and withdraw moves in the arm model before approval: IK along the whole
    path, joint and singularity margins, floor clearance, and that only the tip goes below the
    rim. Also checks the robot controller's own IK picks the same arm configuration."""
    model=model or ArmModel()
    start=plan['hover_tool_pose'];rotation=pose_rotation(start)
    joints=np.asarray(robot.joints_deg(),float)
    xyz,_=model.fk(joints)
    # The model and the live robot must agree on where the tool is (within 1 mm).
    if np.linalg.norm(xyz-pose_xyz(start))>.001:
        raise ValueError('Model/live hover references disagree by >1 mm')
    limits=hover_settings['limits']
    # The starting pose must have joint-limit, singularity and wrist-bend margin.
    if model.margin(joints)[0]<limits['min_joint_margin_deg'] or model.sigma_min(joints)<limits['min_jacobian_sigma'] or abs(joints[4])<limits['min_wrist_bend_deg']:
        raise ValueError('Current hover is outside insertion joint/singularity limits')
    # The selected tube lumen is the only intentional below-rim region. Non-tip
    # proxy points must remain above the rim; floor protection is retained.
    zones=dict(floor_z_m=hover_settings['plate_top_base_z_m']+hover_settings['collision']['floor_margin_m'],keep_above=[])
    result={}
    points=[pose_xyz(start),np.asarray(plan['inserted_tool_xyz_m']),pose_xyz(start)]
    # Check two segments: hover -> inserted ('insert'), then inserted -> hover ('withdraw').
    for name,segment_start,segment_end in zip(('insert','withdraw'),points,points[1:]):
        checked=check_cartesian_move(model,joints,segment_start,segment_end,rotation,tip,zones,step_m=.001)
        limits=hover_settings['limits']
        # The sampled move must be solvable, keep its margins and stay above the floor.
        if (not checked['ok'] or checked['min_joint_margin_deg']<limits['min_joint_margin_deg']
                or checked['min_sigma']<limits['min_jacobian_sigma'] or checked['worst_clearance']['clearance_m']<0):
            raise ValueError(f'{name} route IK/margin/floor check failed')
        # Check the returned branch and the complete sampled shaft/arm path too.
        count=max(2,math.ceil(np.linalg.norm(segment_end-segment_start)/.001))
        # Step along the segment in 1 mm increments.
        for fraction in np.linspace(0,1,count+1):
            joints,error=model.ik(joints,segment_start+fraction*(segment_end-segment_start),rotation,iterations=100)
            # Stop if IK fails or the wrist gets too close to straight (a singularity).
            if error>1e-4 or abs(joints[4])<limits['min_wrist_bend_deg']:
                raise ValueError('Insertion route lost IK/wrist margin')
            tool_xyz,tool_rotation=model.fk(joints)
            # Points along the pipette body above the tip (tool origin, tip XY at tool height, half way down).
            shaft=[tool_xyz,tool_xyz+tool_rotation@np.r_[tip[:2],0.],tool_xyz+tool_rotation@np.r_[tip[:2],tip[2]/2]]
            # Only the tip may go below the rim; the pipette body and gripper must not.
            if min(point[2] for point in shaft)<=plan['rim_base_m'][2]+.001:
                raise ValueError('Pipette body/gripper proxy would enter the rim plane')
            # No arm link may go below the floor margin.
            if min(model.body_heights())<zones['floor_z_m']:
                raise ValueError('Arm-link floor clearance failed')
        native=robot.native_ik(dict(start,**dict(zip(POSE_KEYS[:3],segment_end))),joints)
        # The controller must choose the same arm configuration as the model.
        if max_joint_difference(native,joints)>hover_settings['execution']['max_native_model_joint_difference_deg']:
            raise ValueError('Controller/model insertion IK branch mismatch')
        result[name]=dict(model=checked,native_joints_deg=list(map(float,native)))
    return result


def execute_aspiration_cycle(robot, rim_base_m, tip_calibration, hover_settings, options,
                             report, save, *, settle, motor_factory, confirm=input,
                             route_validator=validate_vertical_paths, claim=lambda:None, clock=time.monotonic):
    """At an already reached hover, ask once; cancellation opens no motor port.

    Sequence after the typed ASPIRATE approval: press the plunger in air, insert, release the
    plunger to draw liquid, wait, withdraw to the same hover."""
    report.update(status='cycle_preflight',motion_command_sent=False,insertion_commanded=False,
                  pipette_actuated=False,aspiration_command_completed=False,actual_volume_verified=False,
                  gripper_commanded=False,actions=[],samples=[],approval_granted=False)
    motor=None
    # Current phase, shared with the monitor (a list so the nested function can change it).
    active_phase=['hover']
    try:
        blockers=qualification_blockers(tip_calibration,options)
        report['qualification_blockers']=blockers
        # Refuse before anything else if insertion is not qualified.
        if blockers:raise ValueError('Insertion refused: '+'; '.join(blockers))
        tip=check_tip_calibration(tip_calibration,require_accepted=True)
        robot.check_faults()
        # The robot's tool frame must match the one used for the tip calibration and the config.
        expected_tool=tip_calibration.get('kortex_tool_transform') or hover_settings['tool']['expected_kortex_tool_transform']
        check_tool_configuration(robot.tool_configuration(),expected_tool)
        check_tool_configuration(robot.tool_configuration(),hover_settings['tool']['expected_kortex_tool_transform'])
        commanded,initial=robot.read_pair()
        initial_joints=robot.joints_deg()
        # The arm must actually be where it was commanded (it has settled at the hover).
        if np.linalg.norm(pose_xyz(commanded)-pose_xyz(initial))*1000>options['max_commanded_measured_gap_mm'] or orientation_error_deg(commanded,initial)>options['max_orientation_drift_deg']:
            raise ValueError('Commanded/measured hover gap is too large')
        plan=cycle_plan(initial,rim_base_m,tip,options)
        report['plan']=plan
        report['initial_joints_deg']=list(map(float,initial_joints))
        def monitor():
            """Called continuously during motion and plunger moves; logs the tip and stops on
            any drift, tilt or out-of-range depth."""
            robot.check_faults()
            measured=robot.read_pair()[1]
            # Reject corrupt feedback.
            if not all(math.isfinite(measured[k]) for k in POSE_KEYS):raise ValueError('Nonfinite robot feedback')
            actual=tip_position(measured,tip)
            report['samples'].append(dict(phase=active_phase[0],time_monotonic=clock(),tool_pose=measured,tip_m=actual.tolist()))
            lateral=np.linalg.norm(actual[:2]-np.asarray(plan['hover_tip_m'])[:2])*1000
            # The tip must stay in a narrow vertical corridor above/inside the tube.
            if lateral>options['max_tip_lateral_drift_mm']:
                raise ValueError('Tip left the approved vertical insertion corridor')
            # The pipette must stay vertical and keep its starting orientation.
            if tilt_from_vertical_deg(measured)>options['max_tilt_deg'] or orientation_error_deg(measured,initial)>options['max_orientation_drift_deg']:
                raise ValueError('Tip tilt/orientation guard failed')
            floor=plan['inserted_tip_m'][2]-options['max_depth_overshoot_mm']/1000
            ceiling=plan['hover_tip_m'][2]+options['endpoint_z_tolerance_mm']/1000
            # The tip height must stay between the planned bottom and the hover.
            if not floor<=actual[2]<=ceiling:raise ValueError('Tip passed the cycle depth/hover bounds')
            # Before insertion the tip must not move vertically.
            if active_phase[0]=='hover' and abs(actual[2]-plan['hover_tip_m'][2])*1000>options['max_start_change_mm']:
                raise ValueError('Hover moved before insertion')
            # While inserted and drawing liquid, the tip must hold its depth.
            if active_phase[0] in ('aspirating','inserted') and abs(actual[2]-plan['inserted_tip_m'][2])*1000>options['endpoint_z_tolerance_mm']:
                raise ValueError('Inserted endpoint changed during aspiration')
        stable=settle(monitor)
        # The hover must be steady before asking for approval.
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
        # Ctrl+C or a closed input counts as "no approval".
        try:answer=confirm(prompt)
        except (EOFError,KeyboardInterrupt):answer=''
        # Anything but the exact word ASPIRATE cancels without moving or opening the motor port.
        if answer.strip()!='ASPIRATE':
            report['status']='cycle_cancelled_at_hover';save();return report
        report['approval_granted']=True
        report['operator_alignment_confirmed']=options.get('alignment_verification')=='operator_at_hover'
        robot.check_faults()
        check_tool_configuration(robot.tool_configuration(),expected_tool)
        # The arm must not have changed configuration while waiting for the operator.
        if max_joint_difference(robot.joints_deg(),initial_joints)>.5:
            raise ValueError('Robot joint branch changed while awaiting approval')
        commanded_now,measured_now=robot.read_pair()
        # Neither the commanded nor the measured pose may have moved while waiting.
        for first,last in ((commanded,commanded_now),(initial,measured_now)):
            if np.linalg.norm(pose_xyz(first)-pose_xyz(last))*1000>options['max_start_change_mm'] or orientation_error_deg(first,last)>options['max_start_angle_change_deg']:
                raise ValueError('Robot moved while awaiting approval; no insertion sent')
        monitor()
        # Record that this hover has been used, so the same hover cannot be replayed.
        claim()
        report['cycle_claimed']=True
        # Connecting a Nano can reset its servo. Defer even the connection until
        # after approval and keep the tip in air through initialization.
        report.update(status='connecting_actuator_at_hover',actuator_may_move_on_connect=True);save()
        motor=motor_factory(monitor)
        expected_protocol='LEGACY_SERVO_READER_CYCLE' if legacy else 'PIPETTE_POC_V1'
        # The Nano must report the firmware this config expects.
        if motor.protocol!=expected_protocol:raise ValueError('Motor adapter/firmware mismatch')
        # POC firmware: press the plunger now, in air, so releasing it inside the tube draws liquid.
        if not legacy:
            report['pipette_actuated']=True
            motor.prepare()
        report['legacy_in_liquid_press_release']=legacy
        monitor()
        insert_target=dict(commanded,z_m=commanded['z_m']+(plan['inserted_tip_m'][2]-plan['hover_tip_m'][2]))
        report['commanded_hover_anchor']=dict(commanded)
        def move(name,target,speed):
            """Move the tool straight to target under the monitor, wait to settle, and stop if the
            tip ends outside tolerance (no corrective move is ever made)."""
            entry=dict(name=name,commanded_target=dict(target),status='moving')
            report['actions'].append(entry)
            report.update(status=name,motion_command_sent=True)
            if name=='inserting':report['insertion_commanded']=True
            active_phase[0]=name;save()
            robot.move_cartesian(target,speed,monitor)
            measured=settle(monitor)
            # Compare the settled tip with the bottom (inserting) or the hover (withdrawing).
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
        # Let the liquid finish drawing up before moving.
        motor.wait(options['aspiration_dwell_s'])
        final=move('withdrawing',commanded,options['withdraw_speed_m_s'])
        report.update(status='aspiration_command_completed_at_hover',final_tool_pose=final,
                      final_tip_m=tip_position(final,tip).tolist(),return_to_initial_hover=True,
                      full_stroke_command_completed=True,actual_volume_verified=False)
        save()
        return report
    except BaseException as exc:
        # Any failure (including Ctrl+C): record why, stop everything, never retry or recover.
        report.update(status='cycle_stopped',reason=f'{type(exc).__name__}: {exc}',
                      recovery_motion_sent=False,return_to_initial_hover=False)
        # Stop the arm if it may be moving.
        if report['motion_command_sent'] or motor is not None:
            try:robot.stop()
            except Exception as stop_error:report['robot_stop_error']=str(stop_error)
        # Stop the plunger if the motor link was opened.
        if motor is not None:
            try:motor.stop()
            except Exception as stop_error:report['motor_stop_error']=str(stop_error)
            # The legacy firmware cannot be stopped mid-cycle; flag that for the operator.
            if options['motor_firmware']=='legacy' and report['pipette_actuated'] and not report['aspiration_command_completed']:
                report['legacy_cycle_may_continue']=True
        save()
        raise
    finally:
        # Always record the motor commands sent and close the serial port.
        if motor is not None:
            report['motor_commands']=list(motor.commands)
            try:motor.close()
            except Exception as close_error:report['motor_close_error']=str(close_error)
            save()


def open_motor(port, firmware, monitor, *, pause=time.sleep, clock=time.monotonic, serial_factory=None):
    """Called only AFTER approval; a Nano reset can move the servo on connect."""
    # The port and firmware must be given explicitly; never auto-detected.
    if firmware not in ('legacy','poc') or not port:
        raise ValueError('Explicit actuator port and matching firmware required')
    from .serial_pipette import LegacyCyclePipette, SerialPipette
    # Default to a real serial port (tests pass a fake one instead).
    if serial_factory is None:
        import serial
        serial_factory=serial.Serial
    connection=serial_factory(port,9600,timeout=.1,write_timeout=1.)
    try:
        deadline=clock()+2.5
        # Wait 2.5 s for the Nano to reboot after the port opens, monitoring the arm throughout.
        while clock()<deadline:
            monitor();pause(min(.05,max(0.,deadline-clock())))
        connection.reset_input_buffer()
        adapter=LegacyCyclePipette if firmware=='legacy' else SerialPipette
        return adapter(connection,monitor=monitor,pause=pause,clock=clock)
    except BaseException:
        # Never leave the port open if setup fails.
        connection.close()
        raise


def claim_hover_cycle(root, hover_path, cycle_report_path):
    """An approved attempt consumes this hover session, even if it later fails."""
    root=Path(root).resolve()
    hover_path=Path(hover_path).resolve()
    report_path=Path(cycle_report_path).resolve()
    # Claim files may only refer to files inside the project.
    if root not in hover_path.parents or root not in report_path.parents:
        raise ValueError('Hover/cycle artifacts must stay in the project')
    directory=root/'outputs'/'aspiration_cycle_claims'
    directory.mkdir(parents=True,exist_ok=True)
    # One claim file per hover, named by a hash of the hover's path.
    key=hashlib.sha256(str(hover_path.relative_to(root)).encode()).hexdigest()
    path=directory/(key+'.json')
    try:
        # Mode 'x' creates the file only if it does not exist yet, so a second claim fails.
        with path.open('x',encoding='utf-8') as stream:
            json.dump(dict(hover=str(hover_path),cycle_report=str(report_path),
                           note='Approved single attempt; no automatic replay'),stream,indent=2)
            stream.write('\n')
    except FileExistsError as exc:
        raise ValueError('This hover session already has an approved aspiration attempt; do not replay it') from exc
    return str(path)
