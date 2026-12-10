"""Plan, or explicitly approve, an aspiration cycle from a completed top-grasp hover.

Default only reads saved artifacts. --execute still requires a new ASPIRATE
approval at the live hover before the motor port is opened or insertion begins.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from pipette_sim.artifact_paths import repo_artifact_path
from pipette_sim.top_grasp import check_tip_calibration,pose_xyz
from pipette_sim.top_grasp_execution import orientation_error_deg
from pipette_sim.top_grasp_aspiration import (cycle_plan,qualification_blockers,execute_aspiration_cycle,
                                              open_motor,claim_hover_cycle)

# Aspiration settings (speeds, tolerances, operator approval).
CONFIG=ROOT/'config/top_grasp_aspiration_candidate.json'


def load_hover_context(path):
    """Load a completed hover report and check that nothing it depends on has changed since:
    hover settings, tip calibration, camera calibration and rim correction (by file hash)."""
    path=repo_artifact_path(path)
    report=json.loads(path.read_text())
    # Only a hover that was actually reached (or cancelled at the aspiration prompt) can be used.
    if report.get('scope')!='top_grasp_vertical_pipette_hover_plan' or report.get('status') not in ('hover_reached_inspect_alignment','cycle_cancelled_at_hover'):
        raise ValueError('Use a successfully executed top-grasp hover plan.json, not a preview or stopped run')
    # A cancelled hover that already moved or actuated must not be reused.
    if report.get('status')=='cycle_cancelled_at_hover' and any(report.get('aspiration_cycle',{}).get(k) for k in ('approval_granted','motion_command_sent','pipette_actuated')):
        raise ValueError('Cancelled hover already actuated or approved a cycle; do not replay it')
    execution=report.get('execution',{})
    # The report must record where the arm ended up.
    if execution.get('status')!='hover_reached_inspect_alignment' or not execution.get('final_tool_pose'):
        raise ValueError('Hover report lacks a verified final tool pose')
    settings_path=repo_artifact_path(report['config'])
    # The hover settings file must be unchanged.
    if hashlib.sha256(settings_path.read_bytes()).hexdigest()!=report['config_sha256']:
        raise ValueError('Hover settings changed since execution; produce a fresh hover report')
    calibration_path=repo_artifact_path(report['tip']['path'])
    # The tip calibration file must be unchanged.
    if hashlib.sha256(calibration_path.read_bytes()).hexdigest()!=report['tip']['sha256']:
        raise ValueError('Tip calibration changed since this hover; do not replay the old report')
    settings=json.loads(settings_path.read_text())
    # Camera/base and empirical correction are immutable for this hover session.
    for name in ('intrinsics','registration'):
        recorded=report.get('overhead_'+name+'_sha256')
        if not recorded or hashlib.sha256(repo_artifact_path(settings['overhead'][name]).read_bytes()).hexdigest()!=recorded:
            raise ValueError('Overhead calibration changed since the hover')
    correction=settings['overhead'].get('rim_xy_correction',{})
    # If the affine rim correction is in use, its fit file must be unchanged too.
    if correction.get('enabled') and correction.get('model')=='affine':
        if hashlib.sha256(repo_artifact_path(correction['fit']).read_bytes()).hexdigest()!=correction['fit_sha256']:
            raise ValueError('Empirical rim correction changed since hover')
    calibration=json.loads(calibration_path.read_text())
    return report,settings,calibration


def dry_actuator(firmware,monitor):
    """Stand-in for the Nano that only waits; used with --dry-actuator."""
    from pipette_sim.serial_pipette import DryActuator
    protocol='LEGACY_SERVO_READER_CYCLE' if firmware=='legacy' else 'PIPETTE_POC_V1'
    return DryActuator(protocol,monitor=monitor)


def cycle_settler(robot,options):
    """Return a settle(check) function that waits until the arm is still (within the configured
    position and angle ranges), running check() on every sample."""
    from scripts.kinova_feedback_z import settled_pose
    def settle(check):
        return settled_pose(lambda:robot.read_pair()[1],lambda pose:check(),timeout_s=15,
            position_range_m=options['settle_position_range_mm']/1000,
            angle_range_deg=options['settle_angle_range_deg'],
            require_stillness=options.get('settle_require_stillness',True))
    return settle


def main():
    """Build the aspiration plan from a hover report; with --execute, connect to the robot and
    run the approved cycle."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hover-report',type=Path,required=True)
    parser.add_argument('--cycle-config',type=Path,default=CONFIG)
    parser.add_argument('--insertion-depth-mm',type=float,default=20.,help='BELOW RIM, not travel from hover')
    parser.add_argument('--motor-port',help='actual Nano port, e.g. /dev/ttyUSB0; never auto-selected')
    parser.add_argument('--operator-verified-alignment',action='store_true',
                        help='ASPIRATE gate verifies actual XY centering; depth/payload/geometry checks remain')
    parser.add_argument('--ip',default='192.168.1.10')
    parser.add_argument('--username',default='admin')
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--dry-actuator',action='store_true',
                        help='no Nano: insert/dwell/withdraw only; PREPARE/ASPIRATE become timed waits, nothing sent')
    parser.add_argument('--output-dir',type=Path)
    args=parser.parse_args()
    # Executing needs either a real motor port or an explicit dry run, never both.
    if args.execute and not (args.motor_port or args.dry_actuator):parser.error('--execute requires --motor-port or --dry-actuator')
    if args.motor_port and args.dry_actuator:parser.error('--dry-actuator excludes --motor-port')
    source,settings,calibration=load_hover_context(args.hover_report)
    options=json.loads(args.cycle_config.read_text())
    options['insertion_depth_below_rim_mm']=args.insertion_depth_mm
    options['_tip_calibration_sha256']=source['tip']['sha256']
    # The operator confirms the tip is centred over the opening at the ASPIRATE prompt.
    if args.operator_verified_alignment:options['alignment_verification']='operator_at_hover'
    tip=check_tip_calibration(calibration,require_accepted=False)
    geometry=cycle_plan(source['execution']['final_tool_pose'],source['target']['rim_base_m'],tip,options)
    blockers=qualification_blockers(calibration,options)
    output=(args.output_dir or ROOT/'outputs'/('top_grasp_aspiration_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))).resolve()
    # Reports go into a new folder inside the project; never overwrite an old run.
    if ROOT not in output.parents or output.exists():parser.error('Choose a new output directory inside this project')
    output.mkdir(parents=True)
    report=dict(scope='permission_based_top_grasp_aspiration_attempt',hover_report=str(args.hover_report),
                cycle_config=str(args.cycle_config),cycle_config_sha256=hashlib.sha256(args.cycle_config.read_bytes()).hexdigest(),
                status='plan_only' if not blockers else 'plan_only_insertion_blocked',
                motion_command_sent=False,pipette_actuated=False,plan=geometry,qualification_blockers=blockers,
                hardware_execution_validated=False,actual_volume_verified=False)
    def save():(output/'report.json').write_text(json.dumps(report,indent=2,default=float)+'\n')
    save()
    print('Cycle report:',output/'report.json',flush=True)
    print(json.dumps(dict(depth_below_rim_mm=geometry['depth_below_rim_mm'],
        downward_travel_mm=geometry['downward_travel_mm'],motor_firmware=options['motor_firmware'],
        qualification_blockers=blockers),indent=2),flush=True)
    # Without --execute, stop after saving the plan.
    if not args.execute:
        print('PLAN ONLY: no robot connection, serial connection or actuator command.',flush=True)
        return 2 if blockers else 0
    # Refuse before connecting to anything if insertion is not qualified.
    if blockers:
        print('EXECUTION REFUSED before any hardware connection; fix the listed physical qualifications.',file=sys.stderr)
        return 2
    from scripts.plan_top_grasp_hover import KortexTopGrasp
    robot=None
    try:
        robot=KortexTopGrasp(args.ip,args.username)
        current=robot.read_pair()[1]
        original=source['execution']['final_tool_pose']
        # The arm must still be exactly at the recorded hover (0.5 mm, 0.2 deg).
        if np.linalg.norm(pose_xyz(current)-pose_xyz(original))>.0005 or orientation_error_deg(current,original)>.2:
            raise ValueError('Robot changed from the recorded hover; run a fresh hover, not an old cycle')
        cycle=report.setdefault('cycle',{})
        def save_cycle():
            """Copy the cycle's key status fields to the top of the report, then save it."""
            report.update(status=cycle.get('status','cycle_preflight'),
                          motion_command_sent=cycle.get('motion_command_sent',False),
                          pipette_actuated=cycle.get('pipette_actuated',False),
                          insertion_commanded=cycle.get('insertion_commanded',False))
            save()
        execute_aspiration_cycle(robot,source['target']['rim_base_m'],calibration,settings,options,
            cycle,save_cycle,settle=cycle_settler(robot,options),
            motor_factory=(lambda monitor:dry_actuator(options['motor_firmware'],monitor)) if args.dry_actuator else
                          (lambda monitor:open_motor(args.motor_port,options['motor_firmware'],monitor)),
            claim=lambda:claim_hover_cycle(ROOT,args.hover_report,output/'report.json'))
        # Record clearly that a dry run sent no plunger commands.
        if args.dry_actuator:
            cycle.update(dry_actuator=True,pipette_actuated=False,
                         dry_note='No serial port opened and no pipette command sent; actuator phases were timed waits.')
            report.update(dry_actuator=True,pipette_actuated=False);save()
        print('Result:',cycle['status'],'(DRY: no pipette command)' if args.dry_actuator else '(actual liquid volume is not measured)',flush=True)
        return 0
    except (Exception,KeyboardInterrupt) as exc:
        # Failure or Ctrl+C: record the reason and exit non-zero (the sequencer stops here).
        if 'cycle' not in report:report.update(status='cycle_preflight_refused',reason=str(exc))
        if args.dry_actuator:report.update(dry_actuator=True,pipette_actuated=False)
        print('STOPPED:',exc,file=sys.stderr,flush=True)
        return 1
    finally:
        # Always save the report and disconnect from the robot.
        save()
        if robot is not None:robot.close()


if __name__=='__main__':
    raise SystemExit(main())
