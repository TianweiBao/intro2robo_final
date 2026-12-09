"""Prepare a saved-data overhead hover test package. Never commands hardware.

The empty-gripper test references the nominal robot tool origin. It does not
invent a physical pipette/fingertip teach or authorize replay of a stopped route.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from scripts.check_start_move import Arm, track_route
from scripts.kinova_pose_bridge import rotation_xyz_extrinsic
from pipette_sim.artifact_paths import repo_artifact_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preview', type=Path, default=ROOT/'outputs/overhead_hover_preview_20261209T041251654157Z/preview.json')
    parser.add_argument('--telemetry', type=Path, default=ROOT/'outputs/arm_bringup/overhead_trial_setup_telemetry.json')
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    output = (args.output_dir or ROOT/'outputs'/('overhead_hover_test_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))).resolve()
    if ROOT not in output.parents or output.exists():
        parser.error('Use a new output directory inside this repository')
    preview = json.loads(args.preview.read_text())
    telemetry = json.loads(args.telemetry.read_text())
    bundle = ROOT/'outputs/overhead_c920_hover_trial_2026-12-08'
    manifest = json.loads((bundle/'manifest.json').read_text())
    for name,expected in manifest['files'].items():
        if hashlib.sha256((bundle/name).read_bytes()).hexdigest() != expected:
            raise ValueError('Calibration bundle hash mismatch: '+name)
    for key in ('intrinsics','registration'):
        if hashlib.sha256(repo_artifact_path(preview[key]).read_bytes()).hexdigest() != preview[key+'_sha256']:
            raise ValueError('Preview calibration changed: '+key)
    pose = telemetry['tool_pose']
    start = [pose[k+'_m'] for k in ('x','y','z')]
    if not .230 <= start[2] <= .245:
        raise ValueError('Recorded start is outside the reviewed 230..245 mm tool-height band')
    if not .130 <= start[0] <= .200 or not -.072 <= start[1] <= -.065:
        raise ValueError('Recorded start is outside this approach corridor; review a new route')
    target = np.asarray(preview['estimated_rim_base_mm'],float)/1000
    if np.linalg.norm(target[:2]-[.4682725455,-.0140950406]) > .000001:
        raise ValueError('Selected tube differs from this reviewed test')
    points = [start,[.200,start[1],start[2]],[.200,float(target[1]),start[2]],
              [.440,float(target[1]),start[2]],[float(target[0]),float(target[1]),start[2]]]
    angles = [pose['theta_'+k+'_deg'] for k in ('x','y','z')]
    _,margin,detail = track_route(Arm(),np.degrees(telemetry['joint_angles_rad_signed']),points,
                                 np.asarray(rotation_xyz_extrinsic(*angles)),step_m=.001)
    if margin < 3:
        raise ValueError('Route IK/joint margin failed: '+detail)
    checks = telemetry.get('controller_state',{})
    if any(checks.get('last_fault_registers',{}).values()):
        raise ValueError('Recorded base faults/warnings present')
    if any(v for bank in checks.get('last_joint_fault_registers',{}).values() for v in bank):
        raise ValueError('Recorded joint faults present')
    plan = dict(schema_version=1,scope='prepared_nominal_empty_gripper_overhead_hover_test',
        created_utc=datetime.now(timezone.utc).isoformat(),camera_source=6,camera_backend='auto',
        preview=str(args.preview.resolve()),recorded_telemetry=str(args.telemetry.resolve()),
        reference_point='nominal configured empty-gripper tool origin; not a physically taught pipette/fingertip',
        start_pose=pose,waypoints_tool_base_m=points,fixed_orientation_deg=angles,
        selected_rim_height_m=float(target[2]),held_tool_height_m=start[2],
        nominal_tool_clearance_mm=(start[2]-target[2])*1000,
        maximum_step_mm=5,speed_m_s=.002,endpoint_xy_tolerance_mm=1,
        endpoint_z_tolerance_mm=.75,orientation_drift_limit_deg=.5,
        minimum_model_joint_margin_deg=margin,limiting_joint_detail=detail,
        motion_command_sent=False,insertion_allowed=False,automatic_execution_ready=False,
        blockers=['Earlier automatic run stopped on a pose-corridor violation; cause not established',
                  'Two subsequent short terminal tests passed but do not qualify a full approach',
                  'Actual full-arm clearance and finger/TCP clearance are not independently measured',
                  'Camera registration remains a hover candidate (~4.17 mm independent error)'],
        next_actions=['Review this saved-data plan without executing it',
                      'Diagnose prior tracking violation using exact guard logs; keep thresholds unchanged',
                      'Use fresh telemetry and camera/rack check before any subsequent authorized physical trial'])
    output.mkdir(parents=True)
    shutil.copy2(args.telemetry,output/'start_telemetry.json')
    shutil.copy2(args.preview,output/'selected_opening.json')
    shutil.copy2(args.preview.parent/'selected_opening.png',output/'selected_opening.png')
    shutil.copy2(bundle/'validation.json',output/'calibration_validation.json')
    (output/'test_plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    print('Prepared:',output/'test_plan.json')
    print('Nominal tool hover XYZ (mm):',[round(v*1000,3) for v in points[-1]])
    print(f'Minimum offline joint margin: {margin:.2f} deg')
    print('No motion sent. Full-route execution remains blocked by the findings in test_plan.json.')


if __name__=='__main__':
    main()
