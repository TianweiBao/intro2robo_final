"""Portable bundle check, fresh manual tip teach, and small XY hover plan.

All robot poses are entered from the Web App in mm/degrees. No robot SDK,
connection or motion calls. Manual Cartesian jogging is performed by operator.
"""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
import numpy as np
from pipette_sim.artifact_paths import repo_artifact_path
from pipette_sim.hardware_work import orientation_error_deg,POSE_KEYS

CONFIG=ROOT/'config/overhead_c920_hover_trial.json'


def read(path):
    return json.loads(repo_artifact_path(path).read_text())


def pose(values):
    value=np.asarray(values,float)
    if value.shape!=(6,) or not np.isfinite(value).all():
        raise ValueError('Enter SIX Web App values: X Y Z in millimeters, then Rx Ry Rz in degrees')
    return dict(zip(POSE_KEYS,np.r_[value[:3]/1000,value[3:]].tolist()))


def make_teach(reference_m,tool_pose,mount_id):
    reference=np.asarray(reference_m,float)
    tool=np.array([tool_pose[key] for key in POSE_KEYS[:3]])
    if not mount_id.strip() or reference.shape!=(3,) or not np.isfinite(reference).all():
        raise ValueError('Named installed mount and finite independent tip reference required')
    offset=tool-reference
    if np.linalg.norm(offset)>.4:
        raise ValueError('Tool-to-tip offset exceeds 400 mm; check units and reference')
    return dict(schema_version=1,scope='manual_fixed_orientation_overhead_tip_teach',mount_id=mount_id,
                reference_tip_base_m=reference.tolist(),taught_tool_pose=dict(tool_pose),
                tool_minus_tip_base_m=offset.tolist(),mount_installed_confirmed=True,
                tip_reference_alignment_confirmed=True,
                limitation='Operator-entered Web App pose and physically measured reference; valid only for unchanged mount and fixed orientation',
                robot_motion_sent=False,insertion_authorized=False)


def make_plan(preview,teach,current,mount_id,settings):
    if teach.get('scope')!='manual_fixed_orientation_overhead_tip_teach' or not teach.get('mount_installed_confirmed') or not teach.get('tip_reference_alignment_confirmed'):
        raise ValueError('Fresh installed-mount tip teach required; legacy wrist/side teach is not accepted')
    if mount_id!=teach.get('mount_id'):
        raise ValueError('Mount identifier differs; reteach after remounting')
    if orientation_error_deg(current,teach['taught_tool_pose'])>settings['max_orientation_difference_deg']:
        raise ValueError('Tool orientation changed from teach; do not reuse fixed-angle offset')
    if preview.get('scope')!='overhead_manual_selected_opening_hover_preview' or preview.get('clearance_above_rim_mm',0)<20:
        raise ValueError('Require an overhead opening preview with at least 20 mm hover clearance')
    offset=np.asarray(teach['tool_minus_tip_base_m'],float)
    current_xyz=np.array([current[key] for key in POSE_KEYS[:3]])
    if offset.shape!=(3,) or not np.isfinite(offset).all() or not np.isfinite(current_xyz).all():
        raise ValueError('Finite current tool pose and taught offset required')
    tip=current_xyz-offset
    rim=np.asarray(preview['estimated_rim_base_mm'],float)/1000
    if rim.shape!=(3,) or not np.isfinite(rim).all():
        raise ValueError('Invalid opening reference')
    clearance=(tip[2]-rim[2])*1000
    if clearance<20:
        raise ValueError(f'Current taught-tip clearance {clearance:.2f} mm is below the 20 mm minimum; verify fresh tip teach/height and manually establish clearance')
    delta=rim[:2]-tip[:2]
    distance=float(np.linalg.norm(delta)*1000)
    if distance>settings['max_local_xy_mm']:
        raise ValueError(f'Target is {distance:.1f} mm away; manually start within 30 mm, at clear hover height')
    count=max(1,int(np.ceil(distance/settings['max_step_mm'])))
    steps=[]
    for index in range(1,count+1):
        xyz=current_xyz.copy()
        xyz[:2]+=delta*index/count
        steps.append(dict(step=index,tool_xyz_mm=(xyz*1000).tolist(),
                          orientation_deg=[teach['taught_tool_pose'][key] for key in POSE_KEYS[3:]]))
    return dict(scope='manual_local_XY_hover_plan',mount_id=mount_id,current_tool_pose=current,
                current_tip_base_mm=(tip*1000).tolist(),tip_clearance_above_rim_mm=float(clearance),
                requested_xy_delta_mm=(delta*1000).tolist(),xy_distance_mm=distance,steps=steps,
                z_motion_mm=0,orientation_change_deg=orientation_error_deg(current,teach['taught_tool_pose']),
                orientation_reference='fresh taught pose; operator must verify gripper level relative to table',
                motion_command_sent=False,
                automatic_motion_supported=False,insertion_authorized=False,
                note='Operator manually jogs Cartesian XY in reviewed clear space, holding Z and the taught level-gripper orientation. No automatic leveling from an arbitrary pose or descent/insertion.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=CONFIG)
    sub=parser.add_subparsers(dest='operation',required=True)
    sub.add_parser('status')
    teach=sub.add_parser('teach')
    teach.add_argument('--reference-hole',type=int,required=True)
    teach.add_argument('--tip-height-mm',type=float,required=True)
    teach.add_argument('--pose-mm',type=float,nargs=6,required=True,metavar=('X','Y','Z','RX','RY','RZ'))
    teach.add_argument('--mount-id',required=True)
    teach.add_argument('--confirm-gripper-flat',action='store_true',
                       help='record that the gripper was physically checked level relative to the table at teaching')
    teach.add_argument('--confirm-mounted-and-aligned',action='store_true',required=True,
                       help='confirm final mount secured and tip physically at stated reference')
    teach.add_argument('--output',type=Path,required=True)
    plan=sub.add_parser('plan')
    plan.add_argument('--preview',type=Path,required=True)
    plan.add_argument('--teach',type=Path,required=True)
    plan.add_argument('--current-pose-mm',type=float,nargs=6,required=True,metavar=('X','Y','Z','RX','RY','RZ'))
    plan.add_argument('--mount-id',required=True)
    plan.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    settings=read(args.config)
    bundle=repo_artifact_path(settings['bundle'])
    manifest=read(bundle/'manifest.json')
    for name,expected in manifest['files'].items():
        if hashlib.sha256((bundle/name).read_bytes()).hexdigest()!=expected:
            raise ValueError('Trial bundle file changed: '+name)
    if args.operation=='status':
        print(json.dumps(dict(bundle_validation_snapshot=read(bundle/'validation.json'), current_software=dict(execution_script='scripts/execute_overhead_hover.py', supervised_local_XY_execution_available=True, hardware_execution_validated=False, insertion_supported=False)),indent=2))
        return
    output=args.output.resolve()
    if ROOT not in output.parents or output.exists():
        raise ValueError('Choose a new output file inside the repository; do not overwrite prior teaches/plans')
    if args.operation=='teach':
        if not np.isfinite(args.tip_height_mm) or not 0<=args.tip_height_mm<=500:
            raise ValueError('Measure tip height ABOVE PLATE TOP in millimeters (0..500)')
        grid=read(settings['grid_spec'])
        hole=next((p for p in grid['points'] if p['label']==args.reference_hole),None)
        if hole is None:
            raise ValueError('Unknown numbered reference hole')
        base=np.asarray(read(settings['physical_plate_frame'])['base_mount']['T_base_from_plate']['matrix'])
        reference=(base@np.r_[np.asarray(hole['grid_steps_xy'])*grid['grid_pitch_m'],args.tip_height_mm/1000,1])[:3]
        report=make_teach(reference,pose(args.pose_mm),args.mount_id)
        report['gripper_level_at_teach_confirmed']=args.confirm_gripper_flat
        report.update(reference_hole=args.reference_hole,tip_height_above_plate_mm=args.tip_height_mm)
    else:
        preview=read(args.preview)
        if repo_artifact_path(preview['registration']).resolve()!=repo_artifact_path(settings['registration']).resolve():
            raise ValueError('Opening preview uses another camera registration; capture a new bundle-matched preview')
        for key in ('registration','intrinsics'):
            if hashlib.sha256(repo_artifact_path(preview[key]).read_bytes()).hexdigest()!=preview[key+'_sha256']:
                raise ValueError('Opening preview calibration changed; recapture preview')
        report=make_plan(preview,read(args.teach),pose(args.current_pose_mm),args.mount_id,settings)
        report.update(preview=str(args.preview),teach=str(args.teach))
    report['created_utc']=datetime.now(timezone.utc).isoformat()
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
    print('Saved',output,'; no robot connection or motion.')


if __name__=='__main__':
    try:
        main()
    except (ValueError,KeyError) as exc:
        raise SystemExit(str(exc))
