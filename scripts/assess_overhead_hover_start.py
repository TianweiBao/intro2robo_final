"""Offline reachability assessment of a saved overhead target and robot telemetry.

Never connects to hardware. Candidate poses refer to the configured robot tool
origin, not an independently measured finger/pipette tip. No route is certified.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import mujoco
import numpy as np

from scripts.check_start_move import Arm
from scripts.kinova_pose_bridge import rotation_xyz_extrinsic


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--telemetry', type=Path, required=True)
    parser.add_argument('--preview', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if ROOT not in output.parents or output.exists():
        parser.error('Use a new output file inside the repository')
    telemetry = json.loads(args.telemetry.read_text())
    preview = json.loads(args.preview.read_text())
    start_deg = np.degrees(telemetry['joint_angles_rad_signed'])
    start = np.array([telemetry['tool_pose'][k + '_m'] for k in ('x', 'y', 'z')])
    target = np.array(preview['estimated_tip_hover_base_mm']) / 1000
    arm = Arm()
    model_start, _ = arm.tool(start_deg)
    jp, jr = np.zeros((3, arm.model.nv)), np.zeros((3, arm.model.nv))
    mujoco.mj_jacSite(arm.model, arm.data, jp, jr, arm.site)
    singular_values = np.linalg.svd(np.vstack([jp[:, arm.dofs], jr[:, arm.dofs]]), compute_uv=False)
    current_orientation = [telemetry['tool_pose']['theta_' + k + '_deg'] for k in ('x', 'y', 'z')]
    seeds = [start_deg, [0, -40, 80, 0, 70, 0], [0, 40, -80, 0, -70, 0],
             [0, -80, 110, 0, 90, 0], [0, 80, -110, 0, -90, 0]]
    candidates = []
    for name, angles in [('current', current_orientation), ('downward', [180, 0, 90])]:
        rotation = np.asarray(rotation_xyz_extrinsic(*angles))
        solutions = []
        for seed in seeds:
            q, _ = arm.ik(seed, target, rotation, 600)
            position, actual_rotation = arm.tool(q)
            pos_error = float(np.linalg.norm(position - target) * 1000)
            angle_error = float(np.degrees(np.arccos(np.clip((np.trace(rotation @ actual_rotation.T)-1)/2, -1, 1))))
            margin, limiting_joint = arm.margin(q)
            if pos_error < .1 and angle_error < .1 and margin >= 3:
                solutions.append(dict(joints_deg=q.tolist(), joint_margin_deg=margin,
                                      limiting_joint=limiting_joint, position_error_mm=pos_error,
                                      orientation_error_deg=angle_error))
        candidates.append(dict(orientation=name, orientation_deg=angles, solutions=solutions))
    report = dict(scope='offline_overhead_hover_start_assessment',
                  telemetry=str(args.telemetry), preview=str(args.preview),
                  current_tool_base_mm=(start*1000).tolist(),
                  estimated_hover_base_mm=(target*1000).tolist(),
                  xy_distance_mm=float(np.linalg.norm(target[:2]-start[:2])*1000),
                  z_difference_mm=float((target[2]-start[2])*1000),
                  fk_vs_telemetry_mm=float(np.linalg.norm(model_start-start)*1000),
                  jacobian_singular_values=singular_values.tolist(),
                  local_hover_distance_limit_mm=30,
                  local_hover_start_within_distance=bool(np.linalg.norm(target[:2]-start[:2]) <= .030),
                  ik_candidates=candidates, mujoco_version=mujoco.__version__,
                  route_checked=False, collision_clearance_validated=False,
                  physical_finger_tip_offset_validated=False,
                  automatic_execution_ready=False, motion_command_sent=False,
                  limitations=['Endpoint IK is not a checked motion path',
                               'Camera bundle remains a supervised-hover candidate',
                               'Tool-origin positioning does not validate physical fingertip or pipette-tip clearance'])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
