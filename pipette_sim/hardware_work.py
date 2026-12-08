"""Fixed-orientation, rack-relative WORK teaching and offline target arithmetic.

The taught Z difference includes the tube's protrusion above the rack and the
gripper-to-tip offset. It is not a full TCP or wrist hand-eye calibration.
"""
from __future__ import annotations

import numpy as np


def checked_rack(matrix):
    matrix = np.asarray(matrix, float)
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3], [0, 0, 0, 1])
            or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(matrix[:3, :3]), 1., atol=1e-5)):
        raise ValueError("Invalid rack rigid transform")
    tilt = np.degrees(np.arccos(np.clip(matrix[2, 2], -1, 1)))
    if tilt > 5.0:
        raise ValueError(f"Rack tilt {tilt:.2f} deg exceeds level-rack assumption")
    return matrix


def opening_position(rack, opening_rack_xyz):
    rack = checked_rack(rack)
    point = np.asarray(opening_rack_xyz, float)
    if point.shape != (3,) or not np.isfinite(point).all():
        raise ValueError("Opening must be a finite rack-frame XYZ point")
    return rack[:3, :3] @ point + rack[:3, 3]


def teach_from_rim(rack, opening_rack_xyz, tool_pose):
    point = opening_position(rack, opening_rack_xyz)
    position = np.asarray([tool_pose[k] for k in ("x_m", "y_m", "z_m")], float)
    orientation = {k: float(tool_pose[k]) for k in
                   ("theta_x_deg", "theta_y_deg", "theta_z_deg")}
    if not np.isfinite(position).all() or not np.isfinite(list(orientation.values())).all():
        raise ValueError("Invalid tool pose")
    if np.linalg.norm((position - point)[:2]) > .25:
        raise ValueError("Implied lateral tool-to-opening offset exceeds 250 mm; check base-axis signs and camera registration")
    return {
        "schema_version": 1,
        "scope": "physical_fixed_orientation_rack_work_teach",
        "status": "supervised_trial_candidate",
        "tool_minus_opening_at_rim_base_xyz_m": (position - point).tolist(),
        "tool_orientation_kortex_deg": orientation,
        "taught_tool_pose": tool_pose,
        "taught_T_base_from_rack": np.asarray(rack).tolist(),
        "taught_opening_rack_xyz_m": list(opening_rack_xyz),
        "work_clearance_above_rim_m": 0.010,
        "insertion_depth_below_rim_m": 0.020,
        "robot_motion_authorized": False,
        "limitations": [
            "Tip centering and alignment with the rim height are operator-observed.",
            "Fixed tool orientation and unchanged pipette mounting required.",
            "Rack must remain level and tube seating/rim height must match the taught tube.",
            "Z offset combines rim protrusion and gripper-to-tip offset; this is not full TCP calibration.",
            "Insertion target is an offline proposal, not an executed or clearance-validated motion."
        ]
    }


def targets_from_teach(teach, rack, opening_rack_xyz):
    rack = checked_rack(rack)
    offset = np.asarray(teach["tool_minus_opening_at_rim_base_xyz_m"], float)
    if offset.shape != (3,) or not np.isfinite(offset).all():
        raise ValueError("Invalid taught base-frame offset")
    if np.linalg.norm(offset[:2]) > .25:
        raise ValueError("Taught lateral offset exceeds this pipette setup's 250 mm sanity limit")
    rim = opening_position(rack, opening_rack_xyz) + offset
    work = rack[:3, 3] + offset + [0, 0, teach["work_clearance_above_rim_m"]]
    hover = rim + [0, 0, teach["work_clearance_above_rim_m"]]
    insertion = rim - [0, 0, teach["insertion_depth_below_rim_m"]]
    return {"work_tool_base_xyz_m": work.tolist(),
            "above_opening_tool_base_xyz_m": hover.tolist(),
            "rim_tool_base_xyz_m": rim.tolist(),
            "insertion_tool_base_xyz_m": insertion.tolist(),
            "tool_orientation_kortex_deg": teach["tool_orientation_kortex_deg"],
            "motion_command_sent": False}


POSE_KEYS = ("x_m", "y_m", "z_m", "theta_x_deg", "theta_y_deg", "theta_z_deg")


def pose_xyz(pose):
    return np.asarray([pose[k] for k in POSE_KEYS[:3]], float)


def orientation_error_deg(first, second):
    from scripts.kinova_pose_bridge import rotation_xyz_extrinsic
    rotations = [np.asarray(rotation_xyz_extrinsic(*(p[k] for k in POSE_KEYS[3:]))) for p in (first, second)]
    return float(np.degrees(np.arccos(np.clip((np.trace(rotations[0].T @ rotations[1])-1)/2, -1, 1))))


def work_route(measured, target_xyz, taught_orientation):
    """Conservative local lift/transit/lower route; operator reviews clearance."""
    start, target = pose_xyz(measured), np.asarray(target_xyz, float)
    if (target.shape != (3,) or not np.isfinite(target).all()
            or not all(np.isfinite(measured[k]) for k in POSE_KEYS)
            or not all(np.isfinite(taught_orientation[k]) for k in POSE_KEYS[3:])):
        raise ValueError("WORK route requires finite poses")
    angle = orientation_error_deg(measured, taught_orientation)
    if angle > 1.:
        desired_angles = ", ".join(f"{k}={taught_orientation[k]:.3f}" for k in POSE_KEYS[3:])
        raise ValueError(f"Current orientation differs from rim teach by {angle:.2f} degrees (limit 1 degree); "
                         f"restore taught orientation: {desired_angles}. "
                         f"Current Z={start[2]:.4f} m, WORK Z={target[2]:.4f} m; "
                         "this local approach also requires start Z within 50 mm of WORK")
    if np.linalg.norm((target-start)[:2]) > .15 or abs(target[2]-start[2]) > .05:
        raise ValueError("WORK is outside this local trial's 150 mm XY / 50 mm Z range")
    transit_z = max(start[2], target[2]) + .020
    route = [("lift", [start[0], start[1], transit_z]),
             ("transit", [target[0], target[1], transit_z]),
             ("lower_to_work", target.tolist())]
    return [{"phase": phase, "expected_measured_xyz_m": list(xyz)} for phase, xyz in route]


def translated_command(commanded_anchor, measured_anchor, desired_xyz):
    """Shift the original commanded reference by the desired measured delta."""
    if not all(np.isfinite(p[k]) for p in (commanded_anchor, measured_anchor) for k in POSE_KEYS):
        raise ValueError("Invalid commanded/measured anchor")
    desired = np.asarray(desired_xyz, float)
    if desired.shape != (3,) or not np.isfinite(desired).all():
        raise ValueError("Invalid desired tool position")
    if (np.linalg.norm(pose_xyz(commanded_anchor)-pose_xyz(measured_anchor)) > .005
            or orientation_error_deg(commanded_anchor, measured_anchor) > 3.):
        raise ValueError("Commanded/measured references differ by over 5 mm / 3 degrees")
    delta = desired - pose_xyz(measured_anchor)
    if np.linalg.norm(delta) > .20:
        raise ValueError("Desired displacement exceeds 200 mm trial limit")
    return dict(commanded_anchor, **dict(zip(POSE_KEYS[:3], pose_xyz(commanded_anchor)+delta)))


def check_rack_unchanged(reference, current, *, max_shift_m=.003, max_angle_deg=1.5,
                         advice="restart with a fresh preview"):
    first, last = checked_rack(reference), checked_rack(current)
    shift = float(np.linalg.norm(first[:3, 3] - last[:3, 3]))
    angle = float(np.degrees(np.arccos(np.clip((np.trace(first[:3, :3].T @ last[:3, :3])-1)/2, -1, 1))))
    if shift > max_shift_m or angle > max_angle_deg:
        raise ValueError(f"Rack pose changed: {shift*1000:.2f} mm, {angle:.2f} degrees; {advice}")
    return shift, angle


def average_rack(poses, *, median=False):
    """Robust mean of rigid rack poses: per-axis mean/median translation and
    chordal-mean rotation (SVD projection of the summed rotation matrices)."""
    poses = [checked_rack(p) for p in poses]
    if not poses:
        raise ValueError("No rack poses to average")
    translations = np.asarray([p[:3, 3] for p in poses])
    u, _, vt = np.linalg.svd(sum(p[:3, :3] for p in poses))
    rotation = u @ np.diag([1., 1., np.linalg.det(u @ vt)]) @ vt
    result = np.eye(4)
    result[:3, :3] = rotation
    result[:3, 3] = np.median(translations, axis=0) if median else translations.mean(axis=0)
    return checked_rack(result)
