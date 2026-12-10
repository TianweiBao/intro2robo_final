"""Top-grasp (vertical pipette) hover planning. Pure geometry/model code, no hardware I/O.

New tool convention: the gripper grasps the pipette from above, so the pipette
axis is the Kortex tool +Z (approach) axis and points straight down at the
tube (Kortex Euler theta_x=180, theta_y=0, theta_z=yaw). Yaw about the vertical
is then free for a symmetric pipette, and the planner picks the yaw/IK branch
that needs the least joint travel while staying away from joint limits and
singularities.

Frames/sources (see docs/top_grasp_hover_planning.md):
  overhead C920  -> opening XY (ray/plane intersection at rim Z), tube colour,
                    end-effector alignment overlay
  side camera    -> rack frame (ArUco), hence rim Z and opening layout; only
                    used for targeting once its base registration is accepted
  tip calibration-> tip position in the Kortex tool frame (tip_in_tool_m)

Tip position for a tool pose (p, R):  tip = p + R @ tip_in_tool_m.
"""
from __future__ import annotations

import math

import numpy as np

# Order of the six values in a Kortex tool pose (position in metres, Euler angles in degrees).
POSE_KEYS = ("x_m", "y_m", "z_m", "theta_x_deg", "theta_y_deg", "theta_z_deg")
# Euler angles that point the tool +Z axis (the pipette) straight down.
VERTICAL_THETA_X_DEG = 180.0
VERTICAL_THETA_Y_DEG = 0.0


# ---------------------------------------------------------------- orientation
def rotation_xyz_extrinsic(theta_x_deg, theta_y_deg, theta_z_deg):
    """Kortex fixed-axis X, then Y, then Z: Rz @ Ry @ Rx (same as kinova_pose_bridge)."""
    x, y, z = map(math.radians, (theta_x_deg, theta_y_deg, theta_z_deg))
    cx, sx, cy, sy, cz, sz = math.cos(x), math.sin(x), math.cos(y), math.sin(y), math.cos(z), math.sin(z)
    return np.array([[cz*cy, cz*sy*sx-sz*cx, cz*sy*cx+sz*sx],
                     [sz*cy, sz*sy*sx+cz*cx, sz*sy*cx-cz*sx],
                     [-sy, cy*sx, cy*cx]])


def euler_from_rotation(rotation):
    """Inverse of rotation_xyz_extrinsic (one of the equivalent Kortex Euler triples)."""
    r = np.asarray(rotation, float)
    return {"theta_x_deg": math.degrees(math.atan2(r[2, 1], r[2, 2])),
            "theta_y_deg": math.degrees(-math.asin(np.clip(r[2, 0], -1, 1))),
            "theta_z_deg": math.degrees(math.atan2(r[1, 0], r[0, 0]))}


def wrap_deg(value):
    """Wrap angle(s) in degrees into the range [-180, 180)."""
    return ((np.asarray(value, float)+180.) % 360.)-180.


def vertical_orientation(yaw_deg):
    """Kortex Euler angles for tool +Z pointing straight down (base -Z)."""
    return {"theta_x_deg": VERTICAL_THETA_X_DEG, "theta_y_deg": VERTICAL_THETA_Y_DEG,
            "theta_z_deg": float(wrap_deg(yaw_deg))}


def vertical_rotation(yaw_deg):
    """Rotation matrix of a straight-down tool turned to the given yaw."""
    return rotation_xyz_extrinsic(VERTICAL_THETA_X_DEG, VERTICAL_THETA_Y_DEG, yaw_deg)


def pose_rotation(pose):
    """Rotation matrix of a Kortex pose dict."""
    return rotation_xyz_extrinsic(*(pose[k] for k in POSE_KEYS[3:]))


def pose_xyz(pose):
    """Position (x, y, z in metres) of a Kortex pose dict as a numpy array."""
    return np.asarray([pose[k] for k in POSE_KEYS[:3]], float)


def tilt_from_vertical_deg(pose_or_rotation):
    """Angle between tool +Z and base -Z (0 = pipette exactly vertical, tip down)."""
    # Accept either a rotation matrix or a pose dict.
    rotation = pose_or_rotation if isinstance(pose_or_rotation, np.ndarray) else pose_rotation(pose_or_rotation)
    return float(np.degrees(np.arccos(np.clip(-rotation[2, 2], -1, 1))))


def heading_yaw_deg(rotation):
    """Yaw of a (near-)vertical tool: direction of tool +X in the base XY plane."""
    return float(np.degrees(np.arctan2(rotation[1, 0], rotation[0, 0])))


def rotation_log(rotation):
    """Axis*angle vector of a rotation matrix; robust near 0 and 180 degrees."""
    cosine = np.clip((np.trace(rotation)-1)/2, -1, 1)
    angle = math.acos(cosine)
    # No rotation: zero vector.
    if angle < 1e-9:
        return np.zeros(3)
    # Near 180 degrees the usual formula divides by ~0, so use the symmetric part instead.
    if math.pi-angle < 1e-4:
        # axis from the symmetric part: R = 2 a a^T - I at 180 degrees
        symmetric = (rotation+np.eye(3))/2
        axis = np.sqrt(np.clip(np.diag(symmetric), 0, None))
        index = int(np.argmax(axis))
        axis = symmetric[:, index]/max(axis[index], 1e-12)
        return axis/np.linalg.norm(axis)*angle
    # General case: axis from the skew-symmetric part of the matrix.
    vee = np.array([rotation[2, 1]-rotation[1, 2], rotation[0, 2]-rotation[2, 0], rotation[1, 0]-rotation[0, 1]])
    return vee/(2*math.sin(angle))*angle


# ------------------------------------------------------------------- tip model
def check_tip_calibration(calibration, *, require_accepted=True):
    """Validate a tip calibration file and return the tip position in the tool frame (m)."""
    # Only files written by the top-grasp tip calibration script are accepted.
    if calibration.get("scope") != "top_grasp_vertical_pipette_tip_calibration":
        raise ValueError("Tip calibration must come from scripts/calibrate_top_grasp_tip.py (top-grasp scope)")
    tip = np.asarray(calibration.get("tip_in_tool_m"), float)
    # The tip must be three finite numbers.
    if tip.shape != (3,) or not np.isfinite(tip).all():
        raise ValueError("Tip calibration lacks a finite tip_in_tool_m")
    lateral_limit = min(float(calibration.get("gates", {}).get("max_lateral_offset_mm", 20.)), 50.)/1000
    # Sanity range: 20-400 mm along the tool axis and a bounded sideways offset.
    if not .02 <= tip[2] <= .40 or np.linalg.norm(tip[:2]) > lateral_limit:
        raise ValueError(f"Tip offset outside the top-grasp sanity range (20..400 mm along tool Z, "
                         f"<={lateral_limit*1000:.0f} mm lateral)")
    # For motion, the calibration must have passed its acceptance gates.
    if require_accepted and not calibration.get("accepted"):
        raise ValueError("Tip calibration is not accepted (see its gate results); execution refused")
    return tip


def tip_position(tool_pose, tip_in_tool_m):
    """Base-frame tip position for a tool pose: tip = p + R @ tip_in_tool."""
    return pose_xyz(tool_pose)+pose_rotation(tool_pose) @ np.asarray(tip_in_tool_m, float)


def tool_position_for_tip(tip_xyz_m, rotation, tip_in_tool_m):
    """Tool position that puts the tip at tip_xyz_m for a given tool rotation."""
    return np.asarray(tip_xyz_m, float)-rotation @ np.asarray(tip_in_tool_m, float)


def solve_tip_calibration(observations, *, gates=None):
    """Least-squares tip offset from touch/alignment observations.

    Each observation: {"tool_pose": Kortex pose dict, "group": name,
    "reference_z_m": known base Z of the touched surface/point,
    optional "reference_xy_m": known base XY of the point}.
    Model: p_i + R_i t = r_g, with t = tip_in_tool_m and r_g one point per group.
    Unknown group XY is solved jointly; it is only separable from the lateral
    tip offset when the group contains clearly different yaws.
    "reference_z_m": None marks a lateral-only observation (e.g. the tip seated in
    a self-centering nut whose seat height is unknown): it constrains XY only, so
    the tip length must come from other observations with a known surface Z.
    """
    # Default acceptance gates, overridden by any passed in.
    gates = dict(dict(min_observations=4, min_yaw_spread_deg=90., max_residual_rms_mm=.5,
                      max_residual_mm=1., max_residual_z_mm=1., max_tilt_deg=2.), **(gates or {}))
    if not observations:
        raise ValueError("No tip observations")
    groups = sorted({observation["group"] for observation in observations})
    group_xy = {}
    # Find each group's known reference XY, if one was given.
    for group in groups:
        values = [tuple(observation["reference_xy_m"]) for observation in observations if observation["group"] == group and observation.get("reference_xy_m") is not None]
        # All observations in a group must agree on its known XY.
        if values and max(np.linalg.norm(np.subtract(value, values[0])) for value in values) > 1e-6:
            raise ValueError(f"Group {group} has conflicting known reference XY values")
        group_xy[group] = values[0] if values else None
    unknown_xy = [group for group in groups if group_xy[group] is None]
    # Unknowns: 3 tip coordinates plus an X and Y for each group whose position is unknown.
    columns = 3+2*len(unknown_xy)
    rows, rhs = [], []
    # Each observation gives one equation per axis: tool position + R @ tip = reference point.
    for observation in observations:
        rotation, position = pose_rotation(observation["tool_pose"]), pose_xyz(observation["tool_pose"])
        xy = group_xy[observation["group"]]
        z_known = observation.get("reference_z_m") is not None
        z = observation["reference_z_m"] if z_known else 0.
        known = np.asarray([0, 0, z] if xy is None else [xy[0], xy[1], z], float)
        # Use X, Y and Z equations, or only X and Y when the height is unknown.
        for axis in range(3 if z_known else 2):
            row = np.zeros(columns)
            row[:3] = rotation[axis]
            # For a group with unknown XY, that XY is an extra unknown in the equation.
            if axis < 2 and observation["group"] in unknown_xy:
                row[3+2*unknown_xy.index(observation["group"])+axis] = -1
                rhs.append(-position[axis])
            else:
                rhs.append(known[axis]-position[axis])
            rows.append(row)
    a, b = np.asarray(rows), np.asarray(rhs)
    # The rank shows whether every unknown is actually determined by the data.
    singular = np.linalg.svd(a, compute_uv=False)
    rank = int(np.sum(singular > 1e-6*singular[0]))
    solution, *_ = np.linalg.lstsq(a, b, rcond=None)
    tip = solution[:3]
    # Per-observation residual (mm); Z is NaN for lateral-only observations.
    residual = []
    for observation in observations:
        predicted = pose_xyz(observation["tool_pose"])+pose_rotation(observation["tool_pose"]) @ tip
        group = observation["group"]
        # Compare with the group's known XY, or the XY the solver found for it.
        xy = group_xy[group] if group_xy[group] is not None else solution[3+2*unknown_xy.index(group):5+2*unknown_xy.index(group)]
        z = observation["reference_z_m"] if observation.get("reference_z_m") is not None else np.nan
        residual.append((predicted-np.r_[xy[0], xy[1], z])*1000)
    residual = np.asarray(residual)
    z_residuals = residual[np.isfinite(residual[:, 2]), 2]
    tilts = [tilt_from_vertical_deg(observation["tool_pose"]) for observation in observations]
    spreads = {}
    # Heading spread per group: the sideways offset is only measurable with different headings.
    for group in groups:
        yaws = [heading_yaw_deg(pose_rotation(observation["tool_pose"])) for observation in observations if observation["group"] == group]
        spreads[group] = max(abs(float(wrap_deg(a-b))) for a in yaws for b in yaws)
    lateral_observable = rank == columns and all(spreads[group] >= gates["min_yaw_spread_deg"] for group in unknown_xy)
    # XY (lateral) and Z (height) residuals are gated separately: hover tolerates
    # more height scatter than lateral scatter.
    rms = float(np.sqrt(np.mean(np.sum(residual[:, :2]**2, axis=1))))
    worst = float(np.max(np.linalg.norm(residual[:, :2], axis=1)))
    worst_z = float(np.max(np.abs(z_residuals))) if z_residuals.size else np.inf
    # Every check must pass for the calibration to be accepted.
    checks = {
        "enough_observations": len(observations) >= gates["min_observations"],
        "tip_length_referenced": bool(z_residuals.size),
        "full_rank": rank == columns,
        "lateral_offset_observable": bool(lateral_observable),
        "near_vertical_poses": max(tilts) <= gates["max_tilt_deg"],
        "residual_rms_ok": rms <= gates["max_residual_rms_mm"],
        "residual_max_ok": worst <= gates["max_residual_mm"],
        "residual_z_ok": worst_z <= gates["max_residual_z_mm"],
        "tip_length_in_range": bool(.02 <= tip[2] <= .40),
        "lateral_offset_in_range": bool(np.linalg.norm(tip[:2])*1000 <= min(gates.get("max_lateral_offset_mm", 20.), 50.)),
    }
    return dict(scope="top_grasp_vertical_pipette_tip_calibration",
                tip_in_tool_m=tip.tolist(), tip_length_along_tool_z_mm=float(tip[2]*1000),
                lateral_offset_mm=float(np.linalg.norm(tip[:2])*1000),
                group_reference_xy_m={group: solution[3+2*i:5+2*i].tolist() for i, group in enumerate(unknown_xy)},
                residuals_mm=[[None if not np.isfinite(value) else float(value) for value in r] for r in residual],
                residual_rms_mm=rms, residual_max_mm=worst,
                residual_max_z_mm=worst_z, residual_definition="rms/max are lateral XY; Z gated separately",
                rank=rank, unknowns=columns, yaw_spread_deg=spreads, max_tilt_deg=max(tilts),
                gates=gates, checks=checks, accepted=all(checks.values()))


def verify_tip_calibration(calibration, observations):
    """Independent check: predicted tip vs known reference for NEW observations."""
    tip = check_tip_calibration(calibration, require_accepted=False)
    rows = []
    # Predict the tip for each new observation and compare with its known reference.
    for observation in observations:
        predicted = tip_position(observation["tool_pose"], tip)
        row = dict(group=observation["group"], predicted_tip_m=predicted.tolist(),
                   z_error_mm=None if observation.get("reference_z_m") is None else float((predicted[2]-observation["reference_z_m"])*1000))
        # Sideways error only when the reference XY is known.
        if observation.get("reference_xy_m") is not None:
            row["xy_error_mm"] = float(np.linalg.norm(predicted[:2]-np.asarray(observation["reference_xy_m"]))*1000)
        rows.append(row)
    return rows


# ---------------------------------------------------------------- target fusion
def level_rack(T_base_from_rack, max_tilt_deg=5.):
    """Keep estimated origin and yaw, drop roll/pitch (level-rack assumption)."""
    matrix = np.asarray(T_base_from_rack, float)
    tilt = float(np.degrees(np.arccos(np.clip(matrix[2, 2], -1, 1))))
    # A large estimated tilt means a bad estimate (the rack sits on a flat table).
    if tilt > max_tilt_deg:
        raise ValueError(f"Side-camera rack tilt {tilt:.1f} deg exceeds level-rack limit {max_tilt_deg} deg")
    yaw = math.atan2(matrix[1, 0], matrix[0, 0])
    level = np.eye(4)
    level[:3, :3] = rotation_xyz_extrinsic(0, 0, math.degrees(yaw))
    level[:3, 3] = matrix[:3, 3]
    return level, tilt


def rack_openings_base(T_base_from_rack_level, openings_rack_xyz, rim_above_rack_top_m):
    """Base-frame positions of the rack's tube openings at rim height."""
    rack = np.asarray(T_base_from_rack_level, float)
    return [(rack[:3, :3] @ (np.asarray(point, float)+[0, 0, rim_above_rack_top_m])+rack[:3, 3]) for point in openings_rack_xyz]


def fuse_opening_target(*, overhead_pixel, overhead_intrinsics, T_base_from_overhead, fallback_rim_z_m,
                        side_rack_level=None, side_accepted=False, openings_rack_xyz=(),
                        rim_above_rack_top_m=0., max_disagreement_m=.006, xy_correction_m=None):
    """Opening rim centre in base. XY always from the calibrated overhead ray.

    xy_correction_m, if given, is an empirically measured base-frame XY shift (or a
    callable raw_xy_m -> shift, e.g. affine_xy_correction) added
    to the overhead ray/plane point (valid only for the rim height and overhead
    registration it was measured with; callers must check that).

    Rim Z comes from the side-camera rack frame only when that registration is
    accepted; otherwise from the measured fallback rim height. A provisional
    side estimate is still compared and reported, never silently used.
    """
    from .stationary_targeting import pixel_to_base_plane
    report = dict(xy_source="overhead_c920_ray", side_used_for_z=False, side_accepted=bool(side_accepted))
    rim_z = float(fallback_rim_z_m)
    report["z_source"] = "measured_fallback_rim_height"
    side_openings = None
    # If a side-camera rack estimate exists, compute its openings for comparison.
    if side_rack_level is not None:
        side_openings = rack_openings_base(side_rack_level, openings_rack_xyz, rim_above_rack_top_m)
        # Use its rim height only once the side camera's registration is accepted.
        if side_accepted:
            rim_z = float(np.mean([point[2] for point in side_openings]))
            report.update(z_source="side_camera_rack_frame", side_used_for_z=True)
    # Intersect the camera ray through the clicked/detected pixel with the plane at rim height.
    rim = np.asarray(pixel_to_base_plane(overhead_pixel, overhead_intrinsics, T_base_from_overhead, rim_z), float)
    # Apply the measured rim-height XY correction (fixed shift or affine function).
    if xy_correction_m is not None:
        correction = np.asarray(xy_correction_m(rim[:2]) if callable(xy_correction_m) else xy_correction_m, float)
        # Refuse implausible corrections (more than 20 mm).
        if correction.shape != (2,) or not np.all(np.isfinite(correction)) or np.linalg.norm(correction) > .02:
            raise ValueError("Overhead XY correction must be two finite values within 20 mm")
        report.update(overhead_ray_rim_base_m=rim.tolist(), xy_correction_mm=(correction*1000).tolist(),
                      xy_source="overhead_c920_ray+empirical_xy_correction")
        rim = rim + np.array([correction[0], correction[1], 0.])
    report.update(rim_base_m=rim.tolist(), rim_z_m=rim_z)
    # Report how far the overhead target is from the side camera's nearest opening.
    if side_openings is not None:
        distances = [float(np.linalg.norm(rim[:2]-point[:2])) for point in side_openings]
        index = int(np.argmin(distances))
        report.update(side_nearest_opening_index=index+1, side_nearest_opening_base_m=side_openings[index].tolist(),
                      overhead_minus_side_xy_mm=((rim[:2]-side_openings[index][:2])*1000).tolist(),
                      overhead_side_disagreement_mm=distances[index]*1000,
                      side_rim_z_minus_used_mm=float((side_openings[index][2]-rim_z)*1000))
        # If both cameras are trusted, they must agree.
        if side_accepted and distances[index] > max_disagreement_m:
            raise ValueError(f"Overhead opening is {distances[index]*1000:.1f} mm from the nearest side-camera rack "
                             f"opening (limit {max_disagreement_m*1000:.1f} mm); re-check selection/registrations")
    return report


def affine_xy_correction(A, b_mm, bbox_mm, margin_mm):
    """Rim-height overhead correction: true_xy = A @ raw_xy + b (mm, base frame).

    Returns raw_xy_m -> correction_m (true - raw). Refuses raw points more than
    margin_mm outside the bounding box of the fitted points (no extrapolation).
    """
    A, b = np.asarray(A, float), np.asarray(b_mm, float)
    low, high = np.asarray(bbox_mm[0], float)-margin_mm, np.asarray(bbox_mm[1], float)+margin_mm
    if A.shape != (2, 2) or b.shape != (2,) or not (np.all(np.isfinite(A)) and np.all(np.isfinite(b))):
        raise ValueError("Affine correction needs a finite 2x2 A and 2-vector b")

    def correction(raw_xy_m):
        """Correction (m) for one raw overhead point; refuses points outside the fitted area."""
        raw = np.asarray(raw_xy_m, float)[:2]*1000
        if np.any(raw < low) or np.any(raw > high):
            raise ValueError(f"Opening at {np.round(raw, 1).tolist()} mm is outside the affine correction's fitted "
                             f"area {np.round(low, 1).tolist()}..{np.round(high, 1).tolist()} mm; collect a centred point there")
        return (A @ raw+b-raw)/1000
    return correction


def select_color_pixel(observations, color, *, min_area_px=150., ambiguity_ratio=.6):
    """Largest region of the requested colour; reject if a second is comparable."""
    # Regions of the requested colour that are big enough, largest first.
    candidates = sorted((observation for observation in observations if observation.color == color and observation.area_px >= min_area_px),
                        key=lambda observation: -observation.area_px)
    if not candidates:
        raise ValueError(f"No {color} region of at least {min_area_px:g} px in the overhead image")
    # Two similar-sized regions are ambiguous; the operator must pick one.
    if len(candidates) > 1 and candidates[1].area_px >= ambiguity_ratio*candidates[0].area_px:
        raise ValueError(f"Two comparable {color} regions; select the opening pixel explicitly with --pixel/click")
    chosen = candidates[0]
    return [float(value) for value in chosen.image_center_px], dict(color=color, area_px=float(chosen.area_px),
                                                           bbox_px=list(chosen.bbox_px), candidates=len(candidates))


def project_base_points(points_base_m, intrinsics, T_base_from_camera):
    """Base-frame points -> overhead pixels (for end-effector alignment overlays)."""
    import cv2
    camera_from_base = np.linalg.inv(np.asarray(T_base_from_camera, float))
    rvec, _ = cv2.Rodrigues(camera_from_base[:3, :3])
    pixels, _ = cv2.projectPoints(np.asarray(points_base_m, float).reshape(-1, 3), rvec, camera_from_base[:3, 3],
                                  np.asarray(intrinsics["camera_matrix"], float),
                                  np.asarray(intrinsics["distortion_coefficients"], float))
    return pixels.reshape(-1, 2)


# ----------------------------------------------------------------- kinematics
class ArmModel:
    """Thin wrapper over the MuJoCo Gen3 lite model (gripper_tool_frame == Kortex tool)."""

    def __init__(self, arm=None):
        """Load the arm model (or wrap a given one) and note the links checked for floor clearance."""
        if arm is None:
            from scripts.check_start_move import Arm
            arm = Arm()
        import mujoco
        self.mujoco, self.arm = mujoco, arm
        self.limits = np.asarray(arm.limits, float)
        self.bodies = [arm.model.body(n).id for n in ("arm_link", "forearm_link", "lower_wrist_link", "upper_wrist_link")
                       if _has_body(arm.model, n)]

    def fk(self, q_deg):
        """Forward kinematics: joint angles (deg) -> tool position and rotation."""
        return self.arm.tool(np.asarray(q_deg, float))

    def jacobian(self, q_deg=None):
        """Base-frame 6x6 Jacobian; q_deg=None reuses the last fk() state."""
        if q_deg is not None:
            self.fk(q_deg)
        model, data = self.arm.model, self.arm.data
        jacobian_position, jacobian_rotation = np.zeros((3, model.nv)), np.zeros((3, model.nv))
        self.mujoco.mj_jacSite(model, data, jacobian_position, jacobian_rotation, self.arm.site)
        base = data.body("base_link").xmat.reshape(3, 3).T
        return np.vstack([base @ jacobian_position[:, self.arm.dofs], base @ jacobian_rotation[:, self.arm.dofs]])

    def body_heights(self, q_deg=None):
        """Height above the robot base of each checked arm link."""
        if q_deg is not None:
            self.fk(q_deg)
        data = self.arm.data
        base = data.body("base_link")
        rotation = base.xmat.reshape(3, 3).T
        return [float((rotation @ (data.xpos[b]-base.xpos))[2]) for b in self.bodies]

    def margin(self, q_deg):
        """Smallest distance (deg) of any joint to its limit, and which joint (1-6)."""
        joints = np.asarray(q_deg, float)
        values = np.minimum(self.limits[:, 1]-joints, joints-self.limits[:, 0])
        return float(values.min()), int(np.argmin(values))+1

    def sigma_min(self, q_deg=None):
        """Smallest singular value of the Jacobian; near 0 means near a singularity."""
        return float(np.linalg.svd(self.jacobian(q_deg), compute_uv=False)[-1])

    def ik(self, seed_deg, xyz, rotation, *, iterations=150, tolerance=1e-6):
        """Joint-limit-clamped damped least squares with a proper SO(3) error."""
        low, high = np.radians(self.limits[:, 0])+1e-3, np.radians(self.limits[:, 1])-1e-3
        joints = np.clip(np.radians(wrap_deg(seed_deg)), low, high)
        error, best, since = np.inf, np.inf, 0
        # Iterate: measure the pose error, take a damped step towards the target.
        for _ in range(iterations):
            position, current = self.fk(np.degrees(joints))
            e = np.concatenate([np.asarray(xyz)-position, rotation_log(rotation @ current.T)])
            error = float(np.linalg.norm(e[:3])+np.linalg.norm(e[3:]))
            # Converged.
            if error < tolerance:
                break
            # Track progress; give up after 15 steps without a 1% improvement.
            if error < .99*best:
                best, since = error, 0
            else:
                since += 1
                if since >= 15:
                    break  # stalled (typically pinned on a joint limit); try another seed
            jacobian_matrix = self.jacobian()
            step = jacobian_matrix.T @ np.linalg.solve(jacobian_matrix @ jacobian_matrix.T+1e-4*np.eye(6), e)
            norm = np.linalg.norm(step)
            # Limit each step to 0.25 rad so the solver does not jump between arm configurations.
            if norm > .25:
                step *= .25/norm
            joints = np.clip(joints+step, low, high)
        return np.degrees(joints), error


def _has_body(model, name):
    """True if the MuJoCo model has a body with this name."""
    try:
        model.body(name)
        return True
    except KeyError:
        return False


# Starting guesses for IK, covering the arm's different configurations (elbow/wrist flips).
DEFAULT_SEEDS_DEG = ([0, -20, 80, -90, -70, -75], [0, 20, 110, 90, 70, 0], [0, -30, -100, 90, -60, 0],
                     [0, 30, 100, 0, -70, 0], [0, -40, 80, 0, 70, 0], [0, 15, 130, -90, 60, 90],
                     [0, -15, -130, 90, -60, -90])


def _segment_points(xyz, rotation, tip_in_tool):
    """Pipette body = straight line along tool Z through the tip (side mount allowed):
    tool origin, pipette at tool-origin level, pipette midpoint, tip."""
    tip = np.asarray(tip_in_tool, float)
    return [("tool_origin", xyz), ("pipette_at_tool_level", xyz+rotation @ np.r_[tip[:2], 0.]),
            ("pipette_mid", xyz+rotation @ np.r_[tip[:2], tip[2]/2]), ("tip", xyz+rotation @ tip)]


def _clearance(points, zones):
    """Minimum signed clearance of pipette points against zones (cylinders/floor)."""
    worst = (np.inf, None)
    # For each pipette point, find the highest floor it must stay above.
    for name, point in points:
        required = zones["floor_z_m"]
        # Inside a keep-out cylinder, the point must also stay above that cylinder's height.
        for zone in zones["keep_above"]:
            if np.linalg.norm(point[:2]-zone["center_xy_m"]) <= zone["radius_m"]:
                required = max(required, zone["min_z_m"])
        value = float(point[2]-required)
        # Keep the point with the least clearance (negative = collision).
        if value < worst[0]:
            worst = (value, name)
    return worst


def check_joint_move(model, start_deg, goal_deg, tip_in_tool, zones, *, step_deg=1.):
    """Synchronised linear joint interpolation (Kortex ReachJointAngles model)."""
    start, goal = np.asarray(start_deg, float), np.asarray(goal_deg, float)
    count = max(10, int(np.max(np.abs(goal-start))/step_deg))
    xyz, rotation = model.fk(start)
    start_clear, _ = _clearance(_segment_points(xyz, rotation, tip_in_tool), zones)
    # If the move starts slightly inside a zone, allow that much (minus 3 mm) so it can leave.
    allowance = min(0., start_clear-.003)
    worst = dict(clearance_m=np.inf)
    min_margin, min_sigma, min_body = np.inf, np.inf, np.inf
    # Sample the joint-space move about every 1 deg and keep the worst values seen.
    for i in range(count+1):
        joints = start+(goal-start)*i/count
        xyz, rotation = model.fk(joints)
        value, name = _clearance(_segment_points(xyz, rotation, tip_in_tool), zones)
        if value-allowance < worst["clearance_m"]:
            worst = dict(clearance_m=float(value-allowance), point=name, fraction=i/count, joints_deg=joints.tolist(),
                         tool_xyz_m=xyz.tolist())
        min_margin = min(min_margin, model.margin(joints)[0])
        min_sigma = min(min_sigma, model.sigma_min())
        min_body = min([min_body]+model.body_heights())
    return dict(kind="joint", start_deg=start.tolist(), goal_deg=goal.tolist(), samples=count+1,
                worst_clearance=worst, min_joint_margin_deg=float(min_margin), min_sigma=float(min_sigma),
                min_arm_body_z_m=float(min_body), max_joint_travel_deg=float(np.max(np.abs(goal-start))))


def check_cartesian_move(model, start_deg, start_xyz, end_xyz, rotation, tip_in_tool, zones, *, step_m=.001,
                         max_joint_step_deg=2.):
    """Straight-line constant-orientation tool move (Kortex Cartesian action model)."""
    joints = np.asarray(start_deg, float)
    start_xyz, end_xyz = np.asarray(start_xyz, float), np.asarray(end_xyz, float)
    count = max(2, int(np.linalg.norm(end_xyz-start_xyz)/step_m))
    worst = dict(clearance_m=np.inf)
    min_margin, min_sigma, max_step = np.inf, np.inf, 0.
    # Step along the straight line (1 mm by default), solving IK from the previous solution.
    for i in range(1, count+1):
        target = start_xyz+(end_xyz-start_xyz)*i/count
        new, error = model.ik(joints, target, rotation, iterations=60)
        # IK failure means the line cannot be followed.
        if error > 1e-4:
            return dict(kind="cartesian", ok=False, reason=f"IK lost at {i}/{count}", end_deg=None)
        max_step = max(max_step, float(np.max(np.abs(new-joints))))
        joints = new
        xyz, actual = model.fk(joints)
        value, name = _clearance(_segment_points(xyz, actual, tip_in_tool), zones)
        if value < worst["clearance_m"]:
            worst = dict(clearance_m=value, point=name, fraction=i/count, tool_xyz_m=xyz.tolist())
        min_margin = min(min_margin, model.margin(joints)[0])
        min_sigma = min(min_sigma, model.sigma_min())
    # A large joint jump between neighbouring samples means the arm would flip configuration.
    ok = max_step <= max_joint_step_deg
    return dict(kind="cartesian", ok=ok, reason=None if ok else f"joint branch jump {max_step:.2f} deg per {step_m*1000:g} mm",
                start_xyz_m=start_xyz.tolist(), end_xyz_m=end_xyz.tolist(), end_deg=joints.tolist(), samples=count,
                worst_clearance=worst, min_joint_margin_deg=float(min_margin), min_sigma=float(min_sigma),
                max_joint_step_deg=max_step)


def collision_zones(rim_base_m, settings, side_rack_level=None):
    """Conservative keep-above cylinders: around the rack (or target) and the floor."""
    c = settings["collision"]
    rim = np.asarray(rim_base_m, float)
    # Centre the rack zone on the side-camera rack estimate if available, else on the target.
    center = (np.asarray(side_rack_level, float)[:2, 3] if side_rack_level is not None else rim[:2])
    return dict(floor_z_m=float(settings["plate_top_base_z_m"]+c["floor_margin_m"]),
                keep_above=[dict(name="rack_footprint", center_xy_m=center.tolist(),
                                 radius_m=float(c["rack_footprint_radius_m"]+(0 if side_rack_level is not None else c["unknown_rack_extra_radius_m"])),
                                 min_z_m=float(rim[2]+c["rim_margin_m"]))])


def plan_top_grasp_hover(model, current_joints_deg, rim_base_m, tip_in_tool_m, settings, *, side_rack_level=None,
                         extra_keep_above=None):
    """Joint move to a vertical pre-hover above the opening, then a vertical descent to hover.

    Returns the best plan (least joint travel among plans that pass all checks)
    plus every evaluated candidate for review. Raises if none passes.
    """
    hover = settings["hover"]
    limits = settings["limits"]
    # Config sanity checks.
    if hover["clearance_above_rim_mm"] < hover["minimum_clearance_mm"]:
        raise ValueError("Hover clearance below the configured minimum")
    if hover["transit_clearance_above_rim_mm"] < hover["clearance_above_rim_mm"]:
        raise ValueError("Transit clearance must be at least the hover clearance")
    rim = np.asarray(rim_base_m, float)
    tip_in_tool = np.asarray(tip_in_tool_m, float)
    current = wrap_deg(current_joints_deg)
    tip_hover = rim+[0, 0, hover["clearance_above_rim_mm"]/1000]
    zones = collision_zones(rim, settings, side_rack_level)
    # Extra obstacles (e.g. the source rack when moving to the dish) are never relaxed
    # for the final descent.
    zones["keep_above"] += [dict(zone, relax_for_final_descent=False) for zone in (extra_keep_above or [])]
    yaws = np.arange(*settings["tool"]["yaw_search_deg"])
    allowed = settings["tool"].get("allowed_yaw_deg")
    # Optionally restrict the tool headings tried (e.g. to keep the cable on one side).
    if allowed:
        yaws = [y for y in yaws if any(abs(float(wrap_deg(y-a["center"]))) <= a["half_width"] for a in allowed)]
    current_xyz, current_rotation = model.fk(current)
    seeds = [current]+[np.asarray(s, float) for s in DEFAULT_SEEDS_DEG]
    # Prefer the configured transit height; fall back toward hover height when
    # the vertical tool cannot reach that high above this XY (workspace edge).
    transit_options = np.arange(hover["transit_clearance_above_rim_mm"], hover["clearance_above_rim_mm"]-1e-9,
                                -hover.get("transit_fallback_step_mm", 10.))
    candidates, evaluated, best, tip_transit = [], [], None, None
    # Try transit heights from highest to lowest until one gives a passing plan.
    for transit_mm in transit_options:
        tip_transit = rim+[0, 0, transit_mm/1000]
        candidates = []
        branches = []  # solutions of the previous yaw: warm starts (a yaw step is ~a J6 step)
        # For every tool heading, find all distinct IK solutions (arm configurations).
        for yaw in yaws:
            rotation = vertical_rotation(yaw)
            transit_tool = tool_position_for_tip(tip_transit, rotation, tip_in_tool)
            hover_tool = tool_position_for_tip(tip_hover, rotation, tip_in_tool)
            found = []
            step = settings["tool"]["yaw_search_deg"][2]
            # Seed from the previous heading's solutions (fast), or from all default seeds at first.
            trials = ([(b+[0, 0, 0, 0, 0, s*step], 40) for b in branches for s in (1, -1)]+[(current, 150)]
                      if branches else [(s, 150) for s in seeds])
            for seed, iterations in trials:
                joints, error = model.ik(seed, transit_tool, rotation, iterations=iterations)
                # Keep converged solutions that differ from those already found.
                if error < 1e-5 and not any(np.max(np.abs(joints-previous)) < 2 for previous in found):
                    found.append(joints)
            branches = found
            for joints in found:
                candidates.append(dict(yaw_deg=float(yaw), transit_deg=joints, transit_tool_m=transit_tool,
                                       hover_tool_m=hover_tool, rotation=rotation, transit_clearance_mm=float(transit_mm),
                                       travel=float(np.max(np.abs(joints-current)))))
        # Check the candidates needing the least joint travel first; take the first that passes.
        candidates.sort(key=lambda c: c["travel"])
        for candidate in candidates[:settings["planner"]["max_full_checks"]]:
            result = _evaluate(model, current, current_xyz, current_rotation, candidate, tip_in_tool, zones, limits,
                               settings)
            result["transit_clearance_above_rim_mm"] = candidate["transit_clearance_mm"]
            evaluated.append(result)
            if result["passes"]:
                best = result
                break
        if best is not None:
            break
    summary = dict(candidates_considered=len(candidates), evaluated=evaluated)
    # Nothing passed: explain why, listing every rejection reason.
    if best is None:
        reasons = sorted({r for e in evaluated for r in e["rejections"]})
        # No IK solution at all: report how high a vertical tool can reach at this spot.
        if not evaluated:
            reach = max_vertical_tool_z(model, tip_hover[:2], seeds)
            needed = float(tool_position_for_tip(tip_hover, vertical_rotation(0), tip_in_tool)[2])
            reasons = [f"no vertical IK solution even at hover height (needs tool Z {needed*1000:.0f} mm; "
                       + ("not reachable vertically at this XY" if reach is None else
                          f"max reachable vertical tool Z here is ~{reach*1000:.0f} mm")
                       + "). Move the rack closer to the robot or shorten the pipette protrusion"]
            summary["max_vertical_tool_z_m"] = reach
        raise PlanningError("No top-grasp hover plan passed the checks: " + "; ".join(reasons), summary)
    orientation = vertical_orientation(best["yaw_deg"])
    best.update(start_joints_deg=current.tolist(), tip_transit_m=tip_transit.tolist(), tip_hover_m=tip_hover.tolist(), rim_base_m=rim.tolist(),
                tool_orientation_kortex_deg=orientation, collision_zones=zones,
                transit_tool_pose=dict(zip(POSE_KEYS[:3], best["transit_tool_m"]), **orientation),
                hover_tool_pose=dict(zip(POSE_KEYS[:3], best["hover_tool_m"]), **orientation))
    return best, summary


def max_vertical_tool_z(model, xy, seeds, *, low=.05, high=.80, tolerance=.005):
    """Highest vertical-tool origin Z reachable above base XY (bisection; diagnostic only)."""
    def reachable(z):
        """True if any heading and seed gives a vertical IK solution at height z."""
        for yaw in (0, 90, 180, -90):
            for seed in seeds:
                if model.ik(seed, [xy[0], xy[1], z], vertical_rotation(yaw), iterations=200)[1] < 1e-5:
                    return True
        return False
    # Not reachable even at the lowest height: give up.
    if not reachable(low):
        return None
    # Bisection: halve the interval until it is within the tolerance.
    while high-low > tolerance:
        middle = (low+high)/2
        low, high = (middle, high) if reachable(middle) else (low, middle)
    return float(low)


class PlanningError(ValueError):
    """No plan passed; carries the summary of every candidate evaluated."""

    def __init__(self, message, summary):
        super().__init__(message)
        self.summary = summary


def _evaluate(model, current, current_xyz, current_rotation, candidate, tip_in_tool, zones, limits, settings):
    """Fully check one candidate plan (optional lift, joint move, vertical descent) and list
    every reason it fails; it passes only if that list is empty."""
    transit_tool, hover_tool, rotation = candidate["transit_tool_m"], candidate["hover_tool_m"], candidate["rotation"]
    rejections = []
    stages = []
    lift_variants = [None]
    lift_z = max(float(current_xyz[2]), float(transit_tool[2]))
    # If the arm starts below the transit height, also try lifting straight up first.
    if lift_z-current_xyz[2] > .002:
        lift_variants.append(lift_z)
    chosen = None
    # Try without a lift, then with one; keep the first whose joint move stays clear.
    for lift in lift_variants:
        stages = []
        start = current
        if lift is not None:
            up = current_xyz.copy()
            up[2] = lift
            lift_stage = check_cartesian_move(model, current, current_xyz, up, current_rotation, tip_in_tool, zones)
            lift_stage["name"] = "lift_at_current_orientation"
            stages.append(lift_stage)
            # The lift itself failed: try the next variant.
            if not lift_stage["ok"]:
                continue
            start = np.asarray(lift_stage["end_deg"])
        joint = check_joint_move(model, start, candidate["transit_deg"], tip_in_tool, zones)
        joint["name"] = "joint_move_to_vertical_prehover"
        stages.append(joint)
        if joint["worst_clearance"]["clearance_m"] >= 0:
            chosen = stages
            break
    if chosen is None:
        rejections.append("joint move brings the pipette below the rack/floor keep-out")
        chosen = stages
    # Only the final vertical descent may go below the general rim keep-out, down to
    # final_descent_rim_margin_m (must stay below the hover clearance).
    final_margin = settings["collision"].get("final_descent_rim_margin_m", settings["collision"]["rim_margin_m"])
    descent_zones = dict(zones, keep_above=[dict(z, min_z_m=z["min_z_m"]-settings["collision"]["rim_margin_m"]+final_margin)
                                            if z.get("relax_for_final_descent", True) else z
                                            for z in zones["keep_above"]])
    descent = check_cartesian_move(model, candidate["transit_deg"], transit_tool, hover_tool, rotation, tip_in_tool,
                                   descent_zones)
    descent["name"] = "vertical_descent_to_hover"
    chosen = chosen+[descent]
    if not descent["ok"]:
        rejections.append(f"vertical descent: {descent['reason']}")
    else:
        # The hover point itself must be outside every keep-out zone.
        if descent["worst_clearance"]["clearance_m"] < -1e-9:
            rejections.append("hover point is inside the rack keep-out (increase clearance)")
    checked = [s for s in chosen if s.get("min_joint_margin_deg") is not None]
    if not checked:
        rejections.append("no stage could be checked (lift/descent IK failed)")
    margin = min((s["min_joint_margin_deg"] for s in checked), default=-np.inf)
    sigma = min((s["min_sigma"] for s in checked), default=0.)
    final = descent.get("end_deg") or candidate["transit_deg"]
    # Whole-route limits: joint-limit margin, distance from singularities, wrist bend, floor.
    if margin < limits["min_joint_margin_deg"]:
        rejections.append(f"joint-limit margin {margin:.1f} < {limits['min_joint_margin_deg']} deg")
    if sigma < limits["min_jacobian_sigma"]:
        rejections.append(f"near singular (sigma_min {sigma:.4f} < {limits['min_jacobian_sigma']})")
    wrist = min(abs(float(candidate["transit_deg"][4])), abs(float(final[4])))
    if wrist < limits["min_wrist_bend_deg"]:
        rejections.append(f"wrist singularity |J5| {wrist:.1f} < {limits['min_wrist_bend_deg']} deg")
    bodies = [s.get("min_arm_body_z_m") for s in chosen if s.get("min_arm_body_z_m") is not None]
    if bodies and min(bodies) < zones["floor_z_m"]:
        rejections.append("an arm link passes below the floor keep-out")
    return dict(yaw_deg=candidate["yaw_deg"], transit_joints_deg=np.asarray(candidate["transit_deg"]).tolist(),
                hover_joints_deg=None if descent.get("end_deg") is None else list(descent["end_deg"]),
                transit_tool_m=np.asarray(transit_tool).tolist(), hover_tool_m=np.asarray(hover_tool).tolist(),
                max_joint_travel_deg=candidate["travel"], min_joint_margin_deg=margin, min_sigma=sigma,
                min_wrist_bend_deg=wrist, stages=chosen, rejections=rejections, passes=not rejections)
