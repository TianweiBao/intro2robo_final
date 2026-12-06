"""Publish a full 6DOF rack-pose record from image estimates and explicit calibration.

No simulator imports, scene state, plane/height constraints, or truth-based pose
selection. Publication here means local structured data, not robot commands.
"""
from __future__ import annotations

import copy

import cv2
import numpy as np

from .coordinate_frames import camera_frame_name, camera_mount_transform, rack_opening_transforms
from .labware_pose import annotate_frames, estimate_from_detections, rotation_error_deg
from .transforms import RigidTransform


def describe_pose(T_A_from_B):
    """Matrix is authoritative; quaternion is xyzw and translation is in meters."""
    matrix = T_A_from_B.matrix
    rvec, _ = cv2.Rodrigues(matrix[:3, :3])
    angle = float(np.linalg.norm(rvec))
    xyz = rvec.ravel() / angle * np.sin(angle / 2) if angle > 1e-12 else np.zeros(3)
    return dict(**T_A_from_B.to_dict(), translation_m=matrix[:3, 3].tolist(),
                quaternion_xyzw=[*xyz.tolist(), float(np.cos(angle / 2))],
                axes_in_parent={axis: matrix[:3, index].tolist() for index, axis in enumerate("xyz")})


def rack_pose_publication(prediction, calibration, geometry, *, sequence, timestamp_s):
    """Build a fresh record. Read only camera estimates, raw corners and fixed mounts.

    Legacy base poses and evaluation_only fields in prediction are never read.
    All planar raw branches remain visible; an independent single-tag fit may
    reject ambiguity. Reconstructed tag poses are labeled as joint-fit products.
    """
    if camera_frame_name(calibration) != "side_camera":
        raise ValueError("This rack-pose publisher requires a side_camera exposure")
    if (timestamp_s is not None and not np.isfinite(timestamp_s)) or not isinstance(sequence, int) or sequence < 0:
        raise ValueError("Provide a finite exposure timestamp (or None if unknown) and nonnegative integer sequence")
    estimate = prediction["objects"]["rack"]
    mount = camera_mount_transform(calibration)
    result = dict(schema_version=1, sequence=sequence, timestamp_s=float(timestamp_s) if timestamp_s is not None else None,
                  timestamp_convention=("caller-provided exposure time; simulation CLI uses process-local monotonic seconds"
                                        if timestamp_s is not None else "capture time unknown; do not use for robot-state synchronization"),
                  requested_frame_id="base", frame_id=None, child_frame_id="rack", observation_frame="side_camera",
                  pose_model="full_6dof_unconstrained", units="meters",
                  publication_status="unavailable", estimator_status=estimate["status"],
                  accuracy_status="not_evaluated", robot_motion_authorized=False,
                  calibration_scope=calibration.get("scope", "unspecified"),
                  calibration_provenance=calibration.get("provenance", "user supplied"),
                  geometry_sources_sha256=geometry.get("sources_sha256", {}),
                  camera_intrinsics={key: copy.deepcopy(calibration[key]) for key in
                                     ("image_size_px", "camera_matrix", "distortion_coefficients")},
                  pose_policy=copy.deepcopy(prediction["pose_policy"]),
                  contributing_ids=list(estimate["contributing_ids"]), flags=list(estimate["flags"]),
                  rejected_tags=copy.deepcopy(estimate["rejected_tags"]),
                  reprojection_rmse_px=estimate["reprojection_rmse_px"],
                  T_base_from_side_camera=describe_pose(mount) if mount else None,
                  T_side_camera_from_rack=None, T_base_from_rack=None,
                  per_tag={}, reconstructed_tags_from_final_fit={}, openings={})
    final = None
    if estimate["valid"]:
        final = RigidTransform("side_camera", "rack", estimate["T_camera_from_object"])
        result["T_side_camera_from_rack"] = describe_pose(final)
        result["T_base_from_rack"] = describe_pose(mount @ final) if mount else None
        result["publication_status"] = "published" if mount else "camera_pose_only"
        result["frame_id"] = "base" if mount else "side_camera"
        for name, rack_from_tube in rack_opening_transforms().items():
            camera_from_tube = final @ rack_from_tube
            base_from_tube = mount @ camera_from_tube if mount else None
            result["openings"][rack_from_tube.from_frame] = dict(
                **{name: describe_pose(rack_from_tube), camera_from_tube.name: describe_pose(camera_from_tube)},
                **({base_from_tube.name: describe_pose(base_from_tube)} if base_from_tube else {}),
                occupancy="unknown", color=None, plane="rack top Z=0; excludes provisional tube lip height")
    elif estimate["status"] == "ambiguous":
        result["publication_status"] = "ambiguous"

    model = {m["id"]: m for m in geometry["objects"]["rack"]["markers"]}
    detections = prediction["pixel_detection"]["detections"]
    for identifier, marker in model.items():
        key = str(identifier)
        raw = estimate["tag_pose_candidates_camera"].get(key)
        if raw is None:
            continue
        tag_frame = f"tag_{identifier}"
        rack_from_tag = RigidTransform("rack", tag_frame, marker["T_object_from_marker"])
        entry = dict(T_rack_from_tag=describe_pose(rack_from_tag), raw_branches=[],
                     dictionary=marker["dictionary"], marker_length_m=marker["marker_length_m"],
                     source="independent image-corner IPPE branches; not reconstructed from final rack fit")
        observed = [d for d in detections if d["id"] == identifier]
        entry["observed_corners_px"] = copy.deepcopy(observed[0]["corners_px"]) if len(observed) == 1 else None
        for index, candidate in enumerate(raw):
            camera_from_tag = RigidTransform("side_camera", tag_frame, candidate["T_camera_from_marker"])
            camera_from_rack = camera_from_tag @ rack_from_tag.inverse()
            entry["raw_branches"].append(dict(
                branch=index, tag_reprojection_rmse_px=candidate["reprojection_rmse_px"],
                T_side_camera_from_tag=describe_pose(camera_from_tag),
                T_side_camera_from_rack=describe_pose(camera_from_rack),
                T_base_from_rack=describe_pose(mount @ camera_from_rack) if mount else None))
        single = estimate_from_detections(observed, calibration,
                                          geometry, prediction["pose_policy"])["objects"]["rack"]
        independent = dict(status=single["status"], valid=single["valid"],
                           reprojection_rmse_px=single["reprojection_rmse_px"],
                           T_side_camera_from_rack=None, T_base_from_rack=None)
        if single["valid"]:
            single_pose = RigidTransform("side_camera", "rack", single["T_camera_from_object"])
            independent.update(T_side_camera_from_rack=describe_pose(single_pose),
                               T_base_from_rack=describe_pose(mount @ single_pose) if mount else None)
            if final is not None:
                independent["difference_from_final_fit"] = dict(
                    translation_mm=float(np.linalg.norm(single_pose.matrix[:3, 3] - final.matrix[:3, 3]) * 1000),
                    rotation_deg=rotation_error_deg(single_pose.matrix, final.matrix))
        entry["independent_single_tag_fit"] = independent
        result["per_tag"][key] = entry
        if final is not None and identifier in estimate["contributing_ids"]:
            result["reconstructed_tags_from_final_fit"][key] = dict(
                source="final rack pose @ fixed rack-to-tag mount; not an independent tag estimate",
                T_side_camera_from_tag=describe_pose(final @ rack_from_tag))
    return result


def annotate_rack_publication(rgb, prediction, publication, calibration):
    """Image-estimated rack axes and top-plane openings; numeric base pose below."""
    display = copy.deepcopy(prediction)
    display["objects"] = {"rack": display["objects"]["rack"]}
    for index in range(1, 5):
        opening = publication["openings"].get(f"tube_{index}")
        if opening:
            display["objects"]["rack"]["slots"][f"slot_{index}"]["candidate_rim_center_camera_m"] = opening[f"T_side_camera_from_tube_{index}"]["translation_m"]
    annotated = annotate_frames(rgb, display, calibration)
    pose = publication["T_base_from_rack"]
    xyz = (np.array(pose["translation_m"]) * 1000).round(2).tolist() if pose else "unavailable"
    lines = [f"Rack publication: {publication['publication_status']} | base XYZ {xyz} mm | full 6DOF",
             "S1-S4: modeled opening centers at rack Z=0 | accuracy not evaluated at runtime | no motion"]
    panel = np.full((62, rgb.shape[1], 3), 25, np.uint8)
    for index, line in enumerate(lines):
        cv2.putText(panel, line, (10, 24 + index * 25), cv2.FONT_HERSHEY_SIMPLEX, .47, (240, 240, 240), 1, cv2.LINE_AA)
    return np.vstack((annotated, panel))
