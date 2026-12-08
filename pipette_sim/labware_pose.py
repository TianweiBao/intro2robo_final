"""RGB -> tag poses -> independent object poses -> modeled slot positions.

Inputs are pixels, explicit camera calibration, fixed model geometry, and policy.
No simulator imports, scene transforms, masks, depth, or world-up assumptions.
T_camera_from_object follows OpenCV optical (+X right, +Y down, +Z forward).
"""
from __future__ import annotations

from collections import Counter
from itertools import combinations
import json
from pathlib import Path

import cv2
import numpy as np

from .aruco_validation import detect_tags
from .object_frames import apply, inverse, square_corners, transform
from .transforms import validate_transform_matrix as validate_transform
from .coordinate_frames import camera_mount_transform, named_labware_transforms

ROOT = Path(__file__).resolve().parent.parent


def load_calibration(path):
    calibration = json.loads(Path(path).read_text(encoding="utf-8"))
    camera_parameters(calibration)
    return calibration


def camera_parameters(calibration):
    if calibration.get("schema_version") != 1:
        raise ValueError("Unsupported camera calibration schema")
    matrix = np.asarray(calibration["camera_matrix"], float)
    distortion = np.asarray(calibration["distortion_coefficients"], float)
    size = calibration["image_size_px"]
    if (matrix.shape != (3, 3) or not np.isfinite(matrix).all() or min(matrix[0, 0], matrix[1, 1]) <= 0
            or not np.allclose(matrix[2], [0, 0, 1]) or matrix[0, 1] != 0 or matrix[1, 0] != 0
            or distortion.ndim != 1 or distortion.size not in (4, 5, 8, 12, 14) or not np.isfinite(distortion).all()
            or len(size) != 2 or any(type(v) is not int or v <= 0 for v in size)):
        raise ValueError("Invalid intrinsics, image size, or distortion coefficients")
    base = camera_mount_transform(calibration)
    return matrix, distortion, base.matrix if base is not None else None


def load_pose_policy(path=None):
    policy = json.loads(Path(path or ROOT / "config" / "aruco_pose.json").read_text(encoding="utf-8"))
    keys = ("min_cell_px", "min_contrast", "max_reprojection_rmse_px", "ambiguity_gap_px",
            "ambiguity_angle_deg", "ambiguity_translation_m", "axis_length_m")
    if policy.get("schema_version") != 1 or any(not np.isfinite(policy[k]) or policy[k] <= 0 for k in keys):
        raise ValueError("Invalid pose policy")
    return policy


def project(points, pose, matrix, distortion):
    rotation, _ = cv2.Rodrigues(np.asarray(pose)[:3, :3])
    pixels, _ = cv2.projectPoints(np.asarray(points, float), rotation, np.asarray(pose)[:3, 3], matrix, distortion)
    return pixels.reshape(-1, 2)


def rotation_error_deg(first, second):
    relative = np.asarray(first)[:3, :3].T @ np.asarray(second)[:3, :3]
    return float(np.degrees(np.arccos(np.clip((np.trace(relative) - 1) / 2, -1, 1))))


def marker_pose_candidates(points, length, matrix, distortion):
    local = square_corners(length)
    result = cv2.solvePnPGeneric(local, np.ascontiguousarray(points, dtype=float), matrix, distortion,
                                 flags=cv2.SOLVEPNP_IPPE_SQUARE)
    poses = []
    for rvec, tvec in zip(result[1], result[2]):
        rotation, _ = cv2.Rodrigues(rvec)
        pose = transform(rotation, tvec.ravel())
        # All corners in front of camera and printed face toward camera.
        if (apply(pose, local)[:, 2] <= 0).any() or np.dot(rotation[:, 2], tvec.ravel()) >= 0:
            continue
        error = float(np.sqrt(np.mean(np.sum((project(local, pose, matrix, distortion) - points)**2, axis=1))))
        poses.append(dict(T_camera_from_marker=pose.tolist(), reprojection_rmse_px=error))
    return sorted(poses, key=lambda p: p["reprojection_rmse_px"])


def _fit_object(records, matrix, distortion, policy):
    """Joint fits use all available corners; whole-marker consensus rejects outliers."""
    hypotheses = []
    minimum = 1 if len(records) == 1 else 2
    for size in range(len(records), minimum - 1, -1):
        for subset in combinations(records, size):
            points = np.ascontiguousarray(np.concatenate([r["model"]["corners_object_m"] for r in subset]), dtype=float)
            pixels = np.ascontiguousarray(np.concatenate([r["detection"]["corners_px"] for r in subset]), dtype=float)
            for record in subset:
                object_from_marker = np.asarray(record["model"]["T_object_from_marker"])
                for candidate in record["candidates"]:
                    seed = np.asarray(candidate["T_camera_from_marker"]) @ inverse(object_from_marker)
                    rvec, _ = cv2.Rodrigues(seed[:3, :3])
                    try:
                        rvec, tvec = cv2.solvePnPRefineLM(points, pixels, matrix, distortion, rvec, seed[:3, 3].reshape(3, 1).copy())
                    except cv2.error:
                        continue
                    rotation, _ = cv2.Rodrigues(rvec)
                    pose = transform(rotation, tvec.ravel())
                    if not np.isfinite(pose).all():
                        continue
                    inliers, errors = [], {}
                    for other in records:
                        corners = np.array(other["model"]["corners_object_m"])
                        marker_pose = pose @ np.asarray(other["model"]["T_object_from_marker"])
                        if (apply(pose, corners)[:, 2] <= 0).any() or np.dot(marker_pose[:3, 2], marker_pose[:3, 3]) >= 0:
                            continue
                        residual = project(corners, pose, matrix, distortion) - other["detection"]["corners_px"]
                        error = float(np.sqrt(np.mean(np.sum(residual**2, axis=1))))
                        errors[other["model"]["id"]] = error
                        if error <= policy["max_reprojection_rmse_px"]:
                            inliers.append(other["model"]["id"])
                    # A candidate must fit every marker used in its joint optimization.
                    if len(inliers) < minimum or any(r["model"]["id"] not in inliers for r in subset):
                        continue
                    rmse = float(np.sqrt(np.mean([errors[i]**2 for i in inliers])))
                    hypotheses.append(dict(pose=pose, ids=sorted(inliers), rmse=rmse, errors=errors))
        if hypotheses and max(len(h["ids"]) for h in hypotheses) == len(records):
            break
    if not hypotheses:
        return None, "inconsistent_tags" if len(records) > 1 else "reprojection_rejected", []
    hypotheses.sort(key=lambda p: (-len(p["ids"]), p["rmse"]))
    best = hypotheses[0]
    alternatives = []
    for other in hypotheses[1:]:
        if len(other["ids"]) != len(best["ids"]) or other["rmse"] - best["rmse"] > policy["ambiguity_gap_px"]:
            continue
        angle = rotation_error_deg(best["pose"], other["pose"])
        position = float(np.linalg.norm(best["pose"][:3, 3] - other["pose"][:3, 3]))
        if angle > policy["ambiguity_angle_deg"] or position > policy["ambiguity_translation_m"]:
            alternatives.append(dict(T_camera_from_object=other["pose"].tolist(), reprojection_rmse_px=other["rmse"]))
            break
    if alternatives:
        alternatives.insert(0, dict(T_camera_from_object=best["pose"].tolist(), reprojection_rmse_px=best["rmse"]))
        return None, "ambiguous", alternatives
    return best, "ok_multi_tag" if len(best["ids"]) >= 2 else "ok_single_tag", []


def estimate_from_detections(pixel_detections, calibration, geometry, policy=None):
    """Pose stage accepts measured corners; no expected image locations or scene data."""
    policy = policy or load_pose_policy()
    matrix, distortion, base_from_camera = camera_parameters(calibration)
    counts = Counter(d["id"] for d in pixel_detections)
    objects = {}
    for name, model in geometry["objects"].items():
        models = {m["id"]: m for m in model["markers"]}
        records, rejected, tag_candidates = [], {}, {}
        duplicate = any(counts[i] > 1 for i in models)
        for detection in pixel_detections:
            identifier = detection["id"]
            if identifier not in models:
                continue
            # Upright is an image presentation check, not a geometric pose prior.
            checks = detection["checks"]
            reasons = [k for k in ("full_tile_inside_image", "sufficient_cell_pixels", "sufficient_contrast", "canonical_cells_match") if not checks[k]]
            if reasons or counts[identifier] > 1:
                rejected[str(identifier)] = reasons + (["duplicate_id"] if counts[identifier] > 1 else [])
                continue
            marker = models[identifier]
            candidates = marker_pose_candidates(detection["corners_px"], marker["marker_length_m"], matrix, distortion)
            tag_candidates[str(identifier)] = candidates
            if candidates:
                records.append(dict(model=marker, detection=detection, candidates=candidates))
            else:
                rejected[str(identifier)] = ["no_front_facing_pose"]
        best, status, alternatives = (None, "duplicate_id", []) if duplicate else _fit_object(records, matrix, distortion, policy) if records else (None, "no_usable_tags", [])
        result = dict(frame_name=model["frame_name"], valid=best is not None, status=status,
                      contributing_ids=best["ids"] if best else [], rejected_tags=rejected,
                      tag_pose_candidates_camera=tag_candidates, ambiguity_candidates=alternatives,
                      T_camera_from_object=None, T_base_from_object=None, reprojection_rmse_px=None,
                      flags=[], slots={})
        if best:
            pose = best["pose"]
            result.update(T_camera_from_object=pose.tolist(),
                          T_base_from_object=(base_from_camera @ pose).tolist() if base_from_camera is not None else None,
                          reprojection_rmse_px=best["rmse"], per_tag_rmse_px=best["errors"],
                          tag_poses_camera={str(i): (pose @ np.asarray(models[i]["T_object_from_marker"])).tolist() for i in best["ids"]})
            if len(best["ids"]) == 1:
                result["flags"].append("single_tag_lower_constraint")
            if any(r["detection"]["min_cell_px"] < 4 for r in records if r["model"]["id"] in best["ids"]):
                result["flags"].append("below_4px_cell_validation_threshold")
            if base_from_camera is None:
                result["flags"].append("robot_base_calibration_unavailable")
            for identifier in models:
                if counts[identifier] and identifier not in best["ids"] and str(identifier) not in rejected:
                    rejected[str(identifier)] = ["joint_fit_outlier"]
            for slot, description in model.get("slots", {}).items():
                point = np.asarray(description["rim_center_object_m"])
                camera_point = apply(pose, point)
                result["slots"][slot] = dict(candidate_rim_center_camera_m=camera_point.tolist(),
                                            candidate_rim_center_base_m=apply(base_from_camera, camera_point).tolist() if base_from_camera is not None else None,
                                            opening_center_camera_m=apply(pose, description["opening_center_object_m"]).tolist(),
                                            occupancy="unknown", color=None, source="model_slot_projection; not a detected occupied tube")
        objects[name] = result
    result = dict(schema_version=1, calibration_scope=calibration.get("scope", "unspecified"),
                geometry_sources_sha256=geometry.get("sources_sha256", {}),
                calibration_provenance=calibration.get("provenance", "user supplied"),
                coordinate_convention="T_A_from_B; meters; OpenCV camera +X right +Y down +Z forward",
                base_positions_available=base_from_camera is not None,
                robot_motion_authorized=False, pose_policy=policy,
                detected_ids=[d["id"] for d in pixel_detections], objects=objects)
    # New explicit names coexist with legacy object/rim fields; opening Z is 0.
    result["frame_transforms"] = named_labware_transforms(result, calibration)
    return result


def estimate_labware(rgb, calibration, geometry, policy=None):
    policy = policy or load_pose_policy()
    if list(rgb.shape[1::-1]) != calibration["image_size_px"]:
        raise ValueError("Image resolution does not match calibration; supply matching intrinsics")
    detected = detect_tags(rgb, geometry["dictionary"], policy["min_cell_px"], policy["min_contrast"])
    result = estimate_from_detections(detected["detections"], calibration, geometry, policy)
    result["pixel_detection"] = detected
    return result


def annotate_frames(rgb, result, calibration):
    """Draw only image-estimated frames, never model/world reference axes."""
    matrix, distortion, _ = camera_parameters(calibration)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    length = result["pose_policy"]["axis_length_m"]
    labels = []
    for name, estimate in result["objects"].items():
        ids = estimate["contributing_ids"]
        labels.append(f"{name}: {estimate['status']} IDs={ids}" +
                      (f" RMSE={estimate['reprojection_rmse_px']:.2f}px" if estimate["valid"] else ""))
        if not estimate["valid"]:
            continue
        pose = np.array(estimate["T_camera_from_object"])
        axes = np.array([[0, 0, 0], [length, 0, 0], [0, length, 0], [0, 0, length]])
        if (apply(pose, axes)[:, 2] <= 0).any():
            continue
        points = np.round(project(axes, pose, matrix, distortion)).astype(int)
        origin = tuple(points[0])
        for endpoint, color, label in zip(points[1:], ((0, 0, 255), (0, 220, 0), (255, 80, 0)), "XYZ"):
            cv2.arrowedLine(bgr, origin, tuple(endpoint), color, 2, cv2.LINE_AA, tipLength=.2)
            cv2.putText(bgr, label, tuple(endpoint + [3, -3]), cv2.FONT_HERSHEY_SIMPLEX, .5, color, 2, cv2.LINE_AA)
        cv2.putText(bgr, estimate["frame_name"], tuple(points[0] + [6, 17]), cv2.FONT_HERSHEY_SIMPLEX, .45, (20, 20, 20), 3, cv2.LINE_AA)
        cv2.putText(bgr, estimate["frame_name"], tuple(points[0] + [6, 17]), cv2.FONT_HERSHEY_SIMPLEX, .45, (240, 240, 240), 1, cv2.LINE_AA)
        for slot, candidate in estimate["slots"].items():
            point = candidate["candidate_rim_center_camera_m"]
            if point[2] <= 0:
                continue
            pixel = np.round(project([point], np.eye(4), matrix, distortion)[0]).astype(int)
            if 0 <= pixel[0] < bgr.shape[1] and 0 <= pixel[1] < bgr.shape[0]:
                cv2.circle(bgr, tuple(pixel), 4, (0, 230, 255), 1, cv2.LINE_AA)
                cv2.putText(bgr, slot.replace("slot_", "S"), tuple(pixel + [4, -4]), cv2.FONT_HERSHEY_SIMPLEX, .35, (0, 230, 255), 1)
    labels += ["Axes: X red, Y green, Z blue | S1-S4: model candidates; occupancy/color unknown",
               f"Base calibration: {result['calibration_scope']} | single-tag poses are lower constraint; no motion commands"]
    panel = np.full((24 * len(labels) + 12, bgr.shape[1], 3), 25, np.uint8)
    for index, line in enumerate(labels):
        cv2.putText(panel, line, (10, 24 * (index + 1)), cv2.FONT_HERSHEY_SIMPLEX, .48, (240, 240, 240), 1, cv2.LINE_AA)
    return cv2.cvtColor(np.vstack((bgr, panel)), cv2.COLOR_BGR2RGB)
