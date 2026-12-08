"""Offline wrist-calibration diagnosis. No robot/camera access or promotion.

Uses recorded corners and poses to compare intrinsics, solvers, pose conventions,
linearized PnP uncertainty, gravity/time correlations and held-out bundle fits.
All accuracy numbers are internal consistency, not independent tip metrology.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import subprocess

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from pipette_sim.camera_calibration import board_from_definition, matched_points
from pipette_sim.physical_extrinsics import mean_transform, transform_error
from pipette_sim.transforms import invert_transform_matrix as inverse
from scripts.evaluate_wrist_hand_eye import METHODS, solve, error_summary


def pose_vector(matrix):
    return np.r_[cv2.Rodrigues(matrix[:3, :3])[0].ravel(), matrix[:3, 3]]


def vector_pose(vector):
    result = np.eye(4)
    result[:3, :3] = cv2.Rodrigues(np.asarray(vector[:3], float))[0]
    result[:3, 3] = vector[3:6]
    return result


def project_points(objects, pose, matrix, distortion):
    # Project already-transformed points to avoid Rodrigues' near-zero matrix
    # conversion threshold corrupting finite-difference rotation derivatives.
    camera_points = np.asarray(objects, float) @ pose[:3, :3].T+pose[:3, 3]
    return cv2.projectPoints(camera_points, np.zeros(3), np.zeros(3), matrix, distortion)[0].reshape(-1, 2)


def pnp(objects, pixels, matrix, distortion):
    ok, rotation, translation = cv2.solvePnP(objects, pixels, matrix, distortion, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        raise ValueError("Diagnostic PnP failed")
    pose = vector_pose(np.r_[rotation.ravel(), translation.ravel()])
    if np.any((objects @ pose[:3, :3].T+pose[:3, 3])[:, 2] <= 0):
        raise ValueError("Diagnostic PnP behind camera")
    error = project_points(objects, pose, matrix, distortion)-pixels
    return pose, float(np.sqrt(np.mean(np.sum(error**2, axis=1))))


def pnp_uncertainty(objects, pose, matrix, distortion, rms):
    """Local pixel-noise propagation only: excludes board/lens/robot systematics."""
    columns = []
    for index in range(6):
        delta = np.zeros(6); delta[index] = 1e-5
        versions = []
        for sign in (-1., 1.):
            changed = pose.copy()
            changed[:3, :3] = cv2.Rodrigues(sign*delta[:3])[0] @ pose[:3, :3]
            changed[:3, 3] += sign*delta[3:]
            versions.append(project_points(objects, changed, matrix, distortion).ravel())
        columns.append((versions[1]-versions[0])/(2e-5))
    jacobian = np.asarray(columns).T
    covariance = np.linalg.pinv(jacobian.T @ jacobian, rcond=1e-12)*max(.15, rms/np.sqrt(2))**2
    return {"translation_sigma_norm_mm": float(np.sqrt(np.trace(covariance[3:, 3:]))*1000),
            "rotation_sigma_norm_deg": float(np.degrees(np.sqrt(np.trace(covariance[:3, :3])))),
            "scope": "linearized independent corner noise; does not bound systematic errors"}


def correlation(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return None if np.std(a) < 1e-12 or np.std(b) < 1e-12 else float(np.corrcoef(a, b)[0, 1])


def regression_cv(design, values):
    """Cross-validated predictive association, not evidence of causation."""
    design, values = np.asarray(design, float), np.asarray(values, float)
    residual, baseline = [], []
    for fold in range(5):
        test = np.arange(len(values)) % 5 == fold
        train = ~test
        coefficient = np.linalg.lstsq(design[train], values[train], rcond=None)[0]
        residual.extend((values[test]-design[test] @ coefficient).ravel())
        baseline.extend((values[test]-np.mean(values[train], axis=0)).ravel())
    sse, denominator = np.sum(np.asarray(residual)**2), np.sum(np.asarray(baseline)**2)
    return {"heldout_r2_against_train_mean": float(1-sse/max(denominator, 1e-20)),
            "heldout_rms_mm": float(np.sqrt(np.mean(np.asarray(residual)**2))*1000),
            "scope": "same-session association; gravity, view geometry and time can be confounded"}


def lm_fit(function, initial, scales, bounds, iterations=30):
    """Small bounded finite-difference LM; no additional dependency required."""
    parameters = np.asarray(initial, float).copy()
    scales = np.asarray(scales, float)
    damping, accepted = 1e-3, 0
    for _ in range(iterations):
        residual = function(parameters)
        weights = np.sqrt(np.minimum(1., 2./np.maximum(np.abs(residual), 1e-12)))
        columns = []
        for index, scale in enumerate(scales):
            delta = np.zeros_like(parameters); delta[index] = scale*1e-4
            columns.append((function(parameters+delta)-function(parameters-delta))/(2e-4))
        jacobian = np.asarray(columns).T*weights[:, None]
        weighted = residual*weights
        hessian = jacobian.T @ jacobian
        try:
            step = np.linalg.solve(hessian+damping*np.diag(np.maximum(np.diag(hessian), 1.)), -jacobian.T @ weighted)
        except np.linalg.LinAlgError:
            break
        step /= max(1., np.max(np.abs(step)))
        candidate = np.clip(parameters+scales*step, bounds[0], bounds[1])
        before = np.sum(np.where(np.abs(residual) <= 2., .5*residual**2, 2.*(np.abs(residual)-1.)))
        trial = function(candidate)
        after = np.sum(np.where(np.abs(trial) <= 2., .5*trial**2, 2.*(np.abs(trial)-1.)))
        if after < before:
            parameters = candidate; accepted += 1; damping = max(1e-8, damping/3)
            if np.linalg.norm(scales*step) < 1e-7:
                break
        else:
            damping = min(1e10, damping*10)
    return parameters, accepted


def bundle_check(grippers, objects, pixels, matrix, distortion, *, free_intrinsics=False, iterations=30):
    train = [i for i in range(len(grippers)) if i % 5 != 4]
    test = [i for i in range(len(grippers)) if i % 5 == 4]
    targets = [pnp(o, p, matrix, distortion)[0] for o, p in zip(objects, pixels)]
    x0 = solve([grippers[i] for i in train], [targets[i] for i in train], METHODS["PARK"])
    y0 = mean_transform([grippers[i] @ x0 @ targets[i] for i in train])
    initial = np.r_[pose_vector(x0), pose_vector(y0)]
    scales = [.03]*3+[.01]*3+[.03]*3+[.01]*3
    lower, upper = initial-np.r_[[.8]*3, [.4]*3, [.8]*3, [.4]*3], initial+np.r_[[.8]*3, [.4]*3, [.8]*3, [.4]*3]
    if free_intrinsics:
        initial = np.r_[initial, np.zeros(6)]
        scales += [.03, .03, 10., 10., .05, .05]
        lower = np.r_[lower, [-.25, -.25, -80., -80., -.5, -.5]]
        upper = np.r_[upper, [.25, .25, 80., 80., .5, .5]]

    def unpack(parameters):
        x, y = vector_pose(parameters[:6]), vector_pose(parameters[6:12])
        k, d = matrix.copy(), distortion.copy()
        if free_intrinsics:
            k[0, 0] *= np.exp(parameters[12]); k[1, 1] *= np.exp(parameters[13])
            k[0, 2] += parameters[14]; k[1, 2] += parameters[15]
            d[:2] += parameters[16:18]
        return x, y, k, d

    def residual(parameters, indices=train):
        x, y, k, d = unpack(parameters)
        camera_from_flange = inverse(x)
        return np.concatenate([(project_points(objects[i], camera_from_flange @ inverse(grippers[i]) @ y, k, d)-pixels[i]).ravel() for i in indices])
    fitted, accepted = lm_fit(residual, initial, scales, (lower, upper), iterations)
    x, y, k, d = unpack(fitted)
    return {"train_view_indices": [i+1 for i in train], "diagnostic_holdout_view_indices": [i+1 for i in test],
            "train_corner_rms_px": float(np.sqrt(np.mean(residual(fitted)**2)*2)),
            "heldout_corner_rms_px": float(np.sqrt(np.mean(residual(fitted, test)**2)*2)),
            "accepted_optimizer_steps": accepted, "camera_matrix": k.tolist(), "distortion_coefficients": d.tolist(),
            "optimizer_status": "bounded local diagnostic fit; convergence/global optimum not certified",
            "parameters_near_bound": [int(i) for i in np.flatnonzero(np.minimum(fitted-lower, upper-fitted) < 1e-4)],
            "T_flange_from_camera_diagnostic": x.tolist(), "T_base_from_board_diagnostic": y.tolist(),
            "scope": "diagnostic bundle model; no independent metric validation or active calibration update"}


def evaluate_variant(grippers, targets):
    train = [i for i in range(len(grippers)) if i % 5 != 4]
    test = [i for i in range(len(grippers)) if i % 5 == 4]
    x = solve([grippers[i] for i in train], [targets[i] for i in train], METHODS["PARK"])
    center = mean_transform([grippers[i] @ x @ targets[i] for i in train])
    return {"train": error_summary(center, [grippers[i] @ x @ targets[i] for i in train]),
            "diagnostic_holdout": error_summary(center, [grippers[i] @ x @ targets[i] for i in test])}


def diagnose(manifest_path, *, bundle=True, fk_python=None):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    captures = manifest["captures"]
    calibration_path = ROOT / manifest["camera_intrinsics"]
    calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
    k, d = np.asarray(calibration["camera_matrix"], float), np.asarray(calibration["distortion_coefficients"], float)
    board = board_from_definition(manifest["board_definition"])
    tool_from_flange = inverse(np.asarray(manifest["T_flange_from_kinova_tool"], float))
    tools = [mean_transform([np.asarray(c[f"robot_pose_{when}"]["T_base_from_kinova_tool"]) for when in ("before", "after")]) for c in captures]
    grippers = [t @ tool_from_flange for t in tools]
    stored = [np.asarray(c["T_wrist_camera_from_board"], float) for c in captures]
    objects, pixels = zip(*(matched_points(c["observation"], board) for c in captures))
    result = {"manifest": str(manifest_path), "capture_count": len(captures),
              "intrinsics": str(calibration_path), "intrinsics_hash_matches_capture": hashlib.sha256(calibration_path.read_bytes()).hexdigest() == manifest.get("camera_intrinsics_sha256"),
              "requested_controls": manifest["device_profile"].get("controls", {}),
              "per_capture_control_readbacks_recorded": any("camera_metadata" in c for c in captures),
              "methods": {}, "intrinsic_variants": [], "per_capture": []}
    for name, method in METHODS.items():
        try:
            x = solve(grippers, stored, method)
            reconstructed = [g @ x @ c for g, c in zip(grippers, stored)]
            result["methods"][name] = error_summary(mean_transform(reconstructed), reconstructed)
        except (ValueError, cv2.error, np.linalg.LinAlgError) as exc:
            result["methods"][name] = {"error": str(exc)}
    x = solve(grippers, stored, METHODS["PARK"])
    reconstructed = [g @ x @ c for g, c in zip(grippers, stored)]
    center = mean_transform(reconstructed)
    residuals, gravity = [], []
    for i, (capture, pose, o, p) in enumerate(zip(captures, stored, objects, pixels)):
        error = transform_error(center, reconstructed[i])
        row = {"index": i+1, "corner_count": len(o), "span_area_fraction": float(np.prod(capture["observation"]["span_fraction_xy"])),
               "camera_distance_m": float(np.linalg.norm(pose[:3, 3])),
               "board_tilt_deg": float(np.degrees(np.arccos(np.clip(abs(pose[2, 2]), -1, 1)))),
               "translation_error_mm": error["position_error_m"]*1000, "rotation_error_deg": error["rotation_error_deg"],
               "reprojection_rms_px": capture["board_reprojection_rmse_px"],
               "bracketing_joint_delta_deg": capture["max_bracketing_joint_delta_deg"],
               "blocking_read_s": capture["camera_timestamp"].get("blocking_read_s"),
               "pnp_pixel_noise_uncertainty": pnp_uncertainty(o, pose, k, d, capture["board_reprojection_rmse_px"])}
        result["per_capture"].append(row)
        residuals.append(reconstructed[i][:3, 3]-center[:3, 3])
        gravity.append(tools[i][:3, :3].T @ [0, 0, -1.])
    result["correlations_with_translation_residual"] = {key: correlation([r[key] for r in result["per_capture"]], [r["translation_error_mm"] for r in result["per_capture"]]) for key in
        ("span_area_fraction", "camera_distance_m", "board_tilt_deg", "corner_count", "reprojection_rms_px", "bracketing_joint_delta_deg")}
    result["gravity_association"] = regression_cv(np.c_[np.ones(len(tools)), gravity], residuals)
    result["time_index_association"] = regression_cv(np.c_[np.ones(len(tools)), np.linspace(-1, 1, len(tools))], residuals)
    axes = []
    for i in range(1, len(grippers)):
        rotation = grippers[0][:3, :3].T @ grippers[i][:3, :3]
        vector = cv2.Rodrigues(rotation)[0].ravel()
        if np.linalg.norm(vector) > np.radians(5):
            axes.append(vector/np.linalg.norm(vector))
    result["rotation_axis_singular_values"] = np.linalg.svd(np.asarray(axes), compute_uv=False).tolist() if axes else []
    for label, other in (("stored", calibration), ("independent_intrinsics_03", json.loads((ROOT/"config/camera_wrist_c920_intrinsics_03_candidate.json").read_text()))):
        matrix = np.asarray(other["camera_matrix"], float); distortion = np.asarray(other["distortion_coefficients"], float)
        poses = [pnp(o, p, matrix, distortion)[0] for o, p in zip(objects, pixels)]
        result["intrinsic_variants"].append({"name": label, **evaluate_variant(grippers, poses)})
    for scale in np.linspace(.85, 1.10, 11):
        matrix = k.copy(); matrix[0, 0] *= scale; matrix[1, 1] *= scale
        poses = [pnp(o, p, matrix, d)[0] for o, p in zip(objects, pixels)]
        result["intrinsic_variants"].append({"name": "focal_sweep", "scale": float(scale), **evaluate_variant(grippers, poses)})
    result["pose_source_variants"] = {}
    for when in ("before", "after"):
        gs = [np.asarray(c[f"robot_pose_{when}"]["T_base_from_kinova_tool"]) @ tool_from_flange for c in captures]
        result["pose_source_variants"][when] = evaluate_variant(gs, stored)
    # Independent implementation of FK still uses the same encoders: it tests
    # conventions/software, not physical flex or encoder-to-tool metrology.
    worker = fk_python or Path(sys.executable).parent.parent/"mujoco/python.exe"
    fk_result = subprocess.run([str(worker), str(ROOT/"scripts/hand_eye_fk_batch.py"), str(manifest_path)],
                               capture_output=True, text=True, check=True, timeout=60.)
    fk_poses = json.loads(fk_result.stdout)
    fk_tools, differences = [], []
    for capture, fk_pose in zip(captures, fk_poses):
        t = np.asarray(fk_pose, float)
        fk_tools.append(t @ tool_from_flange)
        differences.append(transform_error(np.asarray(capture["robot_pose_before"]["T_base_from_kinova_tool"]), t))
    result["fk_vs_recorded"] = {"position_max_mm": max(v["position_error_m"] for v in differences)*1000,
                                "rotation_max_deg": max(v["rotation_error_deg"] for v in differences),
                                "consistency": evaluate_variant(fk_tools, stored)}
    if bundle:
        result["bundle_fixed_intrinsics"] = bundle_check(grippers, objects, pixels, k, d)
        result["bundle_free_intrinsics"] = bundle_check(grippers, objects, pixels, k, d, free_intrinsics=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sessions", nargs="+", default=["02", "04", "06", "07"])
    parser.add_argument("--output-dir", type=Path, default=ROOT/"outputs/hand_eye_diagnosis_01")
    parser.add_argument("--skip-bundle", action="store_true")
    parser.add_argument("--fk-python", type=Path, help="MuJoCo interpreter for independent offline FK")
    args = parser.parse_args()
    if not hasattr(cv2, "calibrateHandEye"):
        parser.error("Use the kinova/OpenCV-4 environment; the local OpenCV-5 build has no calibrateHandEye API")
    if args.output_dir.exists(): parser.error("Choose a new output directory")
    args.output_dir.mkdir(parents=True)
    result = {"scope": "offline_diagnosis_not_calibration", "robot_motion_authorized": False, "sessions": []}
    for session in args.sessions:
        path = ROOT/f"data/calibration/wrist_hand_eye_{session}/manifest.json"
        print(f"Diagnosing session {session}...", flush=True)
        row = diagnose(path, bundle=not args.skip_bundle, fk_python=args.fk_python)
        result["sessions"].append(row)
        (args.output_dir/"report.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
        park = row["methods"]["PARK"]
        print(f"PARK mean/max: {park['translation_mean_mm']:.2f}/{park['translation_max_mm']:.2f} mm; "
              f"FK max {row['fk_vs_recorded']['position_max_mm']:.4f} mm", flush=True)
    print(f"Report: {args.output_dir/'report.json'}")


if __name__ == "__main__":
    main()
