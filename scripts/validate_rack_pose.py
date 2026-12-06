"""Publish and validate full 6DOF rack poses; no robot motion or physical calibration.

Default: paired original/balanced camera tests, eight yaws, three trials per yaw.
Exit 1 means at least one nominal test failed/unavailable; deliberate calibration
error cases are diagnostic and do not determine exit status. Reports are preserved.
--image requires explicit calibration and publishes without ground-truth scoring.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from pipette_sim.coordinate_frames import camera_mount_transform  # noqa: E402
from pipette_sim.labware_pose import estimate_labware, load_calibration, load_pose_policy  # noqa: E402
from pipette_sim.object_frames import load_object_frames  # noqa: E402
from pipette_sim.rack_pose import annotate_rack_publication, rack_pose_publication  # noqa: E402
from pipette_sim.rack_pose_evaluation import evaluate_rack_publication, load_rack_tolerances  # noqa: E402
from pipette_sim.transforms import make_transform_matrix, invert_transform_matrix  # noqa: E402
from scripts.estimate_labware_frames import set_render_camera, write_image  # noqa: E402


def calibration_cases(calibration, sensitivity=True):
    """Perturb ONLY the calibration input; the image and physical virtual camera stay fixed."""
    cases = {"nominal": calibration}
    if sensitivity:
        true_mount = camera_mount_transform(calibration).matrix
        rotation, _ = cv2.Rodrigues(np.array([0., np.radians(1.), 0.]))
        matrices = {
            "base_x_plus_10mm": make_transform_matrix(translation=[.01, 0, 0]) @ true_mount,
            "camera_y_rotation_plus_1deg": true_mount @ make_transform_matrix(rotation=rotation),
        }
        for name, matrix in matrices.items():
            changed = copy.deepcopy(calibration)
            changed.pop("T_base_from_camera", None)
            changed["T_base_from_side_camera"] = matrix.tolist()
            changed["provenance"] = f"SIMULATION SENSITIVITY ONLY: deliberate {name}; image camera unchanged"
            cases[name] = changed
    return cases


def rack_truth_after_prediction(sim, geometry):
    """Privileged evaluation adapter, called only after all publications exist."""
    base, rack = sim.data.body("base_link"), sim.data.body("tube_rack")
    world_from_base = make_transform_matrix(base.xmat.reshape(3, 3), base.xpos)
    world_from_rack = make_transform_matrix(rack.xmat.reshape(3, 3), rack.xpos) @ geometry["objects"]["rack"]["T_body_from_object"]
    cid = sim.model.camera("side").id
    world_from_camera = make_transform_matrix(sim.data.cam_xmat[cid].reshape(3, 3), sim.data.cam_xpos[cid]) @ np.diag([1., -1., -1., 1.])
    return (invert_transform_matrix(world_from_camera) @ world_from_rack,
            invert_transform_matrix(world_from_base) @ world_from_rack)


def summarize(rows):
    groups = {}
    for camera, case in sorted({(r["camera"], r["calibration_case"]) for r in rows}):
        selected = [r for r in rows if r["camera"] == camera and r["calibration_case"] == case]
        positions = [r["evaluation"]["base"]["max_opening_error_mm"] for r in selected
                     if r["evaluation"]["base"] and r["evaluation"]["base"]["max_opening_error_mm"] is not None]
        angles = [r["evaluation"]["base"]["rotation_error_deg"] for r in selected if r["evaluation"]["base"]]
        groups[f"{camera}/{case}"] = dict(
            camera=camera, calibration_case=case, total=len(selected),
            passed=sum(r["evaluation"]["passed"] for r in selected),
            published=sum(r["publication_status"] == "published" for r in selected),
            unavailable=sum(r["evaluation"]["status"] == "UNAVAILABLE" for r in selected),
            single_tag=sum(r["estimator_status"] == "ok_single_tag" for r in selected),
            multi_tag=sum(r["estimator_status"] == "ok_multi_tag" for r in selected),
            worst_opening_error_mm=max(positions) if positions else None,
            p95_opening_error_mm=float(np.percentile(positions, 95)) if positions else None,
            worst_rotation_error_deg=max(angles) if angles else None)
    return groups


def save_reports(output, rows, tolerances, settings):
    groups = summarize(rows)
    nominal = [r for r in rows if r["calibration_case"] == "nominal"]
    overall = bool(nominal) and all(r["evaluation"]["passed"] for r in nominal)
    report = dict(schema_version=1, nominal_all_passed=overall, tolerances=tolerances,
                  settings=settings, groups=groups, rows=rows)
    (output / "evaluation_results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    fields = ["view", "camera", "yaw_offset_deg", "trial", "calibration_case", "publication_status", "estimator_status",
              "ids", "reprojection_rmse_px", "validation", "camera_max_opening_error_mm", "base_origin_error_mm",
              "base_max_opening_error_mm", "base_rotation_error_deg", "tube_1_error_mm", "tube_2_error_mm", "tube_3_error_mm", "tube_4_error_mm", "reasons"]
    with (output / "results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            evaluation = row["evaluation"]
            base, camera = evaluation["base"], evaluation["camera"]
            flat = {k: row[k] for k in fields[:7]}
            flat.update(ids=str(row["ids"]), reprojection_rmse_px=row["reprojection_rmse_px"], validation=evaluation["status"],
                        camera_max_opening_error_mm=camera["max_opening_error_mm"] if camera else None,
                        base_origin_error_mm=base["origin_error_mm"] if base else None,
                        base_max_opening_error_mm=base["max_opening_error_mm"] if base else None,
                        base_rotation_error_deg=base["rotation_error_deg"] if base else None,
                        reasons=";".join(evaluation["reasons"]))
            for i in range(1, 5):
                flat[f"tube_{i}_error_mm"] = base["openings"].get(f"tube_{i}", {}).get("error_mm") if base else None
            writer.writerow(flat)

    def number(value):
        return f"{value:.3f}" if value is not None else "n/a"

    lines = ["# Rack pose publication and validation", "",
             f"Nominal tests: **{'PASS' if overall else 'NOT ALL PASS'}** ({sum(r['evaluation']['passed'] for r in nominal)}/{len(nominal)}).",
             f"Acceptance: every base-frame opening error <= {tolerances['max_opening_position_error_m']*1000:g} mm AND full rotation error <= {tolerances['max_rack_rotation_error_deg']:g} degrees.",
             "Unavailable/ambiguous observations count as non-passing; they are never zero-error samples.",
             "Publications remain accuracy_status=not_evaluated. Only these separate evaluation results have PASS/FAIL labels.", "",
             "| Camera | Calibration input | Pass/total | Published | Single / multi | Unavailable | Worst opening mm | P95 opening mm | Worst rotation deg |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for group in groups.values():
        lines.append(f"| {group['camera']} | {group['calibration_case']} | {group['passed']}/{group['total']} | {group['published']} | {group['single_tag']} / {group['multi_tag']} | {group['unavailable']} | {number(group['worst_opening_error_mm'])} | {number(group['p95_opening_error_mm'])} | {number(group['worst_rotation_error_deg'])} |")
    lines += ["", "## What is published", "",
              "`publications/*.json` contains full 6DOF T_side_camera_from_tag, fixed T_rack_from_tag, each implied T_side_camera_from_rack/T_base_from_rack branch, independent single-tag fits, final rack fits, and all four opening transforms.",
              "Raw planar branches are not silently treated as selected poses. `reconstructed_tags_from_final_fit` is explicitly reconstructed, not independent evidence.",
              "The matrix is authoritative; translations are meters, quaternion order is xyzw, and axes_in_parent gives rack X/Y/Z directions. No height/tilt/world-up constraint is applied.",
              "Publication means local JSON output, not robot motion or an accuracy guarantee. Missing extrinsics yield camera_pose_only and no base pose. Ambiguous/lost detections yield no exported final pose.",
              "S1-S4 in images are model opening centers at rack Z=0; occupancy/color and aspiration depth remain unknown.", "",
              "## Experiment and interpretation", "",
              f"Settings: `{json.dumps(settings)}`", "",
              "Trial 0 preserves nominal rack height/tilt at each yaw. Other trials randomize placement, yaw, lighting, materials, slot assignment and fill, then add bounded roll/pitch and a positive lift for static 6DOF stress renders. The lift avoids bench penetration; it is not a simulated placement trajectory.",
              "Both cameras receive the same seeded scene variations. Their calibrated virtual mount/FOV is restored before rendering. Detection receives RGB pixels, intrinsics and fixed model mounts only.",
              "The camera-to-base calibration sensitivity cases reuse the EXACT SAME image-derived poses/corners. They change only the supplied mount: +10 mm base X, or +1 degree about camera Y at the camera center. Rendering/truth stay nominal. Low reprojection error cannot reveal these errors.",
              "Sensitivity failures are expected diagnostics and do not determine CLI exit status. Exit 1 means at least one NOMINAL view failed or was unavailable. Reports are still saved.",
              "Worst/P95 errors use published samples only; pass/total includes every attempted nominal view. These are errors across different poses, not temporal jitter measurements.",
              "See `results.csv` for every opening and camera/base errors, and `evaluation_results.json` for complete scoring. Truth is collected after all publication records have been produced and stays outside them.",
              "Open camera contact sheets or individual `*_axes.png` images; axes are estimated, not truth overlays. Physical calibration placeholders and the active scene model are unchanged."]
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return overall


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cameras", nargs="+", choices=("original", "balanced"), default=["original", "balanced"])
    parser.add_argument("--angles", nargs="+", type=float, default=list(range(0, 360, 45)))
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tilt-deg", type=float, default=3.)
    parser.add_argument("--lift-m", type=float, default=.01)
    parser.add_argument("--no-sensitivity", action="store_true")
    parser.add_argument("--no-images", action="store_true")
    parser.add_argument("--image", type=Path)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "rack_pose_validation")
    args = parser.parse_args()
    if args.trials < 1 or not np.isfinite(args.angles).all() or not np.isfinite([args.tilt_deg, args.lift_m]).all() or not 0 <= args.tilt_deg <= 10 or args.lift_m < 0:
        parser.error("Finite angles/height required, trials >=1, tilt 0..10 degrees, lift >=0")
    if args.tilt_deg > 0 and args.lift_m < .1 * np.sin(np.radians(args.tilt_deg)):
        parser.error("Lift must be >=0.1*sin(tilt) m for the static tilt test's bench clearance")
    if args.image and not args.calibration:
        parser.error("--image requires an explicit matching --calibration")
    if args.calibration and not args.image:
        parser.error("Use --cameras for simulation; --calibration is for saved image input")
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    (output / "publications").mkdir(exist_ok=True)
    geometry, policy, tolerances = load_object_frames(), load_pose_policy(args.policy), load_rack_tolerances()
    if args.image:
        calibration = load_calibration(args.calibration)
        bgr = cv2.imread(str(args.image))
        if bgr is None:
            raise ValueError(f"Cannot read {args.image}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        prediction = estimate_labware(rgb, calibration, geometry, policy)
        publication = rack_pose_publication(prediction, calibration, geometry, sequence=0, timestamp_s=None)
        (output / "publications" / "image.json").write_text(json.dumps(publication, indent=2) + "\n", encoding="utf-8")
        if not args.no_images:
            write_image(output / "image_axes.png", annotate_rack_publication(rgb, prediction, publication, calibration))
        (output / "publication_summary.txt").write_text(f"{publication['publication_status']}; {publication['estimator_status']}\nAccuracy not evaluated: saved-image mode has no ground truth. No motion.\n", encoding="utf-8")
        artifacts = "pose" if args.no_images else "pose/axes"
        print(f"{publication['publication_status']}; wrote {artifacts} to {output}; accuracy not evaluated")
        return 0

    import mujoco
    from pipette_sim.sim import PipetteSim
    from pipette_sim.randomization import randomize
    sim, rows = PipetteSim(), []
    settings = dict(cameras=args.cameras, angles_deg=args.angles, trials=args.trials, seed=args.seed,
                    tilt_deg=args.tilt_deg, lift_m=args.lift_m, sensitivity=not args.no_sensitivity)
    sequence = 0
    try:
        for camera in args.cameras:
            filename = "camera_side_sim.json" if camera == "original" else "camera_side_balanced_sim.json"
            calibration = load_calibration(ROOT / "config" / filename)
            cases = calibration_cases(calibration, not args.no_sensitivity)
            rng, thumbnails = np.random.default_rng(args.seed), []
            folder = output / camera
            folder.mkdir(exist_ok=True)
            for angle_index, angle in enumerate(args.angles):
                for trial in range(args.trials):
                    if trial:
                        randomize(sim, rng)
                    else:
                        sim.reset()
                    rid = sim.model.body("tube_rack").id
                    original_quat = sim.model.body_quat[rid].copy()
                    roll, pitch = rng.uniform(-args.tilt_deg, args.tilt_deg, 2) if trial else (0., 0.)
                    rvecs = ([np.radians(roll), 0., 0.], [0., np.radians(pitch), 0.], [0., 0., np.radians(angle)])
                    rotations = [cv2.Rodrigues(np.array(v))[0] for v in rvecs]
                    delta_quat = np.empty(4)
                    mujoco.mju_mat2Quat(delta_quat, (rotations[2] @ rotations[1] @ rotations[0]).ravel())
                    mujoco.mju_mulQuat(sim.model.body_quat[rid], original_quat, delta_quat)
                    if trial:
                        sim.model.body_pos[rid, 2] += args.lift_m + rng.uniform(0, .005)
                    mujoco.mj_forward(sim.model, sim.data)
                    set_render_camera(sim, calibration)
                    width, height = calibration["image_size_px"]
                    rgb = sim.render("side", width, height)
                    timestamp = time.monotonic()
                    prediction = estimate_labware(rgb, calibration, geometry, policy)
                    publications = {name: rack_pose_publication(prediction, supplied, geometry,
                                        sequence=sequence, timestamp_s=timestamp) for name, supplied in cases.items()}
                    # Strict boundary: no object truth is read until ALL publications return.
                    camera_truth, base_truth = rack_truth_after_prediction(sim, geometry)
                    stem = f"{camera}_yaw_{angle:03g}_{angle_index}_trial_{trial:02d}"
                    for name, publication in publications.items():
                        evaluation = evaluate_rack_publication(publication, T_side_camera_from_rack_truth=camera_truth,
                                                               T_base_from_rack_truth=base_truth, tolerances=tolerances)
                        relative = f"publications/{stem}__{name}.json"
                        (output / relative).write_text(json.dumps(publication, indent=2) + "\n", encoding="utf-8")
                        rows.append(dict(view=stem, camera=camera, yaw_offset_deg=angle, trial=trial, calibration_case=name,
                                         publication_status=publication["publication_status"], estimator_status=publication["estimator_status"],
                                         ids=publication["contributing_ids"], reprojection_rmse_px=publication["reprojection_rmse_px"],
                                         publication_file=relative, evaluation=evaluation))
                    nominal = publications["nominal"]
                    if not args.no_images:
                        write_image(folder / f"{stem}_rgb.png", rgb)
                        annotated = annotate_rack_publication(rgb, prediction, nominal, calibration)
                        write_image(folder / f"{stem}_axes.png", annotated)
                        thumbnails.append(cv2.resize(annotated, (640, 445), interpolation=cv2.INTER_AREA))
                    sequence += 1
                print(f"{camera} yaw {angle:g}: completed {args.trials} trials", flush=True)
            if thumbnails:
                if len(thumbnails) % 2:
                    thumbnails.append(np.zeros_like(thumbnails[0]))
                write_image(folder / "contact_sheet.png", np.vstack([np.hstack(thumbnails[i:i + 2]) for i in range(0, len(thumbnails), 2)]))
            save_reports(output, rows, tolerances, settings)
    finally:
        sim.close()
    passed = save_reports(output, rows, tolerances, settings)
    for group in summarize(rows).values():
        print(f"{group['camera']}/{group['calibration_case']}: {group['passed']}/{group['total']} pass")
    print(f"Wrote {output}; nominal acceptance: {'PASS' if passed else 'NOT ALL PASS'}; no motion")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
