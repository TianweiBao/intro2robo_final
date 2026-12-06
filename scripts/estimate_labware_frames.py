"""Estimate/draw rack and dish frames from RGB ArUco corners.

Default: render the normal side camera at four rack yaws. --image reads an RGB
source via OpenCV instead; supply its matching calibration explicitly. Optional
--evaluate adds simulator-truth scoring AFTER estimation, never as estimator input.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from pipette_sim.labware_pose import (annotate_frames, estimate_labware, load_calibration,
                                      load_pose_policy, rotation_error_deg)  # noqa: E402
from pipette_sim.object_frames import apply, inverse, load_object_frames, transform  # noqa: E402
from pipette_sim.coordinate_frames import camera_frame_name, camera_mount_transform  # noqa: E402


def set_render_camera(sim, calibration):
    """Rendering adapter only: place the virtual camera at its explicit calibration."""
    import mujoco
    mount = camera_mount_transform(calibration)
    if calibration.get("scope") != "simulation_only" or mount is None or camera_frame_name(calibration) != "side_camera":
        raise ValueError("Synthetic rendering requires a simulation_only calibration with a camera mount")
    cid = sim.model.camera("side").id
    base = sim.data.body("base_link")
    world_from_base = transform(base.xmat.reshape(3, 3), base.xpos)
    world_from_optical = world_from_base @ mount.matrix
    world_from_gl = world_from_optical @ np.diag([1., -1., -1., 1.])
    sim.model.cam_pos[cid] = world_from_gl[:3, 3]
    mujoco.mju_mat2Quat(sim.model.cam_quat[cid], world_from_gl[:3, :3].ravel())
    sim.model.cam_fovy[cid] = calibration["vertical_fov_deg"]
    mujoco.mj_forward(sim.model, sim.data)


def evaluate_prediction(sim, result, geometry):
    """Privileged scoring only. Predictions are already complete and immutable."""
    cid = sim.model.camera("side").id
    world_from_camera = transform(sim.data.cam_xmat[cid].reshape(3, 3), sim.data.cam_xpos[cid]) @ np.diag([1., -1., -1., 1.])
    base = sim.data.body("base_link")
    world_from_base = transform(base.xmat.reshape(3, 3), base.xpos)
    evaluation = {}
    for name, definition in geometry["objects"].items():
        estimate = result["objects"][name]
        if not estimate["valid"]:
            evaluation[name] = dict(available=False, status=estimate["status"])
            continue
        body = sim.data.body(definition["model_body"])
        world_from_object = transform(body.xmat.reshape(3, 3), body.xpos) @ definition["T_body_from_object"]
        truth = inverse(world_from_camera) @ world_from_object
        predicted = np.array(estimate["T_camera_from_object"])
        translation = float(np.linalg.norm(predicted[:3, 3] - truth[:3, 3]))
        rotation = rotation_error_deg(predicted, truth)
        row = dict(available=True, origin_error_mm=translation * 1000, rotation_error_deg=rotation,
                   T_camera_from_object_truth=truth.tolist(),
                   within_visualization_reference_tolerance=translation <= .01 and rotation <= 5.)
        if estimate["T_base_from_object"] is not None:
            base_truth = inverse(world_from_base) @ world_from_object
            row["base_origin_error_mm"] = float(np.linalg.norm(np.array(estimate["T_base_from_object"])[:3, 3] - base_truth[:3, 3]) * 1000)
        if estimate["slots"]:
            errors = []
            for slot, candidate in estimate["slots"].items():
                expected = apply(truth, definition["slots"][slot]["rim_center_object_m"])
                errors.append(np.linalg.norm(expected - candidate["candidate_rim_center_camera_m"]) * 1000)
            row["max_candidate_slot_error_mm"] = float(max(errors))
        evaluation[name] = row
    return evaluation


def write_image(path, rgb):
    if not cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
        raise RuntimeError(f"Could not write {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--geometry", type=Path, default=ROOT / "config" / "object_frames.json")
    parser.add_argument("--policy", type=Path, default=ROOT / "config" / "aruco_pose.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "labware_frames")
    parser.add_argument("--angles", type=float, nargs="+", default=[0., 90., 180., 270.])
    parser.add_argument("--randomize", action="store_true", help="vary labware/lighting while keeping the calibrated camera fixed")
    parser.add_argument("--episodes", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--evaluate", action="store_true", help="separately score estimates against simulator truth")
    args = parser.parse_args()
    if args.image and not args.calibration:
        parser.error("--image requires an explicit matching --calibration")
    if args.image and (args.randomize or args.evaluate):
        parser.error("--randomize and --evaluate apply only to simulation")
    if args.episodes < 1 or not np.isfinite(args.angles).all():
        parser.error("Episodes must be positive and angles finite")
    geometry = load_object_frames(args.geometry)
    calibration = load_calibration(args.calibration or ROOT / "config" / "camera_side_sim.json")
    policy = load_pose_policy(args.policy)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "object_geometry.json").write_text(json.dumps(geometry, indent=2) + "\n", encoding="utf-8")
    (args.output_dir / "camera_calibration.json").write_text(json.dumps(calibration, indent=2) + "\n", encoding="utf-8")
    rows, thumbnails, sim = [], [], None

    def process(stem, rgb, evaluation_sim=None):
        result = estimate_labware(rgb, calibration, geometry, policy)
        # No truth information is added until the pixel-only pipeline returns.
        if args.evaluate:
            result["evaluation_only"] = evaluate_prediction(evaluation_sim, result, geometry)
        annotated = annotate_frames(rgb, result, calibration)
        write_image(args.output_dir / f"{stem}_rgb.png", rgb)
        write_image(args.output_dir / f"{stem}_axes.png", annotated)
        (args.output_dir / f"{stem}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        thumbnails.append(cv2.resize(annotated, (768, 497), interpolation=cv2.INTER_AREA))
        row = dict(view=stem, objects=result["objects"], evaluation=result.get("evaluation_only", {}))
        rows.append(row)
        print(stem + ": " + "; ".join(f"{name} {obj['status']} IDs {obj['contributing_ids']}" for name, obj in result["objects"].items()), flush=True)

    try:
        if args.image:
            bgr = cv2.imread(str(args.image))
            if bgr is None:
                raise ValueError(f"Could not read {args.image}")
            process("image", cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        else:
            import mujoco
            from pipette_sim.sim import PipetteSim
            from pipette_sim.randomization import randomize
            sim = PipetteSim()
            rng = np.random.default_rng(args.seed)
            cases = range(args.episodes) if args.randomize else args.angles
            for index, angle in enumerate(cases):
                if args.randomize:
                    randomize(sim, rng)
                    stem = f"episode_{index:03d}"
                else:
                    sim.reset()
                    rid = sim.model.body("tube_rack").id
                    nominal = sim.model.body_quat[rid].copy()
                    half = np.radians(angle) / 2
                    mujoco.mju_mulQuat(sim.model.body_quat[rid], np.array([np.cos(half), 0., 0., np.sin(half)]), nominal)
                    mujoco.mj_forward(sim.model, sim.data)
                    stem = f"yaw_{angle:03g}_{index}"
                set_render_camera(sim, calibration)
                width, height = calibration["image_size_px"]
                process(stem, sim.render("side", width, height), sim)
    finally:
        if sim is not None:
            sim.close()
    if len(thumbnails) % 2:
        thumbnails.append(np.zeros_like(thumbnails[0]))
    write_image(args.output_dir / "contact_sheet.png", np.vstack([np.hstack(thumbnails[i:i + 2]) for i in range(0, len(thumbnails), 2)]))
    (args.output_dir / "results.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    lines = ["# Image-estimated labware frames", "",
             "Only RGB corners, fixed model geometry, and explicit camera calibration enter estimation.",
             "Axes appear on camera images only: X red, Y green, Z blue. Yellow S1-S4 points are candidate slot/rim centers, not occupancy detections.",
             "Rack origin: top between four holes, +Y back/tag 11, +Z up. Dish origin: inside-floor center, axes aligned with tag 14.",
             f"Calibration scope: **{calibration.get('scope', 'unspecified')}**. Robot motion is not connected.",
             "Single-tag estimates are flagged. Ambiguous/inconsistent/rejected results have no exported pose or slot coordinates.",
             "The pose policy permits 3 px/cell for visualization and flags estimates using <4 px/cell; the visibility checker still requires 4.",
             "Reprojection RMSE measures pixel agreement, not metric accuracy. A valid pose is accepted by policy, not certified for aspiration.", "",
             "| View | Object | Status | IDs | RMSE px | Flags |", "|---|---|---|---|---:|---|"]
    for row in rows:
        for name, obj in row["objects"].items():
            error = f"{obj['reprojection_rmse_px']:.3f}" if obj["valid"] else "n/a"
            lines.append(f"| {row['view']} | {name} | {obj['status']} | {obj['contributing_ids']} | {error} | {', '.join(obj['flags'])} |")
    if args.evaluate:
        lines += ["", "## Separate simulator-truth evaluation", "",
                  "These values are computed only after prediction. Reference tolerance is 10 mm origin / 5 degrees, for visualization evaluation, not robot targeting.", "",
                  "| View | Object | Origin error mm | Rotation error deg | Max candidate-slot error mm | Within reference tolerance |",
                  "|---|---|---:|---:|---:|---|"]
        for row in rows:
            for name, score in row["evaluation"].items():
                if score["available"]:
                    slot = f"{score['max_candidate_slot_error_mm']:.3f}" if "max_candidate_slot_error_mm" in score else "n/a"
                    lines.append(f"| {row['view']} | {name} | {score['origin_error_mm']:.3f} | {score['rotation_error_deg']:.3f} | {slot} | {score['within_visualization_reference_tolerance']} |")
    lines += ["", "Per-view JSON records tag pose candidates, accepted marker poses, T_camera_from_object, T_base_from_object, and slot coordinates.",
              "T_A_from_B maps B coordinates into A; all positions are meters. Camera axes follow OpenCV: X right, Y down, Z forward.",
              "Base coordinates are null without an explicit T_base_from_camera. The shipped simulation-only mount is not hardware calibration.",
              "Model slot coordinates do not identify the three occupied slots, colors, actual tube seating, liquid levels, or aspiration depths."]
    (args.output_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote camera overlays and poses to {args.output_dir}")


if __name__ == "__main__":
    main()
