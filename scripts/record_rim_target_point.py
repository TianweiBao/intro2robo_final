"""Record operator-centred tube openings to measure overhead targeting error at rim height.

Never moves the robot. After a hover, the operator jogs (Web App, translation only)
until the pipette tip is centred over the tube opening at hover height. `record`
reads the pose (read-only Kortex, or typed), converts it to the tip position with
the accepted tip calibration, pairs it with the overhead pixel of that opening
(from the hover plan, or given explicitly) and appends one point:

    true_minus_camera = tip XY (operator-centred) - overhead ray/plane XY at rim Z

The overhead point is the RAW ray/plane point (no config rim_xy_correction), so
points stay valid when the correction changes. The pixel must come from an image
taken with the rack where it is now and the ring fully visible.

  record   append one centred point to DATASET/points.json
  summary  constant and affine fits with leave-one-out errors (read-only)
  fit      write an affine fit file (for config overhead.rim_xy_correction)

Example (after scripts/plan_top_grasp_hover.py ... --output-dir outputs/X):
  KINOVA_PASSWORD=... python scripts/record_rim_target_point.py record --live \\
      --from-plan outputs/X/plan.json --tube blue --confirm-centred
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np

from pipette_sim.artifact_paths import repo_artifact_path
from pipette_sim.stationary_targeting import pixel_to_base_plane
from pipette_sim.top_grasp import check_tip_calibration, tilt_from_vertical_deg, tip_position
from scripts.calibrate_top_grasp_tip import read_live, typed_pose

CONFIG = ROOT/"config/top_grasp_hover.json"
DEFAULT_DATASET = ROOT/"outputs/rim_target_points"
MAX_TILT_DEG = 1.0
TOOL_TRANSFORM_TOLERANCE = 1e-3  # m / deg


def read_json(path):
    return json.loads(repo_artifact_path(path).read_text())


def sha256(path):
    return hashlib.sha256(repo_artifact_path(path).read_bytes()).hexdigest()


def inside_repo(path):
    resolved = Path(path).resolve()
    if ROOT not in resolved.parents:
        raise ValueError("Keep the dataset inside this repository")
    return resolved


def load_points(dataset):
    path = dataset/"points.json"
    return json.loads(path.read_text())["points"] if path.exists() else []


def save_points(dataset, points):
    dataset.mkdir(parents=True, exist_ok=True)
    (dataset/"points.json").write_text(json.dumps(dict(
        schema_version=1, scope="top_grasp_rim_target_points",
        definition="true_minus_camera_mm = operator-centred tip XY - raw overhead ray/plane XY at rim Z (base frame, mm)",
        points=points), indent=2)+"\n")


def make_point(*, tube, pixel, pixel_source, pose, joints, tool_transform, pose_source, tip_calibration,
               tip_calibration_path, settings, rim_height_mm, note):
    check_tip_calibration(tip_calibration)
    tilt = tilt_from_vertical_deg(pose)
    if tilt > MAX_TILT_DEG:
        raise ValueError(f"Pipette tilt {tilt:.2f} deg exceeds {MAX_TILT_DEG} deg; restore vertical before recording")
    expected = tip_calibration.get("kortex_tool_transform")
    if tool_transform is not None and expected is not None:
        if any(abs(tool_transform[k]-expected[k]) > TOOL_TRANSFORM_TOLERANCE for k in expected):
            raise ValueError("Live Kortex tool transform differs from the tip calibration's; refusing")
    overhead = settings["overhead"]
    intrinsics, registration = read_json(overhead["intrinsics"]), read_json(overhead["registration"])
    rim_z = settings["plate_top_base_z_m"]+rim_height_mm/1000
    camera = np.asarray(pixel_to_base_plane(pixel, intrinsics, registration["T_base_from_overhead_camera"], rim_z), float)
    tip = np.asarray(tip_position(pose, np.asarray(tip_calibration["tip_in_tool_m"], float)), float)
    return dict(
        tube=tube, recorded_utc=datetime.now(timezone.utc).isoformat(), robot_motion_sent=False,
        pixel_xy=[float(v) for v in pixel], pixel_source=pixel_source,
        overhead_registration=str(overhead["registration"]), overhead_registration_sha256=sha256(overhead["registration"]),
        rim_height_above_plate_mm=rim_height_mm, camera_raw_rim_xy_mm=(camera[:2]*1000).round(2).tolist(),
        tool_pose=pose, joints_deg=joints, kortex_tool_transform=tool_transform, pose_source=pose_source,
        tilt_deg=round(tilt, 3), tip_calibration=str(tip_calibration_path),
        tip_calibration_sha256=sha256(tip_calibration_path), tip_base_mm=(tip*1000).round(2).tolist(),
        tip_above_rim_mm=round(float((tip[2]-rim_z)*1000), 2),
        true_minus_camera_mm=((tip[:2]-camera[:2])*1000).round(2).tolist(), note=note)


def fit_affine(raw, true):
    """true = A @ raw + b, least squares (raw/true: N x 2)."""
    design = np.c_[raw, np.ones(len(raw))]
    coefficients, *_ = np.linalg.lstsq(design, true, rcond=None)
    return coefficients  # 3 x 2


def summarize(points):
    if not points:
        return dict(n=0)
    raw = np.array([p["camera_raw_rim_xy_mm"] for p in points])
    offset = np.array([p["true_minus_camera_mm"] for p in points])
    true = raw+offset
    mean = offset.mean(0)
    report = dict(n=len(points), registrations=sorted({p["overhead_registration_sha256"][:12] for p in points}),
                  constant_offset_mm=mean.round(2).tolist(),
                  constant_residual_mm=[float(np.linalg.norm(o-mean)) for o in offset])
    if len(points) >= 2:
        report["constant_leave_one_out_mm"] = [
            float(np.linalg.norm(offset[i]-np.delete(offset, i, 0).mean(0))) for i in range(len(points))]
    if len(points) >= 4:
        coefficients = fit_affine(raw, true)
        report["affine_A"] = coefficients[:2].T.round(4).tolist()
        report["affine_b_mm"] = coefficients[2].round(2).tolist()
        report["affine_residual_mm"] = [float(np.linalg.norm(np.r_[r, 1] @ coefficients-t)) for r, t in zip(raw, true)]
        loo = []
        for i in range(len(points)):
            keep = np.arange(len(points)) != i
            c = fit_affine(raw[keep], true[keep])
            loo.append(float(np.linalg.norm(np.r_[raw[i], 1] @ c-true[i])))
        report["affine_leave_one_out_mm"] = loo
        if len(points) < 6:
            report["affine_note"] = "fewer than 6 points: affine leave-one-out is weak evidence"
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    sub = parser.add_subparsers(dest="command", required=True)
    record = sub.add_parser("record")
    record.add_argument("--tube", required=True, help="label, e.g. red/green/blue (+ rack placement)")
    pixel = record.add_mutually_exclusive_group(required=True)
    pixel.add_argument("--from-plan", type=Path, help="plan.json of the hover to this opening (uses its selected pixel)")
    pixel.add_argument("--pixel", nargs=2, type=float, metavar=("U", "V"))
    record.add_argument("--image", type=Path, help="overhead image the --pixel was read from (provenance)")
    record.add_argument("--tip-calibration", type=Path,
                        help="accepted tip calibration (default: the one used by --from-plan)")
    source = record.add_mutually_exclusive_group(required=True)
    source.add_argument("--live", action="store_true", help="read the measured pose from the robot (read-only)")
    source.add_argument("--pose-mm", nargs=6, type=float, metavar=("X", "Y", "Z", "TX", "TY", "TZ"))
    record.add_argument("--rim-height-mm", type=float, help="default: config rack fallback rim height")
    record.add_argument("--confirm-centred", action="store_true", required=True,
                        help="operator confirms the tip is centred over THIS opening")
    record.add_argument("--note", default="")
    record.add_argument("--ip", default="192.168.1.10")
    record.add_argument("--username", default="admin")
    sub.add_parser("summary")
    fit = sub.add_parser("fit")
    fit.add_argument("--exclude-tube", nargs="*", default=[], help="point labels to leave out")
    fit.add_argument("--exclude-reason", default="")
    fit.add_argument("--min-points", type=int, default=6)
    fit.add_argument("--model", choices=["affine", "x_shift_y_scale"], default="affine",
                     help="x_shift_y_scale: dx constant, dy linear in raw Y (3 parameters)")
    args = parser.parse_args()

    settings = read_json(args.config)
    dataset = inside_repo(args.dataset)
    points = load_points(dataset)
    if args.command == "summary":
        print(json.dumps(summarize(points), indent=2))
        return
    if args.command == "fit":
        unknown = set(args.exclude_tube)-{p["tube"] for p in points}
        if unknown:
            parser.error(f"Unknown point labels: {sorted(unknown)}")
        if args.exclude_tube and not args.exclude_reason:
            parser.error("Give --exclude-reason")
        used = [p for p in points if p["tube"] not in set(args.exclude_tube)]
        registrations = {p["overhead_registration_sha256"] for p in used}
        heights = {p["rim_height_above_plate_mm"] for p in used}
        if len(registrations) != 1 or len(heights) != 1:
            raise ValueError("Points mix overhead registrations or rim heights")
        if len(used) < args.min_points:
            raise ValueError(f"Need at least {args.min_points} points, have {len(used)}")
        report = summarize(used)
        raw = np.array([p["camera_raw_rim_xy_mm"] for p in used])
        if args.model == "x_shift_y_scale":
            offset = np.array([p["true_minus_camera_mm"] for p in used])

            def fit_xy(index):
                design = np.c_[raw[index, 1], np.ones(len(index))]
                (slope, intercept), *_ = np.linalg.lstsq(design, offset[index, 1], rcond=None)
                return np.array([[1., 0.], [0., 1.+slope]]), np.array([offset[index, 0].mean(), intercept])
            A, b = fit_xy(np.arange(len(used)))
            loo = []
            for i in range(len(used)):
                Ai, bi = fit_xy(np.delete(np.arange(len(used)), i))
                loo.append(float(np.linalg.norm(Ai @ raw[i]+bi-(raw[i]+offset[i]))))
            report.update(affine_A=A.round(5).tolist(), affine_b_mm=b.round(3).tolist(), affine_leave_one_out_mm=loo,
                          affine_residual_mm=[float(np.linalg.norm(A @ r+b-(r+o))) for r, o in zip(raw, offset)])
        result = dict(schema_version=1, scope="overhead_rim_affine_xy_correction", model="true_xy_mm = A @ raw_xy_mm + b_mm",
                      fit_model=args.model,
                      created_utc=datetime.now(timezone.utc).isoformat(), A=report["affine_A"], b_mm=report["affine_b_mm"],
                      fitted_bbox_mm=[raw.min(0).tolist(), raw.max(0).tolist()],
                      overhead_registration_sha256=registrations.pop(), rim_height_above_plate_mm=heights.pop(),
                      points_used=[p["tube"] for p in used], points_excluded=args.exclude_tube,
                      exclude_reason=args.exclude_reason or None, dataset=str(dataset/"points.json"),
                      dataset_sha256=hashlib.sha256((dataset/"points.json").read_bytes()).hexdigest(),
                      residual_mm=report["affine_residual_mm"], leave_one_out_mm=report["affine_leave_one_out_mm"],
                      constant_leave_one_out_mm=report["constant_leave_one_out_mm"])
        output = dataset/f"affine_fit_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}.json"
        output.write_text(json.dumps(result, indent=2)+"\n")
        print(json.dumps({k: result[k] for k in ("A", "b_mm", "fitted_bbox_mm", "points_used", "leave_one_out_mm")}, indent=2))
        print("Saved", output)
        return

    if args.from_plan:
        plan = read_json(args.from_plan)
        if plan["overhead_registration_sha256"] != sha256(settings["overhead"]["registration"]):
            raise ValueError("Plan used a different overhead registration than the config")
        pixel_xy = plan["selected_pixel_xy"]
        pixel_source = dict(plan=str(args.from_plan), image=str(Path(args.from_plan).parent/"overhead_raw.png"))
        tip_path = args.tip_calibration or Path(plan["tip"]["path"])
    else:
        if not args.image:
            parser.error("--pixel needs --image (the overhead frame it was read from)")
        pixel_xy, pixel_source = args.pixel, dict(image=str(args.image))
        if not args.tip_calibration:
            parser.error("--pixel needs --tip-calibration")
        tip_path = args.tip_calibration
    if args.live:
        pose, joints, tool = read_live(args.ip, args.username)
        pose_source = "live_read_only"
    else:
        pose, joints, tool, pose_source = typed_pose(args.pose_mm), None, None, "typed"
    rim_height = args.rim_height_mm if args.rim_height_mm is not None else \
        settings["rack"]["fallback_rim_height_above_plate_mm"]
    point = make_point(tube=args.tube, pixel=pixel_xy, pixel_source=pixel_source, pose=pose, joints=joints,
                       tool_transform=tool, pose_source=pose_source, tip_calibration=read_json(tip_path),
                       tip_calibration_path=tip_path, settings=settings, rim_height_mm=rim_height, note=args.note)
    points.append(point)
    save_points(dataset, points)
    print(f"Recorded point {len(points)} ({args.tube}): tip {point['tip_base_mm']} mm, "
          f"{point['tip_above_rim_mm']:.1f} mm above rim, tilt {point['tilt_deg']:.2f} deg")
    print(f"  camera raw {point['camera_raw_rim_xy_mm']} mm -> true minus camera {point['true_minus_camera_mm']} mm")
    print(f"Saved {dataset/'points.json'}. No robot motion sent.")


if __name__ == "__main__":
    main()
