"""Measure rack-tag detection range by translating the side camera toward the rack.

No scene files are changed. Distances are camera optical center to rack footprint
center on the bench (3D), in meters. The default camera orientation/FOV are kept.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from pipette_sim.aruco_markers import MARKERS, PLACEMENTS  # noqa: E402
from pipette_sim.aruco_validation import detect_tags  # noqa: E402
from pipette_sim.scene_builder import look_at  # noqa: E402
from pipette_sim.sim import PipetteSim  # noqa: E402
from scripts.check_aruco_side_camera import score_view, visibility_oracle, save_image  # noqa: E402


def camera_position_at_distance(rack_center, nominal_camera, distance, azimuth_offset_deg=0.):
    direction = np.asarray(nominal_camera) - np.asarray(rack_center)
    angle = np.radians(azimuth_offset_deg)
    direction = np.array([[np.cos(angle), -np.sin(angle), 0.],
                          [np.sin(angle), np.cos(angle), 0.], [0., 0., 1.]]) @ direction
    return np.asarray(rack_center) + direction / np.linalg.norm(direction) * distance


def adjacent_ids(identifiers):
    normals = {m["id"]: np.array(m["normal"]) for m in MARKERS if m["body"] == "tube_rack"}
    return any(a in normals and b in normals and a != b and abs(np.dot(normals[a], normals[b])) < .1
               for a in identifiers for b in identifiers)


def aggregate_samples(samples):
    """Count evaluated detections, never merely the existence of projected tags."""
    one = [s["one_passed"] for s in samples]
    two = [s["two_passed"] for s in samples]
    angles = sorted({s["yaw_deg"] for s in samples})
    per_yaw = [dict(yaw_deg=angle,
                    one_rate=float(np.mean([s["one_passed"] for s in samples if s["yaw_deg"] == angle])),
                    two_rate=float(np.mean([s["two_passed"] for s in samples if s["yaw_deg"] == angle])),
                    decoded_two_rate=float(np.mean([s.get("decoded_two_passed", s["two_passed"]) for s in samples if s["yaw_deg"] == angle]))) for angle in angles]
    cardinals = [s for s in samples if np.isclose(s["yaw_deg"] % 90, 0)]
    raw_one = [s.get("decoded_one_passed", s["one_passed"]) for s in samples]
    raw_two = [s.get("decoded_two_passed", s["two_passed"]) for s in samples]
    return dict(samples=len(samples), one_rate=float(np.mean(one)), two_rate=float(np.mean(two)),
                decoded_one_rate=float(np.mean(raw_one)), decoded_two_rate=float(np.mean(raw_two)),
                one_all=all(one), two_all=all(two), per_yaw=per_yaw,
                cardinal_one_rate=float(np.mean([s["one_passed"] for s in cardinals])) if cardinals else None,
                cardinal_two_rate=float(np.mean([s["two_passed"] for s in cardinals])) if cardinals else None,
                cardinal_decoded_two_rate=float(np.mean([s.get("decoded_two_passed", s["two_passed"]) for s in cardinals])) if cardinals else None)


def farthest(rows, predicate):
    passing = [r["distance_m"] for r in rows if predicate(r)]
    return max(passing) if passing else None


def annotated_image(rgb, sample):
    image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    for detection in sample["detections"]:
        points = np.round(detection["corners_px"]).astype(np.int32)
        good = detection["id"] in sample["reliable_rack_ids"]
        color = (30, 220, 30) if good else (0, 180, 255)
        cv2.polylines(image, [points], True, color, 2)
        cv2.putText(image, str(detection["id"]), tuple(points[0] + [0, -5]), cv2.FONT_HERSHEY_SIMPLEX, .5, color, 1)
    panel = np.full((55, image.shape[1], 3), 25, np.uint8)
    label = (f"Distance to rack base: {sample['distance_m']:.3f} m | yaw {sample['yaw_deg']:g} deg | "
             f"reliable IDs {sample['reliable_rack_ids']}")
    cv2.putText(panel, label, (10, 32), cv2.FONT_HERSHEY_SIMPLEX, .52, (240, 240, 240), 1, cv2.LINE_AA)
    return np.vstack((image, panel))


def save_plot(output, rows):
    """Small code-native diagnostic plot, independent of plotting packages."""
    canvas = np.full((480, 900, 3), 255, np.uint8)
    left, right, top, bottom = 90, 850, 80, 395
    low, high = min(r["distance_m"] for r in rows), max(r["distance_m"] for r in rows)

    def point(distance, rate):
        return (int(left + (distance - low) / max(high - low, .01) * (right - left)), int(bottom - rate * (bottom - top)))

    for rate in (0, .25, .5, .75, 1):
        y = point(low, rate)[1]
        cv2.line(canvas, (left, y), (right, y), (220, 220, 220), 1)
        cv2.putText(canvas, f"{rate:.0%}", (20, y + 6), cv2.FONT_HERSHEY_SIMPLEX, .5, (40, 40, 40), 1)
    for key, color in (("decoded_two_rate", (130, 130, 130)), ("one_rate", (40, 145, 20)),
                       ("two_rate", (220, 80, 30)), ("cardinal_two_rate", (20, 130, 230))):
        points = [point(r["distance_m"], r[key]) for r in rows if r[key] is not None]
        if len(points) > 1:
            cv2.polylines(canvas, [np.array(points)], False, color, 2)
        for p in points:
            cv2.circle(canvas, p, 4, color, -1)
    for r in rows:
        x = point(r["distance_m"], 0)[0]
        cv2.putText(canvas, f"{r['distance_m']:.2f}", (x - 14, 420), cv2.FONT_HERSHEY_SIMPLEX, .38, (40, 40, 40), 1)
    cv2.putText(canvas, "Camera optical center to rack footprint center (m)", (200, 454), cv2.FONT_HERSHEY_SIMPLEX, .55, (30, 30, 30), 1)
    cv2.putText(canvas, "Green: >=1 reliable   Blue: 2 reliable   Orange: 2 reliable, cardinal yaws", (95, 28), cv2.FONT_HERSHEY_SIMPLEX, .5, (30, 30, 30), 1)
    cv2.putText(canvas, "Gray: 2 correctly decoded IDs (quality gate excluded)", (95, 55), cv2.FONT_HERSHEY_SIMPLEX, .5, (90, 90, 90), 1)
    save_image(output / "detection_rates.png", canvas)


def write_reports(output, report):
    rows = report["distances"]
    report["max_decoded_two_all_m"] = farthest(rows, lambda r: r["decoded_two_rate"] == 1.)
    (output / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    fields = ("distance_m", "horizontal_distance_m", "camera_height_above_bench_m", "distance_to_marker_region_m",
              "one_rate", "two_rate", "decoded_one_rate", "decoded_two_rate", "cardinal_one_rate", "cardinal_two_rate",
              "cardinal_decoded_two_rate", "one_all", "two_all", "samples")
    with (output / "distance_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    def meters(value):
        return f"{value:.3f} m" if value is not None else "none in tested range"

    lines = ["# Side-camera detection range", "",
             f"Nominal camera distance to rack footprint center: **{report['nominal_distance_m']:.3f} m**.",
             f"Resolution: {report['width']} x {report['height']}; vertical FOV: {report['fovy_deg']:g} degrees; aim mode: {report['aim']}.",
             f"Camera azimuth offset from the original ray: {report['azimuth_offset_deg']:g} degrees.",
             f"Yaws: {report['angles_deg']}; trials per yaw: {report['trials']}.", "",
             f"- Farthest tested distance with >=1 reliable rack tag in every sample: **{meters(report['max_one_all_m'])}**.",
             f"- Farthest with two reliable adjacent rack tags in every sample: **{meters(report['max_two_all_m'])}**.",
             f"- Farthest with >=1 in every sample and two in at least {report['required_two_rate']:.0%} of samples: **{meters(report['max_two_rate_m'])}**.",
             f"- Farthest with two in every cardinal-yaw sample only: **{meters(report['max_cardinal_two_all_m'])}**.", "",
             f"- Farthest with two correctly decoded adjacent IDs in at least {report['required_two_rate']:.0%} of samples (quality gate excluded): **{meters(report['max_decoded_two_rate_m'])}**.", "",
             f"- Farthest with two correctly decoded adjacent IDs in every sample (quality gate excluded): **{meters(report['max_decoded_two_all_m'])}**.", "",
             "These are sampled simulation results, not a certified maximum distance. Detection can vary non-monotonically",
             "with pixel sampling, angle, and clipping. Use the full table; passing at one distance does not prove all closer distances pass.",
             "A passing farthest tested point means the upper limit has not been bracketed. Refine the grid around transitions.", "",
             "## Distance definition and experiment", "",
             "Distance is 3D from the camera optical center to the rack footprint center at bench height, not to its nearest face.",
             f"Rack footprint center in world coordinates: {report['rack_base_world_m']} m.",
             "The camera moves along the ray from that point toward its original position, rotated by the stated optional azimuth offset. Camera height changes along this ray.",
             "The table also gives horizontal range, height above the bench, and distance to rack-local (0,0,0.1225 m), near the tag centers.",
             "Fixed aim preserves the original camera quaternion; rack aim points at that tag-region center (a separate framing experiment).",
             "Original focal settings, labware positions, ready robot, tube fills, marker sizes, and lighting are unchanged.",
             f"Trial 0 is exact. Other trials add uniform camera translation up to +/-{report['position_jitter_mm']:g} mm per axis",
             f"and rack-yaw perturbation up to +/-{report['yaw_jitter_deg']:g} degrees. Identical perturbations are used at each distance.",
             "Distances in the table are nominal; each sample records its actual perturbed distance and camera position.", "",
             "OpenCV receives RGB pixels only, at native resolution. Simulator projection/segmentation score identities and occlusion afterward.",
             "Reliable means correct ID/location, full white buffer in frame, upright, >=4 px/cell, contrast >=60, zero wrong cell centers,",
             "and >=97% tile visibility. Two-tag counts require adjacent rack faces. Dish ID 14 never contributes.",
             "Missed extra tags do not fail a sample that meets its one/two-tag target. Unexpected IDs fail both targets.", "",
             "Decoded rates require correct image IDs/locations; reliable rates additionally apply the quality gate above.",
             "A correctly decoded tag can fail upright/size/contrast checks; these outcomes are kept separate.", "",
             "## Results", "",
             "| 3D range (m) | Horizontal (m) | Height (m) | To tag region (m) | >=1 reliable | 2 decoded | 2 reliable | 2 reliable, cardinal |",
             "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        cardinal = f"{r['cardinal_two_rate']:.1%}" if r["cardinal_two_rate"] is not None else "n/a"
        lines.append(f"| {r['distance_m']:.3f} | {r['horizontal_distance_m']:.3f} | {r['camera_height_above_bench_m']:.3f} | {r['distance_to_marker_region_m']:.3f} | {r['one_rate']:.1%} | {r['decoded_two_rate']:.1%} | {r['two_rate']:.1%} | {cardinal} |")
    lines += ["", "## Inspection", "",
              "Open `detection_rates.png`, `distance_summary.csv`, and the `range_*/contact_sheet.png` images.",
              "Each range saves trial-0 raw/annotated cardinal views; `--save-all-views` saves every nominal yaw.",
              "`results.json` contains per-yaw rates, pixel detections, quality failures, and camera poses for every trial.",
              "The saved images precede any annotations; the detector never receives scoring overlays.", "",
              "With tags on four perpendicular faces, a camera aligned directly with a face may only see that one face.",
              "Moving closer increases pixel size but cannot guarantee two tags at every possible yaw. A second camera or",
              "different marker surfaces may be needed for that requirement. Real optics/noise/blur and hardware clearances are not modeled here."]
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    save_plot(output, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--distances", nargs="+", type=float, default=[.3, .4, .5, .6, .7, .8, .9, 1., 1.2])
    parser.add_argument("--angles", nargs="+", type=float, default=list(range(0, 360, 15)))
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--position-jitter-mm", type=float, default=2.)
    parser.add_argument("--yaw-jitter-deg", type=float, default=1.)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--required-two-rate", type=float, default=.95)
    parser.add_argument("--aim", choices=("fixed", "rack"), default="fixed")
    parser.add_argument("--azimuth-offset-deg", type=float, default=0., help="orbit camera about rack +Z relative to original viewing ray")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--save-all-views", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "aruco_camera_distance")
    args = parser.parse_args()
    if not np.isfinite(args.distances).all() or min(args.distances) <= .15:
        parser.error("Distances must be finite and greater than 0.15 m")
    if not np.isfinite(args.angles).all() or args.trials < 1:
        parser.error("Angles must be finite and trials must be >=1")
    if not 64 <= args.width <= 1920 or not 64 <= args.height <= 1080:
        parser.error("Resolution must fit the 1920 x 1080 framebuffer (minimum 64 per axis)")
    if not (0 < args.required_two_rate <= 1) or not np.isfinite([args.position_jitter_mm, args.yaw_jitter_deg]).all() or min(args.position_jitter_mm, args.yaw_jitter_deg) < 0:
        parser.error("Required rate must be (0,1]; jitters must be finite and nonnegative")
    if not np.isfinite(args.azimuth_offset_deg):
        parser.error("Azimuth offset must be finite")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    sim, rows = PipetteSim(), []
    try:
        cid, rid = sim.model.camera("side").id, sim.model.body("tube_rack").id
        rack_base = sim.data.body("tube_rack").xpos.copy()
        original_camera = sim.data.cam_xpos[cid].copy()
        nominal_distance = float(np.linalg.norm(original_camera - rack_base))
        distances = sorted(set(args.distances + [nominal_distance]))
        region = rack_base + [0., 0., .1225]
        rng = np.random.default_rng(args.seed)
        perturbations = {(angle, trial): (np.zeros(3), 0.) if trial == 0 else
                         (rng.uniform(-1, 1, 3) * args.position_jitter_mm / 1000,
                          float(rng.uniform(-args.yaw_jitter_deg, args.yaw_jitter_deg)))
                         for angle in args.angles for trial in range(args.trials)}
        report = dict(nominal_distance_m=nominal_distance, original_camera_world_m=original_camera.tolist(),
                      rack_base_world_m=rack_base.tolist(), distance_reference="camera optical center to rack footprint center, 3D",
                      width=args.width, height=args.height, fovy_deg=float(sim.model.cam_fovy[cid]),
                      aim=args.aim, azimuth_offset_deg=args.azimuth_offset_deg, angles_deg=args.angles, trials=args.trials, seed=args.seed,
                      position_jitter_mm=args.position_jitter_mm, yaw_jitter_deg=args.yaw_jitter_deg,
                      required_two_rate=args.required_two_rate, distances=rows)
        for index, distance in enumerate(distances):
            camera_position = camera_position_at_distance(rack_base, original_camera, distance, args.azimuth_offset_deg)
            samples, thumbnails = [], []
            folder = args.output_dir / f"range_{index:02d}_{distance:.3f}m"
            folder.mkdir(exist_ok=True)
            for angle in args.angles:
                for trial in range(args.trials):
                    sim.reset()
                    jitter, yaw_jitter = perturbations[(angle, trial)]
                    sim.model.cam_pos[cid] = camera_position + jitter
                    if args.aim == "rack":
                        axes = np.fromstring(look_at(camera_position + jitter, region), sep=" ")
                        rotation = np.column_stack((axes[:3], axes[3:], np.cross(axes[:3], axes[3:])))
                        mujoco.mju_mat2Quat(sim.model.cam_quat[cid], rotation.ravel())
                    yaw = np.radians(angle + yaw_jitter) / 2
                    nominal = sim.model.body_quat[rid].copy()
                    mujoco.mju_mulQuat(sim.model.body_quat[rid], np.array([np.cos(yaw), 0., 0., np.sin(yaw)]), nominal)
                    mujoco.mj_forward(sim.model, sim.data)
                    rgb = sim.render("side", args.width, args.height)
                    pixels = detect_tags(rgb, PLACEMENTS["dictionary"])
                    segmentation = sim.render("side", args.width, args.height, segmentation=True)
                    truth = visibility_oracle(sim, segmentation, args.width, args.height)
                    scored = score_view(pixels, truth)
                    decoded = [m["id"] for m in scored["markers"] if m["body"] == "tube_rack"
                               and m["visible"] and m["checks"]["correct_id_from_rgb"]]
                    sample = dict(distance_m=distance, actual_distance_m=float(np.linalg.norm(camera_position + jitter - rack_base)),
                                  yaw_deg=angle, actual_yaw_deg=angle + yaw_jitter, trial=trial,
                                  camera_world_m=(camera_position + jitter).tolist(), camera_quaternion_wxyz=sim.model.cam_quat[cid].tolist(),
                                  detected_ids=scored["detected_ids"], reliable_rack_ids=scored["reliable_rack_ids"],
                                  decoded_rack_ids=decoded,
                                  decoded_one_passed=bool(decoded) and not scored["unexpected_ids"],
                                  decoded_two_passed=adjacent_ids(decoded) and not scored["unexpected_ids"],
                                  unexpected_ids=scored["unexpected_ids"],
                                  one_passed=scored["coverage_passed"] and not scored["unexpected_ids"],
                                  two_passed=scored["two_adjacent_passed"] and not scored["unexpected_ids"],
                                  detections=pixels["detections"],
                                  marker_diagnostics=[dict(id=m["id"], visible=m["visible"], checks=m["checks"],
                                                           approximate_min_cell_px_oracle=m["approximate_min_cell_px_oracle"])
                                                      for m in scored["markers"] if m["body"] == "tube_rack"])
                    samples.append(sample)
                    if trial == 0 and (args.save_all_views or np.isclose(angle % 90, 0)):
                        stem = f"yaw_{angle:03g}"
                        save_image(folder / f"{stem}_rgb.png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                        annotated = annotated_image(rgb, sample)
                        save_image(folder / f"{stem}_annotated.png", annotated)
                        thumbnails.append(cv2.resize(annotated, (640, 388), interpolation=cv2.INTER_AREA))
            if thumbnails:
                if len(thumbnails) % 2:
                    thumbnails.append(np.zeros_like(thumbnails[0]))
                save_image(folder / "contact_sheet.png", np.vstack([np.hstack(thumbnails[i:i + 2]) for i in range(0, len(thumbnails), 2)]))
            row = dict(distance_m=distance, horizontal_distance_m=float(np.linalg.norm(camera_position[:2] - rack_base[:2])),
                       camera_height_above_bench_m=float(camera_position[2] - rack_base[2]),
                       distance_to_marker_region_m=float(np.linalg.norm(camera_position - region)),
                       camera_world_m=camera_position.tolist(), image_folder=folder.name,
                       **aggregate_samples(samples), views=samples)
            rows.append(row)
            print(f"Range {distance:.3f} m: 2 decoded {row['decoded_two_rate']:.1%}; "
                  f">=1 reliable {row['one_rate']:.1%}; 2 reliable {row['two_rate']:.1%}; "
                  f"cardinal two reliable {row['cardinal_two_rate']}", flush=True)
            report.update(max_one_all_m=farthest(rows, lambda r: r["one_all"]),
                          max_two_all_m=farthest(rows, lambda r: r["two_all"]),
                          max_two_rate_m=farthest(rows, lambda r: r["one_all"] and r["two_rate"] >= args.required_two_rate),
                          max_decoded_two_rate_m=farthest(rows, lambda r: r["decoded_two_rate"] >= args.required_two_rate),
                          max_cardinal_two_all_m=farthest(rows, lambda r: r["cardinal_two_rate"] == 1.))
            # Checkpoint each distance so completed results survive interruption.
            write_reports(args.output_dir, report)
    finally:
        sim.close()
    print(f"Wrote range measurements to {args.output_dir}")
    print(f"Farthest >=1 in all samples: {report['max_one_all_m']}; two in all: {report['max_two_all_m']}; "
          f"two at requested rate: {report['max_two_rate_m']}; cardinal two in all: {report['max_cardinal_two_all_m']}")


if __name__ == "__main__":
    main()
