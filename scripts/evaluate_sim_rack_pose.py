"""Simulation-only single-tag rack-pose / physical opening-target accuracy.

The scene's side camera, robot, lighting and optics stay unchanged. Deterministic
translations/cardinal yaws precede seeded random scenes. --randomize-dish varies
the dish only in random scenes; every pair is range/workspace/overlap checked.
Truth is read after RGB-only estimation/publication. No motion or calibration.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from pipette_sim import specs as S  # noqa: E402
from pipette_sim.coordinate_frames import camera_mount_transform  # noqa: E402
from pipette_sim.labware_pose import load_pose_policy  # noqa: E402
from pipette_sim.object_frames import load_object_frames  # noqa: E402
from pipette_sim.rack_pose import annotate_rack_publication, rack_pose_publication  # noqa: E402
from pipette_sim.rack_pose_evaluation import evaluate_rack_publication, load_rack_tolerances  # noqa: E402
from pipette_sim.single_tag_rack import estimate_single_tag_rack  # noqa: E402
from pipette_sim.transforms import make_transform_matrix  # noqa: E402
from pipette_sim.randomization import _rects_overlap  # noqa: E402
from scripts.build_vision_geometry import export_calibration  # noqa: E402
from scripts.estimate_labware_frames import write_image  # noqa: E402
from scripts.validate_rack_pose import rack_truth_after_prediction  # noqa: E402


def yaw_matrix(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def check_placement(case, environment):
    """Scene-generation constraints only; never supplied to the pixel estimator.

    Pure yaw on a common bench permits a conservative oriented-footprint test.
    A 10 mm clearance also covers the small dish trim/visual decal overhangs.
    """
    reasons, distances = [], {}
    rack, dish = np.array(case["rack_position_world_m"]), np.array(case["dish_position_world_m"])
    poses = (("rack", rack, case["rack_yaw_rad"], S.TUBE_RACK_HALF, environment["rack_origin_local_m"]),
             ("dish", dish, case["dish_yaw_rad"], (S.DISH.radius + S.DISH_WALL,) * 2, environment["dish_origin_local_m"]))
    direction = np.array(environment["camera_world_m"][:2]) - environment["base_world_m"][:2]
    for name, position, yaw, half, origin in poses:
        center = position + yaw_matrix(yaw) @ origin
        distances[name] = float(np.linalg.norm(center - environment["camera_world_m"]))
        if distances[name] > environment["max_distance_m"]:
            reasons.append(f"{name}_beyond_camera_range")
        half_world = np.abs(yaw_matrix(yaw)[:2, :2]) @ half
        if (position[:2] - half_world < environment["bench_min_xy"]).any() or (position[:2] + half_world > environment["bench_max_xy"]).any():
            reasons.append(f"{name}_outside_bench")
        fraction = float(np.dot(position[:2] - environment["base_world_m"][:2], direction) / np.dot(direction, direction))
        radius = float(np.linalg.norm(position[:2] - environment["base_world_m"][:2]))
        if not 0 < fraction < 1 or not .20 <= radius <= .45:
            reasons.append(f"{name}_outside_fixture_workspace")
    overlap = _rects_overlap(rack[:2], S.TUBE_RACK_HALF, case["rack_yaw_rad"], dish[:2],
                             (S.DISH.radius + S.DISH_WALL,) * 2, case["dish_yaw_rad"], margin=.01)
    if overlap:
        reasons.append("rack_dish_overlap_or_clearance")
    return reasons, distances


def make_scenes(environment, mode, count, seed, randomize_dish):
    """Prescribed scenes are filtered only by physical constraints, never images."""
    scenes = []
    rack0, dish0 = np.array(environment["rack_nominal_m"]), np.array(environment["dish_nominal_m"])
    yaw0, dish_yaw0 = environment["rack_nominal_yaw_rad"], environment["dish_nominal_yaw_rad"]
    if mode in ("deterministic", "both"):
        for dx, dy in ((0., 0.), (-.025, 0.), (.025, 0.), (0., -.025), (0., .025)):
            for yaw in (0., 90., 180., 270.):
                case = dict(mode="deterministic", random_seed=None, master_seed=seed,
                            rack_position_world_m=(rack0 + [dx, dy, 0]).tolist(), rack_yaw_rad=yaw0 + np.radians(yaw),
                            rack_yaw_offset_deg=yaw, dish_position_world_m=dish0.tolist(), dish_yaw_rad=dish_yaw0,
                            sampling_attempts=1, sampling_rejections={})
                reasons, distances = check_placement(case, environment)
                if reasons:
                    raise ValueError(f"Deterministic scene violates constraints: {reasons}; adjust --max-distance-m or the model setup")
                case["camera_distances_m"] = distances
                scenes.append(case)
    rng = np.random.default_rng(seed)
    if mode in ("randomized", "both"):
        for _ in range(count):
            scene_seed = int(rng.integers(0, 2**32))
            local = np.random.default_rng(scene_seed)
            rejections = Counter()
            for attempt in range(1, 1001):
                rack = rack0 + [*local.uniform(-.06, .06, 2), 0.]
                dish = dish0 + [*local.uniform(-.12, .12, 2), 0.] if randomize_dish else dish0.copy()
                yaw = float(local.uniform(-180, 180))
                case = dict(mode="randomized", random_seed=scene_seed, master_seed=seed,
                            rack_position_world_m=rack.tolist(), rack_yaw_rad=yaw0 + np.radians(yaw),
                            rack_yaw_offset_deg=yaw, dish_position_world_m=dish.tolist(),
                            dish_yaw_rad=float(local.uniform(-np.pi, np.pi)) if randomize_dish else dish_yaw0)
                reasons, distances = check_placement(case, environment)
                if not reasons:
                    case.update(camera_distances_m=distances, sampling_attempts=attempt, sampling_rejections=dict(rejections))
                    scenes.append(case)
                    break
                rejections.update(reasons)
            else:
                raise ValueError("Unable to sample non-overlapping fixtures within distance/workspace constraints after 1000 attempts")
    return [dict(case, scene_number=i) for i, case in enumerate(scenes)]


def assess_rgb(rgb, calibration, geometry, policy, thresholds, *, truth_provider, sequence):
    """Explicit boundary: truth_provider is invoked ONLY after perception returns."""
    prediction, selection = estimate_single_tag_rack(rgb, calibration, geometry, policy)
    publication = rack_pose_publication(prediction, calibration, geometry, sequence=sequence, timestamp_s=time.monotonic())
    camera_truth, base_truth = truth_provider()
    evaluation = evaluate_rack_publication(publication, T_side_camera_from_rack_truth=camera_truth,
                                           T_base_from_rack_truth=base_truth, tolerances=thresholds)
    valid = publication["publication_status"] == "published"
    outcome = "correct_valid" if valid and evaluation["passed"] else "wrong_valid" if valid else "safe_rejected"
    reason = ("within_acceptance_thresholds" if outcome == "correct_valid" else
              ";".join(evaluation["reasons"]) if valid else selection["rejection_reason"] or publication["estimator_status"])
    yaw_error = None
    if valid:
        estimate = np.array(publication["T_base_from_rack"]["matrix"])
        delta = np.degrees(np.arctan2(estimate[1, 0], estimate[0, 0]) - np.arctan2(base_truth[1, 0], base_truth[0, 0]))
        yaw_error = float(abs((delta + 180) % 360 - 180))
    base = evaluation["base"]
    row = dict(detected_rack_ids=selection["detected_rack_ids"], readable_rack_ids=selection["readable_rack_ids"],
               tag_used=selection["selected_tag_id"], ignored_non_rack_ids=selection["ignored_non_rack_ids"],
               valid=valid, reason=reason, outcome=outcome, passed=evaluation["passed"],
               estimator_status=publication["estimator_status"], reprojection_error_px=publication["reprojection_rmse_px"],
               rack_translation_error_m=base["origin_error_mm"] / 1000 if base else None,
               rack_yaw_error_deg=yaw_error, rack_orientation_error_deg=base["rotation_error_deg"] if base else None,
               max_opening_error_m=base["max_opening_error_mm"] / 1000 if base and base["max_opening_error_mm"] is not None else None,
               estimate=publication, evaluation_only=evaluation)
    for i in range(1, 5):
        error = base["openings"].get(f"tube_{i}", {}).get("error_mm") if base else None
        row[f"tube_{i}_error_m"] = error / 1000 if error is not None else None
    return row, prediction


def apply_scene(sim, case):
    """Only fixture translation/yaw change; reset preserves the fixed baseline."""
    import mujoco
    sim.reset()
    for name, prefix in (("tube_rack", "rack"), ("dish", "dish")):
        index = sim.model.body(name).id
        yaw = case[f"{prefix}_yaw_rad"]
        sim.model.body_pos[index] = case[f"{prefix}_position_world_m"]
        sim.model.body_quat[index] = [np.cos(yaw / 2), 0., 0., np.sin(yaw / 2)]
    mujoco.mj_forward(sim.model, sim.data)


def aggregate(rows, thresholds, settings):
    counts = Counter(r["outcome"] for r in rows)
    valid = [r for r in rows if r["valid"]]
    metrics = {}
    for key in ("rack_translation_error_m", "rack_yaw_error_deg", "rack_orientation_error_deg", "max_opening_error_m", "reprojection_error_px"):
        values = [r[key] for r in valid if r[key] is not None]
        metrics[key] = dict(mean=float(np.mean(values)), p95=float(np.percentile(values, 95)), maximum=max(values)) if values else None
    return dict(total=len(rows), valid=len(valid), correct_valid=counts["correct_valid"], safe_rejected=counts["safe_rejected"],
                wrong_valid=counts["wrong_valid"], correct_valid_rate=counts["correct_valid"] / len(rows) if rows else 0.,
                wrong_valid_fraction_of_valid=counts["wrong_valid"] / len(valid) if valid else None,
                thresholds=thresholds, metrics_over_valid_estimates=metrics, settings=settings,
                generation_resampled_pairs=sum(row["sampling_attempts"] - 1 for row in rows),
                generation_rejection_reasons=dict(sum((Counter(row["sampling_rejections"]) for row in rows), Counter())),
                outcome_by_mode={mode: {outcome: sum(r["outcome"] == outcome for r in rows if r["mode"] == mode)
                                       for outcome in ("correct_valid", "safe_rejected", "wrong_valid")}
                                 for mode in sorted({r["mode"] for r in rows})})


def save_reports(output, rows, thresholds, settings):
    summary = aggregate(rows, thresholds, settings)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (output / "results.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    fields = ["scene_number", "mode", "master_seed", "random_seed", "rack_translation_base_m", "rack_yaw_base_deg",
              "rack_yaw_offset_deg", "dish_position_world_m", "camera_distances_m", "detected_rack_ids", "tag_used", "valid", "reason", "outcome", "passed",
              "rack_translation_error_m", "rack_yaw_error_deg", "rack_orientation_error_deg", "reprojection_error_px",
              "tube_1_error_m", "tube_2_error_m", "tube_3_error_m", "tube_4_error_m", "max_opening_error_m", "annotated_image"]
    with (output / "results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(row[key]) if isinstance(row[key], (list, dict)) else row[key] for key in fields})
    lines = ["# Simulation single-tag rack-pose / tube-opening targeting accuracy", "",
             f"Scenes: {len(rows)}. Correct valid: **{summary['correct_valid']}**; safe rejected: **{summary['safe_rejected']}**; wrong valid: **{summary['wrong_valid']}**.",
             f"Acceptance: all four base-frame opening errors <= {thresholds['max_opening_position_error_m']:g} m and full rack rotation error <= {thresholds['max_rack_rotation_error_deg']:g} degrees.",
             f"Camera unchanged: height {settings['camera_height_above_table_m']:.3f} m; optical axis {settings['camera_downward_pitch_deg']:.3f} degrees downward from the tabletop.",
             "A valid estimate is not automatically accurate. Wrong-valid estimates remain marked valid and are exposed as failures; truth never repairs or filters them.", "",
             "| Group | Correct valid | Safe rejected | Wrong valid |", "|---|---:|---:|---:|"]
    for mode, values in summary["outcome_by_mode"].items():
        lines.append(f"| {mode} | {values.get('correct_valid',0)} | {values.get('safe_rejected',0)} | {values.get('wrong_valid',0)} |")
    lines += ["", "| Metric (valid estimates only) | Mean | P95 | Maximum |", "|---|---:|---:|---:|"]
    for key, values in summary["metrics_over_valid_estimates"].items():
        lines.append(f"| {key} | {values['mean']:.6f} | {values['p95']:.6f} | {values['maximum']:.6f} |" if values else f"| {key} | n/a | n/a | n/a |")
    lines += ["", "## Interpretation and reproduction", "",
              "- Marker readability asks whether pixels decode an ID. This evaluator asks whether one image-selected rack tag produces accurate rack/opening positions in robot base.",
              "- Selection uses greatest minimum cell width, then contrast, then lowest ID. Dish/extra tags are excluded. Exactly one tag is attempted; ambiguous best-tag fits are rejected without retry or multi-tag fitting.",
              "- Single-tag rejection is conservative, not proof of physical robot safety. Opening frames denote physical slots at Z=0, with occupancy/color unknown.",
              "- Camera mount, height, angle, FOV, robot, lighting and tube contents/assignment remain as in the loaded scene. The 30-60 degree camera-angle proposal is not applied.",
              "- Deterministic grid: five rack XY offsets (center and +/-25 mm along each axis) crossed with four cardinal yaw offsets. Dish is fixed in that baseline.",
              "- Random mode: seeded rack XY +/-60 mm and yaw +/-180 degrees; optional dish XY +/-120 mm/yaw +/-180 degrees. No roll, pitch or rack lift is commanded; the estimator still solves full 6DOF.",
              "- Both object frame origins must be within the specified 3D optical-center distance, inside the bench, and in the fixture workspace (0.20-0.45 m radial distance from base; XY projection between base and camera). This is not an IK reachability check.",
              "- Every pair passes a conservative oriented-footprint overlap test with 10 mm clearance. The dish uses a bounding square. This can reject feasible placements; it avoids overlap for these upright bench fixtures. Robot/fixture clearance is not evaluated.",
              "- Generation resamples only geometry/range violations, never detections or errors. sampling_attempts/rejections are recorded in results.json. Commanded placement metadata is not a perception input.",
              f"- Placement sampling resampled {summary['generation_resampled_pairs']} pairs; reason counts (which may overlap): {summary['generation_rejection_reasons']}.",
              "- Known camera intrinsics/mount are exported from model declarations once and saved in camera_calibration.json. No camera is moved or calibrated from object truth. Physical calibration remains untouched.",
              "- RGB estimation and target generation complete before the truth-provider callback is called. Oracle data appears only in scene/evaluation metadata; it is not passed into perception.",
              "- Rejected metrics are null, not zero. Metric statistics include all valid estimates, including wrong-valid ones. Counts/rates include rejected scenes.",
              "- All failure annotations and up to eight representative successes are saved under images/. Axis/target overlays use estimated poses; the outcome text is explicitly evaluation-only.",
              "- Exit 1 means wrong-valid results exist or no correct-valid pose was obtained. Reports retain all three outcome categories. Exit 0 is not a guarantee of 100% coverage.",
              f"- Run settings: `{json.dumps(settings)}`"]
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=("deterministic", "randomized", "both"), default="both")
    parser.add_argument("--random-scenes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--randomize-dish", action="store_true")
    parser.add_argument("--max-distance-m", type=float, default=.9)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "sim_rack_pose")
    parser.add_argument("--show", action="store_true", help="display annotations; Q stops early and saves partial results")
    args = parser.parse_args()
    if args.random_scenes < 0 or (args.mode == "randomized" and args.random_scenes == 0) or args.seed < 0:
        parser.error("Use a nonnegative seed/count, with at least one scene in randomized-only mode")
    if not np.isfinite(args.max_distance_m) or args.max_distance_m <= 0:
        parser.error("--max-distance-m must be finite and positive")
    from pipette_sim.sim import PipetteSim
    sim = PipetteSim()
    try:
        geometry, policy, thresholds = load_object_frames(), load_pose_policy(), load_rack_tolerances()
        calibration = export_calibration()
        graph = sim.coordinate_frames()
        mount = camera_mount_transform(calibration)
        if not np.allclose(mount.matrix, graph.resolve(to_frame="base", from_frame="side_camera").matrix, atol=1e-6, rtol=0):
            raise ValueError("Scene camera mount disagrees with declared simulation calibration")
        base = sim.data.body("base_link")
        world_from_base = make_transform_matrix(base.xmat.reshape(3, 3), base.xpos)
        ids = {name: sim.model.body(name).id for name in ("tube_rack", "dish")}
        positions = {name: sim.model.body_pos[index].copy() for name, index in ids.items()}
        yaws = {name: float(2 * np.arctan2(sim.model.body_quat[index, 3], sim.model.body_quat[index, 0])) for name, index in ids.items()}
        bench = sim.model.geom("bench_top")
        environment = dict(camera_world_m=(world_from_base @ mount.matrix)[:3, 3], base_world_m=base.xpos.copy(),
                           rack_nominal_m=positions["tube_rack"], dish_nominal_m=positions["dish"],
                           rack_nominal_yaw_rad=yaws["tube_rack"], dish_nominal_yaw_rad=yaws["dish"],
                           rack_origin_local_m=np.array(geometry["objects"]["rack"]["T_body_from_object"])[:3, 3],
                           dish_origin_local_m=np.array(geometry["objects"]["dish"]["T_body_from_object"])[:3, 3],
                           bench_min_xy=bench.pos[:2] - bench.size[:2], bench_max_xy=bench.pos[:2] + bench.size[:2],
                           max_distance_m=args.max_distance_m)
        cases = make_scenes(environment, args.mode, args.random_scenes, args.seed, args.randomize_dish)
        output = args.output_dir
        (output / "images").mkdir(parents=True, exist_ok=True)
        (output / "camera_calibration.json").write_text(json.dumps(calibration, indent=2) + "\n", encoding="utf-8")
        settings = dict(mode=args.mode, random_scenes=args.random_scenes, seed=args.seed, randomize_dish=args.randomize_dish,
                        max_distance_m=args.max_distance_m, requested_scenes=len(cases), camera="unchanged scene side camera",
                        camera_calibration=calibration, stopped_early=False,
                        camera_height_above_table_m=float(environment["camera_world_m"][2] - bench.pos[2] - bench.size[2]),
                        camera_downward_pitch_deg=float(np.degrees(np.arctan2(-(world_from_base @ mount.matrix)[2, 2],
                                                               np.linalg.norm((world_from_base @ mount.matrix)[:2, 2])))),
                        readability_script_sha256=hashlib.sha256((ROOT / "scripts" / "check_aruco_side_camera.py").read_bytes()).hexdigest())
        rows, successes = [], set()
        for case in cases:
            apply_scene(sim, case)
            width, height = calibration["image_size_px"]
            rgb = sim.render("side", width, height)
            truth = {}

            def truth_provider():
                truth["camera"], truth["base"] = rack_truth_after_prediction(sim, geometry)
                return truth["camera"], truth["base"]

            row, prediction = assess_rgb(rgb, calibration, geometry, policy, thresholds,
                                          truth_provider=truth_provider, sequence=case["scene_number"])
            row.update(case, rack_translation_base_m=truth["base"][:3, 3].tolist(),
                       rack_yaw_base_deg=float(np.degrees(np.arctan2(truth["base"][1, 0], truth["base"][0, 0]))), annotated_image=None)
            category = (case["mode"], row["tag_used"])
            save = row["outcome"] != "correct_valid" or (category not in successes and len(successes) < 8)
            if row["outcome"] == "correct_valid" and save:
                successes.add(category)
            if save or args.show:
                annotated = annotate_rack_publication(rgb, prediction, row["estimate"], calibration)
                panel = np.full((35, width, 3), 25, np.uint8)
                label = f"EVALUATION ONLY: scene {case['scene_number']} | {row['outcome']} | tag {row['tag_used']} | {row['reason']}"
                cv2.putText(panel, label, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, .45, (240, 240, 240), 1, cv2.LINE_AA)
                annotated = np.vstack((annotated, panel))
                if save:
                    stem = f"scene_{case['scene_number']:04d}_{row['outcome']}"
                    row["annotated_image"] = f"images/{stem}_axes.png"
                    write_image(output / row["annotated_image"], annotated)
                    write_image(output / "images" / f"{stem}_rgb.png", rgb)
                if args.show:
                    cv2.imshow("Simulation single-tag rack pose", cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR))
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        settings["stopped_early"] = True
            rows.append(row)
            if len(rows) % 20 == 0:
                print(f"Evaluated {len(rows)}/{len(cases)}: {dict(Counter(r['outcome'] for r in rows))}", flush=True)
            if settings["stopped_early"]:
                break
        summary = save_reports(output, rows, thresholds, settings)
        print(f"Correct valid {summary['correct_valid']}; safe rejected {summary['safe_rejected']}; wrong valid {summary['wrong_valid']}; total {summary['total']}")
        print(f"Wrote {output}; scene camera/robot/lighting unchanged")
        return 1 if summary["wrong_valid"] or not summary["correct_valid"] else 0
    finally:
        sim.close()
        if args.show:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    sys.exit(main())
