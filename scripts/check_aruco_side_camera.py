"""Check real RGB ArUco detection from the unchanged side camera at fixed rack yaws.

Run: python scripts/check_aruco_side_camera.py
Exit 0: all required checks passed; exit 1: a visibility/readability/identity check failed.
Images and reports are still written on a failed check. No model files are edited.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from pipette_sim.aruco_markers import MARKERS, PLACEMENTS, TILE_SIZE_M, marker_axes  # noqa: E402
from pipette_sim.aruco_validation import detect_tags  # noqa: E402
from pipette_sim.sim import PipetteSim  # noqa: E402


def polygon_iou(first, second):
    first, second = (np.asarray(p, np.float32) for p in (first, second))
    intersection, _ = cv2.intersectConvexConvex(first, second)
    union = abs(cv2.contourArea(first)) + abs(cv2.contourArea(second)) - intersection
    return float(intersection / union) if union > 0 else 0.


def visibility_oracle(sim, segmentation, width, height):
    """Evaluation ONLY. This data is never supplied to detect_tags().

    Project printed outlines and compare with a separate segmentation rendering
    to expose clipping, missed tags, and overlapping geometry. This is simulation
    ground truth, not a camera perception result or a pose estimate.
    """
    model, data = sim.model, sim.data
    camera = model.camera("side").id
    camera_rotation = data.cam_xmat[camera].reshape(3, 3)
    camera_position = data.cam_xpos[camera]
    focal = height / (2 * np.tan(np.radians(model.cam_fovy[camera]) / 2))
    rows = []
    for marker in MARKERS:
        body = data.body(marker["body"])
        rotation = body.xmat.reshape(3, 3) @ marker_axes(marker)
        center = body.xpos + body.xmat.reshape(3, 3) @ marker["position_m"]
        front_facing = float(np.dot(rotation[:, 2], camera_position - center)) > 0

        def project(side):
            h = side / 2
            points = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]])
            local = (points @ rotation.T + center - camera_position) @ camera_rotation
            if (local[:, 2] >= -1e-6).any():
                return None
            return np.column_stack((width / 2 + focal * local[:, 0] / -local[:, 2],
                                    height / 2 - focal * local[:, 1] / -local[:, 2]))

        tile, black = project(TILE_SIZE_M), project(marker["marker_length_m"])
        gid = model.geom(f"aruco_tag_{marker['id']}").id
        visible_mask = (segmentation[:, :, 0] == gid) & (segmentation[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM))
        visible_pixels = int(visible_mask.sum())
        inside, fraction = False, 0.
        if tile is not None:
            inside = bool((tile[:, 0] >= 2).all() and (tile[:, 0] <= width - 3).all()
                          and (tile[:, 1] >= 2).all() and (tile[:, 1] <= height - 3).all())
            mask = np.zeros((height, width), np.uint8)
            cv2.fillConvexPoly(mask, np.round(np.clip(tile, -1e6, 1e6)).astype(np.int32), 1)
            # Exclude one rasterization edge pixel before checking occlusion.
            mask = cv2.erode(mask, np.ones((3, 3), np.uint8)).astype(bool)
            if mask.any():
                fraction = float(visible_mask[mask].mean())
        visible = bool(front_facing and visible_pixels >= 4 and black is not None)
        state = ("visible" if visible else "back_facing" if not front_facing else
                 "behind_camera" if tile is None else "out_of_frame_or_occluded")
        rows.append(dict(id=marker["id"], body=marker["body"], state=state, visible=visible,
                         visible_tile_pixels=visible_pixels, full_tile_inside_image=inside,
                         unoccluded_tile_fraction=fraction,
                         approximate_min_cell_px_oracle=(float(np.linalg.norm(np.roll(black, -1, axis=0) - black, axis=1).min() / 6)
                                                         if black is not None else None),
                         black_corners_px=black.tolist() if black is not None else None,
                         full_tile_corners_px=tile.tolist() if tile is not None else None))
    return rows


def score_view(pixel_result, truth):
    rows = []
    for expected in truth:
        row = dict(expected)
        polygon = expected["black_corners_px"]

        def matches(candidates):
            return [d for d in candidates if polygon is not None and polygon_iou(polygon, d["corners_px"]) >= .3]

        nearby = matches(pixel_result["detections"])
        correct = next((d for d in nearby if d["id"] == expected["id"]), None)
        mirrored = any(d["id"] == expected["id"] for d in matches(pixel_result["mirrored_diagnostic_candidates"]))
        checks = dict(full_tile_inside_image=expected["full_tile_inside_image"],
                      no_geometry_overlap=expected["unoccluded_tile_fraction"] >= .97,
                      correct_id_from_rgb=correct is not None,
                      canonical_unmirrored_pattern=(True if correct is not None and correct["cell_errors"] == 0
                                                    else False if mirrored else None))
        if correct:
            checks.update(correct["checks"])
        else:
            checks.update(upright=None, sufficient_cell_pixels=None, sufficient_contrast=None,
                          canonical_cells_match=None)
        row.update(detected_id_at_location=[d["id"] for d in nearby],
                   mirror_only_expected_id=mirrored and correct is None,
                   measurements=correct, checks=checks,
                   passed=bool(expected["visible"] and all(checks.values())))
        rows.append(row)
    # A decoded ID must also agree with a real configured marker at that location.
    unexpected = [d["id"] for d in pixel_result["detections"] if not any(
        t["id"] == d["id"] and t["black_corners_px"] is not None
        and polygon_iou(t["black_corners_px"], d["corners_px"]) >= .3 for t in truth)]
    rack_rows = [r for r in rows if r["body"] == "tube_rack"]
    reliable = [r["id"] for r in rack_rows if r["passed"]]
    normals = {m["id"]: np.array(m["normal"]) for m in MARKERS}
    adjacent = any(abs(np.dot(normals[a], normals[b])) < .1 for a in reliable for b in reliable if a != b)
    visible = [r for r in rack_rows if r["visible"]]
    return dict(markers=rows, visible_rack_ids=[r["id"] for r in visible],
                detected_ids=[d["id"] for d in pixel_result["detections"]],
                reliable_rack_ids=reliable, unexpected_ids=unexpected,
                coverage_passed=bool(reliable), two_adjacent_passed=adjacent,
                all_visible_rack_checks_passed=bool(visible) and all(r["passed"] for r in visible),
                passed=bool(reliable) and bool(visible) and all(r["passed"] for r in visible) and not unexpected)


def save_image(path, bgr):
    if not cv2.imwrite(str(path), bgr):
        raise RuntimeError(f"Could not write {path}")


def save_view(output, stem, rgb, result):
    save_image(output / f"{stem}_rgb.png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    annotated = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    for row in result["markers"]:
        if not row["visible"]:
            continue
        points = np.round(row["full_tile_corners_px"]).astype(np.int32)
        cv2.polylines(annotated, [points], True, (0, 220, 255), 1)
        center = np.mean(points, axis=0).astype(int)
        cv2.putText(annotated, f"GT {row['id']}", tuple(center + [-18, -22]),
                    cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 220, 255), 1, cv2.LINE_AA)
        x1, y1 = np.maximum(points.min(axis=0) - 8, 0)
        x2, y2 = np.minimum(points.max(axis=0) + 9, [rgb.shape[1], rgb.shape[0]])
        if x2 > x1 and y2 > y1:
            crop = cv2.cvtColor(rgb[y1:y2, x1:x2], cv2.COLOR_RGB2BGR)
            # Nearest-neighbor makes the ORIGINAL resolution easy to inspect.
            save_image(output / f"{stem}_tag_{row['id']}_pixels_x6.png",
                       cv2.resize(crop, None, fx=6, fy=6, interpolation=cv2.INTER_NEAREST))
    for detection in result["pixel_detection"]["detections"]:
        color = (50, 230, 50) if detection["passed"] else (50, 50, 255)
        points = np.round(detection["corners_px"]).astype(np.int32)
        cv2.polylines(annotated, [points], True, color, 2)
        # Dot marks canonical top-left; TL->TR arrow exposes upside-down patterns.
        cv2.circle(annotated, tuple(points[0]), 3, (255, 80, 80), -1)
        cv2.arrowedLine(annotated, tuple(points[0]), tuple(points[1]), color, 1, tipLength=.25)
        label = f"D{detection['id']} {detection['min_cell_px']:.1f}px/cell"
        cv2.putText(annotated, label, tuple(points[0] + [0, 20]), cv2.FONT_HERSHEY_SIMPLEX, .45, color, 1, cv2.LINE_AA)
    panel = np.full((76, rgb.shape[1], 3), 30, np.uint8)
    lines = [f"Rack yaw {result['yaw_deg']:g} deg | RGB IDs {result['detected_ids']} | reliable rack IDs {result['reliable_rack_ids']}",
             f"{'PASS' if result['passed'] else 'FAIL'} | Yellow GT: scoring only. D labels: pixel detections. Arrow: canonical top edge."]
    for index, line in enumerate(lines):
        cv2.putText(panel, line, (12, 26 + index * 28), cv2.FONT_HERSHEY_SIMPLEX, .5, (240, 240, 240), 1, cv2.LINE_AA)
    annotated = np.vstack((annotated, panel))
    save_image(output / f"{stem}_annotated.png", annotated)
    return annotated


def write_summary(output, report):
    lines = ["# Side-camera ArUco check", "",
             f"Overall: **{'PASS' if report['passed'] else 'FAIL'}**. Resolution: {report['width']} x {report['height']}.",
             f"At least one reliable rack tag at every yaw: {report['coverage_passed']}.",
             f"Two reliable adjacent tags in most orientations: {report['preferred_two_adjacent_passed']} (preferred, not required).", "",
             "The camera, rack center, robot ready pose, tubes, lighting, and dish retain their defaults; only rack yaw changes.",
             "RGB images enter OpenCV unchanged. Geometry/segmentation are separate scoring oracles only; they never supply detections.", "",
             "| Yaw | Visible rack IDs (oracle) | RGB IDs (including dish) | Reliable rack IDs | Checks |",
             "|---:|---|---|---|---|"]
    for view in report["views"]:
        lines.append(f"| {view['yaw_deg']:g} | {view['visible_rack_ids']} | {view['detected_ids']} | {view['reliable_rack_ids']} | {'PASS' if view['passed'] else 'FAIL'} |")
    lines += ["", "## Per-tag observations", "",
              "| Yaw | Rack tag | State | Tile unoccluded | Approx px/cell (oracle) | Measured px/cell | Contrast (0-255) | Roll | Failed / unmeasured checks |",
              "|---:|---:|---|---:|---:|---:|---:|---:|---|"]
    for view in report["views"]:
        for row in view["markers"]:
            if row["body"] != "tube_rack":
                continue
            m = row["measurements"]
            metrics = f"{m['min_cell_px']:.2f} | {m['contrast_gray_levels']:.1f} | {m['roll_deg']:.1f}" if m else "n/a | n/a | n/a"
            failed = ", ".join(k + (" (unmeasured)" if v is None else "") for k, v in row["checks"].items() if not v) if row["visible"] else "not evaluated: hidden"
            approx = row["approximate_min_cell_px_oracle"]
            approx_text = f"{approx:.2f}" if approx is not None else "n/a"
            lines.append(f"| {view['yaw_deg']:g} | {row['id']} | {row['state']} | {row['unoccluded_tile_fraction']:.1%} | {approx_text} | {metrics} | {failed or 'none'} |")
    lines += ["", "## Inspecting results", "",
              "- Open `contact_sheet.png`, then the full-resolution `yaw_*_annotated.png` files.",
              "- Raw `yaw_*_rgb.png` files are exactly what the detector received.",
              "- `*_pixels_x6.png` magnifies raw pixels with nearest-neighbor interpolation; it adds no detail.",
              "- Yellow outlines/GT labels are simulator truth; green/red D outlines are pixel detections/readability checks.",
              "- Blue dot is decoded top-left; arrow follows decoded top-left to top-right.",
              "- `results.json` includes all detections, missed tags, mirrored-image diagnostics, corners, and thresholds.",
              "- `rack_markers.json` exports the configured rack-frame transforms (no estimated poses).", "",
              "A reliable rack tag must decode the correct ID at its expected location, show zero wrong cell centers,",
              "have sufficient pixel size/contrast, be upright (roll within 60 degrees), fit with its full white buffer",
              "inside the image, and have at least 97% of its inset tile unobscured in the segmentation oracle.",
              "All physically visible rack tags (at least 4 tile pixels) are checked, even if too small to decode.",
              "For missed tags, pixel quality is unmeasured, not assumed inverted or low contrast; approximate",
              "oracle px/cell is a geometric diagnostic only and never substitutes for a pixel measurement/detection.",
              "A mirrored-image recovery is diagnostic only and never counts as a successful detection. Some dictionary",
              "patterns can be ambiguous under reflection; expected-ID/location and canonical-cell checks provide additional checks.",
              "These are static synthetic-image checks; manually inspect the saved raw crops for printing/texture artifacts.",
              "They do not establish real-camera calibration, physical detectability, or robot targeting accuracy."]
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "aruco_side_camera_check")
    parser.add_argument("--angles", nargs="+", type=float, default=[0., 90., 180., 270.], help="rack yaw offsets in degrees")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--min-cell-px", type=float, default=4., help="minimum projected width of every black-square cell")
    parser.add_argument("--min-contrast", type=float, default=60., help="minimum median white-minus-black grayscale contrast")
    args = parser.parse_args()
    if not (64 <= args.width <= 1920 and 64 <= args.height <= 1080):
        parser.error("Resolution must fit the scene framebuffer: width 64..1920, height 64..1080")
    if not np.isfinite(args.angles).all() or not np.isfinite(args.min_cell_px) or args.min_cell_px <= 0:
        parser.error("Angles must be finite and --min-cell-px must be positive and finite")
    if not np.isfinite(args.min_contrast) or not 0 < args.min_contrast <= 255:
        parser.error("--min-contrast must be between 0 and 255")
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    rack_config = {k: v for k, v in PLACEMENTS.items() if k != "markers"}
    rack_config["markers"] = [m for m in MARKERS if m["body"] == "tube_rack"]
    (output / "rack_markers.json").write_text(json.dumps(rack_config, indent=2) + "\n", encoding="utf-8")
    sim, views, thumbnails = PipetteSim(), [], []
    try:
        for index, angle in enumerate(args.angles):
            sim.reset()
            rack = sim.model.body("tube_rack").id
            half = np.radians(angle) / 2
            quat = np.array([np.cos(half), 0., 0., np.sin(half)])
            nominal = sim.model.body_quat[rack].copy()
            mujoco.mju_mulQuat(sim.model.body_quat[rack], quat, nominal)
            mujoco.mj_forward(sim.model, sim.data)
            rgb = sim.render("side", args.width, args.height)
            # Detector has NO access to sim, projected corners, masks, expected IDs, or pose.
            pixels = detect_tags(rgb, PLACEMENTS["dictionary"], args.min_cell_px, args.min_contrast,
                                 PLACEMENTS["white_margin_each_side_m"] / PLACEMENTS["marker_length_m"])
            segmentation = sim.render("side", args.width, args.height, segmentation=True)
            truth = visibility_oracle(sim, segmentation, args.width, args.height)
            scored = score_view(pixels, truth)
            stem = f"yaw_{angle:03g}" if args.angles.count(angle) == 1 else f"yaw_{angle:03g}_{index}"
            view = dict(yaw_deg=angle, stem=stem, pixel_detection=pixels, **scored)
            annotated = save_view(output, stem, rgb, view)
            thumbnails.append(cv2.resize(annotated, (640, 398), interpolation=cv2.INTER_AREA))
            views.append(view)
            print(f"Yaw {angle:6g}: visible rack {view['visible_rack_ids']}; RGB {view['detected_ids']}; "
                  f"reliable rack {view['reliable_rack_ids']} => {'PASS' if view['passed'] else 'FAIL'}", flush=True)
    finally:
        sim.close()
    if len(thumbnails) % 2:
        thumbnails.append(np.zeros_like(thumbnails[0]))
    sheet = np.vstack([np.hstack(thumbnails[i:i + 2]) for i in range(0, len(thumbnails), 2)])
    save_image(output / "contact_sheet.png", sheet)
    report = dict(camera="side", width=args.width, height=args.height,
                  dictionary=PLACEMENTS["dictionary"], detector_input="RGB pixels only; normal image, no upscaling",
                  oracle="Projection + separate segmentation render, scoring only",
                  thresholds=dict(min_cell_px=args.min_cell_px, min_contrast=args.min_contrast,
                                  min_unoccluded_fraction=.97, max_upright_roll_deg=60,
                                  min_visible_tile_pixels=4, max_cell_errors=0),
                  coverage_passed=all(v["coverage_passed"] for v in views),
                  preferred_two_adjacent_passed=sum(v["two_adjacent_passed"] for v in views) > len(views) / 2,
                  passed=all(v["passed"] for v in views), views=views)
    (output / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    write_summary(output, report)
    print(f"\n{'PASS' if report['passed'] else 'FAIL'}; wrote images and report to {output}")
    print(f"Coverage at every yaw: {report['coverage_passed']}; two adjacent in most: {report['preferred_two_adjacent_passed']}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
