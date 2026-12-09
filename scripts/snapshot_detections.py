"""Capture the overhead C920 and save an annotated picture of the tube-colour and dish-tag detections.

Read-only: no robot connection. Writes raw + annotated PNGs and a JSON of the detections.
Base coordinates are raw camera estimates (tubes at rim height, tag at tag height), without
the rim-height affine correction.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import cv2
import numpy as np

COLOURS = dict(red=(0, 0, 255), green=(0, 200, 0), blue=(255, 80, 0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hover-config", type=Path, default=ROOT/"config/top_grasp_hover.json")
    parser.add_argument("--transfer-config", type=Path, default=ROOT/"config/top_grasp_transfer.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT/"outputs/detection_snapshots")
    args = parser.parse_args()
    from scripts.plan_top_grasp_hover import capture, read_json
    from pipette_sim.aruco_validation import detect_tags
    from pipette_sim.stationary_targeting import pixel_to_base_plane
    from pipette_sim.vision_config import load_vision_config

    settings, options = read_json(args.hover_config), read_json(args.transfer_config)
    overhead = settings["overhead"]
    intrinsics, registration = read_json(overhead["intrinsics"]), read_json(overhead["registration"])
    T = registration["T_base_from_overhead_camera"]
    plate = settings["plate_top_base_z_m"]
    rim_z = plate+settings["rack"]["fallback_rim_height_above_plate_mm"]/1000
    tag_z = plate+options["tag_height_above_plate_mm"]/1000

    frame, metadata = capture(overhead["source"], intrinsics, overhead["backend"])
    image = frame.copy()
    record = dict(captured_utc=datetime.now(timezone.utc).isoformat(), tubes=[], tags=[],
                  note="base mm are raw camera estimates (no rim-height affine correction)")

    observations = load_vision_config(None).observe(frame, camera="overhead")
    record["ignored_small_blobs"] = 0
    selected = []
    for name in COLOURS:   # the blob the planner would select: largest of that colour, >=150 px
        blobs = sorted((o for o in observations if o.color == name and o.area_px >= 150), key=lambda o: -o.area_px)
        record["ignored_small_blobs"] += sum(o.color == name for o in observations)-min(1, len(blobs))
        selected += blobs[:1]
    for obs in selected:
        colour = COLOURS[obs.color]
        x, y, w, h = (int(v) for v in obs.bbox_px)
        centre = (x+w/2, y+h/2)   # opening-centre rule used by the planner
        base = np.asarray(pixel_to_base_plane(centre, intrinsics, T, rim_z))*1000
        cv2.rectangle(image, (x, y), (x+w, y+h), colour, 2)
        cv2.drawMarker(image, (int(centre[0]), int(centre[1])), colour, cv2.MARKER_CROSS, 16, 2)
        label = f"{obs.color} ({base[0]:.0f},{base[1]:.0f})mm"
        width = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, .55, 1)[0][0]
        pos = (x-width-6, y+h//2+5) if obs.color == "blue" else (x+w+6, y+h//2+5)
        cv2.putText(image, label, pos, cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 0), 3)
        cv2.putText(image, label, pos, cv2.FONT_HERSHEY_SIMPLEX, .55, colour, 1)
        record["tubes"].append(dict(color=obs.color, bbox_px=[x, y, w, h], center_px=list(centre),
                                    area_px=float(obs.area_px), rim_base_mm=base.round(1).tolist()))

    tags = detect_tags(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), options["dish_tag_dictionary"],
                       min_cell_px=options["dish_tag_min_cell_px"])
    for tag in tags["detections"]:
        corners = np.asarray(tag["corners_px"], float)
        centre = corners.mean(0)
        base = np.asarray(pixel_to_base_plane(centre, intrinsics, T, tag_z))*1000
        dish = tag["id"] == options["dish_tag_id"]
        colour = (0, 255, 255) if dish and tag["passed"] else (0, 0, 255)
        cv2.polylines(image, [corners.astype(np.int32)], True, colour, 2)
        cv2.circle(image, (int(centre[0]), int(centre[1])), 5, colour, -1)
        if not dish:   # other tags (e.g. rack side tag 17): outline only, recorded in JSON
            record["tags"].append(dict(id=tag["id"], dish=False, passed=tag["passed"], center_px=centre.tolist()))
            continue
        label = f"DISH tag {tag['id']} ({base[0]:.0f},{base[1]:.0f})mm" + ("" if tag["passed"] else " QUALITY FAIL")
        pos = (int(corners[:, 0].max())+8, int(centre[1]))
        cv2.putText(image, label, pos, cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 0), 3)
        cv2.putText(image, label, pos, cv2.FONT_HERSHEY_SIMPLEX, .55, colour, 1)
        record["tags"].append(dict(id=tag["id"], dish=dish, passed=tag["passed"], center_px=centre.tolist(),
                                   base_mm=base.round(1).tolist()))

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = args.output_dir.resolve()
    if ROOT not in output.parents:
        parser.error("Output must stay inside this project")
    output.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output/f"overhead_raw_{stamp}.png"), frame)
    legend = "boxes: tube ring the planner selects (+ = opening centre) | yellow: dish tag 14 | raw camera mm"
    cv2.rectangle(image, (0, image.shape[0]-32), (image.shape[1], image.shape[0]), (30, 30, 30), -1)
    cv2.putText(image, legend, (10, image.shape[0]-12), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1)
    cv2.imwrite(str(output/f"detections_{stamp}.png"), image)
    (output/f"detections_{stamp}.json").write_text(json.dumps(record, indent=2)+"\n")
    print(output/f"detections_{stamp}.png")
    print(json.dumps(record, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
