"""Preview the physical rack-relative WORK target without connecting to a robot.

Live: S saves the current rack observation and proposed tool target; Q exits.
--image evaluates a saved image without opening a window. No motion API is used.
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

import cv2
import numpy as np

from pipette_sim.hardware_work import checked_rack, targets_from_teach
from pipette_sim.labware_pose import annotate_frames, estimate_labware, load_calibration, project
from pipette_sim.physical_camera import PhysicalCamera, validate_session_match, write_json, utc_now
from pipette_sim.physical_print import load_physical_object_frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=int, default=3)
    parser.add_argument("--backend", choices=("dshow", "msmf", "v4l2", "auto"), default="dshow")
    parser.add_argument("--teach", type=Path, default=ROOT / "config/rack_work_red_01_candidate.json")
    parser.add_argument("--physical-calibration", type=Path, default=ROOT / "config/physical_calibration.json")
    parser.add_argument("--image", type=Path, help="offline check; no camera, window or robot connection")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / ("physical_work_preview_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    if output.exists():
        parser.error("Choose a new output directory; prior observations are preserved")
    teach = json.loads(args.teach.read_text(encoding="utf-8"))
    profile = teach["camera_profile"]
    intrinsics = load_calibration(teach["side_intrinsics"])
    validate_session_match(intrinsics, profile)
    physical = json.loads(args.physical_calibration.read_text(encoding="utf-8"))
    mount = physical["transforms"]["T_base_from_side_camera"]
    if mount["status"] != "calibrated" or mount["matrix"] is None:
        parser.error("Side-camera registration is unavailable")
    if mount["provenance"] != teach.get("side_extrinsics_provenance"):
        parser.error("Rim teach must be recomputed against the current side-camera registration")
    base_from_camera = np.asarray(mount["matrix"], float)
    geometry = load_physical_object_frames()
    openings = json.loads((ROOT / "config/rack_opening_frames.json").read_text(encoding="utf-8"))
    points = [np.asarray(openings["transforms"][f"T_rack_from_tube_{i}"]["matrix"], float)[:3, 3]
              for i in range(1, 5)]

    def observe(frame):
        if list(frame.shape[1::-1]) != intrinsics["image_size_px"]:
            raise ValueError("Frame resolution differs from the calibrated camera")
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        prediction = estimate_labware(rgb, intrinsics, geometry)
        rack = prediction["objects"]["rack"]
        view = cv2.cvtColor(annotate_frames(rgb, prediction, intrinsics), cv2.COLOR_RGB2BGR)
        result, reason = None, f"Need two rack tags; status {rack['status']}"
        valid = (rack["valid"] and rack["status"] == "ok_multi_tag"
                 and len(rack["contributing_ids"]) >= 2)
        if valid:
            try:
                if rack["reprojection_rmse_px"] > 3.:
                    raise ValueError("Rack reprojection error exceeds 3 px")
                base_from_rack = checked_rack(base_from_camera @ np.asarray(rack["T_camera_from_object"], float))
                targets = targets_from_teach(teach, base_from_rack, teach["taught_opening_rack_xyz_m"])
                result = dict(status="preview_only", created_utc=utc_now(), teach=str(args.teach),
                              teach_sha256=hashlib.sha256(args.teach.read_bytes()).hexdigest(),
                              side_extrinsics_provenance=mount["provenance"],
                              T_base_from_rack=base_from_rack.tolist(),
                              contributing_tag_ids=rack["contributing_ids"],
                              reprojection_rmse_px=rack["reprojection_rmse_px"],
                              targets=targets, motion_command_sent=False,
                              note="WORK is the tool target placing the tip nominally 10 mm above the rack-center rim plane. No physical clearance or tip alignment has been verified.")
                xyz = targets["work_tool_base_xyz_m"]
                reason = "WORK tool XYZ (m): " + ", ".join(f"{v:.4f}" for v in xyz)
                pixels = project([np.zeros(3)] + points, rack["T_camera_from_object"],
                                 np.asarray(intrinsics["camera_matrix"], float),
                                 np.asarray(intrinsics["distortion_coefficients"], float))
                for label, pixel in zip(("RACK CENTER", "1", "2", "3", "4"), pixels):
                    if np.isfinite(pixel).all() and 0 <= pixel[0] < frame.shape[1] and 0 <= pixel[1] < frame.shape[0]:
                        xy = tuple(np.rint(pixel).astype(int))
                        cv2.drawMarker(view, xy, (0, 255, 255), cv2.MARKER_CROSS, 22, 2)
                        cv2.putText(view, label, (xy[0]+12, xy[1]-12), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 255, 255), 2)
            except ValueError as exc:
                reason = str(exc)
        cv2.rectangle(view, (0, 0), (view.shape[1]-1, 78), (0, 0, 0), -1)
        cv2.putText(view, "PREVIEW ONLY | S save | Q quit | rack may move", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, .75, (255, 255, 255), 2)
        cv2.putText(view, reason, (12, 63), cv2.FONT_HERSHEY_SIMPLEX, .7,
                    (0, 255, 0) if result else (0, 180, 255), 2)
        return view, result, reason

    def save(frame, view, result):
        output.mkdir(parents=True, exist_ok=False)
        for name, pixels in (("side_raw.png", frame), ("side_work_overlay.png", view)):
            if not cv2.imwrite(str(output / name), pixels):
                raise ValueError(f"Could not save {name}")
        write_json(output / "work_preview.json", result)
        print(json.dumps(result, indent=2), flush=True)
        print(f"Saved: {output / 'work_preview.json'}", flush=True)

    if args.image:
        frame = cv2.imread(str(args.image))
        if frame is None:
            raise ValueError("Could not read the supplied image")
        view, result, reason = observe(frame)
        if result is None:
            raise ValueError(reason)
        result["source_image"] = str(args.image)
        save(frame, view, result)
        return 0

    camera = None
    window = "Physical WORK preview - no robot connection"
    try:
        camera = PhysicalCamera(args.source, profile, backend=args.backend)
        validate_session_match(intrinsics, profile, camera.metadata())
        cv2.namedWindow(window, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow(window, 1100, 650)
        print("Place the rack with at least two tags visible. Keep it still, then S saves. Q exits.", flush=True)
        print("The yellow center cross marks the rack plane, not the elevated pipette tip.", flush=True)
        while True:
            frame, stamp = camera.read()
            view, result, reason = observe(frame)
            cv2.imshow(window, view)
            key = cv2.waitKey(1) & 0xff
            if key in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                return 0
            if key in (ord("s"), ord("S")):
                if result is None:
                    print("Cannot save:", reason, flush=True)
                    continue
                result["timestamp"] = stamp
                save(frame, view, result)
                return 0
    finally:
        if camera is not None:
            camera.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())
