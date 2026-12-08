"""Live laptop-webcam HSV color-basin identifier.

Example:
    python scripts/webcam_basin_demo.py --camera 0 --min-area 500
"""
from __future__ import annotations

import argparse
import hashlib
from datetime import datetime, timezone
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402

from pipette_sim.basin_vision import annotate_observations  # noqa: E402
from pipette_sim.vision_config import load_vision_config  # noqa: E402
from pipette_sim.vision_dataset import grouped_split  # noqa: E402
from pipette_sim.physical_camera import PhysicalCamera, load_profile, write_json
from pipette_sim.hsv_calibration import validate_hsv_profile


def annotate_centering(view, observations, requested_color):
    """Draw the reference in raw image pixels; return a printable readout."""
    height, width = view.shape[:2]
    center = (width // 2, height // 2)
    cv2.line(view, (center[0], 0), (center[0], height - 1), (255, 255, 255), 1)
    cv2.line(view, (0, center[1]), (width - 1, center[1]), (255, 255, 255), 1)
    cv2.circle(view, center, 5, (255, 255, 255), 2)
    candidates = [o for o in observations if o.color == requested_color]
    readout = {"color": requested_color, "reference_pixel_xy": list(center),
               "candidate_count": len(candidates), "status": "NO TARGET"}
    label = f"IMAGE CENTER {center} | {requested_color.upper()}: NO TARGET"
    color = (0, 180, 255)
    if candidates:
        selected = max(candidates, key=lambda o: o.area_px)
        centroid = tuple(int(v) for v in selected.image_center_px)
        error = (centroid[0] - center[0], centroid[1] - center[1])
        x, y, w, h = selected.bbox_px
        clipped = x <= 0 or y <= 0 or x + w >= width or y + h >= height
        status = ("MULTIPLE TARGETS" if len(candidates) != 1 else
                  "CLIPPED TARGET" if clipped else
                  "LOW CONFIDENCE" if selected.confidence < 0.75 else
                  "CENTERED" if max(abs(v) for v in error) <= 5 else "MOVE ROBOT XY")
        readout.update(centroid_px=list(centroid), error_px=list(error), status=status)
        if status == "CENTERED":
            color = (0, 220, 0)
        cv2.line(view, center, centroid, color, 2)
        cv2.circle(view, centroid, 8, color, 2)
        label = (f"{status} | centroid {centroid} -> CENTER {center} | "
                 f"pixel error ({error[0]:+d}, {error[1]:+d})")
    cv2.rectangle(view, (0, 0), (width - 1, 42), (0, 0, 0), -1)
    cv2.putText(view, label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, .58, color, 2)
    return readout


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera", type=int, default=0, help="webcam index (default: 0)")
    parser.add_argument("--min-area", type=float, help="minimum contour area override (webcam default: 500)")
    parser.add_argument("--hsv-config", type=Path, help="versioned HSV JSON settings")
    parser.add_argument("--capture-dir", type=Path, help="new dataset directory; press s to save raw frames")
    parser.add_argument("--camera-role", choices=("side", "wrist"), default="side")
    parser.add_argument("--rack-layout", choices=("grid_2x2", "legacy_row"), default="grid_2x2")
    parser.add_argument("--session-id", help="shared across recordings from the same capture session")
    parser.add_argument("--scene-id", help="shared across views of the same arrangement")
    parser.add_argument("--pose-id", default="manual")
    parser.add_argument("--lighting", default="unspecified")
    parser.add_argument("--requested-color", choices=("red", "green", "blue"))
    parser.add_argument("--width", type=int, help="requested capture width in pixels")
    parser.add_argument("--height", type=int, help="requested capture height in pixels")
    parser.add_argument('--profile', type=Path, help='physical camera profile; use the shared camera adapter and record settings')
    parser.add_argument('--split', choices=('development','validation','test'), help='explicit split for the entire capture session')
    parser.add_argument('--target-type', choices=('ring','tube_color_region'), default='ring')
    parser.add_argument('--backend', choices=('auto','dshow','msmf','v4l2'), default='auto')
    parser.add_argument('--focus', type=float, help='driver manual focus value, as used during camera calibration')
    args = parser.parse_args()
    profile = load_profile(args.profile) if args.profile else None
    if profile:
        args.camera_role = profile['camera']
        if args.width or args.height:
            parser.error('With --profile, set native resolution in the profile instead of --width/--height')
    if args.capture_dir and args.target_type == 'tube_color_region' and not (profile and args.split):
        parser.error('Whole-tube HSV capture requires --profile and an explicit session --split')
    config = load_vision_config(args.hsv_config, args.min_area if args.min_area is not None else
                                (None if args.hsv_config else 500.0))
    session = args.session_id or datetime.now(timezone.utc).strftime("physical_%Y%m%dT%H%M%S%fZ")
    dataset = {"schema_version": 1, "images": [], "capture_failures": []}
    physical = PhysicalCamera(args.camera, profile, backend=args.backend, focus=args.focus) if profile else None
    capture = physical.capture if physical else cv2.VideoCapture(args.camera)
    if args.width and not physical:
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    if args.height and not physical:
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    if not capture.isOpened():
        raise SystemExit(f"Could not open camera {args.camera}. Try another index with --camera.")
    if args.capture_dir:
        args.capture_dir.mkdir(parents=True, exist_ok=False)
        (args.capture_dir / "images").mkdir()
        write_json(args.capture_dir/'manifest.json', dataset)

    window = "RGB basin identifier"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(window, 960, 540)
    print("Webcam demo running. Press s to save a raw frame when --capture-dir is set; q/Esc quits.")
    print("Wrist target centering: put the detected centroid on the white crosshair; S prints the pixel readout.")
    seen_pixels = set()
    try:
        if physical:
            metadata = physical.metadata()
            validate_hsv_profile(config, profile, metadata)
            print('Reported settings:',metadata['reported_controls'])
            for warning in metadata['warnings']:
                print('Camera setting:',warning)
        while True:
            if physical:
                frame, stamp = physical.read()
                validate_hsv_profile(config, profile, physical.metadata())
            else:
                ok, frame = capture.read()
                stamp = {'received_monotonic_s':time.monotonic()}
                if not ok:
                    raise RuntimeError("Could not read a frame from the webcam")
            observations = config.observe(frame, camera=args.camera_role, timestamp_s=time.monotonic())
            view = annotate_observations(frame, observations)
            centering = None
            if args.camera_role == 'wrist' and args.requested_color:
                centering = annotate_centering(view, observations, args.requested_color)
            cv2.putText(view, f'{args.camera_role} | {args.target_type} | split {args.split or grouped_split(session)} | S save raw / Q quit',
                        (10,view.shape[0]-12),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,220,255),1)
            cv2.imshow(window, view)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("s") and centering is not None:
                print("Wrist centering:", centering, flush=True)
            if key == ord("s") and args.capture_dir:
                digest = hashlib.sha256(frame.tobytes()).hexdigest()
                if digest in seen_pixels:
                    print('Duplicate frame not saved; move objects/change view.')
                    continue
                seen_pixels.add(digest)
                identifier = f"frame_{len(dataset['images']):05d}"
                relative = f"images/{identifier}.png"
                if not cv2.imwrite(str(args.capture_dir / relative), frame):
                    raise RuntimeError("Could not save raw frame")
                dataset["images"].append({
                    "id": identifier, "image": relative, "image_size_px": list(frame.shape[1::-1]),
                    "source": "physical", "camera": args.camera_role, "session_id": session,
                    'target_type':args.target_type, 'pixel_sha256':digest,
                    "scene_id": args.scene_id or session, "pose_id": args.pose_id,
                    "split": args.split or grouped_split(session), "annotation_status": "pending", "all_targets_labeled": False,
                    "requested_color": args.requested_color, "targets": [], "rack_bbox_px": None,
                    "captured_utc": datetime.now(timezone.utc).isoformat(),
                    "metadata": {"lighting": args.lighting, "camera_index": args.camera, "rack_layout": args.rack_layout,
                                 'device_profile':profile, 'capture':physical.metadata() if physical else None, 'timestamp':stamp,
                                 "exposure": capture.get(cv2.CAP_PROP_EXPOSURE),
                                 "auto_exposure": capture.get(cv2.CAP_PROP_AUTO_EXPOSURE),
                                 "auto_white_balance": capture.get(cv2.CAP_PROP_AUTO_WB),
                                 "white_balance_temperature": capture.get(cv2.CAP_PROP_WB_TEMPERATURE),
                                 "robot_joint_positions_rad": None}})
                write_json(args.capture_dir/'manifest.json', dataset)
                print(f"Saved {relative}; annotation pending")
            if key in (ord("q"), 27) or cv2.getWindowProperty(window,cv2.WND_PROP_VISIBLE)<1:
                break
    finally:
        physical.close() if physical else capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except (ValueError, cv2.error) as exc:
        raise SystemExit(str(exc))
