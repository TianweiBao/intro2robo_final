"""Export model-derived object frames and a SIMULATION-ONLY side-camera calibration.

Calibration uses declared camera/base mounting geometry in the model XML, never
detected object poses or runtime simulator data. Hardware needs measured calibration.
"""
import argparse
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from pipette_sim.object_frames import build_object_frames, transform  # noqa: E402


def export_calibration(position=None, target=None, width=1280, height=720):
    scene = ET.parse(ROOT / "models" / "scene.xml").getroot()
    camera = scene.find("worldbody/camera[@name='side']")
    if camera is None:
        raise ValueError("Expected a fixed world-mounted side camera in the model")
    base = ET.parse(ROOT / "models" / "gen3_lite_pipette.xml").find("worldbody/body[@name='base_link']")
    if base is None or any(k in base.attrib for k in ("pos", "quat", "euler", "xyaxes")):
        raise ValueError("Exporter expects the model's untransformed base_link; supply measured calibration for other mounts")
    pos = np.array(position) if position is not None else np.fromstring(camera.attrib["pos"], sep=" ")
    if pos.shape != (3,) or not np.isfinite(pos).all():
        raise ValueError("Camera position must have three finite coordinates")
    if target is None:
        axes = np.fromstring(camera.attrib["xyaxes"], sep=" ")
        right, up = axes[:3], axes[3:]
        right /= np.linalg.norm(right)
        normal = np.cross(right, up)
        normal /= np.linalg.norm(normal)
        up = np.cross(normal, right)
    else:
        normal = pos - np.array(target)
        if not np.isfinite(normal).all() or np.linalg.norm(normal) < 1e-9:
            raise ValueError("Camera look-at target must be finite and separate from camera center")
        normal /= np.linalg.norm(normal)
        right = np.cross([0., 0., 1.], normal)
        if np.linalg.norm(right) < 1e-9:
            raise ValueError("Vertical look-at needs an explicit roll convention; use a nonvertical target")
        right /= np.linalg.norm(right)
        up = np.cross(normal, right)
    optical_rotation = np.column_stack((right, -up, -normal))
    fovy = float(camera.attrib["fovy"])
    f = height / (2 * np.tan(np.radians(fovy) / 2))
    return dict(schema_version=1, scope="simulation_only", camera="side", robot_base_frame="base_link", image_size_px=[width, height],
                camera_matrix=[[f, 0., (width - 1) / 2], [0., f, (height - 1) / 2], [0., 0., 1.]],
                distortion_coefficients=[0., 0., 0., 0., 0.], vertical_fov_deg=fovy,
                T_base_from_camera=transform(optical_rotation, pos).tolist(),
                provenance="Known mounting calibration from declared simulation camera geometry and identity base_link; not estimated from labware/world detections",
                note="OpenCV optical axes. Valid only for this camera mount, resolution, and optics; replace with measured hardware intrinsics/extrinsics. No runtime calibration updates.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration-output", type=Path, default=ROOT / "config" / "camera_side_sim.json")
    parser.add_argument("--position", type=float, nargs=3)
    parser.add_argument("--look-at", type=float, nargs=3)
    args = parser.parse_args()
    if bool(args.position) != bool(args.look_at):
        parser.error("Supply both --position and --look-at")
    frames = ROOT / "config" / "object_frames.json"
    frames.write_text(json.dumps(build_object_frames(), indent=2) + "\n", encoding="utf-8")
    args.calibration_output.write_text(json.dumps(export_calibration(args.position, args.look_at), indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {frames} and {args.calibration_output}")


if __name__ == "__main__":
    main()
