"""Demonstrate current robot FK + fresh side-camera RGB poses in a named graph.

Virtual mounting relationships are explicitly simulation-only. No runtime labware
truth enters the graph, and no robot motion is commanded.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from pipette_sim.coordinate_frames import add_labware_estimates  # noqa: E402
from pipette_sim.labware_pose import annotate_frames, estimate_labware, load_calibration  # noqa: E402
from pipette_sim.object_frames import load_object_frames  # noqa: E402
from pipette_sim.sim import PipetteSim  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "coordinate_frames")
    args = parser.parse_args()
    calibration = load_calibration(ROOT / "config" / "camera_side_sim.json")
    geometry = load_object_frames()
    sim = PipetteSim()
    try:
        graph = sim.coordinate_frames()
        # The saved optical calibration must describe this virtual camera.
        saved = np.array(calibration["T_base_from_camera"])
        current = graph.resolve(to_frame="base", from_frame="side_camera").matrix
        if not np.allclose(saved, current, atol=1e-6, rtol=0):
            raise ValueError("Saved side-camera mount is stale; regenerate with scripts/build_vision_geometry.py")
        width, height = calibration["image_size_px"]
        rgb = sim.render("side", width, height)
        prediction = estimate_labware(rgb, calibration, geometry)
        add_labware_estimates(graph, prediction, camera_frame="side_camera")
        snapshot = dict(scope="simulation_demo", relations=graph.to_dict(), derived={}, unavailable=[])
        for source in ("flange", "tcp", "side_camera", "wrist_camera", "rack", "dish", "tube_1", "tube_2", "tube_3", "tube_4"):
            try:
                entry = graph.resolve(to_frame="base", from_frame=source)
            except KeyError:
                snapshot["unavailable"].append(f"T_base_from_{source}")
                continue
            snapshot["derived"][entry.name] = entry.to_dict()
            print(f"{entry.name}: origin in base = {entry.matrix[:3, 3].round(6).tolist()} m")
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "snapshot.json").write_text(json.dumps(snapshot, indent=2) + "\n", encoding="utf-8")
        (args.output_dir / "rgb_estimates.json").write_text(json.dumps(prediction, indent=2) + "\n", encoding="utf-8")
        for name, pixels in (("side_rgb.png", rgb), ("side_axes.png", annotate_frames(rgb, prediction, calibration))):
            if not cv2.imwrite(str(args.output_dir / name), cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR)):
                raise RuntimeError(f"Could not write {name}")
        print(f"Wrote {args.output_dir}; opening frames are physical slots, occupancy unknown")
    finally:
        sim.close()


if __name__ == "__main__":
    main()
