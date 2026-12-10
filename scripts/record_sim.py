"""Record one randomized simulated pipetting task to an MP4 (side | overhead camera grid).

    python scripts/record_sim.py                 # scene 1 -> outputs/sim_scene1.mp4
    python scripts/record_sim.py --scene 3 --output outputs/my_run.mp4

Scenes use the same seed/sequence as scripts/check_scene.py (section 5), so scene N here is
randomized task N there. Only successful runs are saved (exit code 1 otherwise; try another
scene). Needs an OpenGL context: on Windows set MUJOCO_GL=glfw (done here by default).
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

os.environ.setdefault("MUJOCO_GL", "glfw" if sys.platform == "win32" else "egl")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/"scripts"))

import imageio  # noqa: E402
import numpy as np  # noqa: E402

from check_scene import frame_grid  # noqa: E402
from pipette_sim import scripted  # noqa: E402
from pipette_sim.motion import MotionPrimitives  # noqa: E402
from pipette_sim.randomization import randomize  # noqa: E402
from pipette_sim.sim import PipetteSim  # noqa: E402


def main() -> int:
    """Build scene N, run the scripted task while capturing frames, and save the video if it succeeded."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", type=int, default=1, help="randomized scene number (seed 0 sequence)")
    parser.add_argument("--output", type=Path, help="MP4 path (default outputs/sim_scene<N>.mp4)")
    parser.add_argument("--fps", type=int, default=25)
    args = parser.parse_args()

    sim = PipetteSim()
    rng = np.random.default_rng(0)
    # Draw randomized scenes in the same order as check_scene.py until we reach scene N.
    for _ in range(args.scene + 1):
        info = randomize(sim, rng)
    sim.step(25)
    frames, phase, count = [], {"name": ""}, {"k": 0}
    task = f"Scene {args.scene}: move the {info['target_color'].upper()} liquid to the dish (sim)"

    def on_step():
        """Called every simulation step; keeps every 4th frame for the video."""
        count["k"] += 1
        # Sub-sample to keep the video at real-time-ish speed.
        if count["k"] % 4 == 0:
            frames.append(frame_grid(sim, phase["name"], task))

    result = scripted.run_task(MotionPrimitives(sim, on_step),
                               on_phase=lambda phase_name: phase.update(name="" if phase_name == "return" else phase_name))
    events = sim.events
    # Success = right tube, 1000 uL delivered, no spill and no collisions.
    task_succeeded = (result["source"] == sim.tube_with(info["target_color"]) and abs(result["dest_change_ul"] - 1000) < 1
          and events.spilled_ul < 1e-6 and events.robot_collision_steps == 0 and events.self_collision_steps == 0)
    print(f"scene {args.scene}: {info['target_color']} -> {result['source']}, "
          f"dish +{result['dest_change_ul']:.1f} uL: {'OK' if task_succeeded else 'FAILED (not saved; try another --scene)'}")
    # Only successful runs are saved.
    if task_succeeded:
        video_path = (args.output or ROOT/"outputs"/f"sim_scene{args.scene}.mp4").resolve()
        video_path.parent.mkdir(parents=True, exist_ok=True)
        with imageio.get_writer(video_path, fps=args.fps, codec="libx264", quality=7, macro_block_size=8) as writer:
            # Write all frames, then hold the last frame for one second.
            for frame in frames + [frames[-1]] * args.fps:
                writer.append_data(frame)
        print(f"saved {video_path} ({len(frames) / args.fps:.0f} s)")
    sim.close()
    return 0 if task_succeeded else 1


if __name__ == "__main__":
    raise SystemExit(main())
