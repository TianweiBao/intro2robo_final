"""Randomized rehearsal of the REAL hardware proof code with simulated devices.

Runs HardwareProofBackend + run_proof (search, centering, rim targeting, insert,
motor cycle, withdraw) for random rack placements, slot color assortments and
requested colors. Replaced: Kinova link (arm lands 0-3 mm off target), side-camera
rack watcher (true rack + estimate noise), wrist-camera color detections
(projected from true geometry with calibration error) and the Arduino.

This tests decision logic, reachability and failure handling. It does not test
real camera calibration accuracy, lighting, or physical contact.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

from pipette_sim import proof_hardware as ph
from pipette_sim.autonomy import run_proof
from pipette_sim.hardware_work import opening_position
from pipette_sim.serial_pipette import LegacyCyclePipette

COLORS = ("red", "green", "blue")
RING_RADIUS_M = .014


def rack_pose(x, y, yaw_deg, z=.1735, tilt_deg=2.3):
    c, s = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
    t = np.radians(tilt_deg)
    T = np.eye(4)
    T[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ np.array(
        [[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]])
    T[:3, 3] = [x, y, z]
    return T


class World:
    def __init__(self, rng, rack, slots, *, rack_noise_m=.0004, hint_error_m=.003, map_scale_error=.03,
                 arm_miss_m=.0015, arm_bias_m=.002):
        self.rng, self.rack, self.slots = rng, rack, slots  # slots: color or None per slot 1..4
        self.rack_noise_m, self.arm_miss_m = rack_noise_m, arm_miss_m
        # Real Kortex misses are mostly a repeatable, pose-dependent offset plus small noise.
        self.arm_bias = rng.uniform(-1, 1, 3)*arm_bias_m
        self.hint_error = rng.normal(0, hint_error_m/2, 2)
        self.map_scale = 1+rng.uniform(-map_scale_error, map_scale_error)
        self.frame = 0
        self.pose = None       # measured
        self.commanded = None  # robot's commanded-pose feedback
        self.actions = 0


def noisy_rack(world):
    T = world.rack.copy()
    T[:3, 3] += world.rng.normal(0, world.rack_noise_m, 3)
    return T


class FakeWatch:
    def __init__(self, world):
        self.world, self.reference, self.recent, self.history = world, None, [], []
        self.mode, self.last_reason = "multi_tag", "simulated"
        self.frame = np.zeros((8, 8, 3), np.uint8)
        self.pose = None

    def check(self, force=False):
        raw = noisy_rack(self.world)
        self.history.append({"pose": raw, "mode": "multi_tag", "frame_number": len(self.history)})
        self.recent = (self.recent+[raw])[-7:]
        self.pose = ph.average_rack(self.recent, median=True)
        if self.reference is not None and len(self.recent) >= 3:
            ph.check_rack_unchanged(self.reference, self.pose)
        return True

    def require_fresh(self):
        self.check()
        return self.pose


class FakeWristFeed:
    def __init__(self, world):
        self.world = world

    def read(self):
        self.world.frame += 1
        return np.zeros((8, 8, 3), np.uint8), {"frame_number": self.world.frame,
                                                "received_monotonic_s": time.monotonic()}

    def close(self):
        pass


class FakeVision:
    """Ring centroids from true geometry: c = ref - M_true^-1 (rim_tool - tool - hint_true)."""
    identifier = "simulated"

    def __init__(self, world, backend):
        self.world, self.backend = world, backend

    def observe(self, frame, camera, timestamp_s):
        w = self.world
        b = self.backend
        tool = np.array([w.pose["x_m"], w.pose["y_m"]])
        true_matrix = b.matrix*w.map_scale
        true_hint = b.offset_hint+w.hint_error
        offset = np.asarray(b.teach["tool_minus_opening_at_rim_base_xyz_m"])[:2]
        width, height = b.wrist_profile["image_size_px"]
        radius_px = RING_RADIUS_M/np.sqrt(abs(np.linalg.det(true_matrix)))
        out = []
        for slot, color in enumerate(w.slots):
            if color is None:
                continue
            rim_tool = opening_position(w.rack, b.openings[slot])[:2]+offset
            center = b.reference_px-np.linalg.solve(true_matrix, rim_tool-tool-true_hint)
            center = center+w.rng.normal(0, .7, 2)
            x, y = center-radius_px
            out.append(SimpleNamespace(color=color, image_center_px=tuple(center), area_px=np.pi*radius_px**2*.8,
                                       confidence=.95, bbox_px=(int(x), int(y), int(2*radius_px), int(2*radius_px))))
        # target_candidates rejects rings touching the image border, as on hardware.
        return out


class FakeNano:
    def __init__(self):
        self.done = False
        self.written = []

    def reset_input_buffer(self):
        pass

    def write(self, data):
        self.written.append(data)
        self.done = data == b"1"

    def readline(self):
        if self.done:
            self.done = False
            return b"Cycle complete\r\n"
        time.sleep(.01)
        return b""

    def close(self):
        pass


def run_trial(rng, settings, *, rack, slots, color, output, start=None, **errors):
    world = World(rng, rack, slots, **errors)
    world.pose = dict(start or dict(x_m=.33, y_m=-.01, z_m=.42, theta_x_deg=93.3,
                                    theta_y_deg=179.05, theta_z_deg=93.9))
    world.commanded = dict(world.pose)
    b = ph.HardwareProofBackend(settings, output, show=False)
    b.base = SimpleNamespace(Stop=lambda: None)
    b.cyclic = object()
    b.watch, b.wrist_feed = FakeWatch(world), FakeWristFeed(world)
    b.vision = FakeVision(world, b)
    b.stable = lambda: dict(world.pose)
    def move_to_start():
        # The model-planned joint move (tested separately) ends above the work point
        # at the task orientation; place the simulated arm there.
        world.pose = dict(x_m=float(b.work[0]), y_m=float(b.work[1]),
                          z_m=settings.get("start_height_m", .43), **b.orientation)
        world.commanded = dict(world.pose)
    b.move_to_start = move_to_start
    b.pose = lambda: dict(world.pose)

    def execute(base, target, timeout_s, monitor, translation_speed_m_s=.005):
        world.actions += 1
        miss = world.arm_bias+rng.normal(0, world.arm_miss_m/2, 3)
        world.commanded = dict(target)
        world.pose = dict(target, x_m=target["x_m"]+miss[0], y_m=target["y_m"]+miss[1], z_m=target["z_m"]+miss[2])
        monitor()

    b.motor = LegacyCyclePipette(FakeNano(), monitor=b.pump)
    goal_slot = slots.index(color) if color in slots else None
    result = {"rack_xy_yaw": [float(rack[0, 3]), float(rack[1, 3]),
                              float(np.degrees(np.arctan2(rack[1, 0], rack[0, 0])))],
              "slots": slots, "color": color}
    with patch.object(ph, "read_pair", lambda c: (dict(world.commanded), dict(world.pose))), \
            patch.object(ph, "execute_action_once", execute):
        try:
            report = run_proof(b, color=color, stop_after="cycle", wet=True)
            result["status"] = report["status"]
        except Exception as exc:
            result["status"] = "stopped"
            result["reason"] = str(exc)
    result["actions"] = world.actions
    if result["status"] == "aspiration_cycle_completed":
        chosen = b.selected["slot"]
        true_rim = opening_position(rack, b.openings[goal_slot]) + np.asarray(b.teach["tool_minus_opening_at_rim_base_xyz_m"])
        inserted = [a for a in b.actions if a["name"] == "INSERT vertical"][-1]["measured_after"]
        tip_error = np.array([inserted["x_m"], inserted["y_m"]])-true_rim[:2]
        result.update(chosen_slot=chosen+1, correct_slot=chosen == goal_slot,
                      inserted_tip_xy_error_mm=float(np.linalg.norm(tip_error)*1000),
                      motor=[c["purpose"] for c in b.motor.commands])
    else:
        result["expected_stop"] = goal_slot is None
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--x-range", type=float, nargs=2, default=(.30, .45), help="rack center X (m)")
    parser.add_argument("--y-range", type=float, nargs=2, default=(-.12, .12), help="rack center Y (m)")
    parser.add_argument("--yaw-range", type=float, nargs=2, default=(-45., 45.), help="rack yaw (deg)")
    parser.add_argument("--include-missing-color", action="store_true",
                        help="sometimes request a color that is not in the rack")
    parser.add_argument("--hint-error-mm", type=float, default=3., help="wrist offset-hint error (2 sigma)")
    parser.add_argument("--map-scale-error", type=float, default=.03, help="wrist pixel map scale error")
    parser.add_argument("--arm-miss-mm", type=float, default=.6, help="arm random settling miss (2 sigma)")
    parser.add_argument("--arm-bias-mm", type=float, default=2., help="arm repeatable offset per axis (max)")
    parser.add_argument("--rack-noise-mm", type=float, default=.4, help="side-camera rack noise (1 sigma)")
    args = parser.parse_args()
    errors = dict(hint_error_m=args.hint_error_mm/1000, map_scale_error=args.map_scale_error,
                  arm_miss_m=args.arm_miss_mm/1000, arm_bias_m=args.arm_bias_mm/1000, rack_noise_m=args.rack_noise_mm/1000)
    settings = json.loads((ROOT/"config/proof_of_concept.json").read_text(encoding="utf-8"))
    settings["preview_max_shift_m"] = None  # random placements
    rng = np.random.default_rng(args.seed)
    results = []
    for trial in range(args.trials):
        rack = rack_pose(rng.uniform(*args.x_range), rng.uniform(*args.y_range), rng.uniform(*args.yaw_range))
        slots = [None, *COLORS]
        rng.shuffle(slots)
        slots = list(slots)
        color = str(rng.choice(COLORS))
        if args.include_missing_color and rng.random() < .2:
            slots[slots.index(color)] = None
        with tempfile.TemporaryDirectory() as output:
            result = run_trial(rng, settings, rack=rack, slots=slots, color=color, output=output, **errors)
        results.append(result)
        tag = result["status"]
        extra = (f"slot {result['chosen_slot']} {'OK' if result['correct_slot'] else 'WRONG'}, "
                 f"tip err {result['inserted_tip_xy_error_mm']:.1f} mm" if tag == "aspiration_cycle_completed"
                 else result.get("reason", ""))
        x, y, yaw = result["rack_xy_yaw"]
        print(f"{trial+1:3d} rack ({x:.3f},{y:+.3f}) yaw {yaw:+5.1f}  {color:5s} slots {slots}  -> {tag}: {extra}",
              flush=True)
    done = [r for r in results if r["status"] == "aspiration_cycle_completed"]
    wrong = [r for r in done if not r["correct_slot"]]
    print(f"\nCompleted {len(done)}/{len(results)}; wrong slot {len(wrong)}; "
          f"tip XY error max {max([r['inserted_tip_xy_error_mm'] for r in done], default=float('nan')):.2f} mm")
    return 0 if not wrong else 1


if __name__ == "__main__":
    raise SystemExit(main())
