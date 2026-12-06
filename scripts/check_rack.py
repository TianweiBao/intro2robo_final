"""Verify all four empty-slot arrangements, optionally transferring from all 12 occupied positions."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from itertools import combinations
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402

from pipette_sim import specs as S  # noqa: E402
from pipette_sim.motion import MotionPrimitives  # noqa: E402
from pipette_sim.rack_layout import LAYOUT, LAYOUT_ID, SLOT_NAMES  # noqa: E402
from pipette_sim.scripted import run_task  # noqa: E402
from pipette_sim.sim import COLORS, PipetteSim  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "rack_import_check")
    parser.add_argument("--no-tasks", action="store_true", help="render all arrangements without running transfers")
    parser.add_argument("--volume-ml", type=float, default=14.0, help="initial fill (default: lower randomized fill, 14 mL)")
    args = parser.parse_args()
    if not 0 < args.volume_ml * 1000 <= S.SOURCE_TUBE.capacity_ul:
        parser.error("Initial volume must fit the modeled tube")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    sim, rows = PipetteSim(), []
    try:
        for active in combinations(SLOT_NAMES, 3):
            sim.reset(active_slots=active, tube_volumes=args.volume_ml * 1000)
            empty = sim.empty_slots[0]
            for camera in ("side", "top", "wrist", "overview"):
                rgb = sim.render(camera, 960, 540)
                if not cv2.imwrite(str(args.output_dir / f"{empty}_empty_{camera}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
                    raise RuntimeError("Could not write rack preview")
            for color in (() if args.no_tasks else COLORS):
                sim.reset(active_slots=active, target_color=color, tube_volumes=args.volume_ml * 1000)
                result = run_task(MotionPrimitives(sim))
                events = asdict(sim.events)
                passed = (abs(result["dest_change_ul"] - S.PIPETTE_VOLUME_UL) < 1
                          and abs(result["source_change_ul"] + S.PIPETTE_VOLUME_UL) < 1
                          and result["source"] == sim.source_tube
                          and events["spilled_ul"] < 1e-6 and events["wrong_source_ul"] < 1e-6
                          and not any(events[k] for k in ("robot_collision_steps", "self_collision_steps", "tip_contact_steps")))
                rows.append(dict(empty_slot=empty, tube_slots=dict(sim.tube_slots), **result, events=events, passed=passed))
                print(f"Empty {empty}; {color} from {result['source_slot']}: {result['dispensed_ul']:.1f} uL {'PASS' if passed else 'FAIL'}", flush=True)
    finally:
        sim.close()
    report = dict(layout_name=LAYOUT["name"], layout_id=LAYOUT_ID,
                  initial_volume_ul=args.volume_ml * 1000, cases=rows,
                  tasks_run=not args.no_tasks, passed=sum(r["passed"] for r in rows), total=len(rows))
    (args.output_dir / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    lines = ["# Uploaded rack verification", "", f"Layout: {LAYOUT['name']} ({LAYOUT_ID})",
             f"Initial fill: {args.volume_ml:g} mL; task results: {report['passed']}/{len(rows)}", "",
             "All four possible empty-slot layouts are rendered in side/top/wrist/overview views.",
             "Tubes are fixed in the rack; this validates robot clearances, not a dynamic seating model.", "",
             "| Empty slot | Color | Source slot | Delivered (uL) | Result |", "|---|---|---|---:|---|"]
    lines += [f"| {r['empty_slot']} | {r['color']} | {r['source_slot']} | {r['dispensed_ul']:.1f} | {'PASS' if r['passed'] else 'FAIL'} |" for r in rows]
    if args.no_tasks:
        lines += ["", "Transfers were not run (--no-tasks)."]
    (args.output_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote previews and report to {args.output_dir}")
    return 0 if all(r["passed"] for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
