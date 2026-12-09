"""One command for the full supervised pipetting sequence on hardware:

  1. hover above the chosen tube        (scripts/plan_top_grasp_hover.py --execute)      type HOVER
  2. insert, aspirate, withdraw         (scripts/run_top_grasp_aspiration.py --execute)  type ASPIRATE
  3. lift, move over the dish, dispense (scripts/run_top_grasp_transfer.py --execute)    type DISPENSE

This wrapper only chains the existing scripts; every safety check, typed approval and
"no retry" rule stays in them. It stops at the first step that does not finish. All reports go
under one run folder: outputs/pipetting_run_<utc>/{hover,aspiration,transfer}.

Several colours (--color red blue green) repeat the three steps per tube, in that order, with
the same tip and the same dish; each tube gets its own subfolder
outputs/pipetting_run_<utc>/<n>_<colour>/{hover,aspiration,transfer}. The next tube's hover is
planned from wherever the previous dispense left the arm.

Before any robot connection it checks that the aspiration config's operator-verified path is
bound to the tip calibration given here (re-bind it after every recalibration).

Example (Windows laptop, overhead C920 = camera 0, Nano on COM5):
  .venv-kinova\\Scripts\\python scripts\\run_pipetting_sequence.py --color red blue ^
      --tip-calibration outputs\\top_grasp_tip_08\\tip_calibration_<utc>.json --motor-port COM5
Add --dry to run all motion with the pipette steps replaced by timed waits (no serial port).
Add --show-commands to print the commands without running anything.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
ASPIRATION_CONFIG = ROOT/"config/top_grasp_aspiration_candidate.json"


def preflight(tip_calibration: Path, depth_mm: float) -> None:
    """Refuse before any motion if aspiration would refuse after the hover."""
    from pipette_sim.top_grasp_aspiration import qualification_blockers
    options = json.loads(ASPIRATION_CONFIG.read_text())
    sha = hashlib.sha256(tip_calibration.read_bytes()).hexdigest()
    bound = (options.get("operator_verified_path") or {}).get("tip_calibration_sha256")
    if bound != sha:
        raise SystemExit("The aspiration config's operator_verified_path is bound to a different tip calibration.\n"
                         "After confirming the tip still enters the tube, re-bind it to this calibration "
                         f"(sha256 {sha}) before running.")
    options.update(insertion_depth_below_rim_mm=depth_mm, _tip_calibration_sha256=sha,
                   alignment_verification="operator_at_hover")
    blockers = qualification_blockers(json.loads(tip_calibration.read_text()), options)
    if blockers:
        raise SystemExit("Aspiration would be refused: " + "; ".join(blockers))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--color", required=True, nargs="+", choices=["red", "green", "blue"],
                        help="source tube ring colour(s); several run one after another, in the order given")
    parser.add_argument("--tip-calibration", type=Path, required=True)
    motor = parser.add_mutually_exclusive_group(required=True)
    motor.add_argument("--motor-port", help="Nano serial port, e.g. COM5 (POC firmware)")
    motor.add_argument("--dry", action="store_true", help="no serial port; pipette steps are timed waits")
    parser.add_argument("--overhead-source", type=int, default=0, help="overhead C920 camera index (laptop: 0)")
    parser.add_argument("--overhead-backend", choices=["dshow", "msmf", "auto"], default="dshow")
    parser.add_argument("--insertion-depth-mm", type=float, default=20., help="depth BELOW THE RIM")
    parser.add_argument("--show-commands", action="store_true", help="print the commands only; no robot, no camera")
    args = parser.parse_args()

    tip = args.tip_calibration.resolve()
    if not tip.exists():
        parser.error(f"Tip calibration not found: {tip}")
    run = ROOT/"outputs"/("pipetting_run_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    camera = ["--overhead-source", str(args.overhead_source), "--overhead-backend", args.overhead_backend]
    actuator = ["--dry-actuator"] if args.dry else ["--motor-port", args.motor_port]
    py = sys.executable
    steps = []
    for n, color in enumerate(args.color, 1):
        base = run if len(args.color) == 1 else run/f"{n}_{color}"
        hover_dir, asp_dir, transfer_dir = base/"hover", base/"aspiration", base/"transfer"
        tag = f"{color.upper()} ({n}/{len(args.color)}) " if len(args.color) > 1 else ""
        steps += [
            (f"{tag}1/3 HOVER", [py, "scripts/plan_top_grasp_hover.py", *camera, "--color", color,
                                 "--tip-calibration", str(tip), "--live-robot", "--execute",
                                 "--confirm-route-clear", "--skip-after-hover-capture",
                                 "--output-dir", str(hover_dir)]),
            (f"{tag}2/3 ASPIRATE", [py, "scripts/run_top_grasp_aspiration.py", "--hover-report",
                                    str(hover_dir/"plan.json"), "--operator-verified-alignment",
                                    "--insertion-depth-mm", str(args.insertion_depth_mm),
                                    *actuator, "--execute", "--output-dir", str(asp_dir)]),
            (f"{tag}3/3 TRANSFER + DISPENSE", [py, "scripts/run_top_grasp_transfer.py",
                                               "--aspiration-report", str(asp_dir/"report.json"), *camera,
                                               *actuator, "--execute", "--output-dir", str(transfer_dir)]),
        ]
    if args.show_commands:
        for name, command in steps:
            print(f"# {name}\n" + subprocess.list2cmdline(command) + "\n")
        return 0

    preflight(tip, args.insertion_depth_mm)
    print(f"Run folder: {run}\nKeep a hand on the E-stop. Each step asks for its own typed approval.\n", flush=True)
    for name, command in steps:
        print(f"===== {name} =====", flush=True)
        code = subprocess.call(command, cwd=ROOT)
        if code != 0:
            print(f"\nSTOPPED at {name} (exit {code}). The robot is left where that step stopped; "
                  "no later step was started. Reports are in the run folder.", file=sys.stderr)
            return code
    print(f"\nSequence finished{' (DRY: no pipette commands)' if args.dry else ''}. Reports: {run}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
