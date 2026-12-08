"""One supervisor: MuJoCo rehearsal or read-only/finite-action hardware proof.

Hardware defaults to shadow mode. --execute prints a concrete preparation route
and requires typed RUN. The default stopping point is aligned, above the tube.
Use --stop-after cycle for dry insertion/withdrawal; --wet also requires
--motor-port. --motor-firmware legacy (default) uses servo_reader.ino: one
press/release cycle in air as a check, then one while inserted. --motor-firmware
poc uses servo_reader_poc.ino (press in air, release while inserted).
No dish transfer is attempted.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipette_sim.autonomy import run_proof
from pipette_sim.physical_camera import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("sim", "hardware"), required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "config/proof_of_concept.json")
    parser.add_argument("--color", choices=("red", "green", "blue"), default="red")
    parser.add_argument("--stop-after", choices=("prepared", "work", "aligned", "cycle"), default="aligned")
    parser.add_argument("--seed", type=int, default=40)
    parser.add_argument("--side-source", type=int)
    parser.add_argument("--wrist-source", type=int)
    parser.add_argument("--ip", default="192.168.1.10")
    parser.add_argument("--username", default="admin")
    parser.add_argument("--model-python", type=Path, default=Path(sys.executable).parent.parent / "mujoco/python.exe")
    parser.add_argument("--motor-port", help="Arduino Nano serial port, e.g. COM6")
    parser.add_argument("--motor-firmware", choices=("legacy", "poc"), default="legacy",
                        help="legacy = servo_reader.ino (default); poc = servo_reader_poc.ino")
    parser.add_argument("--no-view", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--wet", action="store_true")
    args = parser.parse_args()
    if args.wet and args.stop_after != "cycle":
        parser.error("--wet requires --stop-after cycle")
    if args.backend == "hardware" and args.wet and (not args.execute or not args.motor_port):
        parser.error("Wet hardware operation requires --execute and --motor-port")
    settings = json.loads(args.config.read_text(encoding="utf-8"))
    if settings.get("schema_version") != 1 or not 0 < settings["insertion_depth_m"] <= .020:
        parser.error("Proof config must use schema 1 and insertion depth at most 20 mm")
    output = args.output_dir or ROOT / "outputs" / ("pipetting_proof_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    if output.exists():
        parser.error("Choose a new output directory to preserve prior runs")
    output.mkdir(parents=True)
    backend = None
    report = {"status": "opened", "backend": args.backend, "color": args.color, "wet": args.wet,
              "stop_after": args.stop_after, "phases": [], "settings": settings,
              "motion_command_sent": False, "pipette_actuated": False}

    def save():
        if backend is not None:
            report["actions"] = backend.actions
            report["motor_commands"] = backend.motor.commands
            if args.backend == "hardware":
                report["motion_command_sent"] = backend.motion_sent
                if getattr(backend, "located", None):
                    report["located_rack"] = backend.located
                report["pipette_actuated"] = any(r["operation"] in ("PREPARE", "ASPIRATE", "DISPENSE", "RESET", "CYCLE")
                                                   for r in backend.motor.commands)
        write_json(output / "report.json", report)

    def phase(name):
        print(f"Phase: {name}", flush=True)
        report["phases"].append(name)
        save()

    try:
        print(f"Report: {output / 'report.json'}", flush=True)
        if args.backend == "sim":
            from pipette_sim.proof_simulation import SimulationProofBackend
            backend = SimulationProofBackend(output, color=args.color, seed=args.seed,
                                               insertion_depth_m=settings["insertion_depth_m"])
        else:
            from pipette_sim.proof_hardware import HardwareProofBackend, preparation_route
            backend = HardwareProofBackend(settings, output, side_source=args.side_source,
                                             wrist_source=args.wrist_source, show=not args.no_view)
            backend.color = args.color
            backend.connect(args.ip, args.username)
            backend.locate()
            report["robot_model_check"] = backend.model_check(args.model_python)
            current = backend.stable()
            start_move = backend.plan_start_move()
            plan = "model-planned start above the rack at the task orientation"
            print(f"Task route joint margin {start_move['route_margin_deg']:.1f} deg (tightest: {start_move['route_limit']})", flush=True)
            if start_move["stages_deg"]:
                print(f"Start move: joints {[round(v, 1) for v in start_move['start_deg']]} -> "
                      f"{[round(v, 1) for v in start_move['goal_deg']]} in {len(start_move['stages_deg'])} stage(s); "
                      f"model clearance margin {start_move['worst']['clearance_m']*1000:.0f} mm; "
                      f"tool ends near {[round(v, 3) for v in start_move['end_tool_xyz_m']]}", flush=True)
            else:
                print("Already at the planned start pose; no joint move needed.", flush=True)
            report["preflight"] = {"current_tool_pose": current, "start_move": start_move, "preparation": plan,
                                    "work_tool_xyz_m": backend.work.tolist(),
                                    "rack_tracking_mode": backend.watch.mode,
                                    "motion_profile": (f"joint move to start pose at {settings.get('start_move_joint_speed_deg_s', 10.)} deg/s; "
                                                       f"native finite Cartesian actions, {settings.get('transit_speed_m_s', .005)*1000:.0f} mm/s "
                                                       "transit, 5 mm/s near rack; no velocity pulses")}
            save()
            print(json.dumps(report["preflight"], indent=2), flush=True)
            if not args.execute:
                report["status"] = "shadow_ready"
                print("Shadow complete: no robot or motor motion sent. Add --execute to run the printed approach.", flush=True)
                return 0
            if args.wet:
                backend.attach_motor(args.motor_port, args.motor_firmware)
                report["motor_firmware"] = args.motor_firmware
                if args.motor_firmware == "legacy":
                    print(f"Opened {args.motor_port} (servo_reader.ino; cannot be identified until its first cycle).", flush=True)
                    print("The first press/release cycle runs in air above the tube; the second runs inserted.", flush=True)
                else:
                    print(f"Identified servo_reader_poc firmware on {args.motor_port}.", flush=True)
                print("Water must cover the tip at 20 mm insertion.", flush=True)
            else:
                print("Dry mode: Arduino is not opened or actuated.", flush=True)
            print("Review the complete tool/camera sweep during preparation, transit and lowering.", flush=True)
            print(f"Stopping point: {args.stop_after}. Q in either camera or Ctrl+C stops. Type RUN to begin.", flush=True)
            if input("RUN > ").strip().upper() != "RUN":
                report["status"] = "cancelled"
                return 0
            fresh = backend.stable()
            from pipette_sim.hardware_work import pose_xyz, orientation_error_deg
            import numpy as np
            if np.linalg.norm(pose_xyz(fresh)-pose_xyz(current)) > .002 or orientation_error_deg(fresh, current) > .5:
                raise ValueError("Robot changed after the printed preparation plan; restart preflight")
        result = run_proof(backend, color=args.color, stop_after=args.stop_after, wet=args.wet, on_phase=phase)
        report["result"] = result
        report["status"] = result["status"]
        if args.backend == "sim":
            report["evaluation_only"] = backend.evaluation()
        print(f"Result: {report['status']}", flush=True)
        if args.backend == "hardware" and args.stop_after == "aligned":
            print("Check the actual tip is centered above the opening and nominally 10 mm above its rim.", flush=True)
        return 0
    except (KeyboardInterrupt, EOFError):
        report["status"] = "operator_stopped"
        if backend is not None:
            backend.stop()
            backend.motor.stop()
        return 1
    except Exception as exc:
        report.update(status="failed", reason=str(exc))
        print(f"Proof stopped: {exc}", file=sys.stderr, flush=True)
        return 1
    finally:
        save()
        if backend is not None:
            backend.close()


if __name__ == "__main__":
    raise SystemExit(main())
