"""Transfer from a completed aspiration (tip back at the tube hover) to above the dish tag and dispense.

Default: plan only (live robot read + live overhead capture; no motion, no serial).
--execute requires a typed DISPENSE approval before the lift. --dry-actuator runs
the full motion with DISPENSE/RESET replaced by timed waits (no serial port opened).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import cv2
import numpy as np

from pipette_sim.artifact_paths import repo_artifact_path
from pipette_sim.top_grasp import PlanningError, check_tip_calibration, pose_xyz, project_base_points
from pipette_sim.top_grasp_execution import orientation_error_deg
from pipette_sim.top_grasp_transfer import dish_target_from_tag, execute_transfer, plan_dish_route, plan_transfer

# Transfer settings: dish tag, heights above the dish, lift and speed limits.
CONFIG = ROOT/"config/top_grasp_transfer.json"
# Status an aspiration report must have before a transfer may start.
ASPIRATED_STATUS = "aspiration_command_completed_at_hover"


def load_aspiration_context(path):
    """Load a finished aspiration report plus its hover, settings and tip calibration."""
    from scripts.run_top_grasp_aspiration import load_hover_context
    path = repo_artifact_path(path)
    report = json.loads(path.read_text())
    # Accept a report from run_top_grasp_aspiration.py ...
    if report.get("scope") == "permission_based_top_grasp_aspiration_attempt":
        cycle, hover_path = report.get("cycle", {}), report["hover_report"]
    # ... or a hover plan that aspirated right after hovering.
    elif report.get("scope") == "top_grasp_vertical_pipette_hover_plan":   # --aspirate-after-hover runs
        cycle, hover_path = report.get("aspiration_cycle", {}), path
    else:
        raise ValueError("Give an aspiration report.json (run_top_grasp_aspiration) or a hover plan.json "
                         "run with --aspirate-after-hover")
    # The aspiration must have finished with the tip back at the hover.
    if cycle.get("status") != ASPIRATED_STATUS or not cycle.get("final_tool_pose"):
        raise ValueError(f"Aspiration did not finish back at the hover (status {cycle.get('status')!r})")
    hover, settings, calibration = load_hover_context(hover_path)
    return dict(report=report, cycle=cycle, hover=hover, settings=settings, calibration=calibration,
                dry_aspiration=bool(report.get("dry_actuator") or cycle.get("dry_actuator")))


def claim_transfer(source_path, report_path):
    """One approved transfer per aspiration, even if it later fails."""
    source, target = Path(source_path).resolve(), Path(report_path).resolve()
    directory = ROOT/"outputs"/"transfer_claims"
    directory.mkdir(parents=True, exist_ok=True)
    # One claim file per aspiration report, named by a hash of its path.
    key = hashlib.sha256(str(source.relative_to(ROOT)).encode()).hexdigest()
    try:
        # Mode "x" only creates a new file, so a second claim for the same aspiration fails.
        with (directory/(key+".json")).open("x") as stream:
            json.dump(dict(aspiration=str(source), transfer_report=str(target)), stream, indent=2)
    except FileExistsError as exc:
        raise ValueError("This aspiration already has an approved transfer; do not replay it") from exc


def overlay(frame, intrinsics, registration, detection, transfer):
    """Draw the dish tag, source tube, dish target and dispense point on the overhead image."""
    image = frame.copy()
    T_base_from_camera = registration["T_base_from_overhead_camera"]
    cv2.circle(image, tuple(int(round(v)) for v in detection["tag_center_px"]), 6, (0, 255, 255), 2)
    points = [transfer["source_rim_m"], transfer["dish_target_m"], transfer["dispense_tip_m"]]
    pixels = project_base_points(np.asarray(points), intrinsics, T_base_from_camera)
    # Mark each point with a coloured cross and a label.
    for (u, v), colour, label in zip(pixels, [(0, 0, 255), (255, 0, 0), (0, 255, 0)], ["source", "dish", "dispense"]):
        cv2.drawMarker(image, (int(round(u)), int(round(v))), colour, cv2.MARKER_CROSS, 18, 2)
        cv2.putText(image, label, (int(u)+8, int(v)-8), cv2.FONT_HERSHEY_SIMPLEX, .5, colour, 1)
    # Line from the source tube to the dispense point.
    (u0, v0), (u1, v1) = pixels[0], pixels[2]
    cv2.line(image, (int(u0), int(v0)), (int(u1), int(v1)), (255, 255, 255), 1)
    return image


def main():
    """Find the dish with the overhead camera, plan the transfer from the current hover and, with
    --execute, run it after the typed DISPENSE approval."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aspiration-report", type=Path, required=True)
    parser.add_argument("--transfer-config", type=Path, default=CONFIG)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--dry-actuator", action="store_true",
                        help="move for real, but DISPENSE/RESET are timed waits; no serial port opened")
    parser.add_argument("--motor-port", help="Nano serial port (POC firmware); opened only above the dish")
    parser.add_argument("--overhead-source", type=int, help="live C920 index (default from the hover config)")
    parser.add_argument("--overhead-backend", choices=["dshow", "msmf", "auto"],
                        help="capture backend (default from the hover config)")
    parser.add_argument("--ip", default="192.168.1.10")
    parser.add_argument("--username", default="admin")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    # Executing needs either a real motor port or an explicit dry run, never both.
    if args.execute and not (args.motor_port or args.dry_actuator):
        parser.error("--execute requires --motor-port or --dry-actuator")
    if args.motor_port and args.dry_actuator:
        parser.error("--dry-actuator excludes --motor-port")

    context = load_aspiration_context(args.aspiration_report)
    settings, calibration, hover = context["settings"], context["calibration"], context["hover"]
    options = json.loads(args.transfer_config.read_text())
    aspiration_options = json.loads(repo_artifact_path(
        context["report"].get("cycle_config") or "config/top_grasp_aspiration_candidate.json").read_text())
    # Dispensing needs the POC firmware (the legacy firmware has no DISPENSE command).
    if aspiration_options.get("motor_firmware") != "poc" and args.motor_port:
        parser.error("DISPENSE/RESET need the POC firmware (motor_firmware 'poc')")
    tip = check_tip_calibration(calibration, require_accepted=args.execute)
    output = (args.output_dir or ROOT/"outputs"/("top_grasp_transfer_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))).resolve()
    # Reports go into a new folder inside the project; never overwrite an old run.
    if ROOT not in output.parents or output.exists():
        parser.error("Choose a new output directory inside this project")

    from scripts.plan_top_grasp_hover import KortexTopGrasp, capture, read_json, verify_overhead_bundle
    from pipette_sim.aruco_validation import detect_tags
    from pipette_sim.top_grasp import ArmModel
    # Refuse if the overhead camera calibration files have changed.
    verify_overhead_bundle(settings)
    overhead = settings["overhead"]
    intrinsics, registration = read_json(overhead["intrinsics"]), read_json(overhead["registration"])
    output.mkdir(parents=True)
    report = dict(schema_version=1, scope="top_grasp_transfer_dispense", created_utc=datetime.now(timezone.utc).isoformat(),
                  aspiration_report=str(args.aspiration_report), dry_aspiration=context["dry_aspiration"],
                  transfer_config=str(args.transfer_config),
                  transfer_config_sha256=hashlib.sha256(args.transfer_config.read_bytes()).hexdigest(),
                  dry_actuator=bool(args.dry_actuator), status="planning", motion_command_sent=False,
                  pipette_actuated=False, hardware_execution_validated=False, actual_volume_verified=False)

    def save():
        """Write the report to disk (called after every state change)."""
        (output/"report.json").write_text(json.dumps(report, indent=2, default=float)+"\n")
    save()
    robot = None
    try:
        # Take a fresh overhead photo and locate the dish from its ArUco tag.
        frame, metadata = capture(overhead["source"] if args.overhead_source is None else args.overhead_source,
                                  intrinsics, args.overhead_backend or overhead["backend"])
        cv2.imwrite(str(output/"overhead_raw.png"), frame)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        tags = detect_tags(rgb, options["dish_tag_dictionary"], min_cell_px=options["dish_tag_min_cell_px"])
        plate = settings["plate_top_base_z_m"]
        detection = dish_target_from_tag(tags["detections"], options["dish_tag_id"], intrinsics,
                                         registration["T_base_from_overhead_camera"],
                                         plate+options["tag_height_above_plate_mm"]/1000,
                                         plate+options["dish_rim_height_above_plate_mm"]/1000)
        report.update(overhead=dict(metadata=metadata), dish=detection)
        save()

        robot = KortexTopGrasp(args.ip, args.username)
        robot.check_faults()
        current = robot.read_pair()[1]
        recorded = context["cycle"]["final_tool_pose"]
        moved = np.linalg.norm(pose_xyz(current)-pose_xyz(recorded))*1000
        # The arm must still be where the aspiration left it.
        if moved > options["max_source_pose_change_mm"] or orientation_error_deg(current, recorded) > .3:
            raise ValueError(f"Robot is {moved:.2f} mm from the post-aspiration hover; not transferring")
        joints = robot.joints_deg()
        source_rim = hover["target"]["rim_base_m"]
        model = ArmModel()
        try:
            transfer = plan_transfer(model, joints, current, source_rim, detection["dish_target_m"], tip, settings,
                                     options)
        except PlanningError as error:
            # No safe route (usually the dish is out of reach): record why, then stop.
            report.update(status="no_valid_dish_plan", reason=str(error),
                          max_vertical_tool_z_m=error.summary.get("max_vertical_tool_z_m"))
            raise
        report.update(status="plan_ready_no_motion", plan=transfer)
        cv2.imwrite(str(output/"overhead_transfer.png"), overlay(frame, intrinsics, registration, detection, transfer))
        save()
        route = transfer["route"]
        print(json.dumps(dict(dish_tag_base_mm=(np.asarray(detection["tag_center_base_m"])*1000).round(1).tolist(),
                              dispense_tip_mm=(np.asarray(transfer["dispense_tip_m"])*1000).round(1).tolist(),
                              lift_mm=round(transfer["lift"]["dz_m"]*1000, 1), yaw_deg=route["yaw_deg"],
                              transit_clearance_above_dish_rim_mm=route["transit_clearance_above_rim_mm"],
                              max_joint_travel_deg=round(route["max_joint_travel_deg"], 1),
                              dry_aspiration=context["dry_aspiration"]), indent=2), flush=True)
        print("Saved", output/"report.json", "and overhead_transfer.png", flush=True)
        # Without --execute, stop after saving the plan.
        if not args.execute:
            print("PLAN ONLY: no motion, no serial connection.", flush=True)
            return 0

        from scripts.run_top_grasp_aspiration import cycle_settler, dry_actuator
        from pipette_sim.top_grasp_aspiration import open_motor
        from pipette_sim.top_grasp_execution import execute_plan
        settle_options = dict(settle_position_range_mm=settings["execution"].get("settle_position_range_mm", .15),
                              settle_angle_range_deg=settings["execution"].get("settle_angle_range_deg", .1),
                              settle_require_stillness=settings["execution"].get("settle_require_stillness", True))
        settle = cycle_settler(robot, settle_options)
        transfer_report = report.setdefault("transfer", {})
        claimed = [False]

        def confirm(prompt):
            """Ask the operator; a DISPENSE answer also claims this aspiration so it cannot be replayed."""
            answer = input(prompt)
            # Claim once, on the first DISPENSE approval.
            if answer.strip() == "DISPENSE" and not claimed[0]:
                claim_transfer(repo_artifact_path(args.aspiration_report), output/"report.json")
                claimed[0] = True
            return answer

        def save_transfer():
            """Copy the transfer's key status fields to the top of the report, then save it."""
            report.update(status=transfer_report.get("status", "transfer_preflight"),
                          motion_command_sent=transfer_report.get("motion_command_sent", False),
                          pipette_actuated=transfer_report.get("pipette_actuated", False) and not args.dry_actuator)
            save()
        execute_transfer(
            robot, transfer, calibration, settings, options, transfer_report, save_transfer, settle=settle,
            route_executor=lambda r, plan, rep, sv, confirm: execute_plan(r, plan, settings, calibration, rep, sv,
                                                                          settle=settle, confirm=confirm),
            motor_factory=(lambda monitor: dry_actuator("poc", monitor)) if args.dry_actuator else
                          (lambda monitor: open_motor(args.motor_port, "poc", monitor)),
            replan_route=lambda q: plan_dish_route(model, q, source_rim, detection["dish_target_m"], tip, settings,
                                                   options)[0],
            confirm=confirm)
        # Record clearly that a dry run sent no plunger commands.
        if args.dry_actuator:
            transfer_report.update(dry_actuator=True, pipette_actuated=False,
                                   dry_note="No serial port opened; DISPENSE/RESET were timed waits.")
        save_transfer()
        print("Result:", transfer_report["status"], "(DRY: no pipette command)" if args.dry_actuator else "", flush=True)
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        # Failure or Ctrl+C: "refused" if it stopped before a plan existed, otherwise "stopped".
        if report["status"] in ("planning", "plan_ready_no_motion"):
            report["status"] = "transfer_refused" if report["status"] == "planning" else "transfer_stopped"
        report.setdefault("reason", f"{type(exc).__name__}: {exc}")
        print("STOPPED:", exc, file=sys.stderr, flush=True)
        return 1
    finally:
        # Always save the report and disconnect from the robot.
        save()
        if robot is not None:
            robot.close()


if __name__ == "__main__":
    raise SystemExit(main())
