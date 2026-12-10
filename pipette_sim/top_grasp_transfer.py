"""Approval-gated transfer: tube hover -> vertical lift -> above the dish tag -> dispense.

Robot, planner, route executor, motor factory, settling and confirmation are
injected; nothing connects to hardware on import. One typed DISPENSE approval
precedes any motion. No recovery motion or retry on failure.
"""
from __future__ import annotations

import copy
import math

import numpy as np

from .top_grasp import (POSE_KEYS, check_cartesian_move, check_tip_calibration, plan_top_grasp_hover,
                        pose_rotation, pose_xyz, tilt_from_vertical_deg, tip_position)
from .top_grasp_execution import check_tool_configuration


def dish_target_from_tag(detections, tag_id, intrinsics, T_base_from_overhead, tag_z_m, rim_z_m):
    """Tag centre -> base XY on the tag plane; target point at dish-rim height."""
    # Convert overhead pixels to robot-base coordinates by intersecting the camera ray with a
    # horizontal plane at a known height.
    from .stationary_targeting import pixel_to_base_plane
    # Keep only detections of the dish's ArUco tag.
    matches = [d for d in detections if d["id"] == tag_id]
    # Refuse if the tag is missing or seen twice: the dish position would be ambiguous.
    if len(matches) != 1:
        raise ValueError(f"Need exactly one dish tag {tag_id} in the overhead image, found {len(matches)}")
    tag = matches[0]
    # Refuse a tag that failed the image checks (cut off, rotated >60 deg, too small, low contrast).
    if not tag.get("passed", False):
        raise ValueError(f"Dish tag {tag_id} failed image-quality checks: {tag.get('checks')}")
    # The tag centre is the mean of its four corner pixels.
    pixel = np.mean(np.asarray(tag["corners_px"], float), axis=0)
    # Project that pixel onto the plane of the tag to get its base-frame position.
    on_tag = np.asarray(pixel_to_base_plane(pixel, intrinsics, T_base_from_overhead, tag_z_m), float)
    # The dispense target is above the tag centre, at the height of the dish rim.
    return dict(tag_id=tag_id, tag_center_px=pixel.tolist(), tag_center_base_m=on_tag.tolist(),
                dish_target_m=[float(on_tag[0]), float(on_tag[1]), float(rim_z_m)])


def source_rack_zone(source_rim_m, settings):
    """Keep-out cylinder around the source rack: the pipette must stay above the rim while
    travelling to the dish."""
    collision = settings["collision"]
    rim = np.asarray(source_rim_m, float)
    return dict(name="source_rack", center_xy_m=rim[:2].tolist(),
                radius_m=float(collision["rack_footprint_radius_m"]+collision["unknown_rack_extra_radius_m"]),
                min_z_m=float(rim[2]+collision["rim_margin_m"]))


def dish_settings(settings, options, source_rim_z_m=None, dish_rim_z_m=None):
    """Hover settings re-targeted at the dish: dispense height and transit above the dish rim.

    The transit is never lower than the post-lift height above the source rim, so the joint
    move crosses over at (about) constant height instead of dipping into the source keep-out."""
    # Work on a copy so the caller's settings are not modified.
    result = copy.deepcopy(settings)
    transit = options["dish_transit_clearance_mm"]
    # When the source rim is known, raise the transit height so the move over to the dish does
    # not drop below the height the tip was lifted to.
    if source_rim_z_m is not None:
        transit = max(transit, (source_rim_z_m-dish_rim_z_m)*1000+options["lift_clearance_above_source_rim_mm"])
    result["hover"].update(clearance_above_rim_mm=options["dispense_clearance_above_dish_rim_mm"],
                           minimum_clearance_mm=min(settings["hover"]["minimum_clearance_mm"],
                                                    options["dispense_clearance_above_dish_rim_mm"]),
                           transit_clearance_above_rim_mm=max(transit, options["dispense_clearance_above_dish_rim_mm"]))
    return result


def plan_dish_route(model, joints_deg, source_rim_m, dish_target_m, tip_in_tool_m, settings, options, *,
                    planner=plan_top_grasp_hover):
    """Plan the route from the lifted pose to the dispense point above the dish, reusing the
    tube-hover planner with dish heights and the source rack as an extra keep-out zone."""
    settings = dish_settings(settings, options, float(source_rim_m[2]), float(dish_target_m[2]))
    return planner(model, joints_deg, dish_target_m, tip_in_tool_m, settings,
                   extra_keep_above=[source_rack_zone(source_rim_m, settings)])


def plan_transfer(model, joints_deg, current_pose, source_rim_m, dish_target_m, tip_in_tool_m, settings, options,
                  *, planner=plan_top_grasp_hover):
    """Lift straight up above the source rack, then a checked route to the dispense point."""
    tip = np.asarray(tip_in_tool_m, float)
    # Only start from a vertical pipette; a tilted one could drip or hit the tube wall.
    if tilt_from_vertical_deg(current_pose) > options["max_tilt_deg"]:
        raise ValueError("Pipette is not vertical at the source hover")
    tip_now = tip_position(current_pose, tip)
    # Lift until the tip is a set clearance above the source rim (no lift if already there).
    lift_tip_z = float(source_rim_m[2])+options["lift_clearance_above_source_rim_mm"]/1000
    lift_dz = max(0., lift_tip_z-tip_now[2])
    start = pose_xyz(current_pose)
    lift_end = start+[0, 0, lift_dz]
    rotation = pose_rotation(current_pose)
    zones = dict(floor_z_m=settings["plate_top_base_z_m"]+settings["collision"]["floor_margin_m"], keep_above=[])
    # Check the straight-up lift in the arm model: IK, joint limits, collisions.
    lift = check_cartesian_move(model, np.asarray(joints_deg, float), start, lift_end, rotation, tip, zones)
    if not lift["ok"]:
        raise ValueError(f"Vertical lift above the source rack fails IK/limits: {lift.get('reason')}")
    lift_joints = lift["end_deg"]
    # Plan the rest of the route (over to the dish and down) from where the lift ends.
    route, summary = plan_dish_route(model, lift_joints, source_rim_m, dish_target_m, tip, settings, options,
                                     planner=planner)
    return dict(lift=dict(start_xyz_m=start.tolist(), end_xyz_m=lift_end.tolist(), dz_m=float(lift_dz),
                          end_joints_deg=list(map(float, lift_joints)), check=lift),
                route=route, route_summary=summary, dispense_tip_m=route["tip_hover_m"],
                source_rim_m=list(map(float, source_rim_m)), dish_target_m=list(map(float, dish_target_m)))


def execute_transfer(robot, transfer, tip_calibration, settings, options, report, save, *, settle,
                     route_executor, motor_factory, replan_route, confirm=input):
    """Run an approved transfer on the robot: lift, move to the dish, dispense, reset.

    replan_route(joints_deg) -> route: re-plans the dish route from the measured joints after the
    lift (the controller's Cartesian lift does not land exactly on the model's IK joints)."""
    report.update(status="transfer_preflight", motion_command_sent=False, pipette_actuated=False,
                  dispense_command_completed=False, actions=[], approval_granted=False)
    motor = None
    try:
        # Pre-motion checks: accepted tip calibration, no robot faults, expected tool frame.
        tip = check_tip_calibration(tip_calibration, require_accepted=True)
        robot.check_faults()
        check_tool_configuration(robot.tool_configuration(), settings["tool"]["expected_kortex_tool_transform"])
        commanded, measured = robot.read_pair()
        # The plan is only valid from where it was made; refuse if the arm has moved since.
        if np.linalg.norm(pose_xyz(measured)-np.asarray(transfer["lift"]["start_xyz_m"]))*1000 > options["max_source_pose_change_mm"]:
            raise ValueError("Robot moved since the transfer was planned; re-plan")
        report.update(status="awaiting_dispense_approval", plan=transfer)
        save()
        prompt = (f"At the source hover. Lift {transfer['lift']['dz_m']*1000:.0f} mm straight up, move over the dish "
                  f"(tag {options['dish_tag_id']}) to tip {transfer['dispense_tip_m'][2]*1000:.0f} mm, then DISPENSE"
                  + (" and RESET (release in air)" if options["reset_after_dispense"] else "")
                  + ". Route and dish clear, E-stop attended. Type DISPENSE to approve: ")
        try:
            answer = confirm(prompt)
        except (EOFError, KeyboardInterrupt):
            # Ctrl+C or a closed input counts as "no approval".
            answer = ""
        # Anything other than the exact word DISPENSE cancels without moving.
        if answer.strip() != "DISPENSE":
            report["status"] = "transfer_cancelled"
            save()
            return report
        report["approval_granted"] = True

        # 1. vertical lift above the source rack, orientation held
        lift = transfer["lift"]
        start_xy = np.asarray(lift["start_xyz_m"][:2])

        def lift_guard():
            """Called repeatedly during the lift; stops it if the pipette drifts sideways or tilts."""
            robot.check_faults()
            pose = robot.read_pair()[1]
            # The lift must stay in a narrow vertical corridor above the tube.
            if np.linalg.norm(pose_xyz(pose)[:2]-start_xy)*1000 > options["max_lift_xy_deviation_mm"]:
                raise ValueError("Lift left its vertical corridor; stopping")
            # The pipette must stay vertical.
            if tilt_from_vertical_deg(pose) > options["max_tilt_deg"]:
                raise ValueError("Pipette tilted during lift; stopping")
        # Skip lifts of less than 0.5 mm (already high enough).
        if lift["dz_m"] > .0005:
            commanded = robot.read_pair()[0]
            target = dict(commanded, z_m=commanded["z_m"]+lift["dz_m"])
            report["actions"].append(dict(name="lift_above_source_rack", commanded_target=target, status="moving"))
            report.update(status="lifting", motion_command_sent=True)
            save()
            robot.move_cartesian(target, options["lift_speed_m_s"], lift_guard)
            after = settle(lift_guard)
            report["actions"][-1].update(status="settled", measured_after=after)
            save()

        # 2. checked route to the dispense point (approval already given above)
        route = replan_route(robot.joints_deg())
        preview_yaw = transfer["route"]["yaw_deg"]
        # The re-planned route must match what the operator approved: same tool heading
        # (within the limit, angles wrapped to +-180 deg) ...
        if abs((route["yaw_deg"]-preview_yaw+180) % 360-180) > options.get("max_replan_yaw_change_deg", 30.):
            raise ValueError(f"Re-planned dish route yaw {route['yaw_deg']:.0f} deg differs from the approved "
                             f"{preview_yaw:.0f} deg; not moving")
        # ... and the same dispense point (within 0.5 mm).
        if np.linalg.norm(np.subtract(route["tip_hover_m"], transfer["dispense_tip_m"]))*1000 > .5:
            raise ValueError("Re-planned dispense point differs from the approved one")
        report["executed_route"] = route
        report.update(status="moving_to_dish")
        save()
        route_report = report.setdefault("route_execution", {})
        # Execute the route; the DISPENSE approval above covers it, so auto-answer its prompt.
        route_executor(robot, route, route_report, save, confirm=lambda _prompt: "HOVER")
        report["motion_command_sent"] = True
        # Stop if the arm did not reach the point above the dish.
        if route_report.get("status") != "hover_reached_inspect_alignment":
            raise ValueError(f"Route to the dish did not complete: {route_report.get('status')} "
                             f"{route_report.get('reason', '')}")

        # 3. dispense in air above the dish
        dispense_tip = np.asarray(transfer["dispense_tip_m"], float)

        def monitor():
            """Called while the plunger moves; stops it if the tip leaves the dispense point."""
            robot.check_faults()
            pose = robot.read_pair()[1]
            # Reject corrupt feedback (NaN or infinite pose values).
            if not all(math.isfinite(pose[k]) for k in POSE_KEYS):
                raise ValueError("Nonfinite robot feedback")
            error = tip_position(pose, tip)-dispense_tip
            # Allow at most 3 mm of tip drift sideways or vertically.
            if np.linalg.norm(error[:2])*1000 > 3. or abs(error[2])*1000 > 3.:
                raise ValueError("Tip left the dispense point")
        monitor()
        report.update(status="connecting_actuator_above_dish")
        save()
        # Open the Nano serial link only now, with the tip in place over the dish.
        motor = motor_factory(monitor)
        report.update(status="dispensing", pipette_actuated=True)
        save()
        motor.dispense()
        motor.wait(options["dispense_dwell_s"])
        # Optionally release the plunger again (draws air, not liquid, since the tip is in air).
        if options["reset_after_dispense"]:
            motor.reset()
        report.update(status="dispensed_above_dish", dispense_command_completed=True,
                      motor_commands=list(motor.commands), final_tool_pose=robot.read_pair()[1])
        save()
        return report
    except BaseException as exc:
        # Any failure (including Ctrl+C): record why, stop the robot and motor, never retry.
        report.update(status="transfer_stopped", reason=f"{type(exc).__name__}: {exc}", recovery_motion_sent=False)
        # Only send a stop if a motion was actually started.
        if report["motion_command_sent"]:
            try:
                robot.stop()
            except Exception as stop_error:
                report["robot_stop_error"] = str(stop_error)
        # Stop the plunger if the motor link was opened.
        if motor is not None:
            try:
                motor.stop()
            except Exception as stop_error:
                report["motor_stop_error"] = str(stop_error)
        save()
        raise
    finally:
        # Always record the motor commands sent and close the serial port.
        if motor is not None:
            report["motor_commands"] = list(motor.commands)
            try:
                motor.close()
            except Exception as close_error:
                report["motor_close_error"] = str(close_error)
            save()
