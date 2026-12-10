"""Supervised execution of a planned top-grasp hover. Robot I/O is injected.

Robot interface (see scripts/plan_top_grasp_hover.py KortexTopGrasp, and the
fake in tests/test_top_grasp.py):
  read_pair() -> (commanded_pose, measured_pose)   Kortex tool poses (m, deg)
  joints_deg() -> six signed joint angles
  check_faults()                                   raises on any fault/warning
  tool_configuration() -> dict(x_m, y_m, z_m, theta_x_deg, theta_y_deg, theta_z_deg)
  native_ik(pose, guess_deg) -> six joint angles   controller IK, no motion
  reach_joints(goal_deg, speed_deg_s, monitor)     one finite joint action
  move_cartesian(target_pose, speed_m_s, monitor)  one finite Cartesian action
  stop()

No corrections or retries: any failed check stops and reports. Hover only; no
descent below the planned hover height, no insertion, gripper or pipette motor.
"""
from __future__ import annotations

import numpy as np

from .top_grasp import (POSE_KEYS, check_tip_calibration, pose_rotation, pose_xyz, rotation_xyz_extrinsic,
                        tilt_from_vertical_deg, tip_position, wrap_deg)


def orientation_error_deg(first, second):
    """Angle (deg) of the single rotation that takes one tool orientation to the other."""
    rotation_first, rotation_second = pose_rotation(first), pose_rotation(second)
    # Rotation angle from the trace of the relative rotation matrix (clipped for rounding error).
    return float(np.degrees(np.arccos(np.clip((np.trace(rotation_first.T @ rotation_second)-1)/2, -1, 1))))


def max_joint_difference(first, second):
    """Largest per-joint difference (deg) between two joint vectors, with angles wrapped to +-180."""
    return float(np.max(np.abs(wrap_deg(np.asarray(first, float)-np.asarray(second, float)))))


def check_tool_configuration(actual, expected, *, position_m=1e-5, angle_deg=.01):
    """Refuse if the robot's configured tool frame differs from the one the plan and tip
    calibration were made with."""
    # Compare each of x, y, z, theta_x, theta_y, theta_z.
    for key in POSE_KEYS:
        limit = angle_deg if key.startswith("theta") else position_m
        # Angles are compared with wrap-around (359 deg == -1 deg); positions directly.
        if abs(float(wrap_deg(actual[key]-expected[key])) if key.startswith("theta") else actual[key]-expected[key]) > limit:
            raise ValueError(f"Kortex tool transform {key}={actual[key]} differs from the calibrated "
                             f"{expected[key]}; the model/tip calibration assume the same tool frame")


def execute_plan(robot, plan, settings, tip_calibration, report, save, *, settle, confirm=input):
    """Run lift (optional) -> joint move to vertical pre-hover -> vertical descent to hover."""
    limits = settings["execution"]
    report.update(status="execution_preflight", motion_command_sent=False, insertion_commanded=False,
                  pipette_actuated=False, gripper_commanded=False, actions=[])
    try:
        # Pre-motion checks: accepted tip calibration, no faults, matching tool frame.
        tip = check_tip_calibration(tip_calibration, require_accepted=True)
        robot.check_faults()
        expected_tool = tip_calibration.get("kortex_tool_transform") or settings["tool"]["expected_kortex_tool_transform"]
        check_tool_configuration(robot.tool_configuration(), expected_tool)
        check_tool_configuration(robot.tool_configuration(), settings["tool"]["expected_kortex_tool_transform"])
        joints = robot.joints_deg()
        # The plan is only valid from the joints it was made from.
        if max_joint_difference(joints, plan["start_joints_deg"]) > limits["max_start_joint_change_deg"]:
            raise ValueError("Robot joints changed since planning; re-plan from the current state")
        stages = {stage["name"]: stage for stage in plan["stages"]}
        native = {}
        # For both target poses, ask the robot controller for its own IK solution and check it
        # matches the arm configuration the planner checked for collisions.
        for name, pose_key, model_key in (("transit", "transit_tool_pose", "transit_joints_deg"),
                                          ("hover", "hover_tool_pose", "hover_joints_deg")):
            solution = robot.native_ik(plan[pose_key], plan[model_key])
            difference = max_joint_difference(solution, plan[model_key])
            if difference > limits["max_native_model_joint_difference_deg"]:
                raise ValueError(f"Controller IK for {name} differs {difference:.2f} deg from the checked model "
                                 "solution (different branch); not executing")
            native[name] = list(map(float, solution))
        report.update(native_ik=native, status="ready_to_execute")
        save()
        answer = confirm("Pipette held vertically, full arm/pipette/cable sweep clear, E-stop attended. Type HOVER: ")
        # Anything but the exact word HOVER cancels without moving.
        if answer.strip() != "HOVER":
            report["status"] = "cancelled_by_operator"
            save()
            return report

        def record(name, **values):
            """Log a motion in the report (marked as moving) before it is sent."""
            entry = dict(name=name, status="moving", **values)
            report["actions"].append(entry)
            report.update(status="moving", motion_command_sent=True)
            save()
            return entry

        # 1. optional vertical lift at the current orientation
        if "lift_at_current_orientation" in stages:
            stage = stages["lift_at_current_orientation"]
            commanded, measured = robot.read_pair()
            target = dict(commanded, z_m=commanded["z_m"]+(stage["end_xyz_m"][2]-measured["z_m"]))
            entry = record("lift", commanded_target=target)
            start_xy = pose_xyz(measured)[:2]

            def lift_guard():
                """Stops the lift if the tool drifts sideways or rotates."""
                robot.check_faults()
                pose = robot.read_pair()[1]
                if np.linalg.norm(pose_xyz(pose)[:2]-start_xy) > limits["max_path_deviation_m"]:
                    raise ValueError("Lift left its vertical corridor; stopping")
                if orientation_error_deg(pose, measured) > limits["max_orientation_drift_deg"]:
                    raise ValueError("Orientation drifted during lift; stopping")
            robot.move_cartesian(target, limits["cartesian_speed_m_s"], lift_guard)
            entry.update(status="settled", measured_after=settle(lift_guard))

        # 2. joint-space move to the vertical pre-hover (no Cartesian singularity crossing)
        # Skip the move if the arm is already there (within 0.5 deg on every joint).
        if max_joint_difference(robot.joints_deg(), native["transit"]) > .5:
            entry = record("joint_move_to_vertical_prehover", goal_deg=native["transit"],
                           speed_deg_s=limits["joint_speed_deg_s"])
            robot.reach_joints(native["transit"], limits["joint_speed_deg_s"], robot.check_faults)
            entry["status"] = "settled"
        after = settle(robot.check_faults)
        error = float(np.linalg.norm(pose_xyz(after)-pose_xyz(plan["transit_tool_pose"])))
        tilt = tilt_from_vertical_deg(after)
        joint_error = max_joint_difference(robot.joints_deg(), native["transit"])
        report["prehover_check"] = dict(measured=after, position_error_mm=error*1000, tilt_deg=tilt,
                                        joint_error_deg=joint_error)
        # Before descending, the arm must be at the pre-hover: right position, vertical, right joints.
        if (error > limits["prehover_position_tolerance_m"] or tilt > limits["max_tilt_deg"]
                or joint_error > limits["joint_goal_tolerance_deg"]):
            raise ValueError(f"Pre-hover check failed: {error*1000:.2f} mm, tilt {tilt:.2f} deg, joints "
                             f"{joint_error:.2f} deg; no descent sent")

        # 3. vertical descent, holding the measured orientation
        commanded, measured = robot.read_pair()
        tip_now = tip_position(measured, tip)
        tip_goal = np.asarray(plan["tip_hover_m"], float)
        desired = pose_xyz(measured)+(tip_goal-tip_now)   # orientation unchanged, so tool shift == tip shift
        # Only a small sideways correction is allowed during the descent.
        if np.linalg.norm(desired[:2]-pose_xyz(measured)[:2]) > limits["max_descent_xy_correction_m"]:
            raise ValueError("Descent would need a lateral correction larger than allowed; re-plan")
        target = dict(commanded, **dict(zip(POSE_KEYS[:3], pose_xyz(commanded)+(desired-pose_xyz(measured)))))
        start = pose_xyz(measured)
        line = desired-start
        floor = desired[2]-limits["max_undershoot_m"]
        # Descent shorter than 0.5 mm: nothing to move.
        if np.linalg.norm(line) < .0005:
            # Reach limit forced transit == hover: nothing to descend; still verify the settled tip below.
            final = settle(robot.check_faults)
            tip_final = tip_position(final, tip)
            error = tip_final-tip_goal
            report.update(final_tool_pose=final, final_tip_m=tip_final.tolist(), descent_skipped=True,
                          final_tip_error_mm=(error*1000).tolist(), final_tilt_deg=tilt_from_vertical_deg(final))
            # The settled tip must still be within tolerance of the hover target.
            if np.linalg.norm(error[:2]) > limits["hover_xy_tolerance_m"] or abs(error[2]) > limits["hover_z_tolerance_m"]:
                raise ValueError(f"Settled hover tip error {np.round(error*1000, 2).tolist()} mm exceeds tolerance")
            report.update(status="hover_reached_inspect_alignment", actual_tip_alignment_validated=False)
            save()
            return report
        entry = record("vertical_descent_to_hover", commanded_target=target, expected_tool_xyz_m=desired.tolist())

        def descent_guard():
            """Stops the descent if the tool leaves its straight line, goes too low or tilts."""
            robot.check_faults()
            pose = robot.read_pair()[1]
            position = pose_xyz(pose)
            # Closest point on the planned line (as a 0..1 fraction of its length).
            fraction = np.clip(np.dot(position-start, line)/max(np.dot(line, line), 1e-12), 0, 1)
            if np.linalg.norm(position-(start+fraction*line)) > limits["max_path_deviation_m"]:
                raise ValueError("Descent left its straight-line corridor; stopping")
            if position[2] < floor:
                raise ValueError("Descent went below the hover height; stopping")
            if tilt_from_vertical_deg(pose) > limits["max_tilt_deg"]:
                raise ValueError("Pipette tilted from vertical during descent; stopping")
        robot.move_cartesian(target, limits["descent_speed_m_s"], descent_guard)
        final = settle(descent_guard)
        tip_final = tip_position(final, tip)
        error = tip_final-tip_goal
        entry.update(status="settled", measured_after=final, tip_error_mm=(error*1000).tolist())
        report.update(final_tool_pose=final, final_tip_m=tip_final.tolist(),
                      final_tip_error_mm=(error*1000).tolist(), final_tilt_deg=tilt_from_vertical_deg(final))
        # The settled tip must be within tolerance; no corrective move is ever sent.
        if np.linalg.norm(error[:2]) > limits["hover_xy_tolerance_m"] or abs(error[2]) > limits["hover_z_tolerance_m"]:
            raise ValueError(f"Settled hover tip error {np.round(error*1000, 2).tolist()} mm exceeds tolerance; "
                             "no correction sent")
        report.update(status="hover_reached_inspect_alignment", actual_tip_alignment_validated=False)
        save()
        return report
    except BaseException as exc:
        # Ctrl+C counts as "stopped", anything else as "failed"; never retry.
        report.update(status="stopped" if isinstance(exc, (KeyboardInterrupt, EOFError)) else "failed",
                      reason=f"{type(exc).__name__}: {exc}")
        # Stop the arm only if a motion was started.
        if report.get("motion_command_sent"):
            try:
                robot.stop()
            except Exception as stop_error:
                report["stop_error"] = str(stop_error)
        save()
        raise


__all__ = ["execute_plan", "orientation_error_deg", "check_tool_configuration", "rotation_xyz_extrinsic"]
