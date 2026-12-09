"""ROS 2 node: run the PiPER-X wrist RGB-D water-pour policy on the real arm.

Talks to:
  - AgileX `agx_arm_ctrl` (agx_arm_ros, ros2 branch), launched with
        arm_type:=piper_x effector_type:=agx_gripper tcp_offset:='[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]'
      feedback: /feedback/joint_states (joint1..6 rad, `gripper` = total width m), /feedback/tcp_pose,
                /feedback/arm_status
      command:  /control/joint_states (sensor_msgs/JointState; arm joints, and `gripper` width + effort)
  - Orbbec `orbbec_camera` (OrbbecSDK_ROS2 v2-main) for the wrist Gemini 305, launched with
        gemini_301_series.launch.py depth_registration:=true color/depth 1280x800
      /camera/color/image_raw (rgb8), /camera/depth/image_raw (16UC1, mm, aligned to color)

Sequence (one episode per run):
  1. wait for color+depth, joint states, and TCP pose
  2. startup checks: image size/aspect and D2C alignment, center depth, gripper present,
     MuJoCo FK of the flange vs. the driver's /feedback/tcp_pose (live mode refuses to move if off)
  3. [live] slow min-jerk move to the training ready pose, gripper open (skipped in dry-run)
  4. [--record] save a snapshot at the ready pose (input for deploy/check_wrist_cam.py)
  5. [live] wait for Enter, then run the policy (default 5 Hz: same per-step motion as the 10 Hz sim,
     at half the speed); press Enter again to stop early
  6. stop when the policy's poured estimate >= 0.85 for 3 steps, or after 135 steps
  7. [live, --return-to-rack] scripted return of the tube to the slot it came from, then ready pose
  8. save the recording and exit; the arm holds its last target (the driver stays enabled)

Safety: dry-run (shadow mode, publishes nothing) is the default; workspace box and per-step joint cap
(as in training); camera/joint data older than --stale-s holds the arm (nothing is published); a joint
tracking error above --max-track-err ends the episode; Ctrl-C stops publishing. Keep the E-stop in hand.

Examples:
    python3 deploy/ros2_pour_node.py --record deploy_runs                       # shadow mode
    python3 deploy/ros2_pour_node.py --live --ready-only --record deploy_runs   # move to ready, snapshot
    python3 deploy/ros2_pour_node.py --live --return-to-rack --record deploy_runs
"""
from __future__ import annotations

import argparse
import math
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from deploy.pour_controller import (  # noqa: E402
    DEFAULT_CKPT,
    GRIP_OPEN_HALF,
    POLICY_SIZE,
    SIM_MAX_STEPS,
    SIM_POLICY_HZ,
    EpisodeRecorder,
    PiperPourPolicy,
    StopRule,
    center_depth_m,
    check_aspect,
    compare_flange_pose,
    depth_to_policy,
    plan_joint_move,
    plan_return_to_rack,
    rgb_to_policy,
    ros_image_to_numpy,
)
from pour_sim import specs as S  # noqa: E402

ARM_JOINTS = list(S.ARM_JOINTS)
GRIPPER_JOINT = "gripper"
GRIP_EFFORT_RANGE = (0.5, 3.0)  # N, agx_arm_ctrl gripper effort range


def stamp_s(msg) -> float:
    return float(msg.header.stamp.sec) + 1e-9 * float(msg.header.stamp.nanosec)


def run(args: argparse.Namespace) -> None:
    try:
        import rclpy
        from diagnostic_msgs.msg import DiagnosticArray
        from geometry_msgs.msg import PoseStamped
        from rclpy.node import Node
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import Image as RosImage
        from sensor_msgs.msg import JointState
    except ImportError as exc:
        raise RuntimeError(
            "ROS 2 Python packages (rclpy, sensor_msgs, geometry_msgs, diagnostic_msgs) are not importable. "
            "Source /opt/ros/<distro>/setup.bash (and the agx_arm_ros / orbbec workspaces) and run this with "
            "the ROS Python, e.g. inside a venv made with --system-site-packages (see deploy/README.md)."
        ) from exc

    class PourNode(Node):
        def __init__(self):
            super().__init__("piperx_pour_policy")
            self.live = bool(args.live)
            self.pol = PiperPourPolicy(
                args.ckpt,
                device=args.device,
                speed_scale=args.speed_scale,
                joint6_limit_deg=args.joint6_limit_deg,
                cpu_threads=args.cpu_threads,
            )
            self.stop_rule = StopRule(args.stop_poured, args.stop_consecutive, args.max_steps)
            self.grip_effort = float(np.clip(args.grip_effort, *GRIP_EFFORT_RANGE))
            self.policy_period = 1.0 / float(args.rate_hz)

            # Latest sensor data
            self._color_msg = None
            self._depth_msg = None
            self.rgb_p: np.ndarray | None = None     # policy-size RGB
            self.depth_p: np.ndarray | None = None   # policy-size depth (0.1 mm)
            self.rgbd_t = 0.0
            self.rgbd_count = 0
            self.full_rgb_first: np.ndarray | None = None
            self.full_depth_first: np.ndarray | None = None
            self.depth_units_m: float | None = None
            self.q: np.ndarray | None = None
            self.grip_width: float | None = None
            self.js_t = 0.0
            self.tcp: tuple[np.ndarray, np.ndarray] | None = None
            self.image_error: str | None = None

            # State machine
            self.phase = "wait_sensors"
            self.phase_t = time.monotonic()
            self.waypoints: list[tuple[np.ndarray, float]] = []
            self.next_policy_t = 0.0
            self.settle_t = 0.0
            self.infer_ms: list[float] = []
            self.last_q_sent: np.ndarray | None = None
            self.last_grip_sent: float | None = None
            self.stop_reason = ""
            self.finished = False
            self._last_warn: dict[str, float] = {}
            self._enter_count = 0
            self._enter_seen = 0
            self.summary: dict = {}
            self.fk_bad_ticks = 0
            self.fk_max_err_mm = 0.0

            self.recorder = None
            if args.record is not None:
                self.recorder = EpisodeRecorder(
                    args.record,
                    tag=("live" if self.live else "dryrun"),
                    meta={
                        "ckpt": str(self.pol.ckpt_path.resolve()),
                        "ckpt_sha256": self.pol.ckpt_sha256,
                        "mode": "live" if self.live else "dry_run",
                        "args": vars(args),
                        "ready_q": self.pol.ready_q.tolist(),
                    },
                )

            self.create_subscription(RosImage, args.color_topic, self._on_color, qos_profile_sensor_data)
            self.create_subscription(RosImage, args.depth_topic, self._on_depth, qos_profile_sensor_data)
            self.create_subscription(JointState, args.joint_states_topic, self._on_joints, 10)
            self.create_subscription(PoseStamped, args.tcp_pose_topic, self._on_tcp, 10)
            self.create_subscription(DiagnosticArray, args.arm_status_topic, self._on_status, 10)
            self.cmd_pub = self.create_publisher(JointState, args.command_topic, 10)
            self.timer = self.create_timer(1.0 / float(args.script_rate_hz), self._tick)
            threading.Thread(target=self._stdin_loop, daemon=True).start()

            self.get_logger().info(
                f"PiPER-X pour policy [{'LIVE' if self.live else 'DRY-RUN (publishes nothing)'}] "
                f"ckpt={self.pol.ckpt_path.name} sha256={self.pol.ckpt_sha256[:12]} device={self.pol.device} | "
                f"policy {args.rate_hz:.1f} Hz (sim {SIM_POLICY_HZ:.0f} Hz) speed_scale={self.pol.speed_scale:.2f} | "
                f"color={args.color_topic} depth={args.depth_topic} cmd={args.command_topic}"
            )

        # -- helpers ----------------------------------------------------------------------------
        def _warn_throttled(self, key: str, text: str, period: float = 2.0) -> None:
            now = time.monotonic()
            if now - self._last_warn.get(key, 0.0) >= period:
                self._last_warn[key] = now
                self.get_logger().warn(text)

        def _set_phase(self, phase: str) -> None:
            self.phase = phase
            self.phase_t = time.monotonic()
            self.get_logger().info(f"--> phase: {phase}")

        def _stdin_loop(self) -> None:
            for _ in sys.stdin:
                self._enter_count += 1

        def _enter_pressed(self) -> bool:
            if self._enter_count > self._enter_seen:
                self._enter_seen = self._enter_count
                return True
            return False

        def _fk_monitor_ok(self) -> bool:
            """Live only: keep comparing MuJoCo FK with /feedback/tcp_pose while the arm moves."""
            if not self.live or self.tcp is None or self.q is None:
                return True
            chk = compare_flange_pose(self.pol, self.q, *self.tcp)
            self.fk_max_err_mm = max(self.fk_max_err_mm, 1000.0 * chk["pos_err_m"])
            bad = chk["pos_err_m"] > 2.0 * args.fk_tol_m or chk["z_axis_err_deg"] > 2.0 * args.fk_tol_deg
            self.fk_bad_ticks = self.fk_bad_ticks + 1 if bad else 0
            if self.fk_bad_ticks >= 5 and not args.skip_fk_check:
                self.stop_reason = (
                    f"FK mismatch during motion ({1000 * chk['pos_err_m']:.1f} mm, {chk['z_axis_err_deg']:.1f} deg)"
                )
                self.get_logger().error(self.stop_reason + ": the sim kinematics do not match the arm. Holding.")
                self._finish()
                return False
            return True

        def _fresh(self) -> bool:
            if not self._fk_monitor_ok():
                return False
            now = time.monotonic()
            ok_img = self.rgb_p is not None and (now - self.rgbd_t) <= args.stale_s
            ok_js = self.q is not None and (now - self.js_t) <= args.stale_s
            if not (ok_img and ok_js):
                self._warn_throttled(
                    "stale",
                    f"Stale sensors (camera ok={ok_img}, joints ok={ok_js}, limit {args.stale_s:.2f}s): holding.",
                    1.0,
                )
            return ok_img and ok_js

        def _publish(self, q: np.ndarray | None, grip_half: float | None) -> None:
            """Send arm and/or gripper targets (live only). The gripper is sent only when it changes > 2 mm."""
            if not self.live:
                return
            if q is not None:
                msg = JointState()
                msg.header.stamp = self.get_clock().now().to_msg()
                msg.name = ARM_JOINTS
                msg.position = [float(v) for v in q]
                self.cmd_pub.publish(msg)
                self.last_q_sent = np.asarray(q, dtype=float).copy()
            if grip_half is not None:
                width = float(np.clip(2.0 * grip_half, 0.0, 0.1))
                if self.last_grip_sent is None or abs(width - self.last_grip_sent) > 0.002:
                    msg = JointState()
                    msg.header.stamp = self.get_clock().now().to_msg()
                    msg.name = [GRIPPER_JOINT]
                    msg.position = [width]
                    msg.effort = [self.grip_effort]
                    self.cmd_pub.publish(msg)
                    self.last_grip_sent = width

        def _record(self, phase, q_target=None, grip_half=None, out=None) -> None:
            if self.recorder is not None and self.rgb_p is not None and self.q is not None:
                self.recorder.add(
                    phase,
                    self.rgb_p,
                    self.depth_p,
                    self.q,
                    float(self.grip_width or 0.0),
                    q_target=q_target,
                    grip_cmd_width=None if grip_half is None else 2.0 * grip_half,
                    out=out,
                )

        # -- callbacks ---------------------------------------------------------------------------
        def _on_color(self, msg) -> None:
            self._color_msg = msg
            self._try_pair()

        def _on_depth(self, msg) -> None:
            self._depth_msg = msg
            self._try_pair()

        def _try_pair(self) -> None:
            c, d = self._color_msg, self._depth_msg
            if c is None or d is None or abs(stamp_s(c) - stamp_s(d)) > args.sync_slop_s:
                return
            self._color_msg = self._depth_msg = None
            try:
                rgb = ros_image_to_numpy(c)
                depth = ros_image_to_numpy(d)
                check_aspect(rgb.shape[1], rgb.shape[0], "color")
                if depth.shape[:2] != rgb.shape[:2]:
                    raise ValueError(
                        f"depth {depth.shape[1]}x{depth.shape[0]} != color {rgb.shape[1]}x{rgb.shape[0]}: depth is "
                        "not aligned to color. Launch the camera with depth_registration:=true."
                    )
                if self.depth_units_m is None:
                    self.depth_units_m = 1.0 if depth.dtype.kind == "f" else float(args.depth_units_m)
                    zc = center_depth_m(depth, self.depth_units_m)
                    zc_txt = f"{zc:.3f} m (check with a tape measure)" if np.isfinite(zc) else "no valid depth"
                    self.get_logger().info(
                        f"Camera: color {c.encoding} {rgb.shape[1]}x{rgb.shape[0]}, depth {d.encoding} -> "
                        f"{self.depth_units_m:g} m/unit; image-center depth: {zc_txt}"
                    )
                self.rgb_p = rgb_to_policy(rgb, POLICY_SIZE)
                self.depth_p = depth_to_policy(depth, self.depth_units_m, POLICY_SIZE)
                if self.full_rgb_first is None:
                    self.full_rgb_first, self.full_depth_first = rgb, depth
                self.rgbd_t = time.monotonic()
                self.rgbd_count += 1
                self.image_error = None
            except ValueError as exc:
                self.image_error = str(exc)
                self._warn_throttled("img", f"Image problem: {exc}")

        def _on_joints(self, msg) -> None:
            by_name = dict(zip(msg.name, msg.position))
            if all(j in by_name for j in ARM_JOINTS):
                self.q = np.array([by_name[j] for j in ARM_JOINTS], dtype=float)
                self.js_t = time.monotonic()
            if GRIPPER_JOINT in by_name:
                self.grip_width = float(by_name[GRIPPER_JOINT])

        def _on_tcp(self, msg) -> None:
            p, o = msg.pose.position, msg.pose.orientation
            self.tcp = (np.array([p.x, p.y, p.z]), np.array([o.x, o.y, o.z, o.w]))

        def _on_status(self, msg) -> None:
            if not msg.status:
                return
            vals = {kv.key: kv.value for kv in msg.status[0].values}
            lim = vals.get("joint_angle_limit", "")
            if "true" in lim.lower():
                self._warn_throttled("limit", f"Driver reports a joint at its angle limit: joint_angle_limit={lim}", 1.0)
            err = vals.get("err_status", "")
            if err and err not in ("0", "{}", "[]", "None", "normal", "NORMAL"):
                self._warn_throttled("err", f"Driver err_status={err}", 5.0)

        # -- main loop -----------------------------------------------------------------------------
        def _tick(self) -> None:
            if self.finished:
                return
            try:
                getattr(self, f"_phase_{self.phase}")()
            except Exception as exc:  # never keep moving after an unexpected error
                self.get_logger().error(f"{type(exc).__name__} in phase '{self.phase}': {exc}. Holding and exiting.")
                self.stop_reason = f"error: {exc}"
                self._finish()

        def _phase_wait_sensors(self) -> None:
            have = {
                "color+depth": self.rgb_p is not None,
                "joint_states": self.q is not None,
                "tcp_pose": self.tcp is not None,
            }
            if not all(have.values()):
                missing = [k for k, v in have.items() if not v]
                extra = f" ({self.image_error})" if self.image_error else ""
                self._warn_throttled("wait", f"Waiting for {missing}{extra}", 3.0)
                return
            self._startup_checks()

        def _startup_checks(self) -> None:
            log = self.get_logger()
            ok = True
            chk = compare_flange_pose(self.pol, self.q, *self.tcp)
            log.info(
                f"FK check: |MuJoCo flange - /feedback/tcp_pose| = {chk['pos_err_m'] * 1000:.1f} mm, "
                f"flange z-axis {chk['z_axis_err_deg']:.1f} deg (full rotation {chk['rot_err_deg']:.1f} deg, info only); "
                f"FK flange=({chk['fk_x']:.3f}, {chk['fk_y']:.3f}, {chk['fk_z']:.3f}) tcp={np.round(self.tcp[0], 3)}"
            )
            if chk["pos_err_m"] > args.fk_tol_m or chk["z_axis_err_deg"] > args.fk_tol_deg:
                log.error(
                    "FK does not match the driver: joint zero/sign conventions or tcp_offset differ from the sim "
                    "model (launch agx_arm_ctrl with tcp_offset all zeros)."
                )
                if self.live and not args.skip_fk_check:
                    ok = False
            if self.grip_width is None:
                log.error(f"No '{GRIPPER_JOINT}' in {args.joint_states_topic}: launch agx_arm_ctrl with effector_type:=agx_gripper.")
                if self.live:
                    ok = False
            else:
                log.info(f"Gripper width {self.grip_width * 1000:.1f} mm (policy half-opening {self.grip_width * 500:.1f} mm)")
            dq = self.q - self.pol.ready_q
            log.info(
                f"Joints {np.round(self.q, 3)}; ready pose {np.round(self.pol.ready_q, 3)}; "
                f"max |dq| = {np.degrees(np.max(np.abs(dq))):.1f} deg"
            )
            if self.full_rgb_first is not None and self.recorder is not None:
                self.recorder.meta["camera_full_res"] = list(self.full_rgb_first.shape[:2][::-1])
                self.recorder.meta["depth_units_m"] = self.depth_units_m
            if not ok:
                self.stop_reason = "startup checks failed"
                self._finish()
                return
            if self.live:
                q_start = self.q.copy()
                self.waypoints = [
                    (q, GRIP_OPEN_HALF)
                    for q in plan_joint_move(q_start, self.pol.ready_q, args.script_rate_hz, max_vel=args.ready_max_vel)
                ]
                log.info(f"Moving to the ready pose over {len(self.waypoints) / args.script_rate_hz:.1f} s (gripper open).")
                self._set_phase("go_ready")
            else:
                self._set_phase("snapshot")

        def _phase_go_ready(self) -> None:
            if not self._fresh():
                return
            if self.waypoints:
                q, g = self.waypoints.pop(0)
                self._publish(q, g)
                if not self.waypoints:
                    self.settle_t = time.monotonic()
                return
            settled_for = time.monotonic() - self.settle_t
            if settled_for < 1.0:
                return
            err = float(np.max(np.abs(self.q - self.pol.ready_q)))
            if err > math.radians(3.0):
                self._warn_throttled("ready", f"Still {math.degrees(err):.1f} deg from the ready pose; waiting.", 1.0)
                if settled_for > 8.0:
                    self.stop_reason = "arm did not reach the ready pose"
                    self.get_logger().error(self.stop_reason)
                    self._finish()
                return
            self._set_phase("snapshot")

        def _phase_snapshot(self) -> None:
            if not self._fresh():
                return
            self._record("ready")
            if args.ready_only:
                self.stop_reason = "ready_only"
                self._finish()
                return
            if self.live and not args.no_wait:
                self.get_logger().info("At the ready pose. Press Enter to start the policy (Enter again stops it; Ctrl-C quits).")
                self._set_phase("wait_start")
            else:
                self._start_policy()

        def _phase_wait_start(self) -> None:
            if self._enter_pressed():
                self._start_policy()

        def _start_policy(self) -> None:
            self.pol.reset(self.q)
            self.stop_rule.reset()
            self.next_policy_t = time.monotonic()
            self.infer_ms = []
            self._set_phase("policy")

        def _phase_policy(self) -> None:
            now = time.monotonic()
            if now < self.next_policy_t:
                return
            if self._enter_pressed():
                self._end_policy("operator stop (Enter)")
                return
            if not self._fresh():
                return
            if self.live and self.last_q_sent is not None:
                track = float(np.max(np.abs(self.q - self.last_q_sent)))
                if track > args.max_track_err:
                    self._end_policy(f"tracking error {math.degrees(track):.0f} deg > {math.degrees(args.max_track_err):.0f} deg")
                    return
            self.next_policy_t = max(self.next_policy_t + self.policy_period, now + 0.5 * self.policy_period)

            out = self.pol.step(self.rgb_p, self.depth_p, self.q, 0.5 * float(self.grip_width or 2 * GRIP_OPEN_HALF))
            self.infer_ms.append(out.infer_ms)
            self._publish(out.q_target, out.grip_half)
            self._record("policy", out.q_target, out.grip_half, out)

            n = self.pol.steps
            if n % args.log_every == 0 or n == 1:
                self.get_logger().info(
                    f"step {n:3d} cmd=({out.cmd_pos[0]:.3f},{out.cmd_pos[1]:.3f},{out.cmd_pos[2]:.3f}) "
                    f"yaw={math.degrees(out.cmd_yaw):5.1f} roll={math.degrees(out.cmd_roll):5.1f} "
                    f"grip={2000 * out.grip_half:4.1f}mm ik={'ok' if out.ik_ok else 'FAIL'} | est: "
                    f"tube=({out.tube_xyz[0]:.3f},{out.tube_xyz[1]:.3f},{out.tube_xyz[2]:.3f}) "
                    f"dish=({out.dish_xy[0]:.3f},{out.dish_xy[1]:.3f}) grasp={out.grasping:.2f} "
                    f"poured={100 * out.poured:3.0f}% stage={out.stage:.1f} | {out.infer_ms:.0f} ms"
                )
            reason = self.stop_rule.update(out)
            if reason:
                self._end_policy(reason)

        def _end_policy(self, reason: str) -> None:
            self.stop_reason = reason
            ms = self.infer_ms
            self.summary.update(
                {
                    "policy_steps": self.pol.steps,
                    "stop_reason": reason,
                    "grasp_pose": None if self.pol.grasp_pose is None else
                    [self.pol.grasp_pose[0].tolist(), self.pol.grasp_pose[1]],
                    "infer_ms_median": float(np.median(ms)) if ms else None,
                }
            )
            self.get_logger().info(
                f"Policy stopped after {self.pol.steps} steps: {reason}. "
                f"Median inference {self.summary['infer_ms_median'] or float('nan'):.0f} ms."
            )
            if self.live and args.return_to_rack:
                if self.pol.grasp_pose is None:
                    self.get_logger().warn("No grasp was commanded, so there is no slot to return to; holding.")
                else:
                    q0 = self.last_q_sent if self.last_q_sent is not None else self.q
                    self.waypoints = plan_return_to_rack(
                        self.pol, q0, self.pol.grasp_pose, self.pol.cmd_grip, args.script_rate_hz
                    )
                    self.get_logger().info(
                        f"Returning the tube to the rack ({len(self.waypoints) / args.script_rate_hz:.1f} s)."
                    )
                    self._set_phase("return")
                    return
            self._finish()

        def _phase_return(self) -> None:
            if self._enter_pressed():
                self.get_logger().warn("Return-to-rack stopped by operator; holding.")
                self._finish()
                return
            if not self._fresh():
                return
            if self.waypoints:
                q, g = self.waypoints.pop(0)
                self._publish(q, g)
                if len(self.waypoints) % max(1, int(args.script_rate_hz)) == 0:
                    self._record("return", q, g)
                return
            self.summary["returned_to_rack"] = True
            self._finish()

        def _finish(self) -> None:
            if self.finished:
                return
            self.finished = True
            self.summary.setdefault("stop_reason", self.stop_reason)
            self.summary["fk_max_err_mm"] = round(self.fk_max_err_mm, 2)
            if self.recorder is not None:
                path = self.recorder.save(self.summary)
                if path is not None:
                    self.get_logger().info(f"Recording saved: {path}")
            self.get_logger().info(
                f"Done ({self.stop_reason or 'finished'}). The arm holds its last target; the driver stays enabled."
            )

    rclpy.init()
    node = PourNode()
    try:
        while rclpy.ok() and not node.finished:
            rclpy.spin_once(node, timeout_sec=0.05)
    except KeyboardInterrupt:
        node.stop_reason = node.stop_reason or "Ctrl-C"
        node._finish()
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="PiPER-X + wrist Gemini 305 RGB-D pour policy (ROS 2)")
    ap.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--device", default=None, help="torch device (default: cuda if available, else cpu)")
    ap.add_argument("--cpu-threads", type=int, default=4, help="torch threads when running on CPU")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true", help="Send commands to the arm (default: dry-run shadow mode)")
    mode.add_argument("--dry-run", action="store_true", help="Explicit shadow mode (the default)")
    ap.add_argument("--ready-only", action="store_true", help="Stop after reaching the ready pose (and saving a snapshot)")
    ap.add_argument("--return-to-rack", action="store_true", help="After the pour, put the tube back in its slot")
    ap.add_argument("--no-wait", action="store_true", help="Start the policy without waiting for Enter")
    ap.add_argument("--record", type=Path, default=None, help="Directory for per-episode recordings (.npz + .json)")
    # Timing
    ap.add_argument("--rate-hz", type=float, default=5.0,
                    help=f"Policy rate. Each step moves as far as in the {SIM_POLICY_HZ:.0f} Hz sim, so 5 Hz = half speed")
    ap.add_argument("--speed-scale", type=float, default=1.0,
                    help="Scales the per-step motion itself (1.0 = as trained; lower values leave the training distribution)")
    ap.add_argument("--script-rate-hz", type=float, default=20.0, help="Timer and scripted-motion streaming rate")
    ap.add_argument("--ready-max-vel", type=float, default=0.3, help="Peak joint speed (rad/s) of the move to ready")
    # Stop rule
    ap.add_argument("--max-steps", type=int, default=SIM_MAX_STEPS)
    ap.add_argument("--stop-poured", type=float, default=0.85, help="Stop when the poured estimate stays above this")
    ap.add_argument("--stop-consecutive", type=int, default=3)
    # Hardware
    ap.add_argument("--grip-effort", type=float, default=2.0, help="Gripper force (N), driver range 0.5..3.0")
    ap.add_argument("--joint6-limit-deg", type=float, default=None,
                    help="Narrow joint6 to +-this (deg) if your arm's limit is below the model's +-170")
    ap.add_argument("--depth-units-m", type=float, default=0.001, help="Meters per raw unit for integer depth (mm = 0.001)")
    # Safety
    ap.add_argument("--stale-s", type=float, default=0.3, help="Hold if camera or joint data is older than this")
    ap.add_argument("--max-track-err", type=float, default=0.6, help="End the episode if |q - q_sent| exceeds this (rad)")
    ap.add_argument("--fk-tol-m", type=float, default=0.005, help="Startup FK check tolerance (2x while moving)")
    ap.add_argument("--fk-tol-deg", type=float, default=2.0, help="Startup flange z-axis tolerance (2x while moving)")
    ap.add_argument("--skip-fk-check", action="store_true", help="Allow live motion even if the FK check fails")
    ap.add_argument("--sync-slop-s", type=float, default=0.04, help="Max color/depth timestamp difference")
    ap.add_argument("--log-every", type=int, default=5)
    # Topics
    ap.add_argument("--color-topic", default="/camera/color/image_raw")
    ap.add_argument("--depth-topic", default="/camera/depth/image_raw")
    ap.add_argument("--joint-states-topic", default="/feedback/joint_states")
    ap.add_argument("--tcp-pose-topic", default="/feedback/tcp_pose")
    ap.add_argument("--arm-status-topic", default="/feedback/arm_status")
    ap.add_argument("--command-topic", default="/control/joint_states")
    return ap


def main() -> None:
    args = build_parser().parse_args()
    if args.dry_run:
        args.live = False
    if args.ready_only and not args.live:
        print("Note: --ready-only in dry-run just records one snapshot at the current pose.")
    run(args)


if __name__ == "__main__":
    main()
