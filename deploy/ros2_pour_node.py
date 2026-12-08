"""ROS 2 closed-loop deployment node for single-tube water pick-and-pour on Kinova Gen3 lite.

Integrates with:
  - Course `project_cameras` / `v4l2_camera` USB webcam driver (Logitech C920 overhead RGB)
  - Kinova `ros2_kortex` (`kortex_bringup`) joint trajectory controller & 2F gripper action server

Safety defaults:
  - `dry_run:=true` by default ("shadow mode"): runs live visual inference & logs predicted
    actions + auxiliary tube/slot/dish estimates without sending commands to the robot.
  - Workspace bounding cage, single-step joint excursion clamp, speed scaling, and stale-image watchdog.
  - Automatically detects `grasp_mode` (`side` or `top_down`) and `layout` (`shared` or `compact`)
    from the trained checkpoint metadata.

Example usage:
    # 1. Shadow mode perception & action check (no robot motion):
    python3 deploy/ros2_pour_node.py --ckpt outputs/pour_rl_water_side/visual_ppo_best.pt --dry-run

    # 2. Live closed-loop execution (start at speed-scale 0.5):
    python3 deploy/ros2_pour_node.py --ckpt outputs/pour_rl_water_side/visual_ppo_best.pt --live --speed-scale 0.5
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pour_sim import specs as S  # noqa: E402
from pour_sim.env import ACT_DIM, ACTION_SCALE, AUX_DIM, PROPRIO_DIM, VIS_AUX_DIM  # noqa: E402
from pour_sim.ik import GripperIK, extract_angles_for_mode  # noqa: E402
from rl.networks import VisualStudentPolicy  # noqa: E402


def decode_ros_image(msg) -> np.ndarray:
    """Decode ROS 2 sensor_msgs/Image (rgb8/bgr8/rgba8/bgra8) to uint8 HxWx3 RGB without cv_bridge."""
    h, w = int(msg.height), int(msg.width)
    enc = msg.encoding.lower()
    raw = np.frombuffer(msg.data, dtype=np.uint8)
    if enc in ("rgb8", "bgr8"):
        img = raw.reshape(h, w, 3)
        return img[:, :, ::-1].copy() if enc == "bgr8" else img.copy()
    if enc in ("rgba8", "bgra8"):
        img = raw.reshape(h, w, 4)[:, :, :3]
        return img[:, :, ::-1].copy() if enc == "bgra8" else img.copy()
    raise ValueError(f"Unsupported ROS image encoding: {msg.encoding}")


class VisualPourController:
    """Hardware-agnostic closed-loop wrapper around VisualStudentPolicy + GripperIK + safety cage."""

    def __init__(
        self,
        ckpt_path: Path,
        speed_scale: float = 0.6,
        device: str | None = None,
        grasp_mode: str | None = None,
        layout: str | None = None,
    ):
        self.speed_scale = float(np.clip(speed_scale, 0.1, 1.0))
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        c_cfg = ckpt.get("config", {})
        self.grasp_mode = grasp_mode or ckpt.get("grasp_mode") or c_cfg.get("grasp_mode", "side")
        self.layout = layout or ckpt.get("layout") or c_cfg.get("layout", "shared")
        if self.grasp_mode == "side":
            self.layout = "shared"

        arm_xml = ROOT / "models" / "gen3_lite_only.xml"
        self.kin_model = mujoco.MjModel.from_xml_path(str(arm_xml))
        self.ik = GripperIK(self.kin_model)

        if self.layout == "shared":
            self.ws_low = np.array(S.SHARED_WORKSPACE_LOW, dtype=float)
            self.ws_high = np.array(S.SHARED_WORKSPACE_HIGH, dtype=float)
        else:
            self.ws_low = np.array(S.WORKSPACE_LOW, dtype=float)
            self.ws_high = np.array(S.WORKSPACE_HIGH, dtype=float)
        self.yaw_range = S.SIDE_YAW_RANGE if self.grasp_mode == "side" else S.YAW_RANGE
        self.angle_range = S.SIDE_ROLL_RANGE if self.grasp_mode == "side" else S.TILT_RANGE
        self.grip_open = S.GRIPPER_CMD_OPEN_SIDE if self.grasp_mode == "side" else S.GRIPPER_CMD_OPEN
        self.grip_closed = S.GRIPPER_CMD_CLOSED

        self.ws_mid = 0.5 * (self.ws_low + self.ws_high)
        self.ws_half = 0.5 * (self.ws_high - self.ws_low)
        self.jnt_mid = 0.5 * (self.ik.lo + self.ik.hi)
        self.jnt_half = 0.5 * (self.ik.hi - self.ik.lo)

        self.rgb_w, self.rgb_h = ckpt.get("rgb_size", [256, 144])
        self.policy = VisualStudentPolicy(
            proprio_dim=ckpt.get("proprio_dim", PROPRIO_DIM),
            act_dim=ACT_DIM,
            vis_aux_dim=ckpt.get("vis_aux_dim", VIS_AUX_DIM),
            aux_dim=ckpt.get("aux_dim", AUX_DIM),
            vis_dim=128,
            gru_dim=256,
            pretrained_backbone=False,
            freeze_stem=False,
        ).to(self.device)
        self.policy.load_state_dict(ckpt["student_state"])
        self.policy.eval()

        self.reset_state()

    def reset_state(self, current_q: np.ndarray | None = None) -> None:
        self.hidden = self.policy.init_hidden(1, self.device)
        self.prev_action = torch.zeros((1, ACT_DIM), device=self.device)
        self.initialized = False
        if self.grasp_mode == "side":
            self.cmd_pos = np.array(S.SHARED_READY_SIDE_POS, dtype=float)
            self.cmd_yaw = float(S.SHARED_READY_SIDE_YAW)
            self.cmd_tilt = float(S.SHARED_READY_SIDE_ROLL)
        elif self.layout == "shared":
            self.cmd_pos = np.array(S.SHARED_READY_TOPDOWN_POS, dtype=float)
            self.cmd_yaw = float(S.SHARED_READY_TOPDOWN_YAW)
            self.cmd_tilt = 0.0
        else:
            self.cmd_pos = np.array(S.READY_EE_POS, dtype=float)
            self.cmd_yaw = float(S.READY_EE_YAW)
            self.cmd_tilt = float(S.READY_EE_TILT)
        self.cmd_grip = float(self.grip_open)
        q_ready, ok = self.ik.solve_robust(self.cmd_pos, self.cmd_yaw, self.cmd_tilt, grasp_mode=self.grasp_mode)
        self.q_cmd = q_ready if ok else self.ik.ready_q()
        if current_q is not None:
            self._sync_from_joints(current_q)

    def _sync_from_joints(self, q: np.ndarray) -> None:
        self.q_cmd = np.asarray(q, dtype=float).copy()
        ee_p, ee_R = self.ik.fk(self.q_cmd)
        self.cmd_pos = np.clip(ee_p, self.ws_low, self.ws_high)
        self.cmd_yaw, self.cmd_tilt = extract_angles_for_mode(ee_R, self.grasp_mode)
        self.initialized = True

    def _build_proprio(self, arm_q: np.ndarray, gripper_rad: float) -> np.ndarray:
        ee_p, ee_R = self.ik.fk(arm_q)
        yaw, tilt = extract_angles_for_mode(ee_R, self.grasp_mode)
        ee_norm = (ee_p - self.ws_mid) / self.ws_half
        q_norm = (arm_q - self.jnt_mid) / self.jnt_half
        g_norm = 2.0 * (gripper_rad - self.grip_open) / (self.grip_closed - self.grip_open) - 1.0
        return np.concatenate(
            [ee_norm, [math.sin(yaw), math.cos(yaw), tilt / self.angle_range[1], g_norm], q_norm]
        ).astype(np.float32)

    @torch.no_grad()
    def compute_step(self, rgb_hwc: np.ndarray, arm_q: np.ndarray, gripper_rad: float) -> dict:
        """Run one 10 Hz policy step from live overhead RGB + measured joint angles."""
        if not self.initialized:
            self._sync_from_joints(arm_q)

        if rgb_hwc.shape[1] != self.rgb_w or rgb_hwc.shape[0] != self.rgb_h:
            rgb_resized = np.array(
                Image.fromarray(rgb_hwc).resize((self.rgb_w, self.rgb_h), Image.BILINEAR), dtype=np.uint8, copy=True
            )
        else:
            rgb_resized = np.array(rgb_hwc, dtype=np.uint8, copy=True)

        proprio = self._build_proprio(arm_q, gripper_rad)
        rgb_t = torch.from_numpy(rgb_resized).unsqueeze(0).to(self.device)
        prop_t = torch.from_numpy(proprio).unsqueeze(0).to(self.device)

        mean, _, aux_pred, self.hidden = self.policy.forward_step(rgb_t, prop_t, self.prev_action, self.hidden)
        action = np.clip(mean.squeeze(0).cpu().numpy(), -1.0, 1.0).astype(np.float32)
        aux = aux_pred.squeeze(0).cpu().numpy()
        self.prev_action = torch.from_numpy(action).unsqueeze(0).to(self.device)

        new_pos = np.clip(self.cmd_pos + action[:3] * ACTION_SCALE[:3] * self.speed_scale, self.ws_low, self.ws_high)
        new_yaw = float(np.clip(self.cmd_yaw + action[3] * ACTION_SCALE[3] * self.speed_scale, *self.yaw_range))
        new_tilt = float(np.clip(self.cmd_tilt + action[4] * ACTION_SCALE[4] * self.speed_scale, *self.angle_range))
        new_grip = float(self.grip_open + 0.5 * (action[5] + 1.0) * (self.grip_closed - self.grip_open))

        q_target, ik_ok = self.ik.solve(
            new_pos,
            new_yaw,
            new_tilt,
            q_init=self.q_cmd,
            iters=35,
            tol_pos=1e-3,
            tol_rot=1e-2,
            grasp_mode=self.grasp_mode,
        )
        if not ik_ok:
            q_alt, alt_ok = self.ik.solve_robust(
                new_pos, new_yaw, new_tilt, q_init=self.q_cmd, n_random=3, grasp_mode=self.grasp_mode
            )
            if alt_ok and float(np.max(np.abs(q_alt - self.q_cmd))) <= 0.45:
                q_target, ik_ok = q_alt, True

        if ik_ok:
            dq = q_target - self.q_cmd
            max_dq = float(np.max(np.abs(dq)))
            cap = 0.35 * self.speed_scale
            if max_dq > cap:
                q_target = self.q_cmd + dq * (cap / max_dq)
                fk_p, fk_R = self.ik.fk(q_target)
                self.cmd_pos = np.clip(fk_p, self.ws_low, self.ws_high)
                self.cmd_yaw, self.cmd_tilt = extract_angles_for_mode(fk_R, self.grasp_mode)
            else:
                self.cmd_pos, self.cmd_yaw, self.cmd_tilt = new_pos, new_yaw, new_tilt
            self.q_cmd = q_target.copy()
        else:
            q_target = self.q_cmd.copy()

        self.cmd_grip = new_grip

        tube_xy = aux[:2] * self.ws_half[:2] + self.ws_mid[:2]
        slot_xy = aux[2:4] * self.ws_half[:2] + self.ws_mid[:2]
        dish_xy = aux[4:6] * self.ws_half[:2] + self.ws_mid[:2]
        rack_yaw_deg = math.degrees(math.atan2(float(aux[6]), float(aux[7])))

        return {
            "action": action,
            "q_target": q_target,
            "gripper_rad": self.cmd_grip,
            "ik_ok": ik_ok,
            "cmd_pos": self.cmd_pos.copy(),
            "cmd_yaw_deg": math.degrees(self.cmd_yaw),
            "cmd_tilt_deg": math.degrees(self.cmd_tilt),
            "aux_tube_xy": tube_xy,
            "aux_slot_xy": slot_xy,
            "aux_dish_xy": dish_xy,
            "aux_rack_yaw_deg": rack_yaw_deg,
            "aux_poured_frac": float(aux[8]),
            "aux_grasping": float(aux[9]),
            "aux_stage": float(aux[10] * 6.0),
        }


def run_ros2_node(args) -> None:
    try:
        import rclpy
        from builtin_interfaces.msg import Duration
        from control_msgs.action import GripperCommand
        from rclpy.action import ActionClient
        from rclpy.node import Node
        from sensor_msgs.msg import Image as RosImage
        from sensor_msgs.msg import JointState
        from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
    except ImportError as exc:
        raise RuntimeError(
            "ROS 2 Python packages (rclpy, sensor_msgs, trajectory_msgs, control_msgs) are not available "
            "in this Python environment. Source `/opt/ros/<distro>/setup.bash` and run on the lab machine."
        ) from exc

    class Ros2PourNode(Node):
        def __init__(self):
            super().__init__("visual_rl_pour_node")
            self.ctrl = VisualPourController(
                ckpt_path=args.ckpt,
                speed_scale=args.speed_scale,
                grasp_mode=args.grasp_mode,
                layout=args.layout,
            )
            self.live = bool(args.live)
            self.rate_hz = float(args.rate_hz)
            self.latest_rgb: np.ndarray | None = None
            self.latest_rgb_t = 0.0
            self.latest_q: np.ndarray | None = None
            self.latest_grip = float(self.ctrl.grip_open)
            self.latest_js_t = 0.0
            self._last_grip_sent = -1.0
            self._step_i = 0

            self.create_subscription(RosImage, args.image_topic, self._on_image, 1)
            self.create_subscription(JointState, args.joint_states_topic, self._on_joints, 5)
            self.arm_pub = self.create_publisher(JointTrajectory, args.arm_traj_topic, 1)
            self.grip_client = ActionClient(self, GripperCommand, args.gripper_action)
            self.timer = self.create_timer(1.0 / self.rate_hz, self._tick)

            mode = "LIVE HARDWARE CONTROL" if self.live else "DRY-RUN SHADOW MODE (no motion)"
            self.get_logger().info(
                f"Visual RL Water-Pour Node started [{mode}] | grasp={self.ctrl.grasp_mode}/{self.ctrl.layout} | "
                f"rate={self.rate_hz:.1f} Hz | image={args.image_topic} | arm={args.arm_traj_topic}"
            )

        def _on_image(self, msg: RosImage) -> None:
            try:
                self.latest_rgb = decode_ros_image(msg)
                self.latest_rgb_t = time.monotonic()
            except Exception as e:
                self.get_logger().warn(f"Image decode failed: {e}")

        def _on_joints(self, msg: JointState) -> None:
            by_name = dict(zip(msg.name, msg.position))
            if all(j in by_name for j in S.ARM_JOINTS):
                self.latest_q = np.array([by_name[j] for j in S.ARM_JOINTS], dtype=float)
                self.latest_js_t = time.monotonic()
            for gname in ("right_finger_bottom_joint", "gripper_right_finger_bottom_joint"):
                if gname in by_name:
                    self.latest_grip = float(by_name[gname])
                    break

        def _tick(self) -> None:
            now = time.monotonic()
            if self.latest_rgb is None or self.latest_q is None:
                if self._step_i % 20 == 0:
                    self.get_logger().info(
                        f"Waiting for sensors... rgb={self.latest_rgb is not None}, joints={self.latest_q is not None}"
                    )
                self._step_i += 1
                return
            if (now - self.latest_rgb_t) > 0.6 or (now - self.latest_js_t) > 0.6:
                self.get_logger().warn("Stale camera or joint_states (>0.6s); holding position.")
                return

            out = self.ctrl.compute_step(self.latest_rgb, self.latest_q, self.latest_grip)
            self._step_i += 1

            if self._step_i % 5 == 0:
                self.get_logger().info(
                    f"step={self._step_i:4d} cmd_xyz={out['cmd_pos'].round(3)} yaw={out['cmd_yaw_deg']:5.1f}deg "
                    f"roll={out['cmd_tilt_deg']:5.1f}deg grip={out['gripper_rad']:.2f} | "
                    f"aux: tube={out['aux_tube_xy'].round(3)} slot={out['aux_slot_xy'].round(3)} "
                    f"dish={out['aux_dish_xy'].round(3)} poured={out['aux_poured_frac']*100:4.0f}% st={out['aux_stage']:.1f}"
                )

            if not self.live:
                return

            traj = JointTrajectory()
            traj.joint_names = list(S.ARM_JOINTS)
            pt = JointTrajectoryPoint()
            pt.positions = [float(v) for v in out["q_target"]]
            dt_ns = int((1.2 / self.rate_hz) * 1e9)
            pt.time_from_start = Duration(sec=dt_ns // 10**9, nanosec=dt_ns % 10**9)
            traj.points = [pt]
            self.arm_pub.publish(traj)

            if abs(out["gripper_rad"] - self._last_grip_sent) > 0.04 and self.grip_client.server_is_ready():
                goal = GripperCommand.Goal()
                goal.command.position = float(out["gripper_rad"])
                goal.command.max_effort = 30.0
                self.grip_client.send_goal_async(goal)
                self._last_grip_sent = out["gripper_rad"]

    rclpy.init()
    node = Ros2PourNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


def main() -> None:
    ap = argparse.ArgumentParser(description="ROS 2 deployment node for single-tube water visual RL pick-and-pour")
    ap.add_argument("--ckpt", type=Path, default=ROOT / "outputs" / "pour_rl_water_side" / "visual_ppo_best.pt")
    ap.add_argument("--grasp-mode", choices=["side", "top_down"], default=None, help="Auto-detected from ckpt if omitted")
    ap.add_argument("--layout", choices=["shared", "compact"], default=None, help="Auto-detected from ckpt if omitted")
    ap.add_argument("--live", action="store_true", help="Enable live robot commands (default is safe dry-run shadow mode)")
    ap.add_argument("--dry-run", action="store_true", help="Explicitly force shadow mode (default)")
    ap.add_argument("--speed-scale", type=float, default=0.5, help="Cartesian step scale in [0.1, 1.0]")
    ap.add_argument("--rate-hz", type=float, default=10.0)
    ap.add_argument("--image-topic", type=str, default="/image_raw")
    ap.add_argument("--joint-states-topic", type=str, default="/joint_states")
    ap.add_argument("--arm-traj-topic", type=str, default="/joint_trajectory_controller/joint_trajectory")
    ap.add_argument("--gripper-action", type=str, default="/gen3_lite_2f_gripper_controller/gripper_cmd")
    args = ap.parse_args()
    if args.dry_run:
        args.live = False
    run_ros2_node(args)


if __name__ == "__main__":
    main()
