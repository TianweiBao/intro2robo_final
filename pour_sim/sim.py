"""Runtime MuJoCo wrapper for PiperX + wrist Orbbec Gemini 305 single-tube water pick-and-pour.

Simulates:
  - AgileX PiPER-X 6-DoF arm + AGX parallel 2F gripper + custom Gemini 305 wrist mount.
  - One dynamic <freejoint/> 50 mL polypropylene tube filled with water, randomly seated in one
    of the 3 holes (`slot_1`, `slot_2`, `slot_3`) of the #FC9A32 65 mm rack.
  - Analytical tilt-geometry pouring into the #FC9A32 70 mm dish (or spilling on the bench).
  - Real frictional bilateral parallel-pad gripper contact detection and wrist RGB-D rendering
    with translucent-tube segmentation masks for realistic Gemini 305 stereo depth simulation.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

from . import specs as S
from .ik import extract_angles_for_mode
from .liquid import Container, LiquidVisuals, pour_threshold_rad, spout_and_landing

POUR_SCENE_SHARED_XML = Path(__file__).resolve().parent.parent / "models" / "pour_scene_shared.xml"
POUR_SCENE_XML = POUR_SCENE_SHARED_XML
ENV, ARM, DIST_BODY, TUBE, GRIPPER = 1, 2, 4, 8, 16


@dataclass
class PourEvents:
    """Episode metrics and safety counters."""

    poured_target_ul: float = 0.0
    poured_wrong_ul: float = 0.0
    spilled_ul: float = 0.0
    robot_env_collision_steps: int = 0
    self_collision_steps: int = 0
    wrong_tube_contact_steps: int = 0
    target_grasp_steps: int = 0
    peak_target_z: float = 0.0
    ever_lifted: bool = False
    ever_poured_enough: bool = False
    returned_to_rack: bool = False
    log: list[str] = field(default_factory=list)


class PourSim:
    def __init__(
        self,
        xml_path: str | Path = POUR_SCENE_SHARED_XML,
        control_dt: float = 0.02,
        grasp_mode: str = "side",
    ):
        assert grasp_mode in ("top_down", "side"), f"unknown grasp_mode: {grasp_mode}"
        self.grasp_mode = "side"  # PiperX uses 15-deg pitched side-grasp with wrist Gemini 305
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.control_dt = control_dt
        self.n_substeps = max(1, round(control_dt / m.opt.timestep))

        self.arm_qadr = np.array([m.joint(j).qposadr[0] for j in S.ARM_JOINTS])
        self.arm_dadr = np.array([m.joint(j).dofadr[0] for j in S.ARM_JOINTS])
        self.act_arm = np.array([m.actuator(j).id for j in S.ARM_JOINTS])
        self.act_gripper = m.actuator("gripper").id
        self.gripper_qadr = np.array([m.joint(j).qposadr[0] for j in S.GRIPPER_JOINTS])
        self.gripper_dadr = np.array([m.joint(j).dofadr[0] for j in S.GRIPPER_JOINTS])
        self.gripper_range = m.actuator_ctrlrange[self.act_gripper].copy()

        self.grasp_site = m.site("grasp_center").id
        self.flange_site = m.site("flange").id
        self.gripper_pad_sites = [m.site(f"gripper_{side}_pad").id for side in ("left", "right")]
        self.wrist_cam_id = m.cam("wrist").id
        side_kid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, "ready_side")
        self.key_ready = side_kid if side_kid >= 0 else m.key("ready").id

        # Parallel gripper finger pad geom IDs for real bilateral pinch detection
        self.left_finger_geoms = {
            gid
            for name in ("finger1_pad", "finger1_col")
            if (gid := mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name)) >= 0
        }
        self.right_finger_geoms = {
            gid
            for name in ("finger2_pad", "finger2_col")
            if (gid := mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name)) >= 0
        }

        self.tube_body_ids = {t: m.body(t).id for t in S.TUBES}
        self.tube_qadr = {t: int(m.joint(f"{t}_joint").qposadr[0]) for t in S.TUBES}
        self.tube_dadr = {t: int(m.joint(f"{t}_joint").dofadr[0]) for t in S.TUBES}
        self.tube_col_geoms = {
            t: {m.geom(f"{t}_col_cyl").id, m.geom(f"{t}_col_cone").id} for t in S.TUBES
        }
        self.tube_grasp_sites = {t: m.site(f"{t}_grasp").id for t in S.TUBES}
        self.tube_rim_sites = {t: m.site(f"{t}_rim").id for t in S.TUBES}
        self.slot_sites = {s: m.site(s).id for s in S.SLOTS}
        self.active_slot_idx = 1

        # Translucent polypropylene tube & water visual geoms (for realistic stereo depth dropout)
        self.translucent_geom_ids = np.array(
            [
                gid
                for name in (
                    f"{S.TUBE_NAME}_wall",
                    f"{S.TUBE_NAME}_cone_vis",
                    f"{S.TUBE_NAME}_rim_vis",
                    f"{S.TUBE_NAME}_liquid",
                    f"{S.TUBE_NAME}_liquid_cone",
                    "dish_liquid",
                    "pour_stream",
                )
                if (gid := mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name)) >= 0
            ],
            dtype=np.int32,
        )

        self.containers: dict[str, Container] = {}
        for name in (*S.TUBES, "dish"):
            g = m.geom(f"{name}_liquid").id
            self.containers[name] = Container(
                name=name,
                spec=S.DISH if name == "dish" else S.TUBE_50ML,
                body_id=m.geom_bodyid[g],
                floor_site=m.site(f"{name}_floor").id,
                liquid_geom=g,
                cone_geom=mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{name}_liquid_cone"),
                base_radius=float(m.geom_size[g, 0]),
            )
        stream_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "pour_stream")
        self.visuals = LiquidVisuals(m, stream_geom=stream_gid)

        # Snapshot nominal values restored on reset()
        self._nominal = {
            k: getattr(m, k).copy()
            for k in (
                "body_pos",
                "body_quat",
                "body_mass",
                "geom_rgba",
                "geom_size",
                "geom_pos",
                "geom_quat",
                "geom_friction",
                "mat_rgba",
                "mat_specular",
                "mat_shininess",
                "light_pos",
                "light_dir",
                "light_diffuse",
                "cam_pos",
                "cam_quat",
                "cam_fovy",
            )
        }
        self._renderers: dict[tuple[int, int], mujoco.Renderer] = {}
        self._grasped_tubes: set[str] = set()
        self.reset()

    # ------------------------------------------------------------------------------------------
    # Episode setup
    # ------------------------------------------------------------------------------------------
    def reset(
        self,
        tube_volumes: float | None = None,
        dish_volume: float = 0.0,
        slot_idx: int | None = None,
    ) -> None:
        m, d = self.model, self.data
        for k, v in self._nominal.items():
            getattr(m, k)[:] = v
        mujoco.mj_resetDataKeyframe(m, d, self.key_ready)

        self.active_slot_idx = 1 if slot_idx is None else int(slot_idx)
        assert 0 <= self.active_slot_idx < S.N_SLOTS, f"slot_idx must be in 0..{S.N_SLOTS - 1}"

        vol = float(S.DEFAULT_TUBE_VOLUME_UL if tube_volumes is None else np.asarray(tube_volumes).reshape(-1)[0])
        for name, c in self.containers.items():
            if name == "dish":
                c.volume = float(dish_volume)
                c.initial_volume = float(dish_volume)
            else:
                c.volume = vol
                c.initial_volume = vol
            c.rgb = np.array(S.WATER_RGB, dtype=float)
            c.alpha = S.WATER_ALPHA
            self.visuals.update_container(c)
        self.visuals.update_stream(False)

        self.events = PourEvents()
        self._grasped_tubes = set()
        mujoco.mj_forward(m, d)
        self.seat_tubes_in_rack()

    def seat_tubes_in_rack(self) -> None:
        """Align the dynamic water tube upright inside `self.active_slot` (call after moving tube_rack)."""
        m, d = self.model, self.data
        mujoco.mj_kinematics(m, d)
        rack_bid = m.body("tube_rack").id
        rack_quat = d.xquat[rack_bid].copy()
        spos = d.site_xpos[self.slot_sites[self.active_slot]].copy()
        t = S.TUBE_NAME
        qa = self.tube_qadr[t]
        da = self.tube_dadr[t]
        d.qpos[qa : qa + 3] = spos
        d.qpos[qa + 3 : qa + 7] = rack_quat
        d.qvel[da : da + 6] = 0.0
        mujoco.mj_forward(m, d)

    @property
    def active_slot(self) -> str:
        return S.SLOTS[self.active_slot_idx]

    @property
    def source_tube(self) -> str:
        return S.TUBE_NAME

    # ------------------------------------------------------------------------------------------
    # Control
    # ------------------------------------------------------------------------------------------
    @property
    def arm_q(self) -> np.ndarray:
        return self.data.qpos[self.arm_qadr].copy()

    @property
    def arm_qd(self) -> np.ndarray:
        return self.data.qvel[self.arm_dadr].copy()

    def set_arm_targets(self, q: np.ndarray) -> None:
        q = np.asarray(q, dtype=float)
        if q.shape != (len(S.ARM_JOINTS),) or not np.isfinite(q).all():
            raise ValueError("arm targets must be six finite joint angles in radians")
        self.data.ctrl[self.act_arm] = q

    @property
    def gripper_q(self) -> np.ndarray:
        return self.data.qpos[self.gripper_qadr].copy()

    @property
    def gripper_pos(self) -> float:
        """Actuated finger half-opening in meters (0 = closed, 0.05 = 100 mm open)."""
        return float(self.data.qpos[self.gripper_qadr[0]])

    @property
    def gripper_target(self) -> float:
        return float(self.data.ctrl[self.act_gripper])

    @property
    def gripper_aperture(self) -> float:
        left, right = self.data.site_xpos[self.gripper_pad_sites]
        return float(np.linalg.norm(left - right))

    def set_gripper(self, half_opening: float) -> None:
        self.data.ctrl[self.act_gripper] = float(np.clip(half_opening, *self.gripper_range))

    def step(self, n: int = 1) -> None:
        for _ in range(n):
            mujoco.mj_step(self.model, self.data, nstep=self.n_substeps)
            self._check_contacts()
            if self._update_pouring(self.control_dt):
                mujoco.mj_kinematics(self.model, self.data)
            self._update_task_milestones()

    # ------------------------------------------------------------------------------------------
    # Geometry & state queries
    # ------------------------------------------------------------------------------------------
    def ee_pos(self) -> np.ndarray:
        return self.data.site_xpos[self.grasp_site].copy()

    def ee_mat(self) -> np.ndarray:
        return self.data.site_xmat[self.grasp_site].reshape(3, 3).copy()

    def ee_yaw_tilt(self) -> tuple[float, float]:
        """Return (approach_yaw, roll) for PiperX pitched side-grasp."""
        return extract_angles_for_mode(self.ee_mat(), self.grasp_mode)

    def wrist_cam_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (origin_world, R_world_from_opencv_optical) of the wrist Gemini 305 camera.

        MuJoCo camera frame columns are [right, up, -forward]; OpenCV optical columns are
        [right, down, forward]. Reflects live randomized cam_pos/cam_quat automatically.
        """
        cid = self.wrist_cam_id
        o = self.data.cam_xpos[cid].copy()
        R_mj = self.data.cam_xmat[cid].reshape(3, 3)
        R_opt = np.column_stack((R_mj[:, 0], -R_mj[:, 1], -R_mj[:, 2]))
        return o, R_opt

    def world_to_wrist_cam(
        self,
        point_world: np.ndarray,
        width: int = S.GEMINI305_RGB_SIZE[0],
        height: int = S.GEMINI305_RGB_SIZE[1],
        margin_px: float = 4.0,
    ) -> tuple[np.ndarray, bool]:
        """Transform a 3D world point into the wrist camera optical frame and test frustum visibility."""
        o, R_opt = self.wrist_cam_pose()
        p_cam = R_opt.T @ (np.asarray(point_world, dtype=float) - o)
        z = float(p_cam[2])
        if z <= 0.030:
            return p_cam, False
        fovy_rad = math.radians(float(self.model.cam_fovy[self.wrist_cam_id]))
        fy = 0.5 * height / math.tan(0.5 * fovy_rad)
        fx = fy  # square pixels
        u = fx * (float(p_cam[0]) / z) + 0.5 * width
        v = fy * (float(p_cam[1]) / z) + 0.5 * height
        vis = (margin_px <= u <= width - margin_px) and (margin_px <= v <= height - margin_px)
        return p_cam, vis

    def rack_pose(self) -> tuple[np.ndarray, float]:
        bid = self.model.body("tube_rack").id
        pos = self.data.xpos[bid].copy()
        q = self.data.xquat[bid]
        yaw = 2.0 * math.atan2(float(q[3]), float(q[0]))
        return pos, yaw

    def dish_pos(self) -> np.ndarray:
        return self.data.site_xpos[self.containers["dish"].floor_site].copy()

    def tube_pos(self, name: str = S.TUBE_NAME) -> np.ndarray:
        return self.data.xpos[self.tube_body_ids[name]].copy()

    def tube_grasp_pos(self, name: str = S.TUBE_NAME) -> np.ndarray:
        return self.data.site_xpos[self.tube_grasp_sites[name]].copy()

    def tube_rim_pos(self, name: str = S.TUBE_NAME) -> np.ndarray:
        return self.data.site_xpos[self.tube_rim_sites[name]].copy()

    def tube_mat(self, name: str = S.TUBE_NAME) -> np.ndarray:
        return self.data.xmat[self.tube_body_ids[name]].reshape(3, 3).copy()

    def tube_tilt_rad(self, name: str = S.TUBE_NAME) -> float:
        uz = float(np.clip(self.tube_mat(name)[2, 2], -1.0, 1.0))
        return math.acos(uz)

    def slot_pos(self, slot_or_tube: str | int | None = None) -> np.ndarray:
        if slot_or_tube is None or slot_or_tube in S.TUBES:
            sname = self.active_slot
        elif isinstance(slot_or_tube, int):
            sname = S.SLOTS[slot_or_tube]
        else:
            sname = str(slot_or_tube)
        return self.data.site_xpos[self.slot_sites[sname]].copy()

    def all_slot_positions(self) -> np.ndarray:
        return np.stack([self.data.site_xpos[self.slot_sites[s]].copy() for s in S.SLOTS], axis=0)

    def is_grasping(self, tube_name: str | None = None) -> bool:
        t = self.source_tube if tube_name is None else tube_name
        return t in self._grasped_tubes

    def is_tube_seated_in_rack(
        self,
        tube_name: str | None = None,
        tol_xy: float = 0.015,
        tol_z: float = 0.018,
        any_slot: bool = True,
    ) -> bool:
        t = self.source_tube if tube_name is None else tube_name
        pos = self.tube_pos(t)
        tilt = self.tube_tilt_rad(t)
        if tilt > math.radians(15.0):
            return False
        slots = self.all_slot_positions() if any_slot else self.slot_pos()[None, :]
        for slot in slots:
            dxy = float(np.linalg.norm(pos[:2] - slot[:2]))
            dz = abs(float(pos[2] - slot[2]))
            if dxy <= tol_xy and dz <= tol_z:
                return True
        return False

    def nearest_slot_xy_err_m(self, tube_name: str | None = None) -> float:
        t = self.source_tube if tube_name is None else tube_name
        pos = self.tube_pos(t)[:2]
        slots = self.all_slot_positions()[:, :2]
        return float(np.min(np.linalg.norm(slots - pos[None, :], axis=1)))

    def target_poured_fraction(self) -> float:
        init_v = self.containers[self.source_tube].initial_volume
        if init_v <= 1e-6:
            return 0.0
        return float(self.events.poured_target_ul / init_v)

    def spilled_fraction(self) -> float:
        init_v = self.containers[self.source_tube].initial_volume
        if init_v <= 1e-6:
            return 0.0
        return float(self.events.spilled_ul / init_v)

    def is_task_success(self) -> bool:
        """Pick -> lift -> transfer -> tilt & pour success criterion (must keep holding the tube cleanly)."""
        poured_ok = self.target_poured_fraction() >= S.POUR_SUCCESS_FRACTION
        spill_ok = self.spilled_fraction() <= S.POUR_MAX_SPILL_FRACTION
        holding_ok = self.is_grasping(self.source_tube)
        return poured_ok and spill_ok and holding_ok

    # ------------------------------------------------------------------------------------------
    # Pouring & contact bookkeeping
    # ------------------------------------------------------------------------------------------
    def _update_pouring(self, dt: float) -> bool:
        d = self.data
        dish = self.containers["dish"]
        dish_floor = d.site_xpos[dish.floor_site]
        dish_rim_z = float(dish_floor[2] + dish.spec.depth)
        dish_surf_z = float(dish_floor[2] + dish.spec.height_of_volume(dish.volume))

        changed = False
        stream_drawn = False

        c = self.containers[self.source_tube]
        if c.volume > 1e-3:
            floor_pos = d.site_xpos[c.floor_site]
            R = d.site_xmat[c.floor_site].reshape(3, 3)
            spout, land_xy, tilt = spout_and_landing(floor_pos, R, c.spec, dish_rim_z)
            theta_pour = pour_threshold_rad(c.spec, c.volume)

            if tilt > theta_pour:
                excess = min((tilt - theta_pour) / 0.45, 1.0)
                rate = S.POUR_MAX_RATE_UL_S * (0.15 + 0.85 * excess)
                out = min(c.volume, rate * dt)
                if out > 1e-6:
                    c.volume -= out
                    changed = True

                    dx = float(land_xy[0] - dish_floor[0])
                    dy = float(land_xy[1] - dish_floor[1])
                    height_ok = dish_floor[2] <= float(spout[2]) <= dish_rim_z + 0.22
                    in_dish = height_ok and dish.spec.inside_xy(dx, dy, margin=0.003)

                    if in_dish:
                        overflow = dish.add(out, c.rgb)
                        delivered = out - overflow
                        self.events.poured_target_ul += delivered
                        self.events.spilled_ul += overflow
                        self.visuals.update_container(dish)
                        stream_end = np.array([land_xy[0], land_xy[1], max(dish_surf_z, dish_floor[2] + 0.002)])
                    else:
                        self.events.spilled_ul += out
                        stream_end = np.array([land_xy[0], land_xy[1], 0.002])

                    self.visuals.update_container(c)
                    self.visuals.update_stream(True, spout, stream_end, c.rgb)
                    stream_drawn = True

        if not stream_drawn:
            self.visuals.update_stream(False)
        return changed

    def _check_contacts(self) -> None:
        m, d = self.model, self.data
        robot_env = False
        self_col = False
        left_touch: set[str] = set()
        right_touch: set[str] = set()
        src = self.source_tube
        tgeoms = self.tube_col_geoms[src]

        for k in range(d.ncon):
            g1, g2 = int(d.contact[k].geom1), int(d.contact[k].geom2)
            t1, t2 = int(m.geom_contype[g1]), int(m.geom_contype[g2])
            pair = {t1, t2}

            if (pair & {ARM, DIST_BODY, GRIPPER}) and ENV in pair:
                robot_env = True
            if ARM in pair and (pair & {DIST_BODY, GRIPPER}):
                self_col = True
            if TUBE in pair and (pair & {ARM, GRIPPER}):
                if g1 in tgeoms or g2 in tgeoms:
                    other = g2 if g1 in tgeoms else g1
                    if other in self.left_finger_geoms:
                        left_touch.add(src)
                    if other in self.right_finger_geoms:
                        right_touch.add(src)

        self._grasped_tubes = left_touch & right_touch
        self.events.robot_env_collision_steps += int(robot_env)
        self.events.self_collision_steps += int(self_col)
        if src in self._grasped_tubes:
            self.events.target_grasp_steps += 1

    def _update_task_milestones(self) -> None:
        src = self.source_tube
        tz = float(self.tube_pos(src)[2])
        if tz > self.events.peak_target_z:
            self.events.peak_target_z = tz
        if tz >= S.TUBE_REST_Z + 0.08 and self.is_grasping(src):
            self.events.ever_lifted = True
        if self.target_poured_fraction() >= S.POUR_SUCCESS_FRACTION:
            self.events.ever_poured_enough = True

    def contacts(self) -> list[str]:
        m, d = self.model, self.data
        name = lambda g: m.geom(g).name or m.body(m.geom_bodyid[g]).name
        out = []
        for k in range(d.ncon):
            g1, g2 = int(d.contact[k].geom1), int(d.contact[k].geom2)
            pair = {int(m.geom_contype[g1]), int(m.geom_contype[g2])}
            if (pair & {ARM, GRIPPER}) and (pair & {ENV, ARM, GRIPPER, TUBE}):
                out.append(f"{name(g1)}<->{name(g2)}")
        return out

    # ------------------------------------------------------------------------------------------
    # Observations & RGB-D rendering
    # ------------------------------------------------------------------------------------------
    def state(self) -> dict:
        yaw, tilt = self.ee_yaw_tilt()
        rack_pos, rack_yaw = self.rack_pose()
        return {
            "time": float(self.data.time),
            "arm_q": self.arm_q,
            "arm_qd": self.arm_qd,
            "gripper_pos": self.gripper_pos,
            "gripper_target": self.gripper_target,
            "gripper_aperture_m": self.gripper_aperture,
            "ee_pos": self.ee_pos(),
            "ee_yaw": yaw,
            "ee_tilt": tilt,
            "rack_pos": rack_pos,
            "rack_yaw": rack_yaw,
            "dish_pos": self.dish_pos(),
            "active_slot_idx": self.active_slot_idx,
            "active_slot": self.active_slot,
            "tube_pos": self.tube_pos(),
            "tube_tilt": self.tube_tilt_rad(),
            "slot_poses": {s: self.slot_pos(s) for s in S.SLOTS},
            "volumes_ul": {k: c.volume for k, c in self.containers.items()},
            "source_tube": self.source_tube,
            "grasping_target": self.is_grasping(self.source_tube),
            "poured_fraction": self.target_poured_fraction(),
            "spilled_fraction": self.spilled_fraction(),
            "task_success": self.is_task_success(),
        }

    def _get_renderer(self, width: int, height: int) -> mujoco.Renderer:
        key = (height, width)
        if key not in self._renderers:
            self._renderers[key] = mujoco.Renderer(self.model, height, width)
        return self._renderers[key]

    def render(self, camera: str = "wrist", width: int = 256, height: int = 160) -> np.ndarray:
        r = self._get_renderer(width, height)
        r.disable_depth_rendering()
        r.disable_segmentation_rendering()
        r.update_scene(self.data, camera=camera)
        return r.render().copy()

    def render_rgbd(
        self,
        camera: str = "wrist",
        width: int = 256,
        height: int = 160,
        return_translucent_mask: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Render aligned RGB (uint8 HxWx3), metric depth (float32 HxW meters), and optional translucent mask."""
        r = self._get_renderer(width, height)
        r.disable_depth_rendering()
        r.disable_segmentation_rendering()
        r.update_scene(self.data, camera=camera)
        rgb = r.render().copy()

        r.enable_depth_rendering()
        r.update_scene(self.data, camera=camera)
        depth_m = r.render().astype(np.float32, copy=True)
        r.disable_depth_rendering()

        trans_mask: np.ndarray | None = None
        if return_translucent_mask:
            r.enable_segmentation_rendering()
            r.update_scene(self.data, camera=camera)
            seg = r.render()
            r.disable_segmentation_rendering()
            # seg[..., 0] is object id, seg[..., 1] is mjtObj (mjOBJ_GEOM == 5)
            is_geom = seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
            trans_mask = is_geom & np.isin(seg[..., 0], self.translucent_geom_ids)

        return rgb, depth_m, trans_mask

    def close(self) -> None:
        for r in self._renderers.values():
            r.close()
        self._renderers.clear()
