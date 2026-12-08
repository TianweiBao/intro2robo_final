"""Generate models/pour_scene_shared.xml for PiperX + wrist Gemini 305 single-tube water pouring.

Key sim-to-real alignment features:
  - Includes models/piper_x_only.xml (AgileX PiPER-X 6-DoF + AGX parallel 2F gripper +
    custom 3D-printed piper_x_gemini305_wrist_mount.stl + Orbbec Gemini 305 RGB-D wrist camera).
  - Imports the exact 3D-printed watertight STL meshes (`models/printable/tube_rack_65mm.stl`
    and `models/printable/pour_dish_70mm.stl`) rendered in #FC9A32 PLA filament color, backed by
    fast analytical collision primitives matching the exact 36.4 mm rack throats and 66 mm dish cavity.
  - Spawns 1 uncapped clear/frosted polypropylene 50 mL Falcon tube (`tube_1`) with <freejoint/>
    containing clear water, seated in one of the 3 rack holes (`slot_1`, `slot_2`, `slot_3`).
  - Diagnostic external side/overhead cameras (for evaluation videos only; policy uses wrist RGB-D).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

from . import specs as S
from .ik import GripperIK
from .liquid import LIQUID_LIFT, liquid_column

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
ENV, ARM, TUBE, GRIPPER = 1, 2, 8, 16


@dataclass
class Placement:
    r: float
    theta_deg: float

    def pose(self) -> tuple[float, float, float]:
        th = math.radians(self.theta_deg)
        return self.r * math.cos(th), self.r * math.sin(th), th + math.pi / 2.0


@dataclass
class PourSceneConfig:
    tube_rack: Placement = field(default_factory=lambda: Placement(S.SHARED_RACK_RADIUS, S.SHARED_RACK_THETA_DEG))
    dish: Placement = field(default_factory=lambda: Placement(S.SHARED_DISH_RADIUS, S.SHARED_DISH_THETA_DEG))
    tube_pitch: float = S.SHARED_TUBE_RACK_PITCH
    rack_half: tuple[float, float] = S.SHARED_TUBE_RACK_HALF
    rack_stl: str = "../../../printable/tube_rack_65mm.stl"
    dish_stl: str = "../../../printable/pour_dish_70mm.stl"
    overhead_pos: tuple[float, float, float] = S.SHARED_OVERHEAD_CAM_POS
    overhead_target: tuple[float, float, float] = S.SHARED_OVERHEAD_CAM_TARGET
    ready_side_pos: tuple[float, float, float] = S.SHARED_READY_SIDE_POS
    ready_side_yaw: float = S.SHARED_READY_SIDE_YAW
    ready_side_roll: float = S.SHARED_READY_SIDE_ROLL
    initial_slot_idx: int = 1  # 0=slot_1, 1=slot_2, 2=slot_3
    tube_volume_ul: float = S.DEFAULT_TUBE_VOLUME_UL
    dish_volume_ul: float = 0.0


def shared_scene_config() -> PourSceneConfig:
    """Default PiperX 65 mm printed-rack layout (r=0.46 m, +-24 deg, 15 deg downward wrist pitch)."""
    return PourSceneConfig()


def _n(v: float) -> str:
    s = f"{float(v):.6g}"
    return "0" if s in ("-0", "0") else s


def _f(*vals) -> str:
    return " ".join(_n(v) for v in vals)


def _yaw_quat(yaw: float) -> np.ndarray:
    return np.array([math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)])


def look_at(pos, target, up=(0.0, 0.0, 1.0)) -> str:
    pos, target, up = (np.asarray(v, dtype=float) for v in (pos, target, up))
    z = pos - target
    z /= np.linalg.norm(z)
    x = np.cross(up, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return _f(*x, *y)


def _ring(r: float, z: float, n: int = 16) -> list[float]:
    out = []
    for k in range(n):
        a = 2.0 * math.pi * k / n
        out += [r * math.cos(a), r * math.sin(a), z]
    return out


def _shell_mesh(name: str, r_out: float, r_in: float, height: float, n: int = 32) -> str:
    verts = []
    for r, z in ((r_out, 0.0), (r_out, height), (r_in, height), (r_in, 0.0)):
        verts += _ring(r, z, n)
    ob, ot, it, ib = 0, n, 2 * n, 3 * n
    faces = []
    for k in range(n):
        k1 = (k + 1) % n
        faces += [ob + k, ob + k1, ot + k1, ob + k, ot + k1, ot + k]
        faces += [ot + k, ot + k1, it + k1, ot + k, it + k1, it + k]
        faces += [it + k, it + k1, ib + k1, it + k, ib + k1, ib + k]
        faces += [ib + k, ib + k1, ob + k1, ib + k, ob + k1, ob + k]
    return (
        f'<mesh name="{name}" inertia="shell" vertex="{_f(*verts)}" '
        f'face="{" ".join(str(i) for i in faces)}"/>'
    )


def _ring_walls(cx: float, cy: float, z0: float, z1: float, r_in: float, t: float, n: int = 16) -> list[str]:
    half_w = (r_in + t) * math.tan(math.pi / n)
    rc = r_in + t / 2.0
    return [
        f'<geom class="env" type="box" size="{_f(t / 2.0, half_w, (z1 - z0) / 2.0)}" '
        f'pos="{_f(cx + rc * math.cos(a), cy + rc * math.sin(a), (z0 + z1) / 2.0)}" euler="0 0 {_n(a)}"/>'
        for a in (2.0 * math.pi * k / n for k in range(n))
    ]


def _liquid_geoms(name: str, spec: S.ContainerSpec, volume: float, floor_z: float, rgb) -> list[str]:
    cone_visible, half, center = liquid_column(spec, volume)
    rgba = lambda vis: _f(*rgb, S.WATER_ALPHA if vis else 0.0)
    out = []
    if spec.cone_height > 0.0:
        out.append(
            f'<geom name="{name}_liquid_cone" class="liquid" type="mesh" mesh="liquid_cone" '
            f'pos="{_f(0, 0, floor_z + spec.cone_height)}" rgba="{rgba(cone_visible)}"/>'
        )
    out.append(
        f'<geom name="{name}_liquid" class="liquid" size="{_f(spec.radius - 0.0002, max(half, 0.0005))}" '
        f'pos="{_f(0, 0, floor_z + max(center, 0.0005) + LIQUID_LIFT)}" rgba="{rgba(half > 0)}"/>'
    )
    return out


def _tube_rack(cfg: PourSceneConfig) -> list[str]:
    x, y, yaw = cfg.tube_rack.pose()
    hx, hy = cfg.rack_half
    upper_z = S.TUBE_RACK_UPPER_DECK_Z
    lower_z = S.TUBE_RACK_LOWER_DECK_Z
    slot_h = S.TUBE_RACK_SLOT_HALF
    pitch = cfg.tube_pitch

    rail_t = hy - slot_h
    rail_y = slot_h + rail_t / 2.0
    end_inner = pitch + slot_h
    end_bar_hx = max((hx - end_inner) / 2.0, 0.0025)
    end_bar_x = end_inner + end_bar_hx

    out = [
        f'<body name="tube_rack" pos="{_f(x, y, 0)}" quat="{_f(*_yaw_quat(yaw))}">',
        '  <geom name="rack_stl_vis" class="env_vis" type="mesh" mesh="tube_rack_stl" material="pla_rack"/>',
        f'  <geom name="rack_base" class="env" type="box" size="{_f(hx, hy, S.TUBE_RACK_BASE / 2.0)}" '
        f'pos="{_f(0, 0, S.TUBE_RACK_BASE / 2.0)}"/>',
    ]
    for sx in (-hx + 0.0035, hx - 0.0035):
        for sy in (-hy + 0.0035, hy - 0.0035):
            out.append(
                f'  <geom class="env" type="cylinder" size="{_f(0.0035, (upper_z - S.TUBE_RACK_BASE) / 2.0)}" '
                f'pos="{_f(sx, sy, (upper_z + S.TUBE_RACK_BASE) / 2.0)}"/>'
            )

    for deck_name, dz, bar_hz in (("lower", lower_z, 0.0025), ("upper", upper_z, 0.0025)):
        r_rail = min(rail_t / 2.0, bar_hz)
        for side, sy in (("front", -rail_y), ("back", rail_y)):
            out.append(
                f'  <geom name="rack_{deck_name}_{side}" class="env" type="capsule" '
                f'size="{_f(r_rail)}" fromto="{_f(-hx, sy, dz, hx, sy, dz)}"/>'
            )
        mid_gap = pitch - 2.0 * slot_h
        for k, gap_cx in enumerate((-pitch / 2.0, pitch / 2.0)):
            if mid_gap <= 0.008:
                r_div = min(mid_gap / 2.0, bar_hz)
                out.append(
                    f'  <geom name="rack_{deck_name}_div_{k}" class="env" type="capsule" '
                    f'size="{_f(r_div)}" fromto="{_f(gap_cx, -hy, dz, gap_cx, hy, dz)}"/>'
                )
            else:
                r_edge = bar_hz
                for side_i, sx in enumerate((gap_cx - mid_gap / 2.0 + r_edge, gap_cx + mid_gap / 2.0 - r_edge)):
                    out.append(
                        f'  <geom name="rack_{deck_name}_div_{k}_{side_i}" class="env" type="capsule" '
                        f'size="{_f(r_edge)}" fromto="{_f(sx, -hy, dz, sx, hy, dz)}"/>'
                    )
        r_end = min(end_bar_hx, bar_hz)
        for side, sx in (("left", -end_bar_x), ("right", end_bar_x)):
            out.append(
                f'  <geom name="rack_{deck_name}_{side}" class="env" type="capsule" '
                f'size="{_f(r_end)}" fromto="{_f(sx, -hy, dz, sx, hy, dz)}"/>'
            )

    for i in range(S.N_SLOTS):
        tx, ty = S.slot_xy(i, pitch=pitch)
        out.append(f'  <site name="slot_{i + 1}" pos="{_f(tx, ty, S.TUBE_REST_Z)}" size="0.003" group="4"/>')
    out.append("</body>")
    return out


def _dynamic_tubes(cfg: PourSceneConfig) -> tuple[list[str], list[float]]:
    """Build the single dynamic <freejoint/> 50 mL water tube seated in `cfg.initial_slot_idx`."""
    rx, ry, ryaw = cfg.tube_rack.pose()
    rq = _yaw_quat(ryaw)
    c, s = math.cos(ryaw), math.sin(ryaw)
    spec = S.TUBE_50ML
    floor_z = S.TUBE_TIP_THICKNESS
    cone_top = floor_z + spec.cone_height
    rim_z = floor_z + spec.depth
    cyl_half = (rim_z - cone_top) / 2.0
    cyl_mid = (rim_z + cone_top) / 2.0

    m_kg = S.TUBE_MASS_KG
    r_out = S.TUBE_OUTER_RADIUS
    L = S.TUBE_TOTAL_HEIGHT
    ixx = max(m_kg * (3.0 * r_out ** 2 + L ** 2) / 12.0, 5.0e-5)
    izz = max(0.5 * m_kg * r_out ** 2, 2.5e-5)

    name = S.TUBE_NAME
    tx, ty = S.slot_xy(cfg.initial_slot_idx, pitch=cfg.tube_pitch)
    wx = rx + c * tx - s * ty
    wy = ry + s * tx + c * ty
    wz = S.TUBE_REST_Z
    tubes_qpos = [wx, wy, wz, float(rq[0]), float(rq[1]), float(rq[2]), float(rq[3])]

    out = [
        f'<body name="{name}" pos="{_f(wx, wy, wz)}" quat="{_f(*rq)}">',
        f'  <freejoint name="{name}_joint"/>',
        f'  <inertial pos="{_f(0, 0, S.TUBE_COM_Z)}" mass="{_n(m_kg)}" diaginertia="{_f(ixx, ixx, izz)}"/>',
        f'  <geom name="{name}_col_cyl" class="tube_col" type="cylinder" '
        f'size="{_f(r_out, cyl_half)}" pos="{_f(0, 0, cyl_mid)}"/>',
        f'  <geom name="{name}_col_cone" class="tube_col" type="mesh" mesh="tube_cone_outer" '
        f'pos="{_f(0, 0, cone_top)}"/>',
        f'  <geom name="{name}_wall" class="env_vis" type="mesh" mesh="tube_shell" '
        f'pos="{_f(0, 0, cone_top)}" material="pp_clear"/>',
        f'  <geom name="{name}_cone_vis" class="env_vis" type="mesh" mesh="tube_cone_outer" '
        f'pos="{_f(0, 0, cone_top)}" material="pp_clear"/>',
        f'  <geom name="{name}_rim_vis" class="env_vis" type="mesh" mesh="tube_rim" '
        f'pos="{_f(0, 0, rim_z - 0.002)}" material="pp_rim"/>',
        f'  <site name="{name}_floor" pos="{_f(0, 0, floor_z)}" size="0.002" group="4"/>',
        f'  <site name="{name}_grasp" pos="{_f(0, 0, S.SIDE_GRASP_HEIGHT - S.TUBE_REST_Z)}" size="0.002" group="4"/>',
        f'  <site name="{name}_rim" pos="{_f(0, 0, rim_z)}" size="0.002" group="4"/>',
        *[f"  {line}" for line in _liquid_geoms(name, spec, cfg.tube_volume_ul, floor_z, S.WATER_RGB)],
        "</body>",
    ]
    return out, tubes_qpos


def _dish(cfg: PourSceneConfig) -> list[str]:
    x, y, yaw = cfg.dish.pose()
    spec, t, floor = S.DISH, S.DISH_WALL, S.DISH_FLOOR_Z
    out = [
        f'<body name="dish" pos="{_f(x, y, 0)}" quat="{_f(*_yaw_quat(yaw))}">',
        '  <geom name="dish_stl_vis" class="env_vis" type="mesh" mesh="pour_dish_stl" material="pla_dish"/>',
        f'  <geom name="dish_bottom" class="env" type="cylinder" size="{_f(spec.radius + t, floor / 2.0)}" '
        f'pos="{_f(0, 0, floor / 2.0)}"/>',
        f'  <site name="dish_floor" pos="{_f(0, 0, floor)}" size="0.002" group="4"/>',
    ]
    out += [f"  {line}" for line in _liquid_geoms("dish", spec, cfg.dish_volume_ul, floor, S.WATER_RGB)]
    out += [f"  {line}" for line in _ring_walls(0.0, 0.0, floor, floor + spec.depth, spec.radius, t, n=16)]
    out.append("</body>")
    return out


def _compute_ready_q(pos: tuple[float, float, float], yaw: float, roll: float = 0.0) -> np.ndarray:
    """Solve IK for a ready pose on models/piper_x_only.xml so keyframes are exact."""
    arm_xml = MODELS_DIR / "piper_x_only.xml"
    model = mujoco.MjModel.from_xml_path(str(arm_xml))
    ik = GripperIK(model)
    return ik.ready_q(pos=pos, yaw=yaw, angle=roll, grasp_mode="side")


def build_pour_scene_xml(cfg: PourSceneConfig | None = None) -> str:
    cfg = cfg or PourSceneConfig()
    tube = S.TUBE_50ML
    r_out = S.TUBE_OUTER_RADIUS
    pla_rgb = _f(*S.PRINTED_ORANGE_RGB)

    meshes = {
        "tube_cone_outer": _ring(r_out, 0.0) + _ring(0.004, -tube.cone_height - S.TUBE_TIP_THICKNESS),
        "liquid_cone": _ring(tube.radius - 0.0002, 0.0) + _ring(0.0005, -tube.cone_height + 0.0002),
    }
    mesh_xml = [
        f'<mesh name="tube_rack_stl" file="{cfg.rack_stl}" scale="0.001 0.001 0.001"/>',
        f'<mesh name="pour_dish_stl" file="{cfg.dish_stl}" scale="0.001 0.001 0.001"/>',
        *[f'<mesh name="{k}" vertex="{_f(*v)}"/>' for k, v in meshes.items()],
        _shell_mesh("tube_shell", r_out, tube.radius, tube.depth - tube.cone_height),
        _shell_mesh("tube_rim", r_out + 0.0008, tube.radius, 0.0025, n=32),
    ]

    tubes_xml, tubes_qpos = _dynamic_tubes(cfg)
    side_q = _compute_ready_q(cfg.ready_side_pos, cfg.ready_side_yaw, cfg.ready_side_roll)
    side_g = S.GRIPPER_CMD_OPEN_SIDE
    side_qpos = _f(*side_q, *S.gripper_joint_positions(side_g), *tubes_qpos)
    side_ctrl = _f(*side_q, side_g)

    keyframes = [
        f'  <key name="ready" qpos="{side_qpos}" ctrl="{side_ctrl}"/>',
        f'  <key name="ready_side" qpos="{side_qpos}" ctrl="{side_ctrl}"/>',
    ]

    # Diagnostic external cameras (for visualization & video recording only)
    overhead_cam = look_at(cfg.overhead_pos, cfg.overhead_target, up=(-1.0, 0.0, 0.0))
    side_pos, overview_pos = (1.02, -0.32, 0.48), (1.25, -0.20, 0.65)
    side_cam = look_at(side_pos, (cfg.overhead_target[0], 0.0, 0.14))
    overview_cam = look_at(overview_pos, (cfg.overhead_target[0] - 0.06, 0.0, 0.24))

    xml = [
        '<mujoco model="pour_transfer_piper_x_scene">',
        '<!-- GENERATED by pour_sim/scene_builder.py (python scripts/build_pour_scene.py). -->',
        '<include file="piper_x_only.xml"/>',
        '<option timestep="0.002" integrator="implicitfast" cone="pyramidal" impratio="4" noslip_iterations="3"/>',
        '<statistic center="0.30 0 0.16" extent="1.0" meansize="0.03"/>',
        '<visual>',
        '  <headlight ambient="0.30 0.30 0.32" diffuse="0.38 0.38 0.38" specular="0.05 0.05 0.05"/>',
        '  <quality shadowsize="4096" offsamples="4"/>',
        '  <global offwidth="1920" offheight="1080" azimuth="180" elevation="-20"/>',
        '  <map znear="0.01" zfar="20"/>',
        '</visual>',
        '<default>',
        f'  <default class="env"><geom contype="{ENV}" conaffinity="{ARM | TUBE | GRIPPER}" group="3" rgba="0.6 0.6 0.6 0.4" friction="0.6 0.005 0.0001"/></default>',
        f'  <default class="env_both"><geom contype="{ENV}" conaffinity="{ARM | TUBE | GRIPPER}" group="2" friction="0.6 0.005 0.0001"/></default>',
        '  <default class="env_vis"><geom contype="0" conaffinity="0" group="2" density="0"/></default>',
        '  <default class="liquid"><geom type="cylinder" contype="0" conaffinity="0" group="1" density="0" material="liquid"/></default>',
        f'  <default class="tube_col"><geom contype="{TUBE}" conaffinity="{ENV | ARM | TUBE | GRIPPER}" group="3" '
        f'condim="4" friction="1.8 0.12 0.01" solref="0.008 1.0" solimp="0.90 0.98 0.002" rgba="0.8 0.8 0.2 0.25" density="0"/></default>',
        '</default>',
        '<asset>',
        '  <texture type="skybox" builtin="gradient" rgb1="0.82 0.85 0.88" rgb2="0.45 0.48 0.52" width="512" height="3072"/>',
        '  <texture name="floor" type="2d" builtin="checker" rgb1="0.55 0.56 0.58" rgb2="0.48 0.49 0.51" width="512" height="512"/>',
        '  <material name="floor" texture="floor" texrepeat="6 6" reflectance="0.05"/>',
        '  <material name="bench" rgba="0.22 0.24 0.27 1" specular="0.22" shininess="0.25"/>',
        '  <material name="steel" rgba="0.6 0.62 0.65 1" specular="0.6" shininess="0.6"/>',
        f'  <material name="pla_rack" rgba="{pla_rgb} 1" specular="0.28" shininess="0.35"/>',
        f'  <material name="pla_dish" rgba="{pla_rgb} 1" specular="0.28" shininess="0.35"/>',
        '  <material name="pp_clear" rgba="0.93 0.95 0.97 0.38" specular="0.48" shininess="0.65"/>',
        '  <material name="pp_rim" rgba="0.92 0.94 0.96 0.78" specular="0.45" shininess="0.55"/>',
        *[f"  {m}" for m in mesh_xml],
        '</asset>',
        '<worldbody>',
        '  <light name="key" type="spot" pos="0.8 -0.6 1.8" dir="-0.3 0.3 -1" cutoff="55" exponent="1" diffuse="0.65 0.65 0.62" specular="0.25 0.25 0.25" castshadow="true"/>',
        '  <light name="fill" type="directional" pos="-0.4 0.6 1.8" dir="0.25 -0.3 -1" diffuse="0.35 0.35 0.38" specular="0 0 0" castshadow="false"/>',
        '  <geom name="floor" class="env_both" type="plane" size="3 3 0.05" pos="0 0 -0.92" material="floor"/>',
        '  <geom name="bench_top" class="env_both" type="box" size="0.60 0.75 0.02" pos="0.20 0 -0.02" material="bench"/>',
        *[
            f'  <geom class="env_vis" type="box" size="0.025 0.025 0.44" pos="{_f(lx, ly, -0.48)}" material="steel"/>'
            for lx in (-0.36, 0.76)
            for ly in (-0.71, 0.71)
        ],
        f'  <camera name="overhead" pos="{_f(*cfg.overhead_pos)}" xyaxes="{overhead_cam}" fovy="{_n(S.C920_FOVY_DEG)}" resolution="1280 720"/>',
        f'  <camera name="side" pos="{_f(*side_pos)}" xyaxes="{side_cam}" fovy="45" resolution="1280 720"/>',
        f'  <camera name="overview" pos="{_f(*overview_pos)}" xyaxes="{overview_cam}" fovy="45" resolution="1280 720"/>',
        '  <geom name="pour_stream" class="liquid" type="cylinder" size="0.003 0.01" pos="0 0 -1" rgba="1 1 1 0"/>',
        *[f"  {line}" for line in _tube_rack(cfg)],
        *[f"  {line}" for line in _dish(cfg)],
        *[f"  {line}" for line in tubes_xml],
        '</worldbody>',
        '<keyframe>',
        *keyframes,
        '</keyframe>',
        '</mujoco>',
    ]
    return "\n".join(xml) + "\n"


def write_shared_pour_scene(path: Path | None = None) -> Path:
    path = path or MODELS_DIR / "pour_scene_shared.xml"
    path.write_text(build_pour_scene_xml(shared_scene_config()))
    return path


write_pour_scene = write_shared_pour_scene
