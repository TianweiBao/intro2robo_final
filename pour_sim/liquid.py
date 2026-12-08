"""Analytical tilt-geometry pouring model and MuJoCo clear-water visuals.

MuJoCo simulates rigid-body grasping, rack contacts, and tube dynamics; this module tracks
water volumes in the tube and dish, computes hydrostatic pour thresholds from the tilted tube
geometry, projects the pour stream to the dish or bench, and resizes translucent water geoms.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import mujoco
import numpy as np

from . import specs as S

LIQUID_LIFT = 0.0003
GRAVITY = 9.81
POUR_EXIT_SPEED = 0.07  # gentle horizontal rim exit speed (m/s)


def liquid_column(spec: S.ContainerSpec, volume_ul: float) -> tuple[bool, float, float]:
    """Return (cone_visible, half_height, center_above_floor) for drawing container liquid."""
    if volume_ul <= 1e-6:
        return False, 0.0, 0.0
    h = spec.height_of_volume(volume_ul)
    if spec.cone_height > 0.0 and h >= spec.cone_height:
        col = h - spec.cone_height
        return True, col / 2.0, spec.cone_height + col / 2.0
    return False, h / 2.0, h / 2.0


def mix_rgb(rgb_a, vol_a: float, rgb_b, vol_b: float) -> np.ndarray:
    total = vol_a + vol_b
    if total <= 0:
        return np.asarray(rgb_b, dtype=float)
    return (np.asarray(rgb_a, dtype=float) * vol_a + np.asarray(rgb_b, dtype=float) * vol_b) / total


def pour_threshold_rad(spec: S.ContainerSpec, volume_ul: float) -> float:
    """Hydrostatic tilt angle (rad from upright) at which water reaches the tube rim."""
    if volume_ul <= 1e-3:
        return math.pi
    h = spec.height_of_volume(volume_ul)
    air = max(spec.depth - h, 0.0)
    return math.atan2(air, spec.radius)


def spout_and_landing(
    floor_pos: np.ndarray,
    tube_R: np.ndarray,
    spec: S.ContainerSpec,
    target_z: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute world-frame lowest rim spout point, ballistic landing xy at target_z, and tilt angle."""
    u = tube_R[:, 2]  # tube local +z (floor -> rim)
    tilt = math.acos(float(np.clip(u[2], -1.0, 1.0)))
    rim_center = floor_pos + spec.depth * u
    down = np.array([0.0, 0.0, -1.0])
    d = down - float(np.dot(down, u)) * u
    dn = float(np.linalg.norm(d))
    if dn < 1e-6:
        spout = rim_center.copy()
        horiz = np.zeros(2)
    else:
        spout = rim_center + spec.radius * (d / dn)
        uh = u[:2]
        uhn = float(np.linalg.norm(uh))
        horiz = uh / uhn if uhn > 1e-6 else np.zeros(2)

    dz = float(spout[2] - target_z)
    if dz <= 0.0:
        land_xy = spout[:2].copy()
    else:
        t_fall = math.sqrt(2.0 * dz / GRAVITY)
        land_xy = spout[:2] + POUR_EXIT_SPEED * t_fall * horiz
    return spout, land_xy, tilt


@dataclass
class Container:
    name: str
    spec: S.ContainerSpec
    body_id: int
    floor_site: int
    liquid_geom: int
    cone_geom: int
    volume: float = 0.0
    initial_volume: float = 0.0
    rgb: np.ndarray = field(default_factory=lambda: np.array(S.WATER_RGB, dtype=float))
    alpha: float = S.WATER_ALPHA
    base_radius: float = 0.0

    def add(self, volume_ul: float, rgb) -> float:
        room = max(self.spec.capacity_ul - self.volume, 0.0)
        taken = min(volume_ul, room)
        self.rgb = mix_rgb(self.rgb, self.volume, rgb, taken)
        self.volume += taken
        return volume_ul - taken


class LiquidVisuals:
    """Updates MuJoCo visual water geoms for containers and active pour stream."""

    def __init__(self, model: mujoco.MjModel, stream_geom: int = -1):
        self.m = model
        self.stream_geom = stream_geom

    def update_container(self, c: Container) -> None:
        m = self.m
        cone_visible, half, center = liquid_column(c.spec, c.volume)
        g = c.liquid_geom
        if half <= 0.0:
            m.geom_rgba[g, 3] = 0.0
        else:
            m.geom_rgba[g, :3] = c.rgb
            m.geom_rgba[g, 3] = c.alpha
            m.geom_size[g, 1] = half
            if c.spec.cone_height > 0.0 and not cone_visible:
                m.geom_size[g, 0] = max(c.base_radius * (2.0 * half) / c.spec.cone_height * 0.75, 0.0005)
            else:
                m.geom_size[g, 0] = c.base_radius
            m.geom_pos[g, 2] = m.site_pos[c.floor_site][2] + center + LIQUID_LIFT
            m.geom_rbound[g] = float(np.hypot(m.geom_size[g, 0], m.geom_size[g, 1]))
        if c.cone_geom >= 0:
            m.geom_rgba[c.cone_geom, :3] = c.rgb
            m.geom_rgba[c.cone_geom, 3] = c.alpha if cone_visible else 0.0

    def update_stream(
        self,
        active: bool,
        start: np.ndarray | None = None,
        end: np.ndarray | None = None,
        rgb: np.ndarray | None = None,
    ) -> None:
        if self.stream_geom < 0:
            return
        m = self.m
        g = self.stream_geom
        if not active or start is None or end is None or rgb is None:
            m.geom_rgba[g, 3] = 0.0
            return
        vec = end - start
        length = float(np.linalg.norm(vec))
        if length < 1e-4:
            m.geom_rgba[g, 3] = 0.0
            return
        z_ax = vec / length
        ref = np.array([1.0, 0.0, 0.0]) if abs(z_ax[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        x_ax = np.cross(ref, z_ax)
        x_ax /= np.linalg.norm(x_ax)
        y_ax = np.cross(z_ax, x_ax)
        R = np.column_stack((x_ax, y_ax, z_ax))
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, R.ravel())
        m.geom_pos[g] = 0.5 * (start + end)
        m.geom_quat[g] = quat
        m.geom_size[g] = [0.0028, 0.5 * length, 0.0]
        m.geom_rbound[g] = 0.5 * length + 0.005
        m.geom_rgba[g, :3] = rgb
        m.geom_rgba[g, 3] = S.STREAM_ALPHA
