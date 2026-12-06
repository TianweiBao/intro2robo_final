"""Fixed geometry from the uploaded Y-up tube STL; no scene state or poses.

The seating frame is centered on the CAD axis at the UNDERSIDE of the wide lip.
Native +Y becomes +Z, native +Z becomes -Y, and millimeters become meters.
Body and lip visual parts partition the original triangles without overlays.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from .rack_layout import LAYOUT

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class TubeGeometry:
    triangles: np.ndarray
    lip_mask: np.ndarray
    seat_native_y: float
    lip_height: float
    bottom_z: float
    floor_z: float
    shoulder_z: float
    body_radius: float
    inner_radius: float
    lip_radius: float
    bottom_radius: float

    def dimensions(self):
        return dict(length_m=self.lip_height-self.bottom_z, lip_diameter_m=2*self.lip_radius,
                    body_diameter_m=2*self.body_radius, inner_diameter_m=2*self.inner_radius,
                    bottom_diameter_m=2*self.bottom_radius, bottom_thickness_m=self.floor_z-self.bottom_z,
                    assumed_lip_height_m=self.lip_height, assumed_wall_thickness_m=self.body_radius-self.inner_radius,
                    assumed_neck_diameter_m=2*self.body_radius)


@lru_cache(maxsize=1)
def load_tube_geometry():
    cfg = LAYOUT["tube"]
    raw = (ROOT / cfg["mesh"]).read_bytes()
    count = int.from_bytes(raw[80:84], "little")
    if len(raw) != 84+50*count or count == 0:
        raise ValueError("Tube asset must be a nonempty binary STL")
    dtype = np.dtype([("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)), ("attr", "<u2")])
    records = np.frombuffer(raw, dtype=dtype, count=count, offset=84)
    native = records["vertices"].astype(float)
    if not np.isfinite(native).all() or np.ptp(native.reshape(-1, 3), axis=0).argmax() != 1:
        raise ValueError("Tube STL must be finite and use the declared Y-up axis")
    radial = np.linalg.norm(native[:, :, (0, 2)], axis=2)
    # The largest downward-facing horizontal annulus is the lip underside.
    down = records["normal"][:, 1] < -.9999
    if not down.any():
        raise ValueError("Cannot locate the lip seating surface")
    candidates = np.flatnonzero(down)
    seat = float(native[candidates[np.argmax(radial[candidates].max(axis=1))], :, 1].mean())
    scale = cfg["mesh_scale_to_m"]
    triangles = np.stack((native[:, :, 0], -native[:, :, 2], native[:, :, 1]-seat), axis=-1)*scale
    vertices = triangles.reshape(-1, 3)
    radius = np.linalg.norm(vertices[:, :2], axis=1)
    top, bottom = float(vertices[:, 2].max()), float(vertices[:, 2].min())
    lip_r = float(radius.max())
    top_r = radius[np.isclose(vertices[:, 2], top, atol=1e-8)]
    inner_r = float(top_r.min())
    body_r = float(radius[vertices[:, 2] < -1e-8].max())
    bottom_r = float(radius[np.isclose(vertices[:, 2], bottom, atol=1e-8)].max())
    shoulder = float(vertices[np.isclose(radius, body_r, atol=1e-7), 2].min())
    up = records["normal"][:, 1] > .9999
    below = (triangles[:, :, 2] < -1e-8).all(axis=1)
    floor_faces = triangles[up & below]
    if not len(floor_faces):
        raise ValueError("Cannot locate the tube's inside floor")
    floor = float(floor_faces[:, :, 2].max())
    lip_mask = (triangles[:, :, 2] >= -1e-8).all(axis=1)
    if not lip_mask.any() or lip_mask.all():
        raise ValueError("Tube STL must contain separate lip and shaft surfaces")
    # Micrometer precision suppresses STL float/facet roundoff, not real geometry.
    geometry = TubeGeometry(triangles, lip_mask, seat, *[round(value, 6) for value in
        (top, bottom, floor, shoulder, body_r, inner_r, lip_r, bottom_r)])
    for key, value in geometry.dimensions().items():
        if not np.isclose(cfg[key], value, atol=1e-6, rtol=0):
            raise ValueError(f"Tube mesh/config mismatch for {key}: mesh {value}, config {cfg[key]}")
    if body_r*2 > LAYOUT["hole_diameter_m"] or lip_r*2 <= LAYOUT["hole_diameter_m"]:
        raise ValueError("Tube shaft must fit through the rack while its lip rests on top")
    triangles.setflags(write=False)
    lip_mask.setflags(write=False)
    return geometry


def mesh_xml(name, triangles):
    """Indexed visual mesh retaining the supplied triangles, including its bore."""
    vertices, faces = np.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)
    values = " ".join(f"{v:.9g}" for v in vertices.ravel())
    indices = " ".join(str(int(i)) for i in faces)
    return f'<mesh name="{name}" inertia="shell" vertex="{values}" face="{indices}"/>'


def bottom_collision_vertices():
    """Convex closed base only; never use a convex hull of the whole open tube."""
    g = load_tube_geometry()
    angles = np.arange(32)*2*np.pi/32
    return np.array([[r*np.cos(a), r*np.sin(a), z] for r, z in
                     ((g.bottom_radius, g.bottom_z), (g.body_radius, g.shoulder_z), (g.body_radius, g.floor_z))
                     for a in angles])
