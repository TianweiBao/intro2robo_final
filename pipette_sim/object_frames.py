"""Build fixed object geometry from local model assets, never simulator state."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from .aruco_markers import MARKERS, PLACEMENTS, marker_axes
from .rack_layout import LAYOUT
from . import specs as S
from .transforms import (make_transform_matrix as transform, invert_transform_matrix as inverse,
                         transform_points_matrix as apply)

ROOT = Path(__file__).resolve().parent.parent


def square_corners(length):
    h = length / 2
    return np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], float)


def rack_model_geometry():
    """Recover the top plane and four circular hole centers directly from the STL."""
    raw = (ROOT / LAYOUT["mesh"]).read_bytes()
    count = int.from_bytes(raw[80:84], "little")
    if len(raw) != 84 + 50 * count:
        raise ValueError("Expected the supplied binary rack STL")
    dtype = np.dtype([("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")])
    native = np.frombuffer(raw, dtype=dtype, count=count, offset=84)["vertices"].astype(float)
    # Same declared CAD-to-body convention as the rack model, not its scene pose.
    scale = LAYOUT["mesh_scale_to_m"]
    triangles = np.stack((native[:, :, 0] * scale - .05,
                          .05 - native[:, :, 2] * scale, native[:, :, 1] * scale), axis=-1)
    top_z = float(triangles[:, :, 2].max())
    top = triangles[np.all(np.isclose(triangles[:, :, 2], top_z), axis=1)]
    edges = Counter()
    for triangle in top:
        vertices = [tuple(np.round(p[:2], 8)) for p in triangle]
        for a, b in zip(vertices, vertices[1:] + vertices[:1]):
            edges[tuple(sorted((a, b)))] += 1
    neighbors = {}
    for (a, b), uses in edges.items():
        if uses == 1:
            neighbors.setdefault(a, set()).add(b)
            neighbors.setdefault(b, set()).add(a)
    remaining, holes = set(neighbors), []
    while remaining:
        start = next(iter(remaining))
        component, pending = {start}, [start]
        while pending:
            for other in neighbors[pending.pop()] - component:
                component.add(other)
                pending.append(other)
        remaining -= component
        points = np.array(sorted(component))
        if np.max(np.ptp(points, axis=0)) > LAYOUT["hole_diameter_m"] * 1.2:
            continue  # Outside edge of the top plate.
        x, y = points.T
        cx, cy, c = np.linalg.lstsq(np.column_stack((2 * x, 2 * y, np.ones(len(x)))), x*x + y*y, rcond=None)[0]
        radius = np.sqrt(c + cx*cx + cy*cy)
        residual = np.max(np.abs(np.linalg.norm(points - [cx, cy], axis=1) - radius))
        if abs(radius - LAYOUT["hole_diameter_m"] / 2) > .0001 or residual > .00005:
            raise ValueError("Rack top boundary is inconsistent with circular model holes")
        holes.append([float(cx), float(cy), top_z])
    if len(holes) != 4:
        raise ValueError("Expected four modeled top holes")
    holes = np.array(holes)
    origin = holes.mean(axis=0)
    slots = {}
    for name, xy in LAYOUT["slots"].items():
        distances = np.linalg.norm(holes[:, :2] - xy, axis=1)
        if distances.min() > .0001:
            raise ValueError(f"Model hole does not match {name}")
        opening = holes[np.argmin(distances)] - origin
        slots[name] = dict(opening_center_object_m=opening.tolist(),
                           rim_center_object_m=(opening + [0, 0, LAYOUT["tube"]["assumed_lip_height_m"]]).tolist(),
                           occupancy="unknown", color=None)
    return origin, slots


def build_object_frames():
    rack_origin, slots = rack_model_geometry()
    objects = {}
    for name, body, origin, axes in (
        ("rack", "tube_rack", rack_origin, "+X right, +Y back/tag 11, +Z out of top"),
        ("dish", "dish", [0, 0, S.DISH_FLOOR_Z], "+X/+Y aligned with tag 14; +Z out of inside floor"),
    ):
        body_from_object = transform(translation=origin)
        markers = []
        for marker in MARKERS:
            if marker["body"] != body:
                continue
            object_from_marker = inverse(body_from_object) @ transform(marker_axes(marker), marker["position_m"])
            markers.append(dict(id=marker["id"], dictionary=marker["dictionary"], marker_length_m=marker["marker_length_m"],
                                T_object_from_marker=object_from_marker.tolist(),
                                corners_object_m=apply(object_from_marker, square_corners(marker["marker_length_m"])).tolist()))
        objects[name] = dict(frame_name=f"{name}_top" if name == "rack" else "dish_floor", axes=axes,
                             model_body=body, T_body_from_object=body_from_object.tolist(), markers=markers)
    objects["rack"]["slots"] = slots
    sources = [LAYOUT["mesh"], LAYOUT["tube"]["mesh"], "pipette_sim/tube_geometry.py",
               "config/rack_layout.json", "config/aruco_placements.json", "config/labware_measurements.json", "pipette_sim/specs.py"]
    return dict(schema_version=1, units="meters", dictionary=PLACEMENTS["dictionary"],
                transform_convention="T_A_from_B maps B coordinates into A; column vectors; right handed",
                camera_convention="OpenCV optical: +X right, +Y down, +Z forward",
                provenance="Object definitions use local model geometry and declared marker mounts only; no scene poses",
                sources_sha256={p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in sources},
                notes="All four slots are model candidates, not detected occupied tubes. Rim height uses the uploaded tube lip geometry. Confirm physical tube dimensions and measure real mounts before hardware use.",
                objects=objects)


def load_object_frames(path=None):
    path = Path(path) if path else ROOT / "config" / "object_frames.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema_version") != 1:
        raise ValueError("Unsupported object-frame schema")
    for source, digest in data["sources_sha256"].items():
        if hashlib.sha256((ROOT / source).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Object geometry changed: {source}; run scripts/build_vision_geometry.py")
    return data
