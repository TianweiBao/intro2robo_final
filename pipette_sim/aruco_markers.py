"""Approved ArUco mount geometry, shared by MJCF assets and future calibration.

This module defines visual mounts only. It does not infer rack pose or expose
simulator transforms as camera detections.
"""
from __future__ import annotations

import json
from pathlib import Path
from xml.sax.saxutils import quoteattr

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PLACEMENTS = json.loads((ROOT / "config" / "aruco_placements.json").read_text(encoding="utf-8"))
if PLACEMENTS.get("schema_version") != 1:
    raise ValueError("Unsupported ArUco mount configuration")
MARKERS = tuple(PLACEMENTS["markers"])
MARKER_LENGTH_M = float(PLACEMENTS["marker_length_m"])
WHITE_MARGIN_M = float(PLACEMENTS["white_margin_each_side_m"])
TILE_SIZE_M = MARKER_LENGTH_M + 2 * WHITE_MARGIN_M
if len({m["id"] for m in MARKERS}) != len(MARKERS):
    raise ValueError("ArUco mounts require unique IDs")
for marker in MARKERS:
    if marker.get("dictionary") != PLACEMENTS["dictionary"] or marker.get("marker_length_m") != MARKER_LENGTH_M:
        raise ValueError("Per-marker dictionary/length must match the shared texture settings")


def values(items):
    return " ".join(f"{float(v):.10g}" for v in items)


def marker_axes(marker):
    """Right/up/normal columns; image orientation matches the approved preview."""
    normal = np.asarray(marker["normal"], float)
    if not np.isclose(np.linalg.norm(normal), 1):
        raise ValueError("Marker normals must be unit vectors")
    if "rotation_matrix_parent_from_marker" in marker:
        rotation = np.asarray(marker["rotation_matrix_parent_from_marker"], float)
        if (rotation.shape != (3, 3) or not np.allclose(rotation.T @ rotation, np.eye(3))
                or not np.isclose(np.linalg.det(rotation), 1)
                or not np.allclose(rotation[:, 2], normal)):
            raise ValueError("Marker orientation must be a proper rotation with +Z along its normal")
        return rotation
    up = np.array([0., 0., 1.]) if abs(normal[2]) < .5 else np.array([0., 1., 0.])
    right = np.cross(up, normal)
    right /= np.linalg.norm(right)
    up = np.cross(normal, right)
    return np.column_stack((right, up, normal))


def marker_assets():
    half = TILE_SIZE_M / 2
    vertices = [-half, -half, 0, half, -half, 0, half, half, 0, -half, half, 0]
    result = [f'<mesh name="aruco_tile" vertex="{values(vertices)}" face="0 1 2 0 2 3" '
              'texcoord="0 1 1 1 1 0 0 0" inertia="shell"/>']
    for marker in MARKERS:
        identifier = marker["id"]
        source = ROOT / "aruco" / f"aruco_tag_{identifier}.png"
        if not source.is_file():
            raise FileNotFoundError(f"Missing marker asset {source.name}; regenerate with aruco/generate_tags.py")
        # Textures resolve relative to models/, independently of the arm meshdir.
        relative = f"../aruco/{source.name}"
        result += [f'<texture name="aruco_texture_{identifier}" type="2d" file={quoteattr(relative)}/>',
                   f'<material name="aruco_material_{identifier}" texture="aruco_texture_{identifier}" '
                   'texrepeat="1 1" texuniform="false" rgba="1 1 1 1" specular="0" shininess="0" emission="0.12"/>']
    return result


def marker_geoms(body):
    result = []
    for marker in MARKERS:
        if marker["body"] != body:
            continue
        identifier = marker["id"]
        rotation = marker_axes(marker)
        axes = values([*rotation[:, 0], *rotation[:, 1]])
        position = values(marker["position_m"])
        result += [f'<geom name="aruco_tag_{identifier}" class="env_vis" type="mesh" mesh="aruco_tile" '
                   f'material="aruco_material_{identifier}" pos="{position}" xyaxes="{axes}"/>',
                   f'<site name="aruco_{identifier}_frame" pos="{position}" xyaxes="{axes}" size="0.001" group="4"/>']
    return result
