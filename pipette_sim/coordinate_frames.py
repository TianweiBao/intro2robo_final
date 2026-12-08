"""Named project frame graph: geometry, calibration, FK and RGB estimates only.

Simulator labware truth has no insertion route here. Missing calibration leaves
components disconnected; resolve() raises instead of substituting identity.
Create/update a snapshot for each robot state and image exposure.
"""
from __future__ import annotations

from collections import deque
import json
from pathlib import Path

import numpy as np

from .transforms import RigidTransform

ROOT = Path(__file__).resolve().parent.parent
FRAME_NAMES = ("base", "flange", "tcp", "side_camera", "wrist_camera", "overhead_camera", "rack", "dish",
               "tube_1", "tube_2", "tube_3", "tube_4")
RELATION_KINDS = frozenset(("fixed_geometry", "fixed_calibration", "robot_fk", "estimated_rgb", "simulation_model"))


class FrameGraph:
    """A forest of frame-checked relations; cycles/alternate paths are rejected.

    add(T_A_from_B, ...) updates that directed edge if it already exists.
    resolve(to_frame="A", from_frame="B") returns a named T_A_from_B.
    Derived transforms are resolved, not inserted as redundant calibration edges.
    """

    def __init__(self):
        self._relations = {}

    def _check_frames(self, *frames):
        if any(frame not in FRAME_NAMES for frame in frames):
            raise ValueError(f"Unknown project frame in {frames}; use documented names {FRAME_NAMES}")

    def add(self, T_A_from_B, *, kind, source):
        if not isinstance(T_A_from_B, RigidTransform):
            raise TypeError("A graph edge must be a named RigidTransform")
        self._check_frames(T_A_from_B.to_frame, T_A_from_B.from_frame)
        if kind not in RELATION_KINDS:
            raise ValueError(f"Unsupported relation kind {kind!r}; evaluation truth cannot enter this graph")
        if any(
            frame in ("rack", "dish", "tube_1", "tube_2", "tube_3", "tube_4")
            for frame in (T_A_from_B.to_frame, T_A_from_B.from_frame)
        ):
            opening_pair = (T_A_from_B.to_frame == "rack" and T_A_from_B.from_frame.startswith("tube_")) or (
                T_A_from_B.from_frame == "rack" and T_A_from_B.to_frame.startswith("tube_"))
            camera_observation = (T_A_from_B.to_frame in ("side_camera", "wrist_camera", "overhead_camera")
                                  and T_A_from_B.from_frame in ("rack", "dish"))
            if not ((kind == "fixed_geometry" and opening_pair) or (kind == "estimated_rgb" and camera_observation)):
                raise ValueError("Labware edges must be fixed rack/opening geometry or camera-relative RGB estimates; no world-pose truth")
        if not isinstance(source, str) or not source.strip():
            raise ValueError("Every relation needs explicit provenance")
        key = (T_A_from_B.to_frame, T_A_from_B.from_frame)
        if key[0] == key[1]:
            raise ValueError("Self edges are unnecessary; a frame relative to itself is identity")
        if key not in self._relations:
            try:
                self.resolve(to_frame=key[0], from_frame=key[1])
            except KeyError:
                pass
            else:
                raise ValueError(f"{T_A_from_B.name} would create an alternate path/cycle; update the existing calibration edge")
        self._relations[key] = (T_A_from_B, kind, source)

    def resolve(self, *, to_frame, from_frame):
        self._check_frames(to_frame, from_frame)
        queue = deque([RigidTransform(from_frame, from_frame, np.eye(4))])
        visited = {from_frame}
        while queue:
            current = queue.popleft()  # T_current_frame_from_requested_source
            if current.to_frame == to_frame:
                return current
            for edge, _, _ in self._relations.values():
                if edge.from_frame == current.to_frame:
                    step = edge
                elif edge.to_frame == current.to_frame:
                    step = edge.inverse()
                else:
                    continue
                if step.to_frame not in visited:
                    visited.add(step.to_frame)
                    queue.append(step @ current)
        raise KeyError(f"No calibrated/observed path for T_{to_frame}_from_{from_frame}")

    def to_dict(self):
        return {edge.name: dict(**edge.to_dict(), kind=kind, source=source)
                for edge, kind, source in self._relations.values()}

    def clear_estimates(self):
        """Discard previous image poses; no implicit tracking or stale-pose fallback."""
        self._relations = {key: entry for key, entry in self._relations.items() if entry[1] != "estimated_rgb"}


def _load_entries(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("schema_version") != 1 or data.get("units") != "meters":
        raise ValueError("Frame configuration must use schema 1 and meters")
    entries = {}
    for name, entry in data["transforms"].items():
        if entry["to_frame"] not in FRAME_NAMES or entry["from_frame"] not in FRAME_NAMES:
            raise ValueError(f"Unknown frame in {name}")
        if name != f"T_{entry['to_frame']}_from_{entry['from_frame']}":
            raise ValueError(f"Transform key {name} disagrees with its source/destination labels")
        entries[name] = None if entry["matrix"] is None else RigidTransform(entry["to_frame"], entry["from_frame"], entry["matrix"])
    return data, entries


def rack_opening_transforms(path=None):
    path = path or ROOT / "config" / "rack_opening_frames.json"
    _, entries = _load_entries(path)
    expected = {f"T_rack_from_tube_{i}" for i in range(1, 5)}
    if set(entries) != expected or any(value is None for value in entries.values()):
        raise ValueError("Define all four fixed rack-to-opening transforms")
    return entries


def add_rack_openings(graph):
    for entry in rack_opening_transforms().values():
        graph.add(entry, kind="fixed_geometry", source="config/rack_opening_frames.json; physical opening, independent of occupancy")


def add_physical_calibration(graph, path=None):
    """Load only non-null entries explicitly marked calibrated; return missing names."""
    data, entries = _load_entries(path or ROOT / "config" / "physical_calibration.json")
    expected = {"T_base_from_side_camera", "T_flange_from_tcp", "T_flange_from_wrist_camera"}
    if set(entries) != expected:
        raise ValueError("Physical calibration must declare all three documented mount relationships")
    missing = []
    for name, entry in entries.items():
        if entry is None:
            missing.append(name)
            continue
        metadata = data["transforms"][name]
        if metadata.get("status") != "calibrated":
            raise ValueError(f"{name} has a matrix but is not explicitly marked calibrated")
        graph.add(entry, kind="fixed_calibration", source=metadata["provenance"])
    return missing


def camera_frame_name(calibration):
    camera = calibration.get("camera_frame", calibration.get("camera", "side"))
    aliases = {"side": "side_camera", "wrist": "wrist_camera", "overhead": "overhead_camera",
               "side_camera": "side_camera", "wrist_camera": "wrist_camera", "overhead_camera": "overhead_camera"}
    if camera not in aliases:
        raise ValueError(f"Declare side_camera, wrist_camera or overhead_camera explicitly; got {camera!r}")
    return aliases[camera]


def camera_mount_transform(calibration):
    """Read explicit naming, accepting the older T_base_from_camera as an alias."""
    camera = camera_frame_name(calibration)
    named_key = f"T_base_from_{camera}"
    for other in ("side_camera", "wrist_camera", "overhead_camera"):
        other_key = f"T_base_from_{other}"
        if other != camera and calibration.get(other_key) is not None:
            raise ValueError(f"Calibration for {camera} contains the wrong camera's mount: {other_key}")
    named, legacy = calibration.get(named_key), calibration.get("T_base_from_camera")
    if named is not None and legacy is not None:
        first, second = RigidTransform("base", camera, named), RigidTransform("base", camera, legacy)
        if not np.allclose(first.matrix, second.matrix, atol=1e-9, rtol=0):
            raise ValueError("Explicit and legacy camera transforms disagree")
    value = named if named is not None else legacy
    return RigidTransform("base", camera, value) if value is not None else None


def add_camera_calibration(graph, calibration):
    mount = camera_mount_transform(calibration)
    if mount is not None:
        graph.add(mount, kind="simulation_model" if calibration.get("scope") == "simulation_only" else "fixed_calibration",
                  source=calibration.get("provenance", "explicit camera calibration"))


def add_labware_estimates(graph, prediction, *, camera_frame):
    """Insert accepted RGB estimates only. Deliberately ignore evaluation_only data.

    rack_top/dish_floor in the legacy result are the documented rack/dish frames.
    No scene access, occupancy, cached pose, or default pose is used here.
    """
    if camera_frame not in ("side_camera", "wrist_camera", "overhead_camera"):
        raise ValueError("Image estimates must name their optical camera frame")
    graph.clear_estimates()
    for name in ("rack", "dish"):
        estimate = prediction["objects"].get(name)
        if estimate and estimate["valid"]:
            pose = RigidTransform(camera_frame, name, estimate["T_camera_from_object"])
            graph.add(pose, kind="estimated_rgb", source=f"ArUco RGB fit; IDs {estimate['contributing_ids']}; {estimate['status']}")


def named_labware_transforms(prediction, calibration):
    """Export checked physical-opening transforms alongside legacy rim coordinates."""
    graph = FrameGraph()
    add_rack_openings(graph)
    add_camera_calibration(graph, calibration)
    camera = camera_frame_name(calibration)
    add_labware_estimates(graph, prediction, camera_frame=camera)
    output = graph.to_dict()
    for target in (camera, "base"):
        for source in ("rack", "dish", "tube_1", "tube_2", "tube_3", "tube_4"):
            try:
                entry = graph.resolve(to_frame=target, from_frame=source)
            except KeyError:
                continue
            if entry.name not in output:
                output[entry.name] = dict(**entry.to_dict(), kind="derived", source="composition of recorded geometry/calibration/RGB edges")
    return output
