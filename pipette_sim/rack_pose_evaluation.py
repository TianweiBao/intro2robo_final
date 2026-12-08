"""Post-prediction rack pose scoring. Never imported by the pose publisher."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .coordinate_frames import rack_opening_transforms
from .labware_pose import rotation_error_deg
from .transforms import RigidTransform

ROOT = Path(__file__).resolve().parent.parent


def load_rack_tolerances(path=None):
    settings = json.loads(Path(path or ROOT / "config" / "rack_pose_validation.json").read_text(encoding="utf-8"))
    if settings.get("schema_version") != 1 or any(not np.isfinite(settings[k]) or settings[k] <= 0 for k in
        ("max_opening_position_error_m", "max_rack_rotation_error_deg")):
        raise ValueError("Rack validation tolerances must be finite and positive")
    return settings


def _errors(estimate, truth, opening_transforms, tolerances, published_openings):
    position = float(np.linalg.norm(estimate.matrix[:3, 3] - truth.matrix[:3, 3]))
    angle = rotation_error_deg(estimate.matrix, truth.matrix)
    openings, missing = {}, []
    for opening in opening_transforms.values():
        key = f"T_{estimate.to_frame}_from_{opening.from_frame}"
        published = published_openings.get(opening.from_frame, {}).get(key)
        if published is None:
            missing.append(opening.from_frame)
            continue
        actual = RigidTransform(estimate.to_frame, opening.from_frame, published["matrix"])
        delta = actual.matrix[:3, 3] - (truth @ opening).matrix[:3, 3]
        openings[opening.from_frame] = dict(error_mm=float(np.linalg.norm(delta) * 1000), delta_m=delta.tolist())
    maximum = max(v["error_mm"] for v in openings.values()) if not missing else None
    passed = (not missing and maximum / 1000 <= tolerances["max_opening_position_error_m"] + 1e-12
              and angle <= tolerances["max_rack_rotation_error_deg"] + 1e-10)
    return dict(origin_error_mm=position * 1000, rotation_error_deg=angle,
                openings=openings, missing_openings=missing, max_opening_error_mm=maximum, passed=bool(passed))


def evaluate_rack_publication(publication, *, T_side_camera_from_rack_truth, T_base_from_rack_truth, tolerances=None):
    """Caller provides truth AFTER publication. Primary gate is in robot base.

    Missing estimates count as non-passing/unavailable, not zero-error samples.
    Origin error is diagnostic; every opening and the full rotation set the gate.
    """
    tolerances = tolerances or load_rack_tolerances()
    result = dict(status="UNAVAILABLE", passed=False, camera=None, base=None,
                  reasons=[], tolerances=tolerances, scope="evaluation_only")
    camera = publication["T_side_camera_from_rack"]
    base = publication["T_base_from_rack"]
    openings = rack_opening_transforms()
    if camera is not None:
        estimate = RigidTransform("side_camera", "rack", camera["matrix"])
        truth = RigidTransform("side_camera", "rack", T_side_camera_from_rack_truth)
        result["camera"] = _errors(estimate, truth, openings, tolerances, publication["openings"])
    else:
        result["reasons"].append(publication["estimator_status"])
    if base is not None:
        estimate = RigidTransform("base", "rack", base["matrix"])
        truth = RigidTransform("base", "rack", T_base_from_rack_truth)
        result["base"] = _errors(estimate, truth, openings, tolerances, publication["openings"])
        result["passed"] = result["base"]["passed"]
        result["status"] = "PASS" if result["passed"] else "FAIL"
        if result["base"]["missing_openings"]:
            result["reasons"].append("missing_published_openings")
        elif result["base"]["max_opening_error_mm"] / 1000 > tolerances["max_opening_position_error_m"] + 1e-12:
            result["reasons"].append("opening_position_error_exceeds_limit")
        if result["base"]["rotation_error_deg"] > tolerances["max_rack_rotation_error_deg"] + 1e-10:
            result["reasons"].append("rack_rotation_error_exceeds_limit")
    elif camera is not None:
        result["reasons"].append("base_camera_calibration_unavailable")
    return result
