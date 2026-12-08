"""Fit a local pixel-to-base-XY map from a read-only wrist capture."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

from pipette_sim.physical_camera import utc_now, write_json


def design(centroids):
    return np.column_stack([np.asarray(centroids, float), np.ones(len(centroids))])


def fit_map(centroids, positions):
    coefficients, _, rank, singular = np.linalg.lstsq(design(centroids), positions, rcond=None)
    if rank < 3:
        raise ValueError("Centroid samples do not span a two-dimensional local region")
    return coefficients, singular


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output-candidate", type=Path, required=True)
    parser.add_argument("--min-captures", type=int, default=9)
    parser.add_argument("--min-span-mm", type=float, default=8.0)
    parser.add_argument("--max-fit-rmse-mm", type=float, default=0.75)
    parser.add_argument("--max-heldout-error-mm", type=float, default=1.5)
    args = parser.parse_args()
    if args.output_candidate.exists():
        parser.error("Choose a new output candidate path; existing calibration is preserved")

    data = json.loads(args.manifest.read_text(encoding="utf-8"))
    captures = data.get("captures", [])
    if len(captures) < args.min_captures:
        parser.error(f"Need at least {args.min_captures} captures; found {len(captures)}")
    if any(capture.get("motion_command_sent") is not False for capture in captures):
        raise ValueError("Capture lacks read-only motion provenance")

    centroids = np.asarray([capture["centroid_px"] for capture in captures], float)
    positions = np.asarray([
        np.asarray(capture["T_base_from_kinova_tool_mean"], float)[:2, 3]
        for capture in captures
    ])
    span_mm = np.ptp(positions, axis=0) * 1000.0
    coefficients, singular = fit_map(centroids, positions)
    predictions = design(centroids) @ coefficients
    fit_errors_mm = np.linalg.norm(predictions - positions, axis=1) * 1000.0

    heldout_errors_mm = []
    for index in range(len(captures)):
        keep = np.arange(len(captures)) != index
        fold, _ = fit_map(centroids[keep], positions[keep])
        prediction = design(centroids[index:index + 1]) @ fold
        heldout_errors_mm.append(float(np.linalg.norm(prediction[0] - positions[index]) * 1000.0))
    heldout_errors_mm = np.asarray(heldout_errors_mm)

    pixel_to_base = coefficients[:2, :].T
    condition = float(np.linalg.cond(pixel_to_base))
    passed = bool(
        np.all(span_mm >= args.min_span_mm)
        and np.sqrt(np.mean(fit_errors_mm ** 2)) <= args.max_fit_rmse_mm
        and heldout_errors_mm.max() <= args.max_heldout_error_mm
        and np.isfinite(condition) and condition <= 10.0
    )
    candidate = {
        "schema_version": 1,
        "scope": "wrist_fixed_orientation_local_xy_candidate",
        "status": "validated_candidate" if passed else "failed_do_not_use",
        "created_utc": utc_now(),
        "source_manifest": str(args.manifest),
        "camera_profile": data["device_profile"],
        "hsv_config": data["hsv_config"],
        "hsv_config_id": data["hsv_config_id"],
        "requested_color": data["requested_color"],
        "pixel_to_base_xy_m_per_px": pixel_to_base.tolist(),
        "affine_intercept_base_xy_m": coefficients[2, :].tolist(),
        "command_rule": "delta_base_xy_m = pixel_to_base_xy_m_per_px @ (desired_px - observed_px)",
        "capture_count": len(captures),
        "robot_span_mm": span_mm.tolist(),
        "fit_rmse_mm": float(np.sqrt(np.mean(fit_errors_mm ** 2))),
        "fit_max_error_mm": float(fit_errors_mm.max()),
        "heldout_mean_error_mm": float(heldout_errors_mm.mean()),
        "heldout_max_error_mm": float(heldout_errors_mm.max()),
        "matrix_condition_number": condition,
        "max_z_drift_mm": float(max(capture["z_drift_from_first_mm"] for capture in captures)),
        "max_orientation_drift_deg": float(max(capture["orientation_drift_from_first_deg"] for capture in captures)),
        "thresholds": {
            "min_span_mm_per_base_axis": args.min_span_mm,
            "max_fit_rmse_mm": args.max_fit_rmse_mm,
            "max_heldout_error_mm": args.max_heldout_error_mm,
            "max_matrix_condition_number": 10.0,
        },
        "robot_motion_authorized": False,
        "limitations": [
            "Valid only near the captured tool orientation, Z height, camera settings, and rack plane.",
            "Does not define a desired pipette-over-tube pixel or authorize descent/motion.",
            "Recalibrate after changing camera mounting, tool orientation, height, or image mode."
        ],
    }
    args.output_candidate.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output_candidate, candidate)
    print(json.dumps(candidate, indent=2))
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
