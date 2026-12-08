"""Evaluate centered-wrist-observation to manually aligned tip XY offsets."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

from pipette_sim.physical_camera import utc_now, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifests", type=Path, nargs="+")
    parser.add_argument("--local-xy", type=Path, required=True)
    parser.add_argument("--output-candidate", type=Path, required=True)
    parser.add_argument("--reference-pixel", type=float, nargs=2, default=(640.0, 360.0))
    parser.add_argument("--min-pairs", type=int, default=5)
    parser.add_argument("--min-inliers", type=int, default=4)
    parser.add_argument("--max-offset-residual-mm", type=float, default=2.0)
    parser.add_argument("--min-inlier-fraction", type=float, default=0.8)
    args = parser.parse_args()
    if args.output_candidate.exists():
        parser.error("Choose a new candidate path; existing calibration is preserved")

    datasets = [json.loads(path.read_text(encoding="utf-8")) for path in args.manifests]
    data = datasets[0]
    local = json.loads(args.local_xy.read_text(encoding="utf-8"))
    for other in datasets[1:]:
        for key in ("side_calibration", "hsv_config", "hsv_config_id", "requested_color", "reference_manifest"):
            if other.get(key) != data.get(key):
                raise ValueError(f"Hybrid manifests differ in {key}")
    pairs = []
    for manifest_index, dataset in enumerate(datasets, 1):
        for pair in dataset.get("pairs", []):
            pairs.append((manifest_index, pair))
    if len(pairs) < args.min_pairs:
        parser.error(f"Need at least {args.min_pairs} complete pairs; found {len(pairs)}")
    if local.get("status") != "validated_candidate":
        raise ValueError("Local XY calibration is not a validated candidate")
    if local.get("hsv_config_id") != data.get("hsv_config_id"):
        raise ValueError("Hybrid capture HSV configuration differs from local XY calibration")

    matrix = np.asarray(local["pixel_to_base_xy_m_per_px"], float)
    reference_pixel = np.asarray(args.reference_pixel, float)
    rows, offsets = [], []
    for manifest_index, pair in pairs:
        aligned = np.asarray(pair["aligned"]["T_base_from_kinova_tool_mean"], float)
        observation = np.asarray(pair["observation"]["T_base_from_kinova_tool_mean"], float)
        centroid = np.asarray(pair["observation"]["centroid_px"], float)
        centered_observation_xy = observation[:2, 3] + matrix @ (reference_pixel - centroid)
        offset = aligned[:2, 3] - centered_observation_xy
        offsets.append(offset)
        rows.append({
            "manifest_index": manifest_index,
            "pair_index": pair["index"],
            "observed_centroid_px": centroid.tolist(),
            "centered_observation_base_xy_m": centered_observation_xy.tolist(),
            "aligned_base_xy_m": aligned[:2, 3].tolist(),
            "centered_observation_to_aligned_base_xy_m": offset.tolist(),
            "rack_shift_within_pair_mm": pair["observation"]["rack_shift_within_pair_mm"],
            "rack_rotation_within_pair_deg": pair["observation"]["rack_rotation_within_pair_deg"],
        })

    offsets = np.asarray(offsets)
    robust_center = np.median(offsets, axis=0)
    robust_residuals_mm = np.linalg.norm(offsets - robust_center, axis=1) * 1000.0
    inliers = robust_residuals_mm <= args.max_offset_residual_mm
    required_inliers = max(args.min_inliers, int(np.ceil(args.min_inlier_fraction * len(pairs))))
    mean_offset = offsets[inliers].mean(axis=0) if inliers.any() else robust_center
    residuals_mm = np.linalg.norm(offsets - mean_offset, axis=1) * 1000.0
    inlier_max_residual_mm = (
        float(residuals_mm[inliers].max()) if inliers.any() else float("inf")
    )
    passed = bool(inliers.sum() >= required_inliers
                  and inlier_max_residual_mm <= args.max_offset_residual_mm)
    for row, residual, inlier in zip(rows, residuals_mm, inliers):
        row["offset_residual_mm"] = float(residual)
        row["inlier"] = bool(inlier)
    candidate = {
        "schema_version": 1,
        "scope": "hybrid_centered_wrist_observation_to_tip_xy_candidate",
        "status": "validated_candidate" if passed else "failed_do_not_use",
        "created_utc": utc_now(),
        "source_manifests": [str(path) for path in args.manifests],
        "local_xy_calibration": str(args.local_xy),
        "side_calibration": data["side_calibration"],
        "hsv_config": data["hsv_config"],
        "hsv_config_id": data["hsv_config_id"],
        "requested_color": data["requested_color"],
        "reference_pixel_xy": reference_pixel.tolist(),
        "centered_observation_to_tip_aligned_base_xy_m": mean_offset.tolist(),
        "pair_count": len(pairs),
        "inlier_count": int(inliers.sum()),
        "required_inlier_count": required_inliers,
        "offset_residual_mean_mm": float(residuals_mm[inliers].mean()) if inliers.any() else None,
        "offset_residual_max_mm": float(residuals_mm[inliers].max()) if inliers.any() else None,
        "max_allowed_offset_residual_mm": args.max_offset_residual_mm,
        "pairs": rows,
        "robot_motion_authorized": False,
        "command_sequence": [
            "Use the local wrist map to place the requested color centroid at reference_pixel_xy.",
            "After a fresh side-camera rack-stationarity check, translate in base XY by centered_observation_to_tip_aligned_base_xy_m.",
            "This candidate does not authorize descent or autonomous motion."
        ],
        "limitations": [
            "Valid only at the captured tool Z/orientation, camera settings, rack/tube geometry, and local workspace.",
            "Side-camera rack consistency is checked within calibration pairs; runtime verification remains required.",
            "A separate supervised clearance validation is required before any descent."
        ],
    }
    args.output_candidate.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output_candidate, candidate)
    print(json.dumps(candidate, indent=2))
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
