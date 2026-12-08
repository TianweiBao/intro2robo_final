"""Fit and validate a stationary side-camera transform without robot motion.

The manifest supplies independently measured ``T_base_from_board`` matrices and
paths to saved ChArUco preview JSON files.  The active physical calibration is
never modified by this command.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

from pipette_sim.physical_extrinsics import solve_fixed_camera_extrinsic
from pipette_sim.transforms import validate_transform_matrix


def _resolved_child(root, relative):
    path = (root / relative).resolve()
    try:
        path.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError("Observation path escapes the manifest directory") from exc
    return path


def _load_cases(manifest_path):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1 or manifest.get("camera") != "side":
        raise ValueError("Manifest must use schema 1 and camera 'side'")
    if not isinstance(manifest.get("cases"), list) or not manifest["cases"]:
        raise ValueError("Manifest requires a nonempty cases list")
    seen, loaded = set(), []
    for index, case in enumerate(manifest["cases"]):
        if case.get("split") not in ("fit", "validation"):
            raise ValueError(f"Case {index} split must be fit or validation")
        relative = case.get("observation")
        if not isinstance(relative, str) or not relative:
            raise ValueError(f"Case {index} requires an observation path")
        path = _resolved_child(manifest_path.parent, relative)
        if path in seen:
            raise ValueError("Each saved observation may appear only once")
        seen.add(path)
        observation = json.loads(path.read_text(encoding="utf-8"))
        board = observation.get("objects", {}).get("board", {})
        if (observation.get("scope") != "physical_camera_frame_preview"
                or observation.get("camera") != "side"
                or observation.get("robot_motion_authorized") is not False
                or not board.get("valid")):
            raise ValueError(f"Case {index} is not a valid read-only side-camera board observation")
        method = case.get("reference_method")
        uncertainties = [case.get("reference_uncertainty_m"), case.get("reference_uncertainty_deg")]
        if not isinstance(method, str) or not method.strip():
            raise ValueError(f"Case {index} requires a reference_method")
        if (any(not isinstance(value, (int, float)) for value in uncertainties)
                or not np.isfinite(uncertainties).all() or min(uncertainties) <= 0):
            raise ValueError(f"Case {index} requires positive reference uncertainties")
        loaded.append(dict(
            split=case["split"],
            observation=relative,
            reference_method=method,
            reference_uncertainty_m=float(uncertainties[0]),
            reference_uncertainty_deg=float(uncertainties[1]),
            T_base_from_board=validate_transform_matrix(case.get("T_base_from_board")).tolist(),
            T_side_camera_from_board=validate_transform_matrix(board.get("T_camera_from_object")).tolist(),
            reprojection_rmse_px=board.get("reprojection_rmse_px")))
    return manifest, loaded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-position-error-m", type=float, default=.005)
    parser.add_argument("--max-rotation-error-deg", type=float, default=2.)
    parser.add_argument("--min-translation-span-m", type=float, default=.10)
    parser.add_argument("--min-rotation-span-deg", type=float, default=15.)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("Choose a new output directory")
    manifest, cases = _load_cases(args.manifest)
    fit = [case for case in cases if case["split"] == "fit"]
    validation = [case for case in cases if case["split"] == "validation"]
    estimate, report = solve_fixed_camera_extrinsic(
        fit, validation,
        max_position_error_m=args.max_position_error_m,
        max_rotation_error_deg=args.max_rotation_error_deg,
        min_translation_span_m=args.min_translation_span_m,
        min_rotation_span_deg=args.min_rotation_span_deg)
    report.update(
        manifest=str(args.manifest),
        provenance=manifest.get("provenance", ""),
        cases=cases,
        candidate=dict(
            key="T_base_from_side_camera",
            to_frame="base",
            from_frame="side_camera",
            matrix=estimate.tolist(),
            status="validated_candidate" if report["passed"] else "rejected_candidate",
            provenance=("Offline fit from measured T_base_from_board references and saved physical "
                        "ChArUco observations; see this report for held-out residuals")))
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "result.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    worst_position = max(row["position_error_m"] for row in report["validation_residuals"])
    worst_rotation = max(row["rotation_error_deg"] for row in report["validation_residuals"])
    text = [
        "# Side-camera extrinsic calibration", "",
        f"Overall: **{'PASS' if report['passed'] else 'FAIL'}**.",
        f"Fit/held-out cases: {report['fit_cases']}/{report['validation_cases']}.",
        f"Fit pose span: {report['diversity']['translation_span_m']:.4f} m / "
        f"{report['diversity']['rotation_span_deg']:.3f} deg.",
        f"Worst held-out error: {worst_position * 1000:.3f} mm / {worst_rotation:.3f} deg.", "",
        "This command did not modify config/physical_calibration.json and did not authorize robot motion.",
        "Review result.json, the physical reference method, and measurement uncertainty before promotion."]
    (args.output_dir / "summary.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    print(f"{'PASS' if report['passed'] else 'FAIL'} | report: {args.output_dir / 'summary.md'}")
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        raise SystemExit(str(exc))
