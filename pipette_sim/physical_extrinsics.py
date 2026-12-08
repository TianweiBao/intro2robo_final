"""Offline solvers for measured physical camera extrinsics.

All transforms use the project convention ``T_A_from_B``.  This module never
connects to a camera or robot and never authorizes motion.
"""
from __future__ import annotations

import numpy as np

from .transforms import invert_transform_matrix, validate_transform_matrix


def transform_error(reference, estimate):
    """Return translation and full rotation error between two SE(3) poses."""
    reference = validate_transform_matrix(reference)
    estimate = validate_transform_matrix(estimate)
    position_error_m = float(np.linalg.norm(reference[:3, 3] - estimate[:3, 3]))
    delta = reference[:3, :3].T @ estimate[:3, :3]
    cosine = np.clip((np.trace(delta) - 1.) / 2., -1., 1.)
    rotation_error_deg = float(np.degrees(np.arccos(cosine)))
    return dict(position_error_m=position_error_m, rotation_error_deg=rotation_error_deg)


def mean_transform(matrices):
    """Chordal mean of proper rotations plus arithmetic mean translation."""
    matrices = [validate_transform_matrix(value) for value in matrices]
    if not matrices:
        raise ValueError("At least one transform is required")
    rotation_sum = sum((value[:3, :3] for value in matrices), np.zeros((3, 3)))
    left, _, right = np.linalg.svd(rotation_sum)
    correction = np.diag([1., 1., np.linalg.det(left @ right)])
    rotation = left @ correction @ right
    result = np.eye(4)
    result[:3, :3] = rotation
    result[:3, 3] = np.mean([value[:3, 3] for value in matrices], axis=0)
    return validate_transform_matrix(result)


def pose_diversity(matrices):
    """Largest pairwise translation/rotation separation in a pose set."""
    matrices = [validate_transform_matrix(value) for value in matrices]
    translation_span_m = 0.
    rotation_span_deg = 0.
    for index, first in enumerate(matrices):
        for second in matrices[index + 1:]:
            error = transform_error(first, second)
            translation_span_m = max(translation_span_m, error["position_error_m"])
            rotation_span_deg = max(rotation_span_deg, error["rotation_error_deg"])
    return dict(translation_span_m=translation_span_m, rotation_span_deg=rotation_span_deg)


def solve_fixed_camera_extrinsic(fit_cases, validation_cases, *,
                                 max_position_error_m=.005,
                                 max_rotation_error_deg=2.,
                                 min_translation_span_m=.10,
                                 min_rotation_span_deg=15.):
    """Solve ``T_base_from_side_camera`` from known board poses.

    Each case must contain ``T_base_from_board`` and
    ``T_side_camera_from_board``.  Fit and validation cases must be independent.
    The returned matrix remains a candidate unless every held-out case passes.
    """
    if len(fit_cases) < 3:
        raise ValueError("Require at least three fit cases")
    if len(validation_cases) < 2:
        raise ValueError("Require at least two held-out validation cases")
    thresholds = (max_position_error_m, max_rotation_error_deg,
                  min_translation_span_m, min_rotation_span_deg)
    if not np.isfinite(thresholds).all() or min(thresholds) <= 0:
        raise ValueError("Extrinsic thresholds must be finite and positive")

    def matrices(case):
        base_from_board = validate_transform_matrix(case["T_base_from_board"])
        camera_from_board = validate_transform_matrix(case["T_side_camera_from_board"])
        return base_from_board, camera_from_board

    fit_pairs = [matrices(case) for case in fit_cases]
    validation_pairs = [matrices(case) for case in validation_cases]
    candidates = [base_from_board @ invert_transform_matrix(camera_from_board)
                  for base_from_board, camera_from_board in fit_pairs]
    estimate = mean_transform(candidates)
    fit_rows = [dict(index=index, **transform_error(estimate, candidate))
                for index, candidate in enumerate(candidates)]
    validation_rows = []
    for index, (base_from_board, camera_from_board) in enumerate(validation_pairs):
        predicted = estimate @ camera_from_board
        validation_rows.append(dict(index=index,
            **transform_error(base_from_board, predicted)))

    diversity = pose_diversity([camera for _, camera in fit_pairs])
    diversity_passed = (diversity["translation_span_m"] >= min_translation_span_m
                        and diversity["rotation_span_deg"] >= min_rotation_span_deg)
    validation_passed = all(
        row["position_error_m"] <= max_position_error_m
        and row["rotation_error_deg"] <= max_rotation_error_deg
        for row in validation_rows)
    passed = diversity_passed and validation_passed
    report = dict(
        schema_version=1,
        scope="offline_fixed_side_camera_extrinsic_evaluation",
        fit_cases=len(fit_cases),
        validation_cases=len(validation_cases),
        diversity=diversity,
        thresholds=dict(
            max_position_error_m=max_position_error_m,
            max_rotation_error_deg=max_rotation_error_deg,
            min_translation_span_m=min_translation_span_m,
            min_rotation_span_deg=min_rotation_span_deg),
        fit_residuals=fit_rows,
        validation_residuals=validation_rows,
        diversity_passed=diversity_passed,
        validation_passed=validation_passed,
        passed=passed,
        robot_motion_authorized=False,
        note=("Candidate is computed only from declared physical measurements and camera-frame "
              "board poses. Passing this offline report does not itself authorize motion."))
    return estimate, report
