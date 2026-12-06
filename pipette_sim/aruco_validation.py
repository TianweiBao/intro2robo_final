"""Pixel-only ArUco detection and readability checks. No simulator inputs or imports.

OpenCV returns corners in decoded marker order (TL, TR, BR, BL), so their
orientation also exposes upside-down patterns. A flipped-image pass is diagnostic
only: its detections NEVER count toward successful coverage.
"""
from __future__ import annotations

import cv2
import numpy as np


def dictionary_named(name):
    if not name.startswith("DICT_") or not hasattr(cv2.aruco, name):
        raise ValueError(f"Unknown OpenCV ArUco dictionary: {name}")
    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name))


def tag_quality(gray, corners, identifier, dictionary, min_cell_px=4., min_contrast=60.,
                margin_ratio=1 / 6):
    """Measure the ORIGINAL pixels; enlargement only supports inspection/sampling.

    A 4x4 marker plus its black border has six cells per side. Pixel size uses
    the smallest projected individual cell edge, including perspective effects.
    The default white margin is 5/30 of the black-square side at each edge.
    """
    corners = np.asarray(corners, np.float32).reshape(4, 2)
    unit = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)
    homography = cv2.getPerspectiveTransform(unit, corners)
    outer = np.array([[-margin_ratio, -margin_ratio], [1 + margin_ratio, -margin_ratio],
                      [1 + margin_ratio, 1 + margin_ratio], [-margin_ratio, 1 + margin_ratio]], np.float32)
    tile = cv2.perspectiveTransform(outer[None], homography)[0]
    height, width = gray.shape
    inside = bool((tile[:, 0] >= 2).all() and (tile[:, 0] <= width - 3).all()
                  and (tile[:, 1] >= 2).all() and (tile[:, 1] <= height - 3).all())
    cells = dictionary.markerSize + 2
    grid = np.array([[(x / cells, y / cells) for x in range(cells + 1)]
                     for y in range(cells + 1)], np.float32)
    projected = cv2.perspectiveTransform(grid.reshape(1, -1, 2), homography).reshape(cells + 1, cells + 1, 2)
    cell_px = float(min(np.linalg.norm(np.diff(projected, axis=0), axis=2).min(),
                        np.linalg.norm(np.diff(projected, axis=1), axis=2).min()))
    canonical = cv2.aruco.generateImageMarker(dictionary, int(identifier), cells * 24)
    destination = np.array([[0, 0], [cells * 24 - 1, 0], [cells * 24 - 1, cells * 24 - 1],
                            [0, cells * 24 - 1]], np.float32)
    patch = cv2.warpPerspective(gray, cv2.getPerspectiveTransform(corners, destination), (cells * 24, cells * 24))
    means, white = [], []
    for y in range(cells):
        for x in range(cells):
            means.append(float(np.mean(patch[y * 24 + 6:y * 24 + 18, x * 24 + 6:x * 24 + 18])))
            white.append(bool(canonical[y * 24 + 12, x * 24 + 12] > 127))
    means, white = np.array(means), np.array(white)
    black_level, white_level = float(np.median(means[~white])), float(np.median(means[white]))
    contrast = white_level - black_level
    errors = int(np.count_nonzero((means > (white_level + black_level) / 2) != white))
    edge = corners[1] - corners[0]
    roll = float(np.degrees(np.arctan2(edge[1], edge[0])))
    # Both top and bottom must point to image-right, and top must be above bottom.
    upright = bool(abs(roll) <= 60 and np.mean(corners[:2, 1]) < np.mean(corners[2:, 1]))
    checks = dict(full_tile_inside_image=inside, upright=upright,
                  sufficient_cell_pixels=cell_px >= min_cell_px,
                  sufficient_contrast=contrast >= min_contrast, canonical_cells_match=errors == 0)
    return dict(corners_px=corners.tolist(), full_tile_corners_px=tile.tolist(), min_cell_px=cell_px,
                contrast_gray_levels=contrast, cell_errors=errors, roll_deg=roll,
                checks=checks, passed=all(checks.values()))


def detect_tags(rgb, dictionary_name="DICT_4X4_50", min_cell_px=4., min_contrast=60., margin_ratio=1 / 6):
    """Receive RGB pixels and public print settings only; return image measurements."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    dictionary = dictionary_named(dictionary_name)
    parameters = cv2.aruco.DetectorParameters()
    parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(dictionary, parameters)
    corners, identifiers, rejected = detector.detectMarkers(gray)
    detections = []
    if identifiers is not None:
        for points, identifier in zip(corners, identifiers.ravel()):
            measurements = tag_quality(gray, points, identifier, dictionary, min_cell_px, min_contrast, margin_ratio)
            detections.append(dict(id=int(identifier), **measurements))
    flipped_corners, flipped_ids, _ = detector.detectMarkers(cv2.flip(gray, 1))
    mirrored = []
    if flipped_ids is not None:
        for points, identifier in zip(flipped_corners, flipped_ids.ravel()):
            points = points.reshape(4, 2).copy()
            points[:, 0] = gray.shape[1] - 1 - points[:, 0]
            mirrored.append(dict(id=int(identifier), corners_px=points.tolist()))
    return dict(detections=detections, mirrored_diagnostic_candidates=mirrored, rejected_candidates=len(rejected))
