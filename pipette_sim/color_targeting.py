"""RGB ring centroid -> estimated rim plane -> named target transforms.

No simulator imports or scene state. The only geometric inputs are an RGB rack
estimate, known opening layout, camera calibration, and exposure-matched robot FK.
Color is never obtained from a logical tube identity or simulated material.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .coordinate_frames import rack_opening_transforms
from .tube_geometry import load_tube_geometry
from .labware_pose import project
from .transforms import RigidTransform, invert_transform_matrix, make_transform_matrix, transform_points_matrix

ROOT = Path(__file__).resolve().parent.parent


def load_alignment_settings(path=None):
    settings = json.loads(Path(path or ROOT / "config/color_alignment.json").read_text(encoding="utf-8"))
    positive = ("hover_clearance_m", "lateral_tolerance_m", "frame_interval_s", "max_centroid_spread_m",
                "max_target_displacement_m", "settle_joint_speed_rad_s", "settle_dwell_s", "settle_timeout_s",
                "rectified_half_extent_m", "max_slot_distance_m")
    if settings.get("schema_version") != 1 or any(not np.isfinite(settings[k]) or settings[k] <= 0 for k in positive):
        raise ValueError("Alignment settings require schema 1 and finite positive distances/times")
    for key, minimum in (("stable_frames", 2), ("max_refinements", 1), ("rectified_size_px", 64), ("edge_margin_px", 0)):
        if type(settings[key]) is not int or settings[key] < minimum:
            raise ValueError(f"Invalid {key}")
    for key in ("min_axis_ratio", "min_arc_coverage", "max_inner_fill_fraction",
                "max_bore_to_lip_value_ratio", "min_dark_bore_fraction"):
        if not np.isfinite(settings[key]) or not 0 < settings[key] < 1:
            raise ValueError(f"Invalid {key}")
    offsets = np.asarray(settings["scan_offsets_rack_xy_m"], float)
    diameters = np.asarray(settings["ring_diameter_range_m"], float)
    if offsets.ndim != 2 or offsets.shape[1] != 2 or not len(offsets) or not np.isfinite(offsets).all() or np.max(np.abs(offsets)) > .025:
        raise ValueError("Scan offsets must be finite Nx2 rack coordinates within +/-25 mm")
    if diameters.shape != (2,) or not np.isfinite(diameters).all() or not 0 < diameters[0] < diameters[1]:
        raise ValueError("Invalid ring diameter range")
    return settings


def pixel_to_rim_point(pixel_xy, camera_matrix, distortion, T_base_from_wrist_camera, rim_z_base_m):
    """Intersect a calibrated optical ray with the estimated horizontal rim plane."""
    mount = RigidTransform("base", "wrist_camera", T_base_from_wrist_camera).matrix
    pixel = np.asarray(pixel_xy, float)
    if pixel.shape != (2,) or not np.isfinite(pixel).all() or not np.isfinite(rim_z_base_m):
        raise ValueError("Pixel and rim height must be finite")
    ray_xy = cv2.undistortPoints(pixel.reshape(1, 1, 2), np.asarray(camera_matrix, float), np.asarray(distortion, float)).ravel()
    ray = mount[:3, :3] @ np.r_[ray_xy, 1.]
    if abs(ray[2]) < 1e-8:
        raise ValueError("Optical ray is parallel to the rim plane")
    distance = (rim_z_base_m - mount[2, 3]) / ray[2]
    if distance <= 0 or np.linalg.norm(ray * distance) > 1.2:
        raise ValueError("Rim-plane intersection is behind the camera or outside the observation range")
    return mount[:3, 3] + distance * ray


def find_color_ring(rgb, color, camera_matrix, distortion, T_base_from_wrist_camera,
                    T_base_from_rack_level, rim_offset_m, vision, settings):
    """Rectify the estimated rim plane and fit a colored circular annulus.

    Known opening centers only reject unrelated clutter; measured centers are
    NEVER snapped to model slots. Multiple plausible same-color rings reject.
    Shape/arc/inner-fill gates reject filled liquid blobs and strongly occluded
    arcs. No image depth, segmentation IDs, or fixture truth is accepted.
    """
    if color not in vision.hsv_ranges:
        raise ValueError(f"Unsupported target color {color}")
    rack = RigidTransform("base", "rack", T_base_from_rack_level).matrix
    camera = RigidTransform("base", "wrist_camera", T_base_from_wrist_camera).matrix
    if not np.allclose(rack[:3, 2], [0, 0, 1], atol=1e-6):
        raise ValueError("Ring reconstruction requires the explicit level-rack prior")
    matrix, distortion = np.asarray(camera_matrix, float), np.asarray(distortion, float)
    extent, size = settings["rectified_half_extent_m"], settings["rectified_size_px"]
    corners = np.array([[-extent, -extent, rim_offset_m], [extent, -extent, rim_offset_m],
                        [extent, extent, rim_offset_m], [-extent, extent, rim_offset_m]])
    wrist_from_rack = invert_transform_matrix(camera) @ rack
    if (transform_points_matrix(wrist_from_rack, corners)[:, 2] <= 0).any():
        return dict(valid=False, reason="rim_plane_behind_camera", candidates=[])
    undistorted = cv2.undistort(rgb, matrix, distortion) if np.any(distortion) else rgb
    source = project(corners, wrist_from_rack, matrix, np.zeros(5)).astype(np.float32)
    destination = np.array([[0, 0], [size-1, 0], [size-1, size-1], [0, size-1]], np.float32)
    homography = cv2.getPerspectiveTransform(source, destination)
    mask = vision.masks(cv2.cvtColor(undistorted, cv2.COLOR_RGB2BGR))[color].astype(np.uint8)*255
    flat_mask = cv2.warpPerspective(mask, homography, (size, size), flags=cv2.INTER_NEAREST)
    flat_value = cv2.warpPerspective(cv2.cvtColor(undistorted, cv2.COLOR_RGB2HSV)[:, :, 2],
                                     homography, (size, size))
    contours, _ = cv2.findContours(flat_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    scale = 2*extent/(size-1)
    slots = np.array([t.matrix[:2, 3] for t in rack_opening_transforms().values()])
    accepted, checks = [], []
    for contour in contours:
        if len(contour) < 5 or cv2.contourArea(contour) < vision.min_area_px:
            continue
        (cx, cy), axes, _ = cv2.fitEllipse(contour)
        diameter = float(np.mean(axes)*scale)
        if not settings["ring_diameter_range_m"][0] <= diameter <= settings["ring_diameter_range_m"][1] or min(axes)/max(axes) < settings["min_axis_ratio"]:
            continue
        radius = float(np.mean(axes)/2)
        angles = np.linspace(0, 2*np.pi, 72, endpoint=False)
        rr = radius*np.linspace(.78, 1.12, 8)
        xx = np.rint(cx + np.cos(angles[:, None])*rr).astype(int)
        yy = np.rint(cy + np.sin(angles[:, None])*rr).astype(int)
        if xx.min() < 0 or yy.min() < 0 or xx.max() >= size or yy.max() >= size:
            continue
        coverage = float(np.mean(np.any(flat_mask[yy, xx] > 0, axis=1)))
        iy, ix = np.ogrid[:size, :size]
        # Stay inside the CAD bore, excluding the wide colored lip itself.
        # Fixed shape dimensions are allowed; occupancy and scene truth are not.
        tube = load_tube_geometry()
        radius_squared = (ix-cx)**2+(iy-cy)**2
        bore_ratio = tube.inner_radius/tube.lip_radius
        inner = radius_squared < (.8*bore_ratio*radius)**2
        inner_fill = float(np.mean(flat_mask[inner] > 0))
        # Opaque colored walls and same-color liquid can fill the HSV mask.
        # In that case require a visible dark bore region relative to the flat
        # lip, rather than treating every solid colored disk as an opening.
        lip_band = (radius_squared > ((bore_ratio+.12)*radius)**2) & (radius_squared < (.9*radius)**2)
        bore = radius_squared < (.95*bore_ratio*radius)**2
        lip_value = float(np.median(flat_value[lip_band]))
        dark_bore = float(np.mean(flat_value[bore] < lip_value*settings["max_bore_to_lip_value_ratio"]))
        hollow = inner_fill <= settings["max_inner_fill_fraction"] or dark_bore >= settings["min_dark_bore_fraction"]
        checks.append(dict(diameter_m=diameter, arc_coverage=coverage, inner_fill_fraction=inner_fill,
                           dark_bore_fraction=dark_bore,
                           passes_ring_shape=coverage >= settings["min_arc_coverage"] and hollow))
        if coverage < settings["min_arc_coverage"] or not hollow:
            continue
        local = np.array([cx*scale-extent, cy*scale-extent, rim_offset_m])
        distances = np.linalg.norm(slots-local[:2], axis=1)
        if distances.min() > settings["max_slot_distance_m"]:
            continue
        # Verify the full fitted circumference is inside the original image.
        circle = local + np.column_stack((np.cos(angles), np.sin(angles), np.zeros_like(angles)))*diameter/2
        projected = project(circle, wrist_from_rack, matrix, distortion)
        margin, height, width = settings["edge_margin_px"], *rgb.shape[:2]
        if ((projected[:, 0] < margin).any() or (projected[:, 0] >= width-margin).any()
                or (projected[:, 1] < margin).any() or (projected[:, 1] >= height-margin).any()):
            continue
        pixel = project([local], wrist_from_rack, matrix, distortion)[0]
        point = pixel_to_rim_point(pixel, matrix, distortion, camera, rack[2, 3]+rim_offset_m)
        centroid = RigidTransform("base", "centroid", make_transform_matrix(rack[:3, :3], point))
        accepted.append(dict(pixel_center_xy=pixel.tolist(), position_base_m=point.tolist(),
                             position_rack_m=local.tolist(), nearest_opening=f"tube_{int(distances.argmin())+1}",
                             slot_distance_m=float(distances.min()), diameter_m=diameter,
                             arc_coverage=coverage, inner_fill_fraction=inner_fill,
                             dark_bore_fraction=dark_bore,
                             T_base_from_centroid=centroid.to_dict(),
                             T_wrist_camera_from_centroid=(RigidTransform("base", "wrist_camera", camera).inverse() @ centroid).to_dict()))
    return dict(valid=len(accepted) == 1, color=color,
                reason="ok" if len(accepted) == 1 else "no_qualified_ring" if not accepted else "ambiguous_same_color_rings",
                candidates=accepted, selected=accepted[0] if len(accepted) == 1 else None,
                ring_shape_checks=checks,
                vision_config_id=vision.identifier, centroid_axes="assigned rack axes; orientation is not measured from color")


def annotate_ring(rgb, result):
    image = rgb.copy()
    for candidate in result.get("candidates", []):
        center = tuple(np.rint(candidate["pixel_center_xy"]).astype(int))
        cv2.drawMarker(image, center, (255, 255, 0), cv2.MARKER_CROSS, 22, 2)
        cv2.putText(image, result["color"]+" ring centroid", (center[0]+12, center[1]-10), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 0), 2)
    cv2.putText(image, result.get("color", "")+": "+result["reason"], (12, 28), cv2.FONT_HERSHEY_SIMPLEX, .7, (255, 255, 0), 2)
    return image
