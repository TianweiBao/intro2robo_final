"""Strict single-tag rack benchmark input: RGB + fixed geometry/calibration only.

Choose one configured, readable rack ID using pixels, then call the existing pose
estimator. Other tags cannot enter the fit. No oracle-based selection or retry.
"""
from collections import Counter

from .aruco_validation import detect_tags
from .labware_pose import estimate_from_detections, load_pose_policy


def select_rack_tag(detections, rack_ids):
    configured = [d for d in detections if d["id"] in rack_ids]
    counts = Counter(d["id"] for d in configured)
    checks = ("full_tile_inside_image", "sufficient_cell_pixels", "sufficient_contrast", "canonical_cells_match")
    readable = [d for d in configured if counts[d["id"]] == 1 and all(d["checks"][key] for key in checks)]
    readable.sort(key=lambda d: (-d["min_cell_px"], -d["contrast_gray_levels"], d["id"]))
    selected = readable[0] if readable else None
    info = dict(detected_rack_ids=sorted(counts), readable_rack_ids=[d["id"] for d in readable],
                selected_tag_id=selected["id"] if selected else None,
                ignored_non_rack_ids=sorted({d["id"] for d in detections if d["id"] not in rack_ids}),
                duplicate_rack_ids=sorted(i for i, count in counts.items() if count > 1),
                selection_rule="largest minimum cell width, then contrast, then lowest ID; pixels only; no retry",
                rejection_reason=None if selected else "no_readable_configured_rack_tag" if configured else "no_configured_rack_tag")
    return selected, info


def estimate_single_tag_rack(rgb, calibration, geometry, policy=None):
    policy = policy or load_pose_policy()
    if list(rgb.shape[1::-1]) != calibration["image_size_px"]:
        raise ValueError("RGB resolution must match camera calibration")
    detected = detect_tags(rgb, geometry["dictionary"], policy["min_cell_px"], policy["min_contrast"])
    rack_ids = {marker["id"] for marker in geometry["objects"]["rack"]["markers"]}
    selected, selection = select_rack_tag(detected["detections"], rack_ids)
    used = [selected] if selected else []
    prediction = estimate_from_detections(used, calibration, geometry, policy)
    prediction["pixel_detection"] = dict(detected, detections=used)
    if selected and not prediction["objects"]["rack"]["valid"]:
        selection["rejection_reason"] = prediction["objects"]["rack"]["status"]
    return prediction, selection
