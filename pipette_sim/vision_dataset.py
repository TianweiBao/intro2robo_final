"""Portable labeled-image datasets and scoring; no simulator dependency.

Coordinates are in the original image. Masks are binary PNGs, one per instance.
Dataset paths are relative to the manifest and cannot escape its directory.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from .basin_vision import COLOR_ORDER
from .tube_association import associate_tubes

SPLITS = ("development", "validation", "test")
VISIBILITY = ("visible", "partial", "occluded", "outside", "absent")


def grouped_split(group: str) -> str:
    """Stable 60/20/20 assignment; proportions are approximate for small datasets."""
    bucket = int(hashlib.sha256(group.encode()).hexdigest()[:8], 16) % 10
    return "development" if bucket < 6 else "validation" if bucket < 8 else "test"


def dataset_path(root: Path, relative: str) -> Path:
    path = Path(relative)
    resolved = (root / path).resolve()
    if path.is_absolute() or not resolved.is_relative_to(root.resolve()):
        raise ValueError(f"Dataset path must stay inside its directory: {relative}")
    return resolved


def read_mask(root: Path, relative: str, shape: tuple[int, int]) -> np.ndarray:
    mask = cv2.imread(str(dataset_path(root, relative)), cv2.IMREAD_GRAYSCALE)
    if mask is None or mask.shape != shape:
        raise ValueError(f"Missing mask or wrong dimensions: {relative}")
    return mask > 0


def load_dataset(path: str | Path) -> tuple[Path, dict]:
    path = Path(path).resolve()
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema_version") != 1 or not isinstance(data.get("images"), list):
        raise ValueError("Expected dataset schema_version 1 and images list")
    ids, paths, groups, pixel_groups = set(), set(), {}, {}
    for item in data["images"]:
        identifier = item["id"]
        if identifier in ids or item["image"] in paths:
            raise ValueError("Duplicate image id or path")
        ids.add(identifier)
        paths.add(item["image"])
        if item["split"] not in SPLITS or item["source"] not in ("physical", "simulation"):
            raise ValueError(f"Invalid split/source: {identifier}")
        target_type = item.get('target_type', 'ring')
        if target_type not in ('ring', 'tube_color_region'):
            raise ValueError(f'Unknown target type: {identifier}')
        for field in ("session_id", "scene_id", "camera", "pose_id"):
            if not isinstance(item[field], str) or not item[field].strip():
                raise ValueError(f"Missing {field}: {identifier}")
        # Enforce both session and scene grouping, even if camera/pose changes.
        for field in ("session_id", "scene_id"):
            key = (item["source"], field, item[field])
            if key in groups and groups[key] != item["split"]:
                raise ValueError(f"Split leakage through {field}: {item[field]}")
            groups[key] = item["split"]
        image = cv2.imread(str(dataset_path(path.parent, item["image"])))
        if image is None or list(image.shape[1::-1]) != item["image_size_px"]:
            raise ValueError(f"Missing image or wrong dimensions: {identifier}")
        if target_type == 'tube_color_region':
            digest = hashlib.sha256(image.tobytes()).hexdigest()
            if digest in pixel_groups and pixel_groups[digest] != item['split']:
                raise ValueError('Split leakage: identical color-capture pixels across splits')
            pixel_groups[digest] = item['split']
            profile = item.get('metadata', {}).get('device_profile')
            if profile and (profile.get('camera') != item['camera'] or profile.get('image_size_px') != item['image_size_px']):
                raise ValueError('Color capture profile/image mode mismatch')
        if item.get("ignore_mask"):
            read_mask(path.parent, item["ignore_mask"], image.shape[:2])
        if item.get("annotation_status") not in ("pending", "reviewed", "generated"):
            raise ValueError(f"Invalid annotation_status: {identifier}")
        if item.get("annotation_status") == "pending":
            continue
        if item.get("all_targets_labeled") is not True:
            raise ValueError(f"Scored images must label every visible ring: {identifier}")
        if not isinstance(item.get("targets"), list):
            raise ValueError(f"Expected targets list, including [] for negatives: {identifier}")
        box = item.get("rack_bbox_px")
        if box is not None and (len(box) != 4 or not np.isfinite(box).all() or min(box[:2]) < 0
                                or min(box[2:]) <= 0 or box[0] + box[2] > image.shape[1]
                                or box[1] + box[3] > image.shape[0]):
            raise ValueError(f"Invalid rack box: {identifier}")
        target_ids = set()
        for target in item.get("targets", []):
            if target_type == 'tube_color_region' and (target.get('opening_center_px') is not None
                                                       or target.get('tube_name') is not None):
                raise ValueError('Color-region masks must not claim tube identity or opening centers')
            if target["id"] in target_ids:
                raise ValueError(f"Duplicate target id: {identifier}")
            target_ids.add(target["id"])
            if target["color"] not in COLOR_ORDER or target["visibility"] not in VISIBILITY:
                raise ValueError(f"Invalid target label: {identifier}")
            if target["visibility"] in ("visible", "partial"):
                if not read_mask(path.parent, target["mask"], image.shape[:2]).any():
                    raise ValueError(f"Visible target has empty mask: {identifier}")
            center = target.get("opening_center_px")
            if center is not None and (len(center) != 2 or not np.isfinite(center).all()
                                       or not 0 <= center[0] < image.shape[1]
                                       or not 0 <= center[1] < image.shape[0]):
                raise ValueError(f"Invalid opening center: {identifier}")
        if item.get("requested_color") not in (None, *COLOR_ORDER):
            raise ValueError(f"Invalid requested color: {identifier}")
        truth = item.get("truth_tube_colors")
        if truth is not None and (set(truth) != {"tube_1", "tube_2", "tube_3"}
                                  or set(truth.values()) != set(COLOR_ORDER)):
            raise ValueError(f"Expected complete three-tube truth mapping: {identifier}")
    return path.parent, data


def bbox_iou(a, b) -> float:
    x, y = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    intersection = max(0, right - x) * max(0, bottom - y)
    union = a[2] * a[3] + b[2] * b[3] - intersection
    return intersection / union if union else 0.0


def match_targets(observations, targets, boxes, min_iou: float = 0.25):
    """Maximum-cardinality same-color bbox matching; one detection per ring.

    Prefer larger overlaps when searching for augmenting paths. Does not use
    ground-truth opening centers to choose the best-looking center prediction.
    """
    edges = {
        i: sorted([j for j, target in enumerate(targets)
                   if target["color"] == obs.color and bbox_iou(obs.bbox_px, boxes[j]) >= min_iou],
                  key=lambda j: bbox_iou(obs.bbox_px, boxes[j]), reverse=True)
        for i, obs in enumerate(observations)
    }
    owners = {}

    def augment(i, seen):
        for j in edges[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in owners or augment(owners[j], seen):
                owners[j] = i
                return True
        return False

    for i in edges:
        augment(i, set())
    return [(i, j) for j, i in sorted(owners.items())]


def evaluate_labeled_image(root: Path, item: dict, config, min_iou: float = 0.25):
    target_type = item.get('target_type', 'ring')
    if config.camera_binding:
        from .hsv_calibration import validate_hsv_profile
        profile = item.get('metadata', {}).get('device_profile')
        if not profile:
            raise ValueError('Bound HSV settings require recorded device-profile metadata on evaluation images')
        validate_hsv_profile(config, profile, item.get('metadata', {}).get('capture'))
        if target_type != config.target_type:
            raise ValueError('HSV target type does not match evaluation masks')
    image = cv2.imread(str(dataset_path(root, item["image"])))
    shape = image.shape[:2]
    ignore = read_mask(root, item["ignore_mask"], shape) if item.get("ignore_mask") else np.zeros(shape, bool)
    targets = [target for target in item["targets"] if target["visibility"] in ("visible", "partial")]
    masks = [read_mask(root, target["mask"], shape) & ~ignore for target in targets]
    # Targets completely covered by ignore regions are unscored.
    scored_targets = [(target, mask) for target, mask in zip(targets, masks) if mask.any()]
    targets = [target for target, _ in scored_targets]
    masks = [mask for _, mask in scored_targets]
    boxes = [cv2.boundingRect(mask.astype(np.uint8)) for mask in masks]
    observations = config.observe(image, item["camera"])
    # A detection wholly within an ignored area is also unscored.
    observations = [obs for obs in observations
                    if not ignore[obs.bbox_px[1]:obs.bbox_px[1] + obs.bbox_px[3],
                                  obs.bbox_px[0]:obs.bbox_px[0] + obs.bbox_px[2]].all()]
    pairs = match_targets(observations, targets, boxes, min_iou)
    errors = [float(np.linalg.norm(np.asarray(observations[i].image_center_px) - target["opening_center_px"]))
              for i, j in pairs if (target := targets[j]).get("opening_center_px") is not None]
    counts = {}
    for color, predicted in config.masks(image).items():
        truth = np.zeros(shape, bool)
        for target, mask in zip(targets, masks):
            if target["color"] == color:
                truth |= mask
        predicted &= ~ignore
        counts[color] = {"tp": int((predicted & truth).sum()), "fp": int((predicted & ~truth & ~ignore).sum()),
                         "fn": int((~predicted & truth).sum())}
        if target_type == 'tube_color_region':
            counts[color]['tn'] = int((~predicted & ~truth & ~ignore).sum())
    classification = None
    association = None
    if target_type == 'ring' and item["camera"] == "side" and item.get("truth_tube_colors"):
        association = associate_tubes(observations, rack_layout=item.get("metadata", {}).get("rack_layout", "legacy_row"))
        classification = ("safe_invalid" if not association.valid else "correct"
                          if association.tube_colors == item["truth_tube_colors"] else "wrong_valid")
    requested = item.get("requested_color")
    expected = sum(target["color"] == requested for target in targets) if requested else None
    matched_requested = sum(targets[j]["color"] == requested for _, j in pairs) if requested else None
    requested_errors = [float(np.linalg.norm(np.asarray(observations[i].image_center_px) - targets[j]["opening_center_px"]))
                        for i, j in pairs if targets[j]["color"] == requested
                        and targets[j].get("opening_center_px") is not None]
    result = {key: item[key] for key in ("id", "source", "camera", "pose_id", "session_id", "scene_id", "split")}
    result.update(config_id=config.identifier, expected_rings=len(targets), matched_rings=len(pairs),
                  expected_regions=len(targets), matched_regions=len(pairs), missed_regions=len(targets)-len(pairs),
                  target_type=target_type, negative_image=len(targets) == 0,
                  missed_rings=len(targets) - len(pairs), extra_detections=len(observations) - len(pairs),
                  center_errors_px=errors, center_labeled_rings=sum(t.get("opening_center_px") is not None for t in targets),
                  pixel_counts=counts, classification=classification,
                  requested_expected=expected, requested_matched=matched_requested,
                  requested_center_errors_px=requested_errors,
                  visibility_counts={v: sum(t["visibility"] == v for t in item["targets"]) for v in VISIBILITY},
                  search_required=expected == 0 if requested else None,
                  predicted_tube_colors=association.tube_colors if association and association.valid else {})
    return result, image, observations, targets, pairs


def summarize_labeled(results: list[dict]) -> dict:
    """Micro-aggregate counts; empty denominators are undefined, never perfect."""
    def ratio(a, b):
        return a / b if b else None

    expected = sum(r["expected_rings"] for r in results)
    matched = sum(r["matched_rings"] for r in results)
    extra = sum(r["extra_detections"] for r in results)
    errors = [e for r in results for e in r["center_errors_px"]]
    requested_errors = [e for r in results for e in r["requested_center_errors_px"]]
    pixel = {}
    for color in COLOR_ORDER:
        tp, fp, fn = (sum(r["pixel_counts"][color][key] for r in results) for key in ("tp", "fp", "fn"))
        pixel[color] = dict(tp=tp, fp=fp, fn=fn, precision=ratio(tp, tp + fp),
                            recall=ratio(tp, tp + fn), iou=ratio(tp, tp + fp + fn), f1=ratio(2*tp, 2*tp+fp+fn))
        tn = sum(r['pixel_counts'][color].get('tn', 0) for r in results)
        pixel[color]['background_false_positive_rate'] = ratio(fp, fp+tn) if all('tn' in r['pixel_counts'][color] for r in results) else None
    return dict(images=len(results), expected_rings=expected, matched_rings=matched,
                missed_rings=expected - matched, extra_detections=extra,
                ring_recall=ratio(matched, expected), ring_precision=ratio(matched, matched + extra),
                center_labeled_rings=sum(r["center_labeled_rings"] for r in results),
                center_samples=len(errors), mean_center_error_px=float(np.mean(errors)) if errors else None,
                p95_center_error_px=float(np.percentile(errors, 95)) if errors else None,
                requested_expected=sum(r["requested_expected"] or 0 for r in results),
                requested_matched=sum(r["requested_matched"] or 0 for r in results),
                mean_requested_center_error_px=float(np.mean(requested_errors)) if requested_errors else None,
                p95_requested_center_error_px=float(np.percentile(requested_errors, 95)) if requested_errors else None,
                visibility_counts={v: sum(r["visibility_counts"][v] for r in results) for v in VISIBILITY},
                search_required_images=sum(r["search_required"] is True for r in results),
                mapping={c: sum(r["classification"] == c for r in results)
                         for c in ("correct", "safe_invalid", "wrong_valid")}, pixels=pixel,
                expected_regions=expected, matched_regions=matched, region_precision=ratio(matched, matched+extra),
                region_recall=ratio(matched, expected), negative_images=sum(r.get('negative_image',False) for r in results),
                negatives_with_false_detections=sum(r.get('negative_image',False) and r['extra_detections']>0 for r in results))


def grouped_summaries(results: list[dict]) -> dict:
    groups = defaultdict(list)
    for result in results:
        groups[f"{result['source']}/{result['camera']}/{result['pose_id']}/{result['split']}"].append(result)
    return {key: summarize_labeled(rows) for key, rows in sorted(groups.items())}
