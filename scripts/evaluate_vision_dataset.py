"""Score a versioned labeled-image dataset without importing MuJoCo."""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402

from pipette_sim.basin_vision import annotate_observations  # noqa: E402
from pipette_sim.vision_config import load_vision_config  # noqa: E402
from pipette_sim.vision_dataset import (SPLITS, evaluate_labeled_image, grouped_summaries,
                                       load_dataset, summarize_labeled)  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--split", choices=SPLITS, default="validation")
    parser.add_argument("--source", choices=("physical", "simulation"))
    parser.add_argument("--camera", choices=("side", "wrist"))
    parser.add_argument("--hsv-config", type=Path)
    parser.add_argument('--compare-config', type=Path, help='score a baseline on the exact same held-out images')
    parser.add_argument("--min-area", type=float)
    parser.add_argument("--match-iou", type=float, default=0.25, help="same-color bbox IoU for instance matching")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "vision_dataset_eval")
    parser.add_argument("--max-saved-failures", type=int, default=20)
    parser.add_argument("--center-review-px", type=float, default=5.0,
                        help="save large-center-error cases for review; not a hardware acceptance tolerance")
    args = parser.parse_args()
    if not 0 < args.match_iou <= 1 or args.max_saved_failures < 0 or args.center_review_px < 0:
        parser.error("Invalid matching/review parameters")
    config = load_vision_config(args.hsv_config, args.min_area)
    root, dataset = load_dataset(args.manifest)
    selected = [item for item in dataset["images"] if item["split"] == args.split
                and (args.source is None or item["source"] == args.source)
                and (args.camera is None or item["camera"] == args.camera)]
    pending = sum(item["annotation_status"] == "pending" for item in selected)
    selected = [item for item in selected if item["annotation_status"] != "pending"]
    if not selected:
        parser.error(f"No labeled images in {args.split} with selected source/camera; pending={pending}")
    target_types = {item.get('target_type','ring') for item in selected}
    if len(target_types) != 1:
        parser.error('Evaluate ring masks and whole-tube color masks separately')
    whole_tube = target_types == {'tube_color_region'}
    if whole_tube:
        from pipette_sim.hsv_calibration import capture_binding
        capture_binding(selected)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results, saved = [], 0
    for item in selected:
        result, bgr, observations, targets, pairs = evaluate_labeled_image(root, item, config, args.match_iou)
        results.append(result)
        failure = (result["missed_rings"] or result["extra_detections"] or result["classification"] in ("wrong_valid", "safe_invalid")
                   or any(error > args.center_review_px for error in result["center_errors_px"]))
        if failure and saved < args.max_saved_failures:
            annotated = annotate_observations(bgr, observations)
            for target in targets:
                if target.get("opening_center_px") is not None:
                    center = tuple(round(v) for v in target["opening_center_px"])
                    cv2.drawMarker(annotated, center, (255, 255, 255), cv2.MARKER_CROSS, 12, 1)
            for i, j in pairs:
                if targets[j].get("opening_center_px") is not None:
                    cv2.line(annotated, observations[i].image_center_px,
                             tuple(round(v) for v in targets[j]["opening_center_px"]), (255, 255, 255), 1)
            stem = f"failure_{saved:04d}"
            if not cv2.imwrite(str(args.output_dir / f"{stem}.png"), annotated):
                raise RuntimeError("Could not save annotated failure")
            (args.output_dir / f"{stem}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
            saved += 1
    # Never pool physical and synthetic performance into a single score.
    source_summaries = {source: summarize_labeled([r for r in results if r["source"] == source])
                        for source in sorted({r["source"] for r in results})}
    summary = dict(schema_version=1, manifest=args.manifest.name, split=args.split,
                   target_type=next(iter(target_types)),
                   source_filter=args.source, camera_filter=args.camera,
                   config_name=config.name, config_id=config.identifier, match_iou=args.match_iou,
                   opencv_version=cv2.__version__,
                   skipped_pending=pending, sources=source_summaries, groups=grouped_summaries(results),
                   capture_failures=dataset.get("capture_failures", []))
    if args.compare_config:
        baseline = load_vision_config(args.compare_config, args.min_area)
        baseline_results = [evaluate_labeled_image(root,item,baseline,args.match_iou)[0] for item in selected]
        summary['comparison'] = dict(baseline_name=baseline.name, baseline_id=baseline.identifier,
            baseline_sources={source:summarize_labeled([r for r in baseline_results if r['source']==source])
                              for source in source_summaries},
            note='Identical held-out images/labels. No automatic selection or physical accuracy certification.')
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (args.output_dir / "results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        for result in results:
            writer.writerow({k: json.dumps(v) if isinstance(v, (dict, list)) else v for k, v in result.items()})
    def fmt(value):
        return "n/a" if value is None else f"{value:.3f}"
    lines = ["# Labeled RGB vision evaluation", "", f"Configuration: {config.name} (`{config.identifier}`)",
             f"Split: {args.split}; pending images skipped: {pending}", "",
             "White crosses show labeled opening centers; lines show matched centroid errors.",
             ("Whole visible colored tube material is foreground; unrelated colored clutter is background. Color centroids are not opening centers."
              if whole_tube else "Pixel metrics treat ring material as foreground; liquid and colored clutter count as extra pixels."),
             "Centers are scored only when independently labeled and matched; read alongside ring recall.", ""]
    for source, values in source_summaries.items():
        lines += [f"## {source}", "", f"Images: {values['images']}; matched/expected rings: {values['matched_rings']}/{values['expected_rings']}",
                  f"Missed rings: {values['missed_rings']}; extra detections: {values['extra_detections']}",
                  f"Ring precision/recall: {fmt(values['ring_precision'])} / {fmt(values['ring_recall'])}",
                  f"Mean/p95 center error: {fmt(values['mean_center_error_px'])} / {fmt(values['p95_center_error_px'])} px",
                  f"Center samples/labeled targets: {values['center_samples']}/{values['center_labeled_rings']}",
                  f"Requested ring matched/expected: {values['requested_matched']}/{values['requested_expected']}",
                  f"Requested ring mean/p95 center error: {fmt(values['mean_requested_center_error_px'])} / {fmt(values['p95_requested_center_error_px'])} px",
                  f"Search-required images: {values['search_required_images']}",
                  f"Visibility counts: {values['visibility_counts']}",
                  f"Side mappings: {values['mapping']}", "", "| Color | Pixel precision | Pixel recall | IoU |",
                  "|---|---:|---:|---:|"]
        lines += [f"| {c} | {fmt(v['precision'])} | {fmt(v['recall'])} | {fmt(v['iou'])} |" for c, v in values["pixels"].items()]
        lines.append("")
    lines += ["## Coverage by source/camera/pose/split", "",
              "| Group | Images | Matched / expected | Extra | Mean center error (px) | Search required |",
              "|---|---:|---:|---:|---:|---:|"]
    for key, values in summary["groups"].items():
        lines.append(f"| {key} | {values['images']} | {values['matched_rings']} / {values['expected_rings']} | {values['extra_detections']} | {fmt(values['mean_center_error_px'])} | {values['search_required_images']} |")
    lines += ["", f"Capture failures logged in manifest: {len(summary['capture_failures'])}",
              "Generated simulation labels require review before being marked reviewed.", ""]
    report = "\n".join(lines)
    if whole_tube:
        # Preserve legacy JSON metric keys for existing consumers; use region
        # terminology in human reports so no opening-location claim is implied.
        report = re.sub(r'\bring(s)?\b',lambda m: ('Region' if m[0][0].isupper() else 'region')+('s' if m[1] else ''),report,flags=re.IGNORECASE)
    for source, values in source_summaries.items():
        report += f'\nNegative images: {values["negative_images"]}; negatives with false detections: {values["negatives_with_false_detections"]}.\n'
        report += '\n| Color | F1 | Non-target pixel FP rate |\n|---|---:|---:|\n'
        report += '\n'.join(f'| {c} | {fmt(v["f1"])} | {fmt(v["background_false_positive_rate"])} |' for c,v in values['pixels'].items())+'\n'
    if args.compare_config:
        report += f'\n## Same-image comparison with {baseline.name}\n\n| Source/color | Baseline F1 | Candidate F1 | Baseline IoU | Candidate IoU |\n|---|---:|---:|---:|---:|\n'
        for source, candidate in source_summaries.items():
            previous = summary['comparison']['baseline_sources'][source]
            for color in candidate['pixels']:
                a,b = previous['pixels'][color],candidate['pixels'][color]
                report += f'| {source}/{color} | {fmt(a["f1"])} | {fmt(b["f1"])} | {fmt(a["iou"])} | {fmt(b["iou"])} |\n'
    (args.output_dir / "summary.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
