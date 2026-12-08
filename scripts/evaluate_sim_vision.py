"""Evaluate RGB basin detection and tube association across randomized MuJoCo scenes.

Examples:
    python scripts/evaluate_sim_vision.py --episodes 100 --seed 0
    python scripts/evaluate_sim_vision.py --episodes 500 --seed 100 --no-save-failures
"""
from __future__ import annotations

import argparse
import csv
import json
import textwrap
from dataclasses import asdict
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402

from pipette_sim.basin_vision import annotate_observations  # noqa: E402
from pipette_sim.sim import PipetteSim  # noqa: E402
from pipette_sim.vision_evaluation import evaluate_episode, summarize_results  # noqa: E402
from pipette_sim.vision_config import SIM_CONFIG_PATH, load_vision_config  # noqa: E402


def failure_image(rgb, observations, association, result):
    """Create an annotated image plus a text panel containing truth and prediction metadata."""
    tube_callouts = [] if not association.valid else [
        (item.observation, f"{item.tube_name.upper()} / {item.color.upper()}")
        for item in association.associations
    ]
    image = annotate_observations(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), observations, tube_callouts)
    # White boxes are scoring labels, not detections or approved motion targets.
    for box in result.ring_truth_bboxes_px.values():
        x, y, w, h = box
        cv2.rectangle(image, (x - 1, y - 1), (x + w, y + h), (255, 255, 255), 1)
    lines = [
        f"Episode {result.episode_index}  seed={result.episode_seed}",
        f"Ring locations matched: {result.matched_rings}/{result.visible_rings}; extra color regions: {result.extra_color_regions}",
        f"Unmatched visible rims: {', '.join(t for t in result.ring_truth_bboxes_px if t not in result.matched_ring_names) or 'none'}",
        "White boxes: ground-truth rims, evaluation only. Colored boxes: detector regions.",
        f"Tube mapping: {result.classification}" if result.association_supported else "Tube mapping: NOT AVAILABLE (2x2 rack needs calibrated slot/ArUco association)",
        f"Truth: {result.truth_tube_colors}",
        f"Predicted: {result.predicted_tube_colors or 'none'}",
        f"Reason: {result.failure_reason or 'n/a'}",
    ]
    # Wrap panel text rather than clipping the reason at the image edge.
    char_width = max(18, int(image.shape[1] / 8))
    lines = [part for line in lines for part in textwrap.wrap(line, width=char_width)]
    panel_height = 20 * len(lines) + 12
    image = cv2.copyMakeBorder(image, 0, panel_height, 0, 0, cv2.BORDER_CONSTANT, value=(25, 25, 25))
    y0 = image.shape[0] - panel_height + 19
    for index, line in enumerate(lines):
        cv2.putText(image, line, (10, y0 + 20 * index), cv2.FONT_HERSHEY_SIMPLEX, 0.43,
                    (235, 235, 235), 1, cv2.LINE_AA)
    return image


def write_diagnostic(stem, rgb, observations, association, result):
    if not cv2.imwrite(str(stem.with_suffix(".png")), failure_image(rgb, observations, association, result)):
        raise RuntimeError(f"Could not write diagnostic image {stem.with_suffix('.png')}")
    stem.with_suffix(".json").write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")


def write_csv(path: Path, results) -> None:
    fields = ("episode_index", "episode_seed", "classification", "association_valid", "association_score",
              "truth_tube_colors", "predicted_tube_colors", "detected_colors", "failure_reason",
              "association_supported", "visible_rings", "matched_rings", "extra_color_regions", "matched_ring_names")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for result in results:
            writer.writerow({
                "episode_index": result.episode_index,
                "episode_seed": result.episode_seed,
                "classification": result.classification,
                "association_valid": result.association_valid,
                "association_score": result.association_score,
                "truth_tube_colors": json.dumps(result.truth_tube_colors, sort_keys=True),
                "predicted_tube_colors": json.dumps(result.predicted_tube_colors, sort_keys=True),
                "detected_colors": ";".join(result.detected_colors),
                "failure_reason": result.failure_reason or "",
                "association_supported": result.association_supported,
                "visible_rings": result.visible_rings,
                "matched_rings": result.matched_rings,
                "extra_color_regions": result.extra_color_regions,
                "matched_ring_names": ";".join(result.matched_ring_names),
            })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes", type=int, default=100, help="number of independently seeded scenes")
    parser.add_argument("--seed", type=int, default=0, help="first episode seed; later episodes increment it")
    parser.add_argument("--width", type=int, default=640, help="side-camera render width")
    parser.add_argument("--height", type=int, default=360, help="side-camera render height")
    parser.add_argument("--min-area", type=float, help="override config minimum region area (baseline: 20)")
    parser.add_argument("--hsv-config", type=Path, default=SIM_CONFIG_PATH,
                        help="versioned HSV settings (default: thin_rings, preserving narrow tube lips)")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs", help="directory for reports and failures")
    parser.add_argument("--no-save-failures", action="store_true", help="do not save annotated failure PNG/JSON artifacts")
    parser.add_argument("--max-saved-failures", type=int, default=20, help="maximum failure artifact pairs to save")
    args = parser.parse_args()
    config = load_vision_config(args.hsv_config, args.min_area)
    if args.episodes <= 0:
        parser.error("--episodes must be positive")
    if args.max_saved_failures < 0:
        parser.error("--max-saved-failures must be non-negative")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    failure_dir = args.output_dir / "vision_eval_failures"
    ring_failure_dir = args.output_dir / "vision_ring_failures"
    if not args.no_save_failures:
        failure_dir.mkdir(parents=True, exist_ok=True)
        ring_failure_dir.mkdir(parents=True, exist_ok=True)

    sim, results, saved_failures, saved_ring_failures = PipetteSim(), [], 0, 0
    try:
        for index in range(args.episodes):
            episode_seed = args.seed + index
            result, rgb, observations, association = evaluate_episode(
                sim, index, episode_seed, args.width, args.height, config.min_area_px, config)
            results.append(result)
            # Unsupported grid mapping makes every mapping result invalid. Keep a
            # separate sample of actual rim misses so those do not get crowded out.
            if (result.matched_rings < result.visible_rings and not args.no_save_failures
                    and saved_ring_failures < args.max_saved_failures):
                stem = ring_failure_dir / f"episode_{index:04d}_seed_{episode_seed}"
                write_diagnostic(stem, rgb, observations, association, result)
                saved_ring_failures += 1
            if result.classification != "correct" and not args.no_save_failures and saved_failures < args.max_saved_failures:
                stem = failure_dir / f"episode_{index:04d}_{result.classification}"
                write_diagnostic(stem, rgb, observations, association, result)
                saved_failures += 1
            if (index + 1) % 25 == 0 or index + 1 == args.episodes:
                print(f"Evaluated {index + 1}/{args.episodes} scenes")
    finally:
        sim.close()

    summary = summarize_results(results)
    summary_path, csv_path = args.output_dir / "vision_eval_summary.md", args.output_dir / "vision_eval_results.csv"
    summary_path.write_text(summary.as_markdown() + f"\nConfiguration: {config.name} ({config.identifier})\n", encoding="utf-8")
    (args.output_dir / "vision_eval_summary.json").write_text(json.dumps(asdict(summary), indent=2), encoding="utf-8")
    write_csv(csv_path, results)
    (args.output_dir / "vision_eval_metadata.json").write_text(json.dumps({
        "schema_version": 1, "config_name": config.name, "config_id": config.identifier,
        "episodes": args.episodes, "first_seed": args.seed, "image_size_px": [args.width, args.height],
        "min_area_px": config.min_area_px, "kernel_size": config.kernel_size,
        "opencv_version": cv2.__version__,
    }, indent=2), encoding="utf-8")
    print(summary.as_markdown())
    print(f"Wrote: {summary_path}")
    print(f"Wrote: {csv_path}")
    if not args.no_save_failures:
        print(f"Saved failure artifact pairs: {saved_failures}")
        print(f"Saved ring-miss artifact pairs: {saved_ring_failures} ({ring_failure_dir})")


if __name__ == "__main__":
    main()
