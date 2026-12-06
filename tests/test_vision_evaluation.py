"""Fast, renderer-free tests for simulated vision-evaluation metrics."""
from __future__ import annotations

import unittest
from dataclasses import replace

import numpy as np

from pipette_sim.vision_evaluation import VisionEpisodeResult, json_safe, summarize_results, score_visible_rings
from pipette_sim.basin_vision import BasinObservation


def result(classification: str, score: float | None, colors=("blue", "green", "red")) -> VisionEpisodeResult:
    return VisionEpisodeResult(
        episode_index=0, episode_seed=0,
        truth_tube_colors={"tube_1": "red"}, predicted_tube_colors={"tube_1": "red"},
        association_valid=classification != "safe_invalid", association_score=score,
        detected_colors=colors, classification=classification,
        failure_reason=None, randomization_info={},
    )


class VisionEvaluationTests(unittest.TestCase):
    def test_summary_distinguishes_safe_rejections_from_wrong_valid_predictions(self) -> None:
        summary = summarize_results([
            result("correct", 0.9), result("safe_invalid", None, ("red",)), result("wrong_valid", 0.7),
        ])

        self.assertEqual((summary.episodes, summary.correct, summary.safe_invalid, summary.wrong_valid), (3, 1, 1, 1))
        self.assertEqual(summary.all_colors_detected, 2)
        self.assertAlmostEqual(summary.mean_association_score, 0.8)
        self.assertIn("Wrong valid mapping | 1 / 3", summary.as_markdown())

    def test_json_safe_converts_numpy_values(self) -> None:
        converted = json_safe({"values": np.array([1, 2]), "scalar": np.float32(0.5), "nested": (np.int64(3),)})
        self.assertEqual(converted, {"values": [1, 2], "scalar": 0.5, "nested": [3]})

    def test_all_colors_elsewhere_do_not_count_as_ring_detections(self):
        observations = [BasinObservation(c, "side", 0, (110, 110), (100, 100, 20, 20),
                                         361, (640, 360), 0.9) for c in ("red", "green", "blue")]
        targets = [dict(id=f"tube_{i}", color=c) for i, c in enumerate(("red", "green", "blue"), 1)]
        metrics = score_visible_rings(observations, targets, [(10, 10, 12, 6)] * 3)
        self.assertEqual((metrics["matched_rings"], metrics["visible_rings"], metrics["extra_color_regions"]), (0, 3, 3))

    def test_ring_matches_are_one_to_one_and_independent_of_mapping(self):
        obs = BasinObservation("red", "side", 0, (16, 13), (10, 10, 12, 6), 40, (640, 360), .8)
        metrics = score_visible_rings([obs, obs], [dict(id="tube_1", color="red")], [(10, 10, 12, 6)])
        self.assertEqual(metrics["matched_rings"], 1)
        self.assertEqual(metrics["extra_color_regions"], 1)
        row = replace(result("safe_invalid", None), association_supported=False, **metrics)
        summary = summarize_results([row])
        self.assertEqual(summary.all_visible_rings_detected, 1)
        self.assertIn("NOT AVAILABLE", summary.as_markdown())
        self.assertIn("Matched visible ring locations | 1 / 1", summary.as_markdown())

    def test_no_visible_rings_is_not_a_perfect_detection_frame(self):
        summary = summarize_results([result("safe_invalid", None)])
        self.assertEqual(summary.all_visible_rings_detected, 0)
        self.assertEqual(summary.ring_labeled_episodes, 0)
