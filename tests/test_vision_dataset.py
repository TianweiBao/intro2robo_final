"""Behavior checks for labeled scoring, visibility, split hygiene, and settings."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np

from pipette_sim.basin_vision import BasinObservation, observe_rgb_frame
from pipette_sim.vision_config import load_vision_config
from pipette_sim.vision_dataset import (dataset_path, evaluate_labeled_image, grouped_split, load_dataset,
                                       match_targets, summarize_labeled)


class VisionDatasetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.bgr = np.zeros((100, 160, 3), np.uint8)
        cv2.rectangle(self.bgr, (20, 20), (60, 60), (0, 0, 255), -1)
        cv2.imwrite(str(self.root / "image.png"), self.bgr)
        self.mask = np.zeros(self.bgr.shape[:2], np.uint8)
        self.mask[20:61, 20:61] = 255
        cv2.imwrite(str(self.root / "red.png"), self.mask)
        self.item = dict(id="one", image="image.png", image_size_px=[160, 100], source="physical",
                         camera="wrist", session_id="session", scene_id="scene", split="validation", pose_id="offset",
                         annotation_status="reviewed", all_targets_labeled=True, requested_color="red",
                         targets=[dict(id="tube_1", color="red", mask="red.png", visibility="visible", opening_center_px=[43, 44])])
        self.config = load_vision_config()

    def write_manifest(self, items):
        path = self.root / "manifest.json"
        path.write_text(json.dumps(dict(schema_version=1, images=items)), encoding="utf-8")
        return path

    def score(self, item=None):
        return evaluate_labeled_image(self.root, item or self.item, self.config)[0]

    def test_pixel_scores_and_independent_center_error(self):
        result = self.score()
        self.assertEqual(result["matched_rings"], 1)
        self.assertEqual(result["center_errors_px"], [5.0])
        summary = summarize_labeled([result])
        self.assertEqual(summary["ring_recall"], 1)
        self.assertEqual(summary["pixels"]["red"]["iou"], 1)
        self.assertIsNone(summary["pixels"]["blue"]["iou"])

    def test_invisible_targets_do_not_count_as_misses(self):
        self.item["targets"].append(dict(id="tube_2", color="blue", visibility="outside", opening_center_px=None))
        self.item["targets"].append(dict(id="tube_3", color="green", visibility="occluded", opening_center_px=None))
        self.item["requested_color"] = "blue"
        result = self.score()
        self.assertEqual(result["expected_rings"], 1)
        self.assertEqual(result["missed_rings"], 0)
        self.assertTrue(result["search_required"])

    def test_partial_visible_target_counts_and_unknown_center_is_unscored(self):
        self.item["targets"][0].update(visibility="partial", opening_center_px=None)
        result = self.score()
        self.assertEqual(result["matched_rings"], 1)
        self.assertEqual(result["center_errors_px"], [])

    def test_wrong_color_is_missed_target_and_extra_detection(self):
        self.item["targets"][0]["color"] = "blue"
        result = self.score()
        self.assertEqual((result["missed_rings"], result["extra_detections"]), (1, 1))

    def test_negative_image_counts_false_positive(self):
        self.item["targets"] = []
        result = self.score()
        self.assertEqual((result["expected_rings"], result["extra_detections"]), (0, 1))
        self.assertIsNone(summarize_labeled([result])["ring_recall"])

    def test_ignored_pixels_and_targets_are_unscored(self):
        self.item["ignore_mask"] = "red.png"
        result = self.score()
        self.assertEqual((result["expected_rings"], result["extra_detections"]), (0, 0))
        self.assertEqual(result["pixel_counts"]["red"], dict(tp=0, fp=0, fn=0))

    def test_duplicate_detections_match_only_once(self):
        obs = BasinObservation("red", "wrist", 0, (40, 40), (20, 20, 41, 41), 1600, (160, 100), 0.9)
        pairs = match_targets([obs, obs], self.item["targets"], [(20, 20, 41, 41)])
        self.assertEqual(len(pairs), 1)

    def test_split_leakage_rejected_for_both_session_and_scene(self):
        for shared in ("session_id", "scene_id"):
            other = copy.deepcopy(self.item)
            other.update(id="two", image="two.png", split="test", session_id="other", scene_id="other")
            other[shared] = self.item[shared]
            cv2.imwrite(str(self.root / "two.png"), self.bgr)
            with self.assertRaisesRegex(ValueError, "Split leakage"):
                load_dataset(self.write_manifest([self.item, other]))

    def test_mask_and_image_dimensions_validated(self):
        self.item["image_size_px"] = [10, 10]
        with self.assertRaisesRegex(ValueError, "dimensions"):
            load_dataset(self.write_manifest([self.item]))
        self.item["image_size_px"] = [160, 100]
        cv2.imwrite(str(self.root / "red.png"), np.zeros((5, 5), np.uint8))
        with self.assertRaisesRegex(ValueError, "dimensions"):
            load_dataset(self.write_manifest([self.item]))

    def test_paths_cannot_escape_dataset(self):
        for path in ("../outside.png", str(self.root.parent / "outside.png")):
            with self.assertRaises(ValueError):
                dataset_path(self.root, path)

    def test_pending_images_load_but_do_not_require_labels(self):
        self.item.update(annotation_status="pending", all_targets_labeled=False, targets=[])
        _, data = load_dataset(self.write_manifest([self.item]))
        self.assertEqual(data["images"][0]["annotation_status"], "pending")

    def test_baseline_config_and_rgb_adapter_agree(self):
        expected = observe_rgb_frame(cv2.cvtColor(self.bgr, cv2.COLOR_BGR2RGB), "wrist", 0, 20)
        actual = self.config.observe(self.bgr, "wrist", 0)
        self.assertEqual(expected, actual)
        path = Path(__file__).resolve().parents[1] / "config" / "hsv_baseline.json"
        self.assertEqual(load_vision_config(path).identifier, self.config.identifier)
        self.assertNotEqual(load_vision_config(path, min_area_px=500).identifier, self.config.identifier)

    def test_invalid_hsv_config_rejected(self):
        base = Path(__file__).resolve().parents[1] / "config" / "hsv_baseline.json"
        for field, value in (("kernel_size", 2), ("min_area_px", 0)):
            data = json.loads(base.read_text())
            data[field] = value
            path = self.root / "bad_config.json"
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                load_vision_config(path)

    def test_group_split_stable_and_offline_modules_do_not_import_mujoco(self):
        self.assertEqual(grouped_split("same session"), grouped_split("same session"))
        subprocess.run([sys.executable, "-c", "import sys; import pipette_sim.vision_dataset; import pipette_sim.vision_evaluation; assert 'mujoco' not in sys.modules"], check=True)

    def test_evaluator_cli_writes_reports_and_rejects_empty_filters(self):
        manifest = self.write_manifest([self.item])
        script = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_vision_dataset.py"
        output = self.root / "report"
        command = [sys.executable, str(script), str(manifest), "--split", "validation", "--output-dir", str(output)]
        subprocess.run(command, check=True, capture_output=True, text=True)
        report = json.loads((output / "summary.json").read_text())
        self.assertEqual(report["sources"]["physical"]["matched_rings"], 1)
        self.assertEqual(report["sources"]["physical"]["mean_requested_center_error_px"], 5)
        failed = subprocess.run(command + ["--camera", "side"], capture_output=True, text=True)
        self.assertNotEqual(failed.returncode, 0)
        self.assertIn("No labeled images", failed.stderr)


if __name__ == "__main__":
    unittest.main()
