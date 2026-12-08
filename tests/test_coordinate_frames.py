"""Measured opening frames, calibration absence and RGB-only graph attachments."""
import json
import unittest
from unittest.mock import patch

import numpy as np

from pipette_sim.coordinate_frames import (FRAME_NAMES, FrameGraph, add_camera_calibration,
    add_labware_estimates, add_physical_calibration, add_rack_openings, camera_mount_transform,
    named_labware_transforms, rack_opening_transforms)
from pipette_sim.rack_layout import LAYOUT
from pipette_sim.transforms import RigidTransform


class CoordinateFrameTests(unittest.TestCase):
    def camera_edge(self):
        return RigidTransform.from_rotation_translation("base", "side_camera", translation=[.8, -.2, .4])

    def prediction(self, valid=True):
        pose = RigidTransform.from_rotation_translation("side_camera", "rack", translation=[-.1, .02, .6])
        return dict(objects=dict(rack=dict(valid=valid, T_camera_from_object=pose.matrix.tolist(),
                                          contributing_ids=[17], status="ok_single_tag"), dish=dict(valid=False)))

    def test_required_frame_names_and_exact_openings(self):
        self.assertEqual(set(FRAME_NAMES), {"base", "flange", "tcp", "side_camera", "wrist_camera", "overhead_camera", "rack", "dish",
                                           "tube_1", "tube_2", "tube_3", "tube_4"})
        centers = [[-.025, -.025, 0], [.025, -.025, 0], [-.025, .025, 0], [.025, .025, 0]]
        for index, (entry, expected) in enumerate(zip(rack_opening_transforms().values(), centers), 1):
            self.assertEqual(entry.name, f"T_rack_from_tube_{index}")
            np.testing.assert_array_equal(entry.matrix[:3, 3], expected)
            np.testing.assert_array_equal(entry.matrix[:3, :3], np.eye(3))
            np.testing.assert_array_equal(entry.matrix[:2, 3], LAYOUT["slots"][f"slot_{index}"])

    def test_graph_follows_requested_composition_and_inverse_path(self):
        graph = FrameGraph()
        add_rack_openings(graph)
        graph.add(self.camera_edge(), kind="fixed_calibration", source="test calibration")
        add_labware_estimates(graph, self.prediction(), camera_frame="side_camera")
        result = graph.resolve(to_frame="base", from_frame="tube_1")
        np.testing.assert_allclose(result.matrix[:3, 3], [.675, -.205, 1.])
        back = graph.resolve(to_frame="tube_1", from_frame="base")
        np.testing.assert_allclose((back @ result).matrix, np.eye(4), atol=1e-12)

    def test_partial_physical_calibration_loads_only_measured_transform(self):
        graph = FrameGraph()
        missing = add_physical_calibration(graph)
        self.assertEqual(set(missing), {"T_flange_from_tcp", "T_flange_from_wrist_camera"})
        self.assertIsNotNone(graph.resolve(to_frame="base", from_frame="side_camera"))
        add_rack_openings(graph)
        add_labware_estimates(graph, self.prediction(), camera_frame="side_camera")
        self.assertIsNotNone(graph.resolve(to_frame="base", from_frame="rack"))

    def test_unknown_frame_and_ambiguous_alternate_path_are_rejected(self):
        graph = FrameGraph()
        graph.add(self.camera_edge(), kind="fixed_calibration", source="test")
        with self.assertRaises(ValueError):
            graph.resolve(to_frame="side_cam", from_frame="base")
        with self.assertRaises(ValueError):
            graph.add(self.camera_edge().inverse(), kind="fixed_calibration", source="reversed duplicate")

    def test_no_simulator_labware_truth_is_accepted(self):
        graph = FrameGraph()
        pose = RigidTransform("base", "rack", np.eye(4))
        for kind in ("evaluation_truth", "simulation_model", "robot_fk", "fixed_calibration", "fixed_geometry", "estimated_rgb"):
            with self.assertRaises(ValueError):
                graph.add(pose, kind=kind, source="simulator truth")
        prediction = self.prediction(valid=False)
        prediction["evaluation_only"] = {"rack": {"T_camera_from_object_truth": np.eye(4).tolist()}}
        add_labware_estimates(graph, prediction, camera_frame="side_camera")
        with self.assertRaises(KeyError):
            graph.resolve(to_frame="side_camera", from_frame="rack")

    def test_lost_observation_clears_previous_pose_without_stale_fallback(self):
        graph = FrameGraph()
        add_labware_estimates(graph, self.prediction(), camera_frame="side_camera")
        graph.resolve(to_frame="side_camera", from_frame="rack")
        add_labware_estimates(graph, self.prediction(valid=False), camera_frame="side_camera")
        with self.assertRaises(KeyError):
            graph.resolve(to_frame="side_camera", from_frame="rack")

    def test_named_camera_calibration_and_legacy_alias_are_checked(self):
        matrix = self.camera_edge().matrix.tolist()
        named = dict(camera="side", T_base_from_side_camera=matrix)
        self.assertEqual(camera_mount_transform(named).name, "T_base_from_side_camera")
        graph = FrameGraph()
        add_camera_calibration(graph, named)
        np.testing.assert_array_equal(graph.resolve(to_frame="base", from_frame="side_camera").matrix, matrix)
        with self.assertRaises(ValueError):
            camera_mount_transform(dict(named, T_base_from_camera=np.eye(4).tolist()))
        with self.assertRaises(ValueError):
            camera_mount_transform(dict(camera="wrist", T_base_from_side_camera=matrix))

    def test_configuration_key_must_match_labels(self):
        entry = dict(schema_version=1, units="meters", transforms={
            "T_rack_from_tube_1": dict(to_frame="tube_1", from_frame="rack", matrix=np.eye(4).tolist())})
        with patch("pathlib.Path.read_text", return_value=json.dumps(entry)):
            with self.assertRaises(ValueError):
                rack_opening_transforms("unused.json")

    def test_named_outputs_are_top_plane_openings_and_not_rim_offsets(self):
        matrices = named_labware_transforms(self.prediction(), dict(camera="side", T_base_from_camera=self.camera_edge().matrix.tolist()))
        self.assertIn("T_side_camera_from_rack", matrices)
        self.assertIn("T_base_from_tube_4", matrices)
        np.testing.assert_allclose(np.array(matrices["T_base_from_tube_4"]["matrix"])[:3, 3], [.725, -.155, 1.])
        self.assertEqual(matrices["T_rack_from_tube_4"]["matrix"][2][3], 0)


if __name__ == "__main__":
    unittest.main()
