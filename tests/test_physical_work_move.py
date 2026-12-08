"""Local WORK route, controller-reference separation and live-rack guards."""
import unittest
from contextlib import ExitStack, redirect_stdout, redirect_stderr
import hashlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from pipette_sim.hardware_work import (check_rack_unchanged, orientation_error_deg,
                                       translated_command, work_route)
from scripts.move_to_physical_work import RackWatch
from scripts import move_to_physical_work as work_cli


class PhysicalWorkMoveTests(unittest.TestCase):
    def setUp(self):
        self.measured = dict(x_m=.393, y_m=.017, z_m=.340,
                             theta_x_deg=90.6, theta_y_deg=-179.6, theta_z_deg=79.8)
        self.commanded = dict(self.measured, x_m=.39345, z_m=.34184)
        self.work = [.3644, -.0079, .3470]

    def test_lift_and_lower_are_vertical_and_transit_stays_above_both_endpoints(self):
        for start_z in (.340, .380):
            start = dict(self.measured, z_m=start_z)
            route = work_route(start, self.work, start)
            first, across, final = [r["expected_measured_xyz_m"] for r in route]
            self.assertEqual(first[:2], [.393, .017])
            self.assertEqual(across[:2], self.work[:2])
            self.assertEqual(final, self.work)
            self.assertEqual(first[2], across[2])
            self.assertAlmostEqual(across[2], max(start_z, self.work[2])+.020)

    def test_all_stages_use_original_command_measurement_gap(self):
        route = work_route(self.measured, self.work, self.measured)
        for r in route:
            desired = r["expected_measured_xyz_m"]
            cmd = translated_command(self.commanded, self.measured, desired)
            self.assertAlmostEqual(cmd["x_m"]-desired[0], .00045)
            self.assertAlmostEqual(cmd["z_m"]-desired[2], .00184)
            self.assertEqual(cmd["theta_x_deg"], self.commanded["theta_x_deg"])

    def test_wraparound_orientation_and_local_motion_bounds(self):
        equivalent = dict(self.measured, theta_y_deg=180.4)
        self.assertLess(orientation_error_deg(self.measured, equivalent), 1e-5)
        for target in ([.6, 0, .347], [.3644, 0, .40], [float("nan"), 0, .347]):
            with self.assertRaises(ValueError):
                work_route(self.measured, target, self.measured)
        with self.assertRaisesRegex(ValueError, "orientation"):
            work_route(self.measured, self.work, dict(self.measured, theta_z_deg=83.))
        with self.assertRaisesRegex(ValueError, "references"):
            translated_command(dict(self.commanded, z_m=.35), self.measured, self.work)

    def test_rack_can_relocate_between_runs_but_not_during_a_route(self):
        rack = np.eye(4)
        rack[:3, 3] = [.33, -.01, .17]
        jitter = rack.copy()
        jitter[0, 3] += .0008
        check_rack_unchanged(rack, jitter)
        moved = rack.copy()
        moved[0, 3] += .01
        with self.assertRaisesRegex(ValueError, "Rack pose changed"):
            check_rack_unchanged(rack, moved)
        check_rack_unchanged(moved, moved)
        rotated = rack.copy()
        angle = np.radians(2.)
        rotated[:2, :2] = [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
        with self.assertRaises(ValueError):
            check_rack_unchanged(rack, rotated)

    def test_duplicate_frames_and_missing_tags_cannot_sustain_watch(self):
        frame = np.zeros((10, 20, 3), np.uint8)
        feed = Mock()
        feed.read.return_value = (frame, {"frame_number": 1})
        rack = dict(valid=True, status="ok_multi_tag", contributing_ids=[11, 13],
                    reprojection_rmse_px=1., T_camera_from_object=np.eye(4).tolist())
        with patch("scripts.move_to_physical_work.time.monotonic", return_value=0.) as clock, \
                patch("scripts.move_to_physical_work.estimate_labware", return_value={"objects": {"rack": rack}}):
            watch = RackWatch(feed, {"image_size_px": [20, 10]}, np.eye(4), np.eye(4))
            clock.return_value = .5
            self.assertTrue(watch.check(force=True))
            clock.return_value = 1.6
            with self.assertRaisesRegex(ValueError, "rack observation"):
                watch.check(force=True)
            # A single tag without a paired reference cannot sustain tracking.
            feed.read.return_value = (frame, {"frame_number": 2})
            rack["contributing_ids"] = [11]
            with self.assertRaisesRegex(ValueError, "rack observation"):
                watch.check(force=True)

    def test_single_tag_cancels_paired_tag_offset_but_still_detects_rack_motion(self):
        reference = np.eye(4)
        reference[:3, 3] = [.33, -.01, .17]
        error = np.eye(4)
        angle = np.radians(20.)
        error[:2, :2] = [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
        error[0, 3] = .009
        single_reference = reference @ error
        actual = reference.copy()
        actual[1, 3] += .0008
        raw = actual @ error
        rack = dict(valid=True, status="ok_single_tag", contributing_ids=[11], flags=[],
                    reprojection_rmse_px=.2, T_camera_from_object=raw.tolist())
        frame = np.zeros((10, 20, 3), np.uint8)
        feed = Mock()
        feed.read.return_value = (frame, {"frame_number": 1})
        with patch("scripts.move_to_physical_work.time.monotonic", return_value=0.) as clock, \
                patch("scripts.move_to_physical_work.estimate_labware", return_value={"objects": {"rack": rack}}):
            watch = RackWatch(feed, {"image_size_px": [20, 10]}, np.eye(4), reference, {11: single_reference})
            clock.return_value = .5
            self.assertTrue(watch.check(force=True))
            np.testing.assert_allclose(watch.pose, actual, atol=1e-12)
            self.assertEqual(watch.mode, "anchored_single_tag_11")
            actual[0, 3] += .005
            rack["T_camera_from_object"] = (actual @ error).tolist()
            feed.read.return_value = (frame, {"frame_number": 2})
            clock.return_value = .7
            with self.assertRaisesRegex(ValueError, "Rack pose changed"):
                watch.check(force=True)

    def test_ambiguous_small_and_unreferenced_single_tags_do_not_pass(self):
        frame = np.zeros((10, 20, 3), np.uint8)
        for status, flags, rmse, ids in (("ambiguous", [], .2, []),
                ("ok_single_tag", ["below_4px_cell_validation_threshold"], .2, [11]),
                ("ok_single_tag", [], 2., [11]), ("ok_single_tag", [], .2, [12])):
            with self.subTest(status=status, flags=flags, rmse=rmse, ids=ids):
                rack = dict(valid=status != "ambiguous", status=status, contributing_ids=ids, flags=flags,
                            reprojection_rmse_px=rmse, T_camera_from_object=np.eye(4).tolist())
                feed = Mock()
                feed.read.return_value = (frame, {"frame_number": 1})
                with patch("scripts.move_to_physical_work.estimate_labware", return_value={"objects": {"rack": rack}}):
                    watch = RackWatch(feed, {"image_size_px": [20, 10]}, np.eye(4), np.eye(4), {11: np.eye(4)})
                    self.assertFalse(watch.check(force=True))
                    self.assertIsNone(watch.pose)

    def test_trial_preview_success_and_endpoint_failure_never_retry(self):
        from kortex_api.autogen.messages import Base_pb2
        for mode in ("preview", "success", "endpoint_failure"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
                root = Path(folder)
                rack = np.eye(4)
                rack[:3, 3] = [.3644, -.0079, .167]
                teach = dict(camera_profile={}, side_intrinsics="unused.json", side_extrinsics_provenance="test",
                             tool_minus_opening_at_rim_base_xyz_m=[0., 0., .17],
                             taught_opening_rack_xyz_m=[.025, .025, 0.],
                             tool_orientation_kortex_deg=self.measured,
                             work_clearance_above_rim_m=.01, insertion_depth_below_rim_m=.02)
                teach_path = root / "teach.json"
                teach_path.write_text(json.dumps(teach), encoding="utf-8")
                preview = dict(teach=str(teach_path), teach_sha256=hashlib.sha256(teach_path.read_bytes()).hexdigest(),
                               side_extrinsics_provenance="test", T_base_from_rack=rack.tolist())
                preview_path, physical_path = root / "preview.json", root / "physical.json"
                preview_path.write_text(json.dumps(preview), encoding="utf-8")
                physical_path.write_text(json.dumps({"transforms": {"T_base_from_side_camera": {
                    "status": "calibrated", "matrix": np.eye(4).tolist(), "provenance": "test"}}}), encoding="utf-8")
                argv = ["work", "--preview", str(preview_path), "--physical-calibration", str(physical_path)]
                if mode != "preview":
                    argv.append("--execute")
                stack.enter_context(patch.object(work_cli, "ROOT", root))
                stack.enter_context(patch("sys.argv", argv))
                stack.enter_context(patch.dict("os.environ", {"KINOVA_PASSWORD": "test-only"}))
                stack.enter_context(patch("builtins.input", return_value="WORK"))
                stack.enter_context(patch.object(work_cli, "load_calibration", return_value={}))
                stack.enter_context(patch.object(work_cli, "single_tag_references", return_value={11: np.eye(4)}))
                stack.enter_context(patch.object(work_cli, "validate_session_match"))
                stack.enter_context(patch.object(work_cli, "PhysicalCamera"))
                stack.enter_context(patch.object(work_cli, "CameraFeed"))
                watch = Mock(pose=rack, frame=np.zeros((10, 20, 3), np.uint8), mode="multi_tag", diagnostics={})
                stack.enter_context(patch.object(work_cli, "RackWatch", return_value=watch))
                for name in ("TCPTransport.TCPTransport", "RouterClient.RouterClient", "SessionManager.SessionManager"):
                    stack.enter_context(patch("kortex_api."+name))
                base = Mock()
                base.GetProductConfiguration.return_value = SimpleNamespace(degree_of_freedom=6)
                base.GetServoingMode.return_value = SimpleNamespace(servoing_mode=Base_pb2.SINGLE_LEVEL_SERVOING)
                stack.enter_context(patch("kortex_api.autogen.client_stubs.BaseClientRpc.BaseClient", return_value=base))
                stack.enter_context(patch("kortex_api.autogen.client_stubs.BaseCyclicClientRpc.BaseCyclicClient"))
                state = {"cmd": dict(self.commanded), "measured": dict(self.measured)}
                stack.enter_context(patch.object(work_cli, "read_pair", side_effect=lambda _: (dict(state["cmd"]), dict(state["measured"]))))
                def settle(read, guard, **kwargs):
                    pose = read()
                    guard(pose)
                    return pose
                stack.enter_context(patch.object(work_cli, "settled_pose", side_effect=settle))
                def execute(_, target, **kwargs):
                    state["cmd"] = dict(target)
                    for key in ("x_m", "y_m", "z_m"):
                        state["measured"][key] = self.measured[key]+target[key]-self.commanded[key]
                    if mode == "endpoint_failure":
                        state["measured"]["z_m"] += .002
                execute_mock = stack.enter_context(patch.object(work_cli, "execute_action_once", side_effect=execute))
                stack.enter_context(redirect_stdout(io.StringIO()))
                stack.enter_context(redirect_stderr(io.StringIO()))
                result = work_cli.main()
                report = json.loads(next((root / "outputs").glob("*/report.json")).read_text(encoding="utf-8"))
                self.assertEqual(execute_mock.call_count, {"preview": 0, "success": 3, "endpoint_failure": 1}[mode])
                self.assertEqual(result, 1 if mode == "endpoint_failure" else 0)
                if mode == "success":
                    np.testing.assert_allclose([state["measured"][k] for k in ("x_m", "y_m", "z_m")], self.work)
                    self.assertEqual(report["status"], "reached_work_supervised_trial")
                    self.assertFalse(report["insertion_commanded"])
                if mode == "preview":
                    self.assertFalse(report["motion_command_sent"])
                if mode == "endpoint_failure":
                    base.Stop.assert_called_once()
                base.ExecuteAction.assert_not_called()  # Only the patched finite backend is allowed.
                base.SendTwistCommand.assert_not_called()


if __name__ == "__main__":
    unittest.main()
