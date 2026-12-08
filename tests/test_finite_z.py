"""Command/measurement reference separation; no hardware connections."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from scripts.check_finite_z_move import relative_up_plan, relative_z_plan, make_action, execute_action_once


class FiniteZTests(unittest.TestCase):
    def setUp(self):
        self.measured = dict(x_m=.39303, y_m=.01726, z_m=.34540,
                             theta_x_deg=90.6, theta_y_deg=-179.6, theta_z_deg=79.8)
        self.commanded = dict(self.measured, x_m=.39348, y_m=.01738, z_m=.34724, theta_x_deg=90.9)

    def test_relative_move_preserves_standing_gap_and_commanded_orientation(self):
        p = relative_up_plan(self.commanded, self.measured, 5)
        self.assertAlmostEqual(p["commanded_target"]["z_m"], .35224)
        self.assertAlmostEqual(p["expected_measured_endpoint"]["z_m"], .35040)
        for k in ("x_m", "y_m", "theta_x_deg", "theta_y_deg", "theta_z_deg"):
            self.assertEqual(p["commanded_target"][k], self.commanded[k])

    def test_rejects_downward_excessive_and_inconsistent_references(self):
        for delta in (-1, 0, 11, float("nan")):
            with self.assertRaises(ValueError):
                relative_up_plan(self.commanded, self.measured, delta)
        with self.assertRaises(ValueError):
            relative_up_plan(dict(self.commanded, z_m=.36), self.measured, 5)
        with self.assertRaises(ValueError):
            relative_up_plan(dict(self.commanded, theta_x_deg=100.), self.measured, 5)

    def test_action_is_single_finite_reach_pose(self):
        action = make_action(relative_up_plan(self.commanded, self.measured, 5)["commanded_target"])
        self.assertTrue(action.HasField("reach_pose"))
        self.assertAlmostEqual(action.reach_pose.target_pose.z, .35224, places=6)
        self.assertFalse(action.HasField("send_twist_command"))

    def test_downward_targets_remain_anchored_without_accumulating_standing_gap(self):
        for step in range(1, 11):
            plan = relative_z_plan(self.commanded, self.measured, -step)
            self.assertAlmostEqual(plan["commanded_target"]["z_m"], self.commanded["z_m"] - step / 1000)
            self.assertAlmostEqual(plan["expected_measured_endpoint"]["z_m"], self.measured["z_m"] - step / 1000)

    def test_success_sends_one_action_without_stop_or_twist(self):
        from kortex_api.autogen.messages import Base_pb2
        callback = None
        def subscribe(cb, options):
            nonlocal callback
            callback = cb
            return "subscription"
        base = Mock()
        base.OnNotificationActionTopic.side_effect = subscribe
        base.ExecuteAction.side_effect = lambda action: callback(SimpleNamespace(action_event=Base_pb2.ACTION_END))
        execute_action_once(base, self.commanded)
        self.assertEqual(base.ExecuteAction.call_count, 1)
        base.Stop.assert_not_called()
        base.SendTwistCommand.assert_not_called()
        base.Unsubscribe.assert_called_once_with("subscription")

    def test_timeout_stops_and_never_retries(self):
        base = Mock()
        with self.assertRaises(TimeoutError):
            execute_action_once(base, self.commanded, timeout_s=0)
        self.assertEqual(base.ExecuteAction.call_count, 1)
        base.Stop.assert_called_once()
        base.Unsubscribe.assert_called_once()

    def test_vision_monitor_failure_stops_active_action_without_retry(self):
        base = Mock()
        monitor = Mock(side_effect=ValueError("Rack moved"))
        with self.assertRaisesRegex(ValueError, "Rack moved"):
            execute_action_once(base, self.commanded, monitor=monitor)
        self.assertEqual(base.ExecuteAction.call_count, 1)
        base.Stop.assert_called_once()
        base.SendTwistCommand.assert_not_called()
        base.Unsubscribe.assert_called_once()


if __name__ == "__main__":
    unittest.main()
