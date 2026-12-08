"""Measured feedback and pulse-stop tests; no hardware or network access."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from scripts.kinova_feedback_z import feedback_z, pulse_velocity, settled_pose


class VirtualClock:
    def __init__(self):
        self.value = 0.

    def now(self):
        return self.value

    def sleep(self, seconds):
        self.value += seconds


class FeedbackZTests(unittest.TestCase):
    def run_model(self, delta, scale=1.0):
        timer = VirtualClock()
        pose = {"z_m": .35}
        pulses = []

        def pulse(speed):
            pulses.append(speed)
            pose["z_m"] += speed * .12 * scale

        target = pose["z_m"] + delta
        final = feedback_z(lambda: dict(pose), pulse, target, lambda p: None,
                           clock=timer.now, pause=timer.sleep)
        self.assertLessEqual(abs(final["z_m"] - target), .0005)
        self.assertTrue(pulses)
        self.assertTrue(all(speed * delta > 0 for speed in pulses))

    def test_up_and_down_converge_with_different_response_gains(self):
        for delta in (-.001, .001, .010):
            for scale in (.7, 1., 1.3):
                self.run_model(delta, scale)

    def test_no_progress_wrong_direction_and_excessive_step_stop(self):
        for displacement in (0., -.0003, .001):
            timer = VirtualClock()
            pose = {"z_m": .35}
            def pulse(speed):
                pose["z_m"] += displacement
            with self.assertRaises(ValueError):
                feedback_z(lambda: dict(pose), pulse, .351, lambda p: None,
                           clock=timer.now, pause=timer.sleep)

    def test_pose_guard_can_abort_feedback(self):
        timer = VirtualClock()
        pose = {"z_m": .35}
        def pulse(speed):
            pose["z_m"] += .0001
        def check(pose):
            if pose["z_m"] > .35005:
                raise ValueError("XY drift")
        with self.assertRaisesRegex(ValueError, "XY drift"):
            feedback_z(lambda: dict(pose), pulse, .351, check, clock=timer.now, pause=timer.sleep)

    def test_transient_reverse_vibration_is_not_treated_as_settled_reverse_motion(self):
        timer = VirtualClock()
        position = .35
        pulse_times = []
        def pulse(speed):
            nonlocal position
            position += speed * .12
            pulse_times.append(timer.now())
        def read():
            transient = -.0004 if pulse_times and timer.now() - pulse_times[-1] < .30 else 0
            return {"z_m": position + transient}
        final = feedback_z(read, pulse, .351, lambda p: None, clock=timer.now, pause=timer.sleep)
        self.assertLess(abs(final["z_m"] - .351), .0005)
        self.assertTrue(all(b-a >= 1.0 for a, b in zip(pulse_times, pulse_times[1:])))

    def test_continuous_drift_never_triggers_a_pulse(self):
        timer = VirtualClock()
        pulse = Mock()
        with self.assertRaisesRegex(TimeoutError, "settle"):
            feedback_z(lambda: {"z_m": .35 + timer.now() * .0005}, pulse,
                       .351, lambda p: None, clock=timer.now, pause=timer.sleep)
        pulse.assert_not_called()

    def test_settling_requires_time_window_and_handles_wrapped_angles(self):
        timer = VirtualClock()
        calls = []
        def read():
            calls.append(timer.now())
            return {"z_m": .35, "theta_z_deg": 359.99 if len(calls) % 2 else .01}
        final = settled_pose(read, lambda p: None, clock=timer.now, pause=timer.sleep)
        self.assertGreaterEqual(timer.now(), 1.0)
        self.assertGreaterEqual(len(calls), 5)
        self.assertAlmostEqual(final["z_m"], .35)
        self.assertLess(abs((final["theta_z_deg"] + 180) % 360 - 180), .02)

    def test_slow_drift_inside_range_limit_is_not_settled(self):
        timer = VirtualClock()
        with self.assertRaisesRegex(TimeoutError, "settle"):
            settled_pose(lambda: {"z_m": .35 + timer.now() * .0001}, lambda p: None,
                         clock=timer.now, pause=timer.sleep)

    def test_one_settled_reverse_rebound_can_recover_without_resetting_target(self):
        timer = VirtualClock()
        position = .35
        pulses = []
        notes = []
        def pulse(speed):
            nonlocal position
            pulses.append(speed)
            position += .00032 if len(pulses) == 1 else speed * .12
        final = feedback_z(lambda: {"z_m": position}, pulse, .349, lambda p: None,
                           clock=timer.now, pause=timer.sleep, on_status=notes.append)
        self.assertLess(abs(final["z_m"] - .349), .0005)
        self.assertTrue(any("Bounded retry" in note for note in notes))
        self.assertTrue(all(v < 0 for v in pulses))

    def test_cumulative_wrong_direction_is_stopped_before_more_pulses(self):
        timer = VirtualClock()
        position = .35
        pulses = []
        def pulse(speed):
            nonlocal position
            pulses.append(speed)
            position += .0004
        with self.assertRaisesRegex(ValueError, "Cumulative reverse"):
            feedback_z(lambda: {"z_m": position}, pulse, .349, lambda p: None,
                       clock=timer.now, pause=timer.sleep)
        self.assertEqual(len(pulses), 2)

    def test_three_consecutive_small_reverse_pulses_are_stopped(self):
        timer = VirtualClock()
        position = .35
        pulses = []
        def pulse(speed):
            nonlocal position
            pulses.append(speed)
            position += .00018
        with self.assertRaisesRegex(ValueError, "Sustained reverse"):
            feedback_z(lambda: {"z_m": position}, pulse, .349, lambda p: None,
                       clock=timer.now, pause=timer.sleep)
        self.assertEqual(len(pulses), 3)

    def test_pulse_stops_after_send_failure(self):
        base = SimpleNamespace(SendTwistCommand=Mock(side_effect=RuntimeError("network")), Stop=Mock())
        with patch("scripts.kinova_feedback_z.PULSE_JOG_ENABLED", True):
            with self.assertRaisesRegex(RuntimeError, "network"):
                pulse_velocity(base, .0008)
        base.Stop.assert_called()

    def test_pulse_stops_on_keyboard_interrupt(self):
        base = SimpleNamespace(SendTwistCommand=Mock(), Stop=Mock())
        with patch("scripts.kinova_feedback_z.PULSE_JOG_ENABLED", True), \
                patch("scripts.kinova_feedback_z.time.sleep", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                pulse_velocity(base, .0008)
        base.Stop.assert_called()

    def test_hardware_pulse_is_disabled_before_any_rpc(self):
        base = SimpleNamespace(SendTwistCommand=Mock(), Stop=Mock())
        with self.assertRaisesRegex(RuntimeError, "disabled"):
            pulse_velocity(base, .0008)
        base.SendTwistCommand.assert_not_called()
        base.Stop.assert_not_called()


if __name__ == "__main__":
    unittest.main()
