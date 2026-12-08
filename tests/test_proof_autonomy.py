"""Shared proof supervisor and pipette serial adapters; no hardware connections."""
import json
import sys
import unittest
from pathlib import Path

import numpy as np

from pipette_sim.autonomy import associate_opening, run_proof, source_cycle
from pipette_sim.serial_pipette import DryPipette, LegacyCyclePipette, SerialPipette


class FakeClock:
    def __init__(self):
        self.t = 0.
    def __call__(self):
        return self.t
    def advance(self, dt):
        self.t += dt


class LegacyNano:
    """Mimics servo_reader.ino: '1' -> "Cycle complete" after ~6.6 s."""
    def __init__(self, clock, cycle_s=6.6, respond=True):
        self.clock, self.cycle_s, self.respond = clock, cycle_s, respond
        self.written, self.done_at, self.closed = [], None, False
    def reset_input_buffer(self):
        pass
    def write(self, data):
        self.written.append(data)
        if data == b"1":
            self.done_at = self.clock()+self.cycle_s
    def readline(self):
        self.clock.advance(.1)  # pyserial timeout
        if self.respond and self.done_at is not None and self.clock() >= self.done_at:
            self.done_at = None
            return b"Cycle complete\r\n"
        return b""
    def close(self):
        self.closed = True


class PocNano:
    """Mimics servo_reader_poc.ino acknowledgements."""
    def __init__(self):
        self.written, self.pending = [], []
    def write(self, data):
        self.written.append(data)
        text = data.decode().strip()
        if text == "HELLO":
            self.pending.append(b"OK HELLO PIPETTE_POC_V1\r\n")
        else:
            ident, verb = text.split()
            self.pending.append(f"OK {ident} {verb} 2200\r\n".encode())
    def readline(self):
        return self.pending.pop(0) if self.pending else b""
    def close(self):
        pass


class LegacyPipetteTests(unittest.TestCase):
    def test_each_phase_sends_exactly_one_cycle_and_waits_for_completion(self):
        clock = FakeClock()
        nano = LegacyNano(clock)
        motor = LegacyCyclePipette(nano, clock=clock, pause=clock.advance)
        motor.prepare()
        self.assertGreaterEqual(clock(), 6.6)
        motor.aspirate()
        self.assertEqual(nano.written, [b"1", b"1"])
        self.assertEqual([c["purpose"] for c in motor.commands], ["in_air_check", "inserted_press_release"])
        self.assertTrue(all(c["status"] == "acknowledged" for c in motor.commands))

    def test_missing_reply_times_out_without_retry(self):
        clock = FakeClock()
        nano = LegacyNano(clock, respond=False)
        motor = LegacyCyclePipette(nano, clock=clock, pause=clock.advance)
        with self.assertRaises(TimeoutError):
            motor.prepare()
        self.assertEqual(nano.written, [b"1"])
        self.assertEqual(motor.commands[-1]["status"], "timeout")

    def test_never_sends_hello_or_other_bytes(self):
        clock = FakeClock()
        nano = LegacyNano(clock)
        LegacyCyclePipette(nano, clock=clock, pause=clock.advance)
        self.assertEqual(nano.written, [])


class PocPipetteTests(unittest.TestCase):
    def test_identifies_then_sends_numbered_phases(self):
        nano = PocNano()
        motor = SerialPipette(nano, pause=lambda s: None)
        motor.prepare()
        motor.aspirate()
        self.assertEqual(nano.written, [b"HELLO\n", b"1 PREPARE\n", b"2 ASPIRATE\n"])
        self.assertNotIn(b"1", nano.written[0])  # legacy sketch would cycle on '1'


class Recorder:
    def __init__(self, fail_at=None):
        self.calls, self.fail_at = [], fail_at
        self.dwell_s = .5
        backend = self
        class Motor:
            commands = []
            def prepare(self): backend.calls.append("motor.prepare")
            def aspirate(self): backend.calls.append("motor.aspirate")
            def wait(self, s): backend.calls.append(f"motor.wait {s}")
            def stop(self): backend.calls.append("motor.stop")
        self.motor = Motor()
    def __getattr__(self, name):
        def call(*args):
            self.calls.append(name)
            if name == self.fail_at:
                raise ValueError(name)
        return call


class SupervisorTests(unittest.TestCase):
    def test_wet_cycle_order(self):
        backend = Recorder()
        report = run_proof(backend, stop_after="cycle", wet=True)
        self.assertEqual(report["status"], "aspiration_cycle_completed")
        self.assertEqual(backend.calls, ["locate", "prepare", "approach", "search_align", "verify_source",
                                         "motor.prepare", "insert", "motor.aspirate", "motor.wait 0.5", "withdraw"])

    def test_dry_cycle_never_actuates_motor(self):
        backend = Recorder()
        backend.motor = DryPipette(wait=lambda s: backend.calls.append("wait"))
        report = run_proof(backend, stop_after="cycle")
        self.assertEqual(report["status"], "dry_cycle_completed")
        self.assertIn("dry_insertion_dwell", report["phases"])
        self.assertNotIn("motor.aspirate", backend.calls)

    def test_default_stops_aligned_above_tube(self):
        backend = Recorder()
        self.assertEqual(run_proof(backend)["status"], "aligned")
        self.assertNotIn("insert", backend.calls)

    def test_failure_stops_robot_and_motor_and_skips_later_phases(self):
        backend = Recorder(fail_at="search_align")
        with self.assertRaises(ValueError):
            run_proof(backend, stop_after="cycle", wet=True)
        self.assertEqual(backend.calls[-2:], ["stop", "motor.stop"])
        self.assertNotIn("insert", backend.calls)

    def test_wet_requires_full_cycle(self):
        with self.assertRaises(ValueError):
            run_proof(Recorder(), stop_after="aligned", wet=True)

    def test_source_cycle_prepares_before_insertion(self):
        calls = []
        class M:
            def prepare(self): calls.append("prepare")
            def aspirate(self): calls.append("aspirate")
            def wait(self, s): calls.append("wait")
        source_cycle(M(), insert=lambda: calls.append("insert"), withdraw=lambda: calls.append("withdraw"),
                     phase=lambda name: None, dwell_s=1.)
        self.assertEqual(calls, ["prepare", "insert", "aspirate", "wait", "withdraw"])


class AssociationTests(unittest.TestCase):
    openings = [[.30, .00], [.33, .00], [.30, .03], [.33, .03]]

    def test_unique_nearest_opening(self):
        slot, distance = associate_opening([.33, .03], [320, 240], [320, 240], np.zeros((2, 2)),
                                           [0., 0.], self.openings)
        self.assertEqual(slot, 3)
        self.assertAlmostEqual(distance, 0.)

    def test_ambiguous_or_far_rejected(self):
        with self.assertRaises(ValueError):
            associate_opening([.315, .00], [320, 240], [320, 240], np.zeros((2, 2)), [0., 0.], self.openings)
        with self.assertRaises(ValueError):
            associate_opening([.50, .50], [320, 240], [320, 240], np.zeros((2, 2)), [0., 0.], self.openings)


def rack_at(dx_mm=0., yaw_deg=0.):
    c, s_ = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
    T = np.eye(4)
    T[:3, :3] = [[c, -s_, 0], [s_, c, 0], [0, 0, 1]]
    T[:3, 3] = [.37+dx_mm/1000, .014, .174]
    return T


class RackTrackingTests(unittest.TestCase):
    def test_average_rack_recovers_center_of_noisy_samples(self):
        from pipette_sim.hardware_work import average_rack
        rng = np.random.default_rng(0)
        poses = [rack_at(rng.normal(0, 1.), rng.normal(0, .3)) for _ in range(30)]
        mean = average_rack(poses)
        self.assertLess(abs(mean[0, 3]-.37), .0006)
        self.assertTrue(np.allclose(mean[:3, :3].T @ mean[:3, :3], np.eye(3), atol=1e-9))

    def _watch(self, sequence, window):
        from unittest.mock import patch
        from scripts.move_to_physical_work import RackWatch
        frames = iter(range(1, 1000))
        class Feed:
            def read(self):
                return np.zeros((1080, 1920, 3), np.uint8), {"frame_number": next(frames)}
        B = np.eye(4)
        watch = RackWatch(Feed(), {"image_size_px": [1920, 1080]}, B, rack_at(), window=window)
        poses = iter(sequence)
        def fake(*args, **kwargs):
            return {"objects": {"rack": {"valid": True, "status": "ok_multi_tag", "contributing_ids": [11, 13],
                                         "reprojection_rmse_px": 1.1, "T_camera_from_object": next(poses)}}}
        with patch("scripts.move_to_physical_work.estimate_labware", fake),                 patch("scripts.move_to_physical_work.cv2.cvtColor", lambda f, c: f):
            for _ in sequence:
                watch.check(force=True)
        return watch

    def test_single_outlier_frame_does_not_stop_windowed_monitor(self):
        self._watch([rack_at(.3), rack_at(-.2), rack_at(6.), rack_at(.1), rack_at(0.)], window=7)

    def test_persistent_rack_move_stops_windowed_monitor(self):
        with self.assertRaises(ValueError):
            self._watch([rack_at(0.)]*3+[rack_at(6.)]*6, window=7)

    def test_unwindowed_monitor_keeps_per_frame_behavior(self):
        with self.assertRaises(ValueError):
            self._watch([rack_at(0.), rack_at(6.)], window=1)


class MoveToleranceTests(unittest.TestCase):
    """Fake arm that lands `miss` away from each commanded position."""
    def _backend(self, miss_sequence):
        import json, tempfile
        from unittest.mock import patch
        from pipette_sim import proof_hardware as ph
        settings = json.loads((ph.ROOT / "config/proof_of_concept.json").read_text(encoding="utf-8"))
        b = object.__new__(ph.HardwareProofBackend)
        b.settings, b.output, b.actions = settings, Path(tempfile.mkdtemp()), []
        b.orientation = {"theta_x_deg": 90., "theta_y_deg": -180., "theta_z_deg": 80.}
        b.motion_sent, b.banner = False, ""
        state = {"pose": dict(x_m=.38, y_m=.01, z_m=.45, **b.orientation)}
        misses = iter(miss_sequence)
        speeds = self.speeds = []
        def execute(base, target, timeout_s, monitor, translation_speed_m_s=.005):
            speeds.append(translation_speed_m_s)
            miss = next(misses)
            state["pose"] = dict(target, x_m=target["x_m"]+miss[0], y_m=target["y_m"]+miss[1], z_m=target["z_m"]+miss[2])
        b.stable = lambda: dict(state["pose"])
        b.cyclic = b.base = None
        patches = [patch.object(ph, "read_pair", lambda c: (dict(state["pose"]), dict(state["pose"]))),
                   patch.object(ph, "execute_action_once", execute)]
        for item in patches:
            item.start()
            self.addCleanup(item.stop)
        return b, state

    def test_transit_accepts_two_millimetre_settling_error(self):
        b, state = self._backend([(.0007, -.0019, -.0013)]*3)
        b.move_xyz([.34, .004, .45], "PREPARE clearance", hold_orientation=False, fast=True)
        self.assertEqual(len(b.actions), 1)
        self.assertEqual(self.speeds, [b.settings["transit_speed_m_s"]])

    def test_precise_moves_ignore_fast_and_stay_slow(self):
        b, _ = self._backend([(0, 0, 0)])
        b.move_xyz([.40, .012, .45], "ALIGN tip hover", precise=True, fast=True)
        self.assertEqual(self.speeds, [.005])

    def test_transit_rejects_gross_error(self):
        b, _ = self._backend([(.02, 0, 0)])
        with self.assertRaises(ValueError):
            b.move_xyz([.34, .004, .45], "PREPARE clearance", hold_orientation=False)

    def test_precise_move_corrects_toward_same_target(self):
        b, state = self._backend([(.0007, -.0019, -.0013), (.0002, -.0004, 0.)])
        b.move_xyz([.40, .012, .45], "ALIGN tip hover", precise=True)
        self.assertEqual([a["attempt"] for a in b.actions], [0, 1])
        self.assertTrue(np.allclose(b.actions[0]["expected_xyz_m"], b.actions[1]["expected_xyz_m"]))
        self.assertLess(abs(state["pose"]["y_m"]-.012), .002)

    def test_precise_move_gives_up_after_bounded_corrections(self):
        b, _ = self._backend([(0, .003, 0)]*5)
        with self.assertRaises(ValueError):
            b.move_xyz([.40, .012, .45], "ALIGN tip hover", precise=True)
        self.assertEqual(len(b.actions), 3)


class EulerWrapTests(unittest.TestCase):
    def test_nearest_euler_takes_short_way_and_keeps_orientation(self):
        from pipette_sim.proof_hardware import nearest_euler
        from pipette_sim.hardware_work import orientation_error_deg
        current = {"theta_x_deg": 94.31, "theta_y_deg": 178.63, "theta_z_deg": 100.18}
        taught = {"theta_x_deg": 90.61, "theta_y_deg": -179.65, "theta_z_deg": 79.75}
        wrapped = nearest_euler(taught, current)
        self.assertAlmostEqual(wrapped["theta_y_deg"], 180.35, places=2)
        for k in wrapped:
            self.assertLessEqual(abs(wrapped[k]-current[k]), 180.)
        self.assertLess(orientation_error_deg(wrapped, taught), 1e-6)


class HardwareRehearsalTests(unittest.TestCase):
    """Real HardwareProofBackend + supervisor with simulated devices (slow: ~15 s)."""
    def _trial(self, slots, color, x=.36, y=.03, yaw=20.):
        import json, tempfile
        from scripts.rehearse_hardware_proof import ROOT, rack_pose, run_trial
        settings = json.loads((ROOT / "config/proof_of_concept.json").read_text(encoding="utf-8"))
        settings["preview_max_shift_m"] = None
        with tempfile.TemporaryDirectory() as output:
            return run_trial(np.random.default_rng(5), settings, rack=rack_pose(x, y, yaw),
                             slots=slots, color=color, output=output)

    def test_moved_rack_and_shuffled_tubes_reach_requested_color(self):
        result = self._trial(["blue", None, "red", "green"], "red")
        self.assertEqual(result["status"], "aspiration_cycle_completed", result.get("reason"))
        self.assertTrue(result["correct_slot"])
        self.assertLess(result["inserted_tip_xy_error_mm"], 3.)
        self.assertEqual(result["motor"], ["in_air_check", "inserted_press_release"])

    def test_missing_color_stops_before_insertion(self):
        result = self._trial(["blue", None, None, "green"], "red")
        self.assertEqual(result["status"], "stopped")
        self.assertIn("not uniquely associated", result["reason"])


class StartPoseTests(unittest.TestCase):
    def test_rejects_recorded_failed_starts_and_accepts_good_one(self):
        from pipette_sim.proof_hardware import check_start_joints
        check_start_joints([14.1, 5.8, 142.1, -84.6, 50.5, -92.4])  # moved fine on hardware
        with self.assertRaisesRegex(ValueError, "J6"):
            check_start_joints([9.7, 36.8, 133.2, -30.9, 16.3, -149.0])  # INVALID_PARAM
        with self.assertRaisesRegex(ValueError, "J3"):
            check_start_joints([-4.0, 26.3, 144.8, -89.5, 30.5, -90.8])  # INVALID_PARAM
        with self.assertRaisesRegex(ValueError, "J5"):
            check_start_joints([2.0, 30.2, 110.2, -34.4, -9.8, -120.0])  # crawling turn


MODEL_PYTHON = Path(sys.executable).parent.parent / "mujoco/python.exe"


@unittest.skipUnless(MODEL_PYTHON.exists(), "MuJoCo environment not available")
class StartMoveTests(unittest.TestCase):
    """Real model planning (IK + route limits + swing clearance) against a fake arm."""
    GOOD_RACK = (.47, -.10)   # route fits the taught tool angle
    TODAY_RACK = (.321, -.033)  # today's placement: J6 limit on the route

    def _backend(self, start, rack_xy=GOOD_RACK, rack_yaw=-6.5):
        import tempfile
        from types import SimpleNamespace
        from unittest.mock import patch
        from pipette_sim import proof_hardware as ph
        from scripts.rehearse_hardware_proof import ROOT, rack_pose
        settings = json.loads((ROOT / "config/proof_of_concept.json").read_text(encoding="utf-8"))
        settings["preview_max_shift_m"] = None
        b = ph.HardwareProofBackend(settings, tempfile.mkdtemp(), show=False)
        b.rack = rack_pose(*rack_xy, rack_yaw)
        b.set_rack_geometry()
        b.model_python, b.wait = MODEL_PYTHON, lambda seconds: None
        state = {"joints": list(start)}
        b.joints_deg = lambda: list(state["joints"])
        b.stable = lambda: None
        sent = self.sent = []
        self.stops = []
        b.base = SimpleNamespace(Stop=lambda: self.stops.append(1))
        def execute(base, target, timeout_s, monitor, action=None, **kwargs):
            goal = [a.value for a in action.reach_joint_angles.joint_angles.joint_angles]
            sent.append((goal, action.reach_joint_angles.constraint.value))
            state["joints"] = [((v+180.) % 360.)-180. for v in goal]
        item = patch.object(ph, "execute_action_once", execute)
        item.start()
        self.addCleanup(item.stop)
        return b, state

    def test_plans_reachable_route_and_moves_from_joint_limit_start(self):
        b, state = self._backend([9.7, 36.8, 133.2, -30.9, 16.3, -149.0])  # gave INVALID_PARAM today
        plan = b.plan_start_move()
        self.assertEqual(plan["status"], "clear")
        self.assertGreaterEqual(plan["route_margin_deg"], 3.)
        b.move_to_start()
        self.assertTrue(np.allclose(state["joints"], plan["goal_deg"], atol=.01))
        self.assertGreaterEqual(min(duration for _, duration in self.sent), 3.)
        self.assertTrue(self.stops)  # leftover actions cleared first

    def test_todays_rack_placement_is_refused_before_motion(self):
        b, _ = self._backend([9.7, 36.8, 133.2, -30.9, 16.3, -149.0], rack_xy=self.TODAY_RACK)
        with self.assertRaisesRegex(ValueError, "outside the arm's joint limits"):
            b.move_to_start()
        self.assertEqual(self.sent, [])

    def test_already_at_planned_start_sends_nothing(self):
        b, state = self._backend([9.7, 36.8, 133.2, -30.9, 16.3, -149.0])
        state["joints"] = list(b.plan_start_move()["goal_deg"])
        b.move_to_start()
        self.assertEqual(self.sent, [])

    def test_falls_back_to_speed_constraint_when_duration_rejected(self):
        from pipette_sim import proof_hardware as ph
        from unittest.mock import patch
        from kortex_api.autogen.messages import Base_pb2
        b, state = self._backend([9.7, 36.8, 133.2, -30.9, 16.3, -149.0])
        kinds = []
        def execute(base, target, timeout_s, monitor, action=None, **kwargs):
            reach = action.reach_joint_angles
            kinds.append(reach.constraint.type)
            if len(kinds) == 1:
                raise RuntimeError("Robot aborted the finite action: INVALID_PARAM (3)")
            state["joints"] = [((a.value+180.) % 360.)-180. for a in reach.joint_angles.joint_angles]
        with patch.object(ph, "execute_action_once", execute):
            b.move_to_start()
        self.assertEqual(kinds[:2], [Base_pb2.JOINT_CONSTRAINT_DURATION, Base_pb2.JOINT_CONSTRAINT_SPEED])

    def test_clears_leftover_action_and_retries_once(self):
        from pipette_sim import proof_hardware as ph
        from unittest.mock import patch
        b, state = self._backend([9.7, 36.8, 133.2, -30.9, 16.3, -149.0])
        calls = []
        def execute(base, target, timeout_s, monitor, action=None, **kwargs):
            calls.append(1)
            if len(calls) == 1:
                raise RuntimeError("Robot aborted the finite action: ROBOT_MOVEMENT_IN_PROGRESS (18)")
            state["joints"] = [((a.value+180.) % 360.)-180. for a in action.reach_joint_angles.joint_angles.joint_angles]
        with patch.object(ph, "execute_action_once", execute):
            b.move_to_start()
        self.assertEqual(len(calls), 2)
        self.assertGreaterEqual(len(self.stops), 2)

if __name__ == "__main__":
    unittest.main()
