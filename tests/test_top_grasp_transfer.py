import copy
import json
from pathlib import Path
import unittest

import numpy as np

from pipette_sim.serial_pipette import DryActuator, SerialPipette
from pipette_sim.top_grasp import (ArmModel, plan_top_grasp_hover, pose_rotation, tip_position,
                                   tool_position_for_tip, vertical_orientation)
from pipette_sim.top_grasp_transfer import (dish_target_from_tag, execute_transfer, plan_transfer,
                                            source_rack_zone)

ROOT = Path(__file__).resolve().parents[1]
HOVER = json.loads((ROOT/"config/top_grasp_hover.json").read_text())
OPTIONS = json.loads((ROOT/"config/top_grasp_transfer.json").read_text())
TIP = np.array([.0011, -.0298, .1901])
CALIBRATION = dict(scope="top_grasp_vertical_pipette_tip_calibration", accepted=True, tip_in_tool_m=TIP.tolist(),
                   gates=dict(max_lateral_offset_mm=40.))
SOURCE_RIM = [.3008, -.0903, .18161]   # blue hover of 2026-12-09 (tip_04)
DISPENSE_TIP = [.340, .120, .0263]


def pose_for_tip(tip_xyz, yaw):
    orientation = vertical_orientation(yaw)
    xyz = tool_position_for_tip(np.asarray(tip_xyz), pose_rotation(orientation), TIP)
    return dict(x_m=xyz[0], y_m=xyz[1], z_m=xyz[2], **orientation)


class Robot:
    def __init__(self, pose):
        self.pose = dict(pose)
        self.events, self.stops = [], 0

    def read_pair(self):
        return dict(self.pose), dict(self.pose)

    def joints_deg(self):
        return [0.]*6

    def check_faults(self):
        pass

    def tool_configuration(self):
        return HOVER["tool"]["expected_kortex_tool_transform"]

    def move_cartesian(self, target, speed, monitor):
        self.events.append(("lift", round((target["z_m"]-self.pose["z_m"])*1000, 1)))
        self.pose = dict(target)
        monitor()

    def stop(self):
        self.stops += 1


class Clock:
    def __init__(self):
        self.t = 0.

    def now(self):
        return self.t

    def pause(self, seconds):
        self.t += seconds


class TransferExecutionTests(unittest.TestCase):
    def setUp(self):
        self.robot = Robot(pose_for_tip(np.add(SOURCE_RIM, [0, 0, .010]), 90))
        self.transfer = dict(lift=dict(start_xyz_m=[self.robot.pose[k] for k in ("x_m", "y_m", "z_m")], dz_m=.015),
                             route=dict(yaw_deg=90., tip_hover_m=DISPENSE_TIP), dispense_tip_m=DISPENSE_TIP,
                             source_rim_m=SOURCE_RIM)
        self.report, self.saved, self.clock = {}, [], Clock()
        self.motor = None

    def route_executor(self, robot, route, report, save, *, confirm):
        assert confirm("") == "HOVER"
        robot.events.append(("route", route["yaw_deg"]))
        robot.pose = pose_for_tip(route["tip_hover_m"], route["yaw_deg"])
        report["status"] = "hover_reached_inspect_alignment"

    def motor_factory(self, monitor):
        self.robot.events.append(("motor_open",))
        self.motor = DryActuator("PIPETTE_POC_V1", pause=self.clock.pause, clock=self.clock.now, monitor=monitor)
        return self.motor

    def do_transfer(self, answer="DISPENSE", replan=None, executor=None):
        return execute_transfer(self.robot, self.transfer, CALIBRATION, HOVER, OPTIONS, self.report,
                                lambda: self.saved.append(self.report.get("status")), settle=lambda check: (check(), dict(self.robot.pose))[1],
                                route_executor=executor or self.route_executor, motor_factory=self.motor_factory,
                                replan_route=replan or (lambda q: self.transfer["route"]), confirm=lambda _p: answer)

    def test_dry_transfer_lifts_moves_then_dispenses_and_resets(self):
        report = self.do_transfer()
        self.assertEqual(report["status"], "dispensed_above_dish")
        self.assertEqual([e[0] for e in self.robot.events], ["lift", "route", "motor_open"])
        self.assertEqual(self.robot.events[0][1], 15.)
        self.assertEqual([c["operation"] for c in self.motor.commands], ["DISPENSE", "RESET"])
        self.assertTrue(all(c["status"] == "dry_no_command_sent" for c in self.motor.commands))
        self.assertGreaterEqual(self.clock.t, 2.8*2+OPTIONS["dispense_dwell_s"])
        np.testing.assert_allclose(tip_position(report["final_tool_pose"], TIP), DISPENSE_TIP, atol=1e-9)

    def test_no_approval_means_no_motion_and_no_motor(self):
        report = self.do_transfer(answer="HOVER")
        self.assertEqual(report["status"], "transfer_cancelled")
        self.assertEqual(self.robot.events, [])
        self.assertFalse(report["motion_command_sent"])

    def test_moved_robot_is_refused_before_approval(self):
        self.robot.pose["x_m"] += .002
        with self.assertRaises(ValueError):
            self.do_transfer()
        self.assertEqual(self.robot.events, [])

    def test_replanned_yaw_change_stops_before_route(self):
        with self.assertRaises(ValueError):
            self.do_transfer(replan=lambda q: dict(self.transfer["route"], yaw_deg=180.))
        self.assertEqual([e[0] for e in self.robot.events], ["lift"])
        self.assertEqual(self.report["status"], "transfer_stopped")
        self.assertEqual(self.robot.stops, 1)

    def test_failed_route_never_opens_motor(self):
        def failing(robot, route, report, save, *, confirm):
            report["status"] = "failed"
        with self.assertRaises(ValueError):
            self.do_transfer(executor=failing)
        self.assertNotIn(("motor_open",), self.robot.events)
        self.assertFalse(self.report["pipette_actuated"])

    def test_tip_off_dispense_point_refuses_actuation(self):
        def off(robot, route, report, save, *, confirm):
            robot.pose = pose_for_tip(np.add(route["tip_hover_m"], [.005, 0, 0]), route["yaw_deg"])
            report["status"] = "hover_reached_inspect_alignment"
        with self.assertRaises(ValueError):
            self.do_transfer(executor=off)
        self.assertIsNone(self.motor)


class SerialDispenseTests(unittest.TestCase):
    def test_dispense_and_reset_send_poc_verbs(self):
        class Wire:
            def __init__(self):
                self.writes, self.reply = [], None

            def write(self, data):
                self.writes.append(data)
                if data == b"HELLO\n":
                    self.reply = b"OK HELLO PIPETTE_POC_V1\n"
                    return
                ident, verb = data.decode().split()
                self.reply = f"OK {ident} {verb} 0\n".encode()

            def readline(self):
                reply, self.reply = self.reply or b"", None
                return reply

            def reset_input_buffer(self):
                pass
        wire, clock = Wire(), Clock()
        pipette = SerialPipette(wire, pause=clock.pause, clock=clock.now)
        pipette.dispense()
        pipette.reset()
        self.assertEqual([w.decode().split()[-1] for w in wire.writes], ["HELLO", "DISPENSE", "RESET"])


class DishTargetTests(unittest.TestCase):
    def test_tag_centre_projects_to_base_and_rim_height(self):
        intrinsics = dict(camera_matrix=[[600, 0, 320], [0, 600, 240], [0, 0, 1]], distortion_coefficients=[0]*5)
        T = np.eye(4)
        T[:3, :3] = np.diag([1, -1, -1])   # camera looking straight down
        T[:3, 3] = [.4, 0, 1.0]
        corners = [[310, 230], [330, 230], [330, 250], [310, 250]]
        detection = dish_target_from_tag([dict(id=14, corners_px=corners, passed=True)], 14, intrinsics, T,
                                         -.0095, .0013)
        np.testing.assert_allclose(detection["tag_center_base_m"][:2], [.4, 0], atol=1e-9)
        self.assertAlmostEqual(detection["dish_target_m"][2], .0013)
        with self.assertRaises(ValueError):
            dish_target_from_tag([], 14, intrinsics, T, -.0095, .0013)
        with self.assertRaises(ValueError):
            dish_target_from_tag([dict(id=14, corners_px=corners, passed=False, checks={})], 14, intrinsics, T,
                                 -.0095, .0013)


class TransferPlanningTests(unittest.TestCase):
    def test_plan_lifts_then_routes_over_the_dish_clear_of_the_source_rack(self):
        model = ArmModel()
        hover, _ = plan_top_grasp_hover(model, [19.58, -4.22, 63.23, -89.95, -112.74, -70.45], SOURCE_RIM, TIP, HOVER)
        joints = hover["hover_joints_deg"]
        xyz, rotation = model.fk(np.asarray(joints))
        pose = dict(zip(("x_m", "y_m", "z_m"), xyz), **hover["tool_orientation_kortex_deg"])
        transfer = plan_transfer(model, joints, pose, SOURCE_RIM, [.340, .120, .0013], TIP, HOVER, OPTIONS)
        self.assertAlmostEqual(transfer["lift"]["dz_m"], .015, places=4)
        np.testing.assert_allclose(transfer["dispense_tip_m"], DISPENSE_TIP, atol=1e-9)
        zone = source_rack_zone(SOURCE_RIM, HOVER)
        names = [z["name"] for z in transfer["route"]["collision_zones"]["keep_above"]]
        self.assertIn("source_rack", names)
        for stage in transfer["route"]["stages"]:
            if stage.get("worst_clearance"):
                self.assertGreaterEqual(stage["worst_clearance"]["clearance_m"], -1e-9, stage["name"])
        self.assertGreater(zone["min_z_m"], SOURCE_RIM[2])


if __name__ == "__main__":
    unittest.main()
