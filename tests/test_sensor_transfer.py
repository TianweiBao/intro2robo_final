"""RGB-only transfer orchestration, motor separation, no online fixture truth."""
from contextlib import ExitStack
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from pipette_sim import specs as S
from pipette_sim.object_frames import load_object_frames
from pipette_sim.pipette_actuator import SimulatedPipetteActuator
from pipette_sim.sensor_transfer import load_transfer_settings, run_sensor_transfer
from pipette_sim.sim import PipetteSim
from pipette_sim.transfer_motion import insertion_collision_model
from pipette_sim.transforms import make_transform_matrix
from pipette_sim.work_observation import WorkMotionError, load_work_settings
from scripts.move_to_work import run


class OnlineRobotOnly:
    """Forbid truth access in online transfer; bound physics methods stay real."""
    forbidden = {"source_tube", "tip_volume", "tip_rgb", "tube_colors", "tube_slots", "containers", "container_frame",
                 "rim_z", "surface_z", "events", "contacts", "state", "container_at"}

    def __init__(self, sim):
        self.sim = sim

    def __getattr__(self, name):
        if name in self.forbidden:
            raise AssertionError(f"Online policy read privileged {name}")
        return getattr(self.sim, name)

    def render(self, camera, *args, **kwargs):
        if kwargs.get("depth") or kwargs.get("segmentation"):
            raise AssertionError("Transfer must use RGB only")
        return self.sim.render(camera, *args, **kwargs)


class SensorTransferTests(unittest.TestCase):
    def sim(self):
        sim = PipetteSim()
        self.addCleanup(sim.close)
        return sim

    def test_full_seed40_transfer_is_sensor_driven_and_scored_afterward(self):
        sim, order = self.sim(), []
        from scripts.move_to_work import evaluate_prediction as real_oracle
        def transfer(sim, **kwargs):
            result = run_sensor_transfer(OnlineRobotOnly(sim), **kwargs)
            order.append("transfer_finished")
            return result
        def oracle(*args, **kwargs):
            order.append("oracle")
            return real_oracle(*args, **kwargs)
        with tempfile.TemporaryDirectory() as directory, \
             patch("scripts.move_to_work.run_sensor_transfer", side_effect=transfer), \
             patch("scripts.move_to_work.evaluate_prediction", side_effect=oracle):
            result = run(sim, seed=40, color="blue", settings=load_work_settings(), output_dir=directory, transfer=True)
            self.assertEqual(result["status"], "transfer_commands_completed", result.get("reason"))
            self.assertEqual(result["evaluation_only"]["transfer"]["outcome"], "correct_valid")
            self.assertAlmostEqual(result["evaluation_only"]["transfer"]["dish_final_volume_ul"], 1000., places=4)
            commands = result["sensor_transfer"]["motor_commands"]
            self.assertEqual([c["command"] for c in commands], ["press_volume_stop_in_air", "aspirate_release", "dispense_and_blowout", "reset_after_withdrawal"])
            phases = [p["name"] for p in result["sensor_transfer"]["phases"]]
            self.assertLess(phases.index("withdraw_with_plunger_held"), phases.index("reset_pipette_in_air"))
            self.assertTrue(any(o["camera"] == "wrist" for o in result["sensor_transfer"]["observations"]))
            online = json.loads((Path(directory)/"transfer/sensor_transfer.json").read_text())
            self.assertNotIn("evaluation_only", online)
            self.assertNotIn("actual_volume_ul", online)
        self.assertEqual(order, ["transfer_finished", "oracle"])

    def test_insertion_geometry_uses_all_four_fixed_slots_not_occupancy(self):
        sim = self.sim()
        geometry = load_object_frames()
        rack = make_transform_matrix(translation=[.28, -.15, .185])
        dish = make_transform_matrix(translation=[.28, .15, .003])
        model, data, _ = insertion_collision_model(geometry, rack, dish, .02, sim.data.qpos.copy(),
            source_center_base_m=[.306, -.125, .190], source_opening="tube_4")
        for i in range(1, 5):
            self.assertEqual(model.geom(f"estimated_tube_{i}_wall_0").contype[0], 1)
        for gid, body_id in enumerate(model.geom_bodyid):
            if model.body(int(body_id)).name in {f"tube_{i}_body" for i in range(1, 4)}:
                self.assertEqual(model.geom_contype[gid], 0)
        self.assertEqual(model.geom("rack_top_collision_0").contype[0], 1)
        self.assertEqual(model.geom("dish_bottom").contype[0], 1)
        np.testing.assert_allclose(data.body("estimated_tube_4").xpos[:2], [.306, -.125], atol=1e-7)

    def test_plunger_adapter_has_no_volume_oracle_and_stops_on_cancel(self):
        sim, settings = self.sim(), load_transfer_settings()
        adapter = SimulatedPipetteActuator(OnlineRobotOnly(sim), settings)
        adapter.prepare(500.)
        self.assertAlmostEqual(adapter.commands[-1]["target_stroke_m"], .005)
        def stop():
            raise WorkMotionError("closed viewer")
        adapter.on_step = stop
        with self.assertRaises(WorkMotionError):
            adapter.aspirate()
        self.assertEqual(adapter.commands[-1]["status"], "stopped")

    def test_unsafe_tip_depth_rejected_by_config_before_motion(self):
        settings = load_transfer_settings()
        settings["insertion_depth_m"] = S.TIP_LENGTH
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"settings.json"
            path.write_text(json.dumps(settings))
            with self.assertRaisesRegex(ValueError, "usable tip"):
                load_transfer_settings(path)

    def test_failed_insertion_preflight_never_releases_plunger(self):
        sim = self.sim()
        from pipette_sim.color_targeting import load_alignment_settings
        from pipette_sim.vision_config import load_vision_config, SIM_CONFIG_PATH
        from scripts.build_vision_geometry import export_calibration
        with tempfile.TemporaryDirectory() as directory:
            initial = run(sim, seed=40, color="blue", settings=load_work_settings(), output_dir=directory, align_color=True)
            rack = initial["plan"]["goal"]["T_base_from_rack_raw"]
            prediction = json.loads((Path(directory)/"rgb_estimates.json").read_text())
            with patch("pipette_sim.sensor_transfer.plan_work_trajectory", side_effect=WorkMotionError("blocked insertion")):
                result = run_sensor_transfer(sim, color="blue", alignment=initial["color_alignment"], geometry=load_object_frames(),
                    rack_pose=rack, dish_pose=prediction["objects"]["dish"]["T_base_from_object"], side_calibration=export_calibration(),
                    work_settings=load_work_settings(), alignment_settings=load_alignment_settings(), settings=load_transfer_settings(),
                    vision=load_vision_config(SIM_CONFIG_PATH), output_dir=Path(directory)/"blocked")
            self.assertEqual(result["status"], "transfer_rejected")
            self.assertEqual([c["command"] for c in result["motor_commands"]], ["press_volume_stop_in_air"])
            self.assertEqual(sim.events.aspirated_ul, 0.)


if __name__ == "__main__":
    unittest.main()
