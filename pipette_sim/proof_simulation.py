"""MuJoCo backend for the same proof supervisor used by the real apparatus."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .sim import PipetteSim
from .randomization import randomize, RandomizationConfig
from .object_frames import load_object_frames
from .labware_pose import estimate_labware
from .work_observation import fixture_estimates, load_work_settings, plan_work_trajectory, execute_work_trajectory, work_goal
from .color_alignment import align_over_color, observe_ring, _vertical_target
from .color_targeting import load_alignment_settings
from .sensor_transfer import load_transfer_settings
from .pipette_actuator import SimulatedPipetteActuator
from .transfer_motion import insertion_collision_model
from .vision_config import load_vision_config, SIM_CONFIG_PATH
from scripts.build_vision_geometry import export_calibration


class SimulationProofBackend:
    def __init__(self, output, *, color="red", seed=40, insertion_depth_m=.020):
        self.output, self.color = Path(output), color
        self.sim = PipetteSim()
        self.work_settings, self.alignment_settings = load_work_settings(), load_alignment_settings()
        self.settings, self.geometry = load_transfer_settings(), load_object_frames()
        self.depth = self.settings["insertion_depth_m"]
        self.physical_depth = insertion_depth_m
        self.calibration, self.vision = export_calibration(), load_vision_config(SIM_CONFIG_PATH)
        # Retain the existing virtual tube/liquid geometry and its 62 mm source
        # depth. The physical backend has a separate 20 mm limit. This rehearsal
        # tests shared decisions/ordering, not physical mounting or liquid depth.
        randomize(self.sim, np.random.default_rng(seed), RandomizationConfig(
            labware_xy=.02, labware_yaw_deg=10., color_jitter=0., liquid_color_jitter=0.,
            light_scale=(1., 1.), light_pos_jitter=0., side_cam_pos=0., side_cam_rot_deg=0.,
            wrist_cam_pos=0., wrist_cam_rot_deg=0., fovy_jitter_deg=0.), target_color=color)
        self.actions, self.alignment = [], None
        self.dwell_s = self.settings["liquid_dwell_s"]
        motor = SimulatedPipetteActuator(self.sim, self.settings)
        backend = self
        class Motor:
            commands = motor.commands
            def prepare(self): motor.prepare(backend.settings["volume_ul"])
            def aspirate(self): motor.aspirate()
            def wait(self, seconds): motor.wait(seconds)
            def stop(self): backend.sim.set_plunger(float(backend.sim.data.qpos[motor.encoder_adr]))
        self.motor = Motor()

    def locate(self):
        rgb = self.sim.render("side", *self.calibration["image_size_px"])
        prediction = estimate_labware(rgb, self.calibration, self.geometry)
        self.rack, self.dish = fixture_estimates(prediction)
        self.rack_level = np.asarray(work_goal(self.rack, self.work_settings)["T_base_from_rack_level"])
        cv2.imwrite(str(self.output / "initial_side.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    def prepare(self):
        # MuJoCo reset supplies its model's ready configuration. The physical
        # backend instead prepares the actual, differently mounted tool.
        self.actions.append({"phase": "prepare", "source": "simulation_ready_configuration"})

    def approach(self):
        trajectory = plan_work_trajectory(self.geometry, self.rack, self.dish,
                                          self.sim.data.qpos.copy(), self.work_settings, self.sim.control_dt)
        self.actions.append(execute_work_trajectory(self.sim, trajectory, self.work_settings))

    def search_align(self, color):
        self.alignment = align_over_color(self.sim, color=color, rack_pose=self.rack, dish_pose=self.dish,
                                         geometry=self.geometry, work_settings=self.work_settings,
                                         settings=self.alignment_settings, vision=self.vision,
                                         output_dir=self.output / "alignment")
        if self.alignment["status"] != "aligned_over_color":
            raise RuntimeError(self.alignment.get("reason", "Simulation alignment failed"))
        self.source = self.alignment["final_target"]

    def verify_source(self):
        rgb, result = observe_ring(self.sim, self.color, self.rack_level,
                                   self.work_settings["modeled_rim_above_rack_m"], self.vision, self.alignment_settings)
        if not result["valid"] or result["selected"]["nearest_opening"] != self.source["nearest_opening"]:
            raise RuntimeError("Fresh simulation source verification failed")

    def _vertical(self, position, name):
        def factory(geometry, rack, dish, padding, qpos):
            return insertion_collision_model(geometry, rack, dish, padding, qpos,
                source_center_base_m=self.source["position_base_m"], source_opening=self.source["nearest_opening"])
        trajectory = plan_work_trajectory(self.geometry, self.rack_level, self.dish, self.sim.data.qpos.copy(),
            self.work_settings, self.sim.control_dt, T_base_from_tcp_target=_vertical_target(position),
            goal_name=name, path_mode="vertical", collision_model_factory=factory)
        self.actions.append(execute_work_trajectory(self.sim, trajectory, self.work_settings))

    def insert(self):
        self._vertical(np.asarray(self.source["position_base_m"])-[0, 0, self.depth], "proof_insert")

    def withdraw(self):
        self._vertical(np.asarray(self.source["position_base_m"])+[0, 0, self.alignment_settings["hover_clearance_m"]], "proof_withdraw")

    def stop(self):
        self.sim.set_arm_targets(self.sim.arm_q)

    def evaluation(self):
        from dataclasses import asdict
        return {"scope": "simulation_only_evaluation", "events": asdict(self.sim.events),
                "tip_volume_ul": self.sim.tip_volume,
                "simulated_insertion_depth_m": self.depth,
                "physical_insertion_depth_m": self.physical_depth,
                "scope_limit": "shared sequence rehearsal; geometry and liquid depth are backend-specific"}

    def close(self):
        self.sim.close()
