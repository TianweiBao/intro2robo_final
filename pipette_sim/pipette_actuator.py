"""Provisional simulated pipette motor adapter, separate from arm/perception.

Volume is a calibrated stroke COMMAND. No actual tip/source/dish volume is read.
Replace this adapter with the separate motor driver when it is integrated.
"""
from __future__ import annotations

import numpy as np

from . import specs as S
from .work_observation import WorkMotionError


class SimulatedPipetteActuator:
    def __init__(self, sim, settings, on_step=None):
        self.sim, self.settings, self.on_step = sim, settings, on_step
        self.encoder_adr = int(sim.model.joint("plunger").qposadr[0])
        self.commands = []

    def _step(self):
        self.sim.step()
        if self.on_step:
            self.on_step()

    def wait(self, seconds):
        for _ in range(max(1, int(np.ceil(seconds/self.sim.control_dt)))):
            self._step()

    def command(self, target_m, speed_m_s, name):
        if not 0 <= target_m <= S.PLUNGER_BLOWOUT or not np.isfinite(speed_m_s) or speed_m_s <= 0:
            raise ValueError("Invalid pipette stroke or speed")
        initial = self.sim.plunger_target
        steps = max(1, int(np.ceil(abs(target_m-initial)/(speed_m_s*self.sim.control_dt))))
        row = dict(command=name, target_stroke_m=target_m, speed_m_s=speed_m_s, status="started")
        self.commands.append(row)
        try:
            for index in range(1, steps+1):
                self.sim.set_plunger(initial+(target_m-initial)*index/steps)
                self._step()
            for _ in range(int(self.settings["motor_settle_timeout_s"]/self.sim.control_dt)):
                if abs(self.sim.data.qpos[self.encoder_adr]-target_m) <= self.settings["motor_settle_tolerance_m"]:
                    break
                self._step()
            error = float(abs(self.sim.data.qpos[self.encoder_adr]-target_m))
            row.update(encoder_error_m=error, status="completed")
            if error > self.settings["motor_settle_tolerance_m"]:
                raise WorkMotionError("Pipette motor did not reach its commanded stroke")
        except WorkMotionError:
            row["status"] = "stopped"
            self.sim.set_arm_targets(self.sim.arm_q)
            self.sim.set_plunger(float(self.sim.data.qpos[self.encoder_adr]))
            raise

    def prepare(self, volume_ul):
        if not 0 < volume_ul <= S.PIPETTE_VOLUME_UL:
            raise ValueError("Dose must fit the calibrated simulated pipette")
        self.command(volume_ul/S.UL_PER_M_PLUNGER, self.settings["press_speed_m_s"], "press_volume_stop_in_air")

    def aspirate(self):
        self.command(0., self.settings["aspirate_speed_m_s"], "aspirate_release")

    def blowout(self):
        self.command(S.PLUNGER_BLOWOUT, self.settings["blowout_speed_m_s"], "dispense_and_blowout")

    def reset_in_air(self):
        self.command(0., self.settings["press_speed_m_s"], "reset_after_withdrawal")
