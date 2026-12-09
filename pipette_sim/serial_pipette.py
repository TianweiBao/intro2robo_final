"""Pipette motor adapters.

SerialPipette: acknowledged independent phases (servo_reader_poc.ino).
LegacyCyclePipette: the existing servo_reader.ino full press/release cycle.
"""
from __future__ import annotations

import time


class SerialPipette:
    protocol = "PIPETTE_POC_V1"

    def __init__(self, connection, *, pause=time.sleep, clock=time.monotonic, monitor=lambda: None):
        self.connection, self.pause, self.clock, self.monitor = connection, pause, clock, monitor
        self.sequence = 0
        self.commands = []
        self.identified = False
        self.command("HELLO")
        self.identified = True

    def command(self, verb, timeout_s=8.):
        if verb not in ("HELLO", "PREPARE", "ASPIRATE", "DISPENSE", "RESET", "STOP"):
            raise ValueError("Unsupported pipette operation")
        if verb == "HELLO":
            # No digit '1': the legacy sketch treats that character as a cycle.
            self.connection.write(b"HELLO\n")
            deadline = self.clock()+timeout_s
            while self.clock() < deadline:
                self.monitor()
                line = self.connection.readline().decode("ascii", errors="replace").strip()
                if line == f"OK HELLO {self.protocol}":
                    return line
            raise TimeoutError("Pipette identification failed; upload servo_reader_poc before wet operation")
        if not self.identified:
            raise RuntimeError("Pipette firmware must be identified before movement")
        self.sequence += 1
        identifier = self.sequence
        request = f"{identifier} {verb}\n".encode("ascii")
        self.commands.append({"id": identifier, "operation": verb, "status": "sent"})
        # Never automatically retry a physical operation after a missing reply.
        self.connection.write(request)
        deadline = self.clock()+timeout_s
        while self.clock() < deadline:
            self.monitor()
            line = self.connection.readline().decode("ascii", errors="replace").strip()
            parts = line.split()
            if len(parts) < 3 or parts[1] != str(identifier):
                continue
            if parts[0] == "ERR":
                raise RuntimeError(f"Pipette refused {verb}: {line}")
            if parts[:3] != ["OK", str(identifier), verb]:
                raise RuntimeError(f"Unexpected pipette acknowledgement: {line}")
            if verb == "HELLO" and (len(parts) != 4 or parts[3] != self.protocol):
                raise RuntimeError("Wrong pipette firmware; upload servo_reader_poc first")
            self.commands[-1].update(status="acknowledged", reply=line)
            return line
        raise TimeoutError(f"No acknowledgement for {verb}; no automatic retry")

    def prepare(self):
        self.command("PREPARE")

    def aspirate(self):
        self.command("ASPIRATE")

    def dispense(self):
        self.command("DISPENSE")

    def reset(self):
        self.command("RESET")

    def wait(self, seconds):
        deadline = self.clock()+seconds
        while self.clock() < deadline:
            self.monitor()
            self.pause(min(.05, max(0., deadline-self.clock())))

    def stop(self):
        if self.identified:
            # Do not let a failing vision monitor prevent the independent stop.
            monitor = self.monitor
            self.monitor = lambda: None
            try:
                self.command("STOP", timeout_s=2.)
            finally:
                self.monitor = monitor

    def close(self):
        self.connection.close()


class LegacyCyclePipette:
    """Adapter for the existing servo_reader.ino: '1' -> press, release, "Cycle complete".

    That firmware cannot hold a pressed plunger, so PREPARE cannot happen in air.
    Instead prepare() runs one complete in-air cycle (confirms the firmware
    acknowledges before anything is inserted) and aspirate() runs one cycle
    while inserted: press expels air into the liquid, release draws liquid in.
    This is a limited proof of concept, not controlled-volume pipetting.
    The legacy firmware has no stop command: a started cycle always finishes.
    """
    protocol = "LEGACY_SERVO_READER_CYCLE"
    reply = "Cycle complete"

    def __init__(self, connection, *, pause=time.sleep, clock=time.monotonic, monitor=lambda: None,
                 cycle_timeout_s=12.):
        # Nominal cycle: 2 x (280 steps x 10 ms) + 2 x 500 ms dwell ~= 6.6 s.
        self.connection, self.pause, self.clock, self.monitor = connection, pause, clock, monitor
        self.cycle_timeout_s = cycle_timeout_s
        self.sequence = 0
        self.commands = []

    def cycle(self, purpose):
        self.sequence += 1
        record = {"id": self.sequence, "operation": "CYCLE", "purpose": purpose, "status": "sent"}
        self.commands.append(record)
        self.connection.reset_input_buffer()
        # Exactly one '1' byte; never retried, since a retry would repeat a physical cycle.
        self.connection.write(b"1")
        started = self.clock()
        deadline = started+self.cycle_timeout_s
        while self.clock() < deadline:
            self.monitor()
            line = self.connection.readline().decode("ascii", errors="replace").strip()
            if line == self.reply:
                record.update(status="acknowledged", reply=line, elapsed_s=round(self.clock()-started, 3))
                return line
        record["status"] = "timeout"
        raise TimeoutError(f"No '{self.reply}' within {self.cycle_timeout_s:.0f} s for {purpose}; "
                           "check COM port and that servo_reader.ino is uploaded. No automatic retry.")

    def prepare(self):
        self.cycle("in_air_check")

    def aspirate(self):
        self.cycle("inserted_press_release")

    def wait(self, seconds):
        deadline = self.clock()+seconds
        while self.clock() < deadline:
            self.monitor()
            self.pause(min(.05, max(0., deadline-self.clock())))

    def stop(self):
        pass  # No stop command exists in servo_reader.ino.

    def close(self):
        self.connection.close()


class DryPipette:
    def __init__(self, wait=time.sleep):
        self.wait = wait
        self.commands = []
    def stop(self):
        pass


class DryActuator:
    """No serial port and no pipette command: each phase is a timed wait.

    Lets the robot side of an approved cycle (insert -> dwell -> withdraw) run
    without the Nano. protocol mirrors the configured firmware so the cycle's
    sequencing is unchanged; every record is marked dry.
    """

    def __init__(self, protocol, *, stroke_s=2.8, pause=time.sleep, clock=time.monotonic, monitor=lambda: None):
        self.protocol, self.stroke_s = protocol, stroke_s
        self.pause, self.clock, self.monitor = pause, clock, monitor
        self.commands = []

    def _phase(self, name):
        self.commands.append({"operation": name, "status": "dry_no_command_sent", "waited_s": self.stroke_s})
        self.wait(self.stroke_s)

    def prepare(self):
        self._phase("PREPARE")

    def aspirate(self):
        self._phase("ASPIRATE")

    def dispense(self):
        self._phase("DISPENSE")

    def reset(self):
        self._phase("RESET")

    def wait(self, seconds):
        deadline = self.clock()+seconds
        while self.clock() < deadline:
            self.monitor()
            self.pause(min(.05, max(0., deadline-self.clock())))

    def stop(self):
        pass

    def close(self):
        pass

