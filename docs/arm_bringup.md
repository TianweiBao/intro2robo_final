# Kinova arm bring-up

Start on the lab computer connected to the arm's network. The remote coding
environment may not have access to that network or to the lab computer's USB devices.
Use the existing `kinova` Python environment with its installed Kortex SDK.
Do not replace that environment or change the robot's network/settings to match
the remote coding environment.

1. Secure the base, inspect the attached tool and cables, clear the workspace,
   and keep an operator at the emergency stop. Resolve any temperature/fault
   warnings before motion; overheating was reported in earlier work.
2. Open the robot's known web address, `http://192.168.1.10`, on the lab PC.
   If unreachable, verify power, Ethernet connection and the lab PC's robot-facing
   network adapter. Confirm the actual controller IP before changing any settings.
3. In a terminal at the repository root, run:

   ```text
   conda activate kinova
   python scripts/arm_preflight.py --telemetry
   ```

   The preflight checks the current Python environment and controller TCP port.
   If ready, it requests the robot password interactively and reads identity,
   joints, Cartesian pose, controller state, fault registers and a short feedback
   trace. It sends no motion, gripper, mode-change or fault-clear commands.
   Reports are saved under `outputs/arm_bringup/`; the detailed SDK trace is saved
   under `outputs/kinova_hold_diagnostic_*.json`. Do not send passwords in chat.
4. Check measured joints/pose and fault registers before preparing any move.
   Record the actual tool, payload, camera mount and current scene. Old taught
   poses and calibration are not clearance evidence after a tool/mount change.
5. With operator confirmation and scene clearance, prepare one small, slow move
   from the measured pose. Review its swept path, tool clearance and joint limits
   before executing. Do not start with a saved Home action or the pipetting proof.
   Verify the stopped endpoint, then validate withdrawal/return independently.

For remote assistance, use an existing SSH connection to the lab PC or run this
workflow from that PC's VS Code session. A workspace file connection alone does
not provide access to the PC's hardware. Preserve active calibration and hardware
configuration; new setup candidates must use separate files.

Current session: after power-on, controller ports 80 and 10000 are reachable.
A separate `.venv-kinova` now contains vendor SDK 2.6.0.post3 and protobuf 3.20.0;
the SDK telemetry clients import successfully on Python 3.12. Its obsolete declared
protobuf 3.5.1 dependency fails on this Python; the compatibility replacement
produces an expected pip dependency warning. No active hardware configuration changed.

For this Linux session, use:

```text
.venv-kinova/bin/python scripts/arm_preflight.py --telemetry
```

TCP connectivity, SDK imports and authenticated telemetry are validated. Network
access requires leaving the coding sandbox. User authorized the factory login.

One physical empty-gripper trial was executed after operator readiness confirmation:
`check_finite_z_move.py --up-mm 3 --execute`, using 5 mm/s. It measured +2.069 mm
instead of +3 mm, with 0.151 mm XY drift, failing the existing endpoint tolerance.
No correction or return followed. Subsequent feedback showed zero base/joint faults
and a roughly 0.916 mm commanded/measured position gap. Diagnose tracking/controller
configuration before continuing movement tests. See the living handover for evidence.
