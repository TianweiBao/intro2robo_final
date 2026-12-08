"""Backend-neutral proof-of-concept sequence and source aspiration cycle.

No camera, robot SDK or simulator imports. Backends supply observations/actions;
the same supervisor runs the MuJoCo rehearsal and the physical apparatus.
"""
from __future__ import annotations

import numpy as np


def source_cycle(motor, *, insert, withdraw, phase, dwell_s, dry=False):
    """Shared prepare-in-air / insert / aspirate / withdraw ordering."""
    phase("prepare_pipette_in_air")
    if not dry:
        motor.prepare()
    phase("insert_usable_tip")
    insert()
    phase("aspirate_motor_command" if not dry else "dry_insertion_dwell")
    if not dry:
        motor.aspirate()
    motor.wait(dwell_s)
    phase("withdraw_source")
    withdraw()


def run_proof(backend, *, color="red", stop_after="aligned", wet=False, on_phase=None):
    """One run; any failed observation/action prevents subsequent phases."""
    if color not in ("red", "green", "blue"):
        raise ValueError("Unsupported requested color")
    if stop_after not in ("prepared", "work", "aligned", "cycle"):
        raise ValueError("Unknown proof stopping point")
    if wet and stop_after != "cycle":
        raise ValueError("Wet operation requires the complete source cycle")
    report = {"status": "running", "color": color, "wet": wet, "phases": [],
              "scope": "find_align_aspirate_withdraw; dish dispensing excluded"}

    def phase(name):
        report["phases"].append(name)
        if on_phase:
            on_phase(name)
    try:
        phase("locate_rack")
        backend.locate()
        phase("prepare_robot_pose")
        backend.prepare()
        if stop_after == "prepared":
            report["status"] = "prepared"
            return report
        phase("approach_work")
        backend.approach()
        if stop_after == "work":
            report["status"] = "reached_work"
            return report
        phase("search_and_align_requested_color")
        backend.search_align(color)
        phase("verify_source_rgb")
        backend.verify_source()
        if stop_after == "aligned":
            report["status"] = "aligned"
            return report
        source_cycle(backend.motor, insert=backend.insert, withdraw=backend.withdraw,
                     phase=phase, dwell_s=backend.dwell_s, dry=not wet)
        report["status"] = "aspiration_cycle_completed" if wet else "dry_cycle_completed"
        return report
    except BaseException:
        # No automatic sideways escape/withdrawal on an unknown failure.
        # Motor stop is independent of whether the robot stop succeeds.
        try:
            backend.stop()
        finally:
            backend.motor.stop()
        raise


def associate_opening(tool_xy, centroid, reference_px, matrix, offset_hint, opening_tool_xy,
                      gate_m=.020):
    """Use the wrist map and coarse mount hint to associate a color to a slot.

    This hint never supplies the final pipette target. Final target geometry is
    the side-camera rack pose plus the paired rim teach, at fixed orientation.
    """
    estimated = (np.asarray(tool_xy, float) + np.asarray(matrix) @
                 (np.asarray(reference_px)-np.asarray(centroid)) + np.asarray(offset_hint))
    points = np.asarray(opening_tool_xy, float)
    if (points.shape != (4, 2) or not np.isfinite(points).all()
            or estimated.shape != (2,) or not np.isfinite(estimated).all()):
        raise ValueError("Invalid opening-association inputs")
    distances = np.linalg.norm(points-estimated, axis=1)
    order = np.argsort(distances)
    if distances[order[0]] > gate_m or distances[order[1]]-distances[order[0]] < .010:
        raise ValueError("Color region cannot be associated uniquely with a rack opening")
    return int(order[0]), float(distances[order[0]])
