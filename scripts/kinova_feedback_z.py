"""Measured-Z feedback using short base-frame velocity pulses and explicit stops.

TwistCommand.duration is not relied on: Kortex documents it as unimplemented.
Each pulse has a normal stop plus an independent host watchdog stop. Host/network
failures are not hardware safety functions; use the physical stop if needed.
"""
from __future__ import annotations

import math
import statistics
import threading
import time

# Disabled after sustained physical shaking was reported during hardware trials.
# Keep offline controller tests available; do not expose an execution override.
PULSE_JOG_ENABLED = False


def settled_pose(read_pose, check_pose, *, clock=time.monotonic, pause=time.sleep,
                 min_wait_s=1.0, window_s=.8, timeout_s=8.0, on_sample=None,
                 position_range_m=.00015, angle_range_deg=.10, require_stillness=True):
    """Require a quiet time window; a single position sample cannot pass."""
    started = clock()
    samples = []
    while clock() - started <= timeout_s:
        pose = read_pose()
        now = clock()
        if on_sample:
            on_sample(now - started, pose)
        if not pose or not all(math.isfinite(v) for v in pose.values()):
            raise ValueError("Pose telemetry contains invalid numbers")
        # Keep the lateral/orientation guard active during settling as well.
        check_pose(pose)
        samples.append((now, pose))
        while len(samples) > 1 and samples[1][0] <= now - window_s:
            samples.pop(0)
        if now - started >= min_wait_s and len(samples) >= 5 and now - samples[0][0] >= window_s - 1e-6:
            stable = True
            for key in (pose if require_stillness else ()):
                values = [p[key] for _, p in samples]
                angular = key.startswith("theta_")
                if angular:
                    first = values[0]
                    values = [first + (v - first + 180) % 360 - 180 for v in values]
                limit = angle_range_deg if angular else position_range_m
                if max(values) - min(values) > limit:
                    stable = False
                    break
                # A small range alone can accept slow, monotonic relaxation.
                times = [t - samples[0][0] for t, _ in samples]
                mean_t, mean_v = statistics.mean(times), statistics.mean(values)
                denominator = sum((t - mean_t) ** 2 for t in times)
                slope = sum((t - mean_t) * (v - mean_v)
                            for t, v in zip(times, values)) / denominator
                slope_limit = .03 if angular else .00003
                if abs(slope) > slope_limit:
                    stable = False
                    break
            if stable:
                result = {}
                for key in pose:
                    values = [p[key] for _, p in samples]
                    if key.startswith("theta_"):
                        first = values[0]
                        values = [first + (v - first + 180) % 360 - 180 for v in values]
                    result[key] = float(statistics.median(values))
                return result
        pause(.10)
    raise TimeoutError(f"Pose did not settle within {timeout_s:g} s; no further pulse sent")


def pulse_velocity(base, velocity_m_s, pulse_s=0.12):
    if not PULSE_JOG_ENABLED:
        raise RuntimeError("Pulse Z jog disabled after physical oscillation; no velocity command sent")
    from kortex_api import RouterClient
    from kortex_api.autogen.messages import Base_pb2, Common_pb2

    options = RouterClient.RouterClientSendOptions()
    options.timeout_ms = 500
    errors = []

    def stop():
        try:
            base.Stop(options=options)
        except Exception as exc:
            errors.append(exc)

    command = Base_pb2.TwistCommand()
    command.reference_frame = Common_pb2.CARTESIAN_REFERENCE_FRAME_BASE
    command.duration = 0
    command.twist.linear_z = velocity_m_s
    watchdog = threading.Timer(0.5, stop)
    watchdog.daemon = True
    watchdog.start()
    try:
        base.SendTwistCommand(command, options=options)
        time.sleep(pulse_s)
    finally:
        stop()
        watchdog.cancel()
        watchdog.join(timeout=1.0)
        if watchdog.is_alive() or errors:
            raise RuntimeError("Velocity stop did not complete reliably; use physical stop")


def feedback_z(read_pose, pulse, target_z, check_pose, *, clock=time.monotonic,
               pause=time.sleep, on_sample=None, on_settle_sample=None, on_status=None):
    """pulse must stop before returning; telemetry is read only while stopped."""
    def settle(phase):
        callback = None if on_settle_sample is None else lambda elapsed, p: on_settle_sample(phase, elapsed, p)
        return settled_pose(read_pose, check_pose, clock=clock, pause=pause, on_sample=callback)

    current = settle("before_motion")
    distance = target_z - current["z_m"]
    if not math.isfinite(distance) or abs(distance) > .030001:
        raise ValueError("Feedback Z target must be finite and within 30 mm")
    direction = 1.0 if distance >= 0 else -1.0
    origin_z = current["z_m"]
    reverse_count = 0
    best_progress = 0.0
    stagnant_count = 0
    started = clock()
    # Settling now dominates runtime. Allow for stopped observation windows,
    # rather than treating those quiet periods as failed motion progress.
    expected_pulses = math.ceil(abs(distance) / (.0005 * .12)) + 4
    deadline = started + max(30.0, expected_pulses * 8.5)
    for count in range(500):
        error = target_z - current["z_m"]
        if on_sample:
            on_sample(count, current, error)
        if direction * error <= .00015:
            if direction * error < -.0005:
                raise ValueError("Measured Z passed target by more than 0.5 mm")
            final = settle("final_verification")
            if abs(final["z_m"] - target_z) > .0005:
                raise ValueError("Final measured Z is over 0.5 mm from target")
            return final
        if clock() > deadline:
            raise TimeoutError("Measured-Z feedback did not reach target")
        speed = direction * (.0005 if abs(error) < .0005 else .0008)
        before = current
        pulse(speed)
        current = settle(f"after_pulse_{count}")
        displacement = direction * (current["z_m"] - before["z_m"])
        if abs(current["z_m"] - before["z_m"]) > .0006:
            raise ValueError("One velocity pulse moved Z by over 0.6 mm")
        if displacement < -.00015:
            if on_status:
                on_status(f"Pulse {count}: {abs(displacement)*1000:.3f} mm reverse rebound; rechecking while stopped")
            # No new command while evaluating this rebound.
            current = settle(f"rebound_recheck_{count}")
            displacement = direction * (current["z_m"] - before["z_m"])
        if abs(current["z_m"] - before["z_m"]) > .0006:
            raise ValueError("One velocity pulse moved Z by over 0.6 mm")
        progress = direction * (current["z_m"] - origin_z)
        if progress < -.0006:
            raise ValueError("Cumulative reverse motion exceeded 0.6 mm; stopped")
        if displacement < -.00015:
            reverse_count += 1
            if reverse_count >= 3:
                raise ValueError("Sustained reverse response across three settled pulses; stopped")
            if on_status:
                on_status(f"Bounded retry {reverse_count}/2; target remains unchanged")
        elif displacement > .00005:
            reverse_count = 0
        if progress > best_progress + .0001:
            best_progress = progress
            stagnant_count = 0
        else:
            stagnant_count += 1
        if stagnant_count >= 9:
            raise ValueError("No sustained measured Z progress across nine pulses; stopped")
    raise TimeoutError("Measured-Z feedback pulse limit reached")
