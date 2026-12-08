"""Optional RealSense SDK RGB source for stationary calibration, RGB only.

No depth-to-color assumptions or robot commands. Factory distortion parameters
are metadata, not silently relabeled as OpenCV Brown-Conrady calibration.
"""
from __future__ import annotations

import time
import numpy as np
from .physical_camera import CONTROLS, utc_now


def open_calibration_camera(source, profile, *, backend="auto", focus=None):
    if backend == "realsense":
        if focus is not None:
            raise ValueError("RealSense RGB focus is fixed; do not pass a UVC focus value")
        return RealSenseRGBCamera(source, profile)
    from .physical_camera import PhysicalCamera
    return PhysicalCamera(source, profile, backend=backend, focus=focus)


class RealSenseRGBCamera:
    def __init__(self, source, profile):
        try:
            import pyrealsense2 as rs
        except ImportError as exc:
            raise ValueError("Install optional requirements-realsense.txt in the chosen environment before using D435") from exc
        self.rs, self.profile = rs, profile
        devices = list(rs.context().query_devices())
        serials = [d.get_info(rs.camera_info.serial_number) for d in devices]
        if source in ("auto", "", None):
            if len(serials) != 1:
                raise ValueError(f"Select the camera serial explicitly; connected RealSense devices: {serials}")
            source = serials[0]
        source = str(source)
        if source not in serials:
            raise ValueError(f"RealSense serial {source!r} not found; available: {serials}")
        self.serial = source
        self.pipeline, self.started = rs.pipeline(), False
        config = rs.config()
        config.enable_device(source)
        width, height = profile["image_size_px"]
        config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, int(profile.get("fps", 30)))
        try:
            active = self.pipeline.start(config); self.started = True
            self.device = active.get_device()
            sensor = self.device.first_color_sensor()
            # Warm up photometry, then hold this session's exposure/white balance.
            # No UVC exposure=-6 is translated into RealSense exposure units.
            for _ in range(30): self.pipeline.wait_for_frames(5000)
            for option in (rs.option.enable_auto_exposure, rs.option.enable_auto_white_balance):
                if sensor.supports(option): sensor.set_option(option, 0.)
            self.sensor = sensor
            self.intrinsics = active.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        except BaseException:
            self.close()
            raise

    def read(self):
        start = time.monotonic()
        frame = self.pipeline.wait_for_frames(5000).get_color_frame()
        received = time.monotonic()
        if not frame:
            raise ValueError("No fresh RealSense RGB frame")
        pixels = np.asanyarray(frame.get_data()).copy()
        if list(pixels.shape[1::-1]) != self.profile["image_size_px"]:
            raise ValueError("RealSense RGB mode differs from requested profile")
        return pixels, dict(frame_number=int(frame.get_frame_number()), received_utc=utc_now(),
            received_monotonic_s=received, blocking_read_s=received-start,
            sensor_timestamp_ms=float(frame.get_timestamp()), sensor_timestamp_domain=str(frame.get_frame_timestamp_domain()),
            timestamp_source="SDK frame number and sensor clock; host receipt is not exposure synchronization",
            source_freshness_verified=False, sdk_frame_counter_recorded=True)

    def metadata(self):
        rs = self.rs
        controls = {name: None for name in CONTROLS}
        for key, option in (("exposure", rs.option.exposure), ("auto_exposure", rs.option.enable_auto_exposure),
                            ("auto_white_balance", rs.option.enable_auto_white_balance),
                            ("white_balance_temperature", rs.option.white_balance)):
            if self.sensor.supports(option): controls[key] = float(self.sensor.get_option(option))
        i = self.intrinsics
        return dict(source_kind="realsense_serial", backend="REALSENSE", profile=self.profile,
                    camera_identity_source="RealSense SDK serial", serial_number=self.serial,
                    device_name=self.device.get_info(rs.camera_info.name),
                    reported_controls=controls, reported_fourcc="BGR8", reported_fps=self.profile.get("fps", 30),
                    warnings=["RGB-only stream; depth is not a calibrated tube-rim or liquid-level measurement"],
                    factory_intrinsics=dict(fx=i.fx, fy=i.fy, cx=i.ppx, cy=i.ppy,
                                            distortion_model=str(i.model), coefficients=list(i.coeffs)),
                    note="Factory intrinsics are retained as SDK metadata. The wizard fits an explicit OpenCV camera model.")

    def close(self):
        if getattr(self, "started", False):
            self.started = False
            self.pipeline.stop()
