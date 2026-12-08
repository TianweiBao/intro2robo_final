"""Read-only OpenCV sources and explicit physical-camera profiles. No robot API.

Source can be a webcam index, a video path, or an explicitly supplied network URL.
OpenCV cannot reliably verify USB serials or network exposure timestamps: device
identity is user-declared; timestamps below describe host receipt, never exposure.
"""
from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

CONTROLS = dict(autofocus=cv2.CAP_PROP_AUTOFOCUS, focus=cv2.CAP_PROP_FOCUS,
                exposure=cv2.CAP_PROP_EXPOSURE, auto_exposure=cv2.CAP_PROP_AUTO_EXPOSURE,
                auto_white_balance=cv2.CAP_PROP_AUTO_WB,
                white_balance_temperature=cv2.CAP_PROP_WB_TEMPERATURE, zoom=cv2.CAP_PROP_ZOOM)
BACKENDS = dict(auto=cv2.CAP_ANY, dshow=cv2.CAP_DSHOW, msmf=cv2.CAP_MSMF,
                v4l2=cv2.CAP_V4L2, ffmpeg=cv2.CAP_FFMPEG)


def autofocus_enabled(value, backend=None):
    """Interpret autofocus readback, including DirectShow mode flags.

    DirectShow IAMCameraControl reports 1 for automatic and 2 for manual mode.
    Other OpenCV backends normally expose CAP_PROP_AUTOFOCUS as a boolean.
    Negative values are unsupported/unknown rather than evidence of autofocus.
    """
    if value is None or not np.isfinite(value) or value < 0:
        return False
    if str(backend).upper() == 'DSHOW':
        return bool(int(round(value)) & 0x1)
    return value > .5


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def load_profile(path):
    profile = json.loads(Path(path).read_text(encoding='utf-8'))
    size = profile.get('image_size_px', [])
    if (profile.get('schema_version') != 1 or profile.get('camera') not in ('side', 'wrist', 'overhead')
            or not profile.get('device_label') or not profile.get('model')
            or len(size) != 2 or any(type(n) is not int or n <= 0 for n in size)):
        raise ValueError('Profile requires camera role, device label/model and positive [width,height]')
    for key, value in profile.get('controls', {}).items():
        if key not in CONTROLS or not np.isfinite(value):
            raise ValueError(f'Unsupported/nonfinite camera control: {key}')
    fourcc = profile.get('fourcc')
    if fourcc is not None and (not isinstance(fourcc, str) or len(fourcc) != 4
                               or not fourcc.isascii() or not fourcc.isprintable()):
        raise ValueError('Profile fourcc must be exactly four printable ASCII characters')
    fps = profile.get('fps')
    if fps is not None and (isinstance(fps, bool) or not isinstance(fps, (int, float))
                            or not np.isfinite(fps) or fps <= 0):
        raise ValueError('Profile fps must be finite and positive')
    return profile


def source_arguments(parser, *, required=True, allow_realsense=False):
    source = parser.add_mutually_exclusive_group(required=required)
    source.add_argument('--source', help='USB index, video file, or confirmed local video URL')
    source.add_argument('--source-env', help='environment variable containing a stream URL (not saved in reports)')
    parser.add_argument('--backend', choices=list(BACKENDS)+(['realsense'] if allow_realsense else []), default='auto')
    parser.add_argument('--focus', type=float, help='driver-specific manual focus value; requires autofocus off')


def resolve_source(args):
    value = os.environ.get(args.source_env) if args.source_env else args.source
    if not value:
        raise ValueError('Source missing or source environment variable is empty')
    if getattr(args, 'backend', None) == 'realsense':
        return value  # SDK serials are identifiers, including any leading zeros.
    return int(value) if value.isdecimal() else value


class PhysicalCamera:
    def __init__(self, source, profile, *, backend='auto', focus=None):
        self.profile = profile
        network = isinstance(source, str) and '://' in source
        if network:
            if backend not in ('auto', 'ffmpeg'):
                raise ValueError('Network streams require auto/ffmpeg backend for bounded open/read timeouts')
            self.capture = cv2.VideoCapture(source, cv2.CAP_FFMPEG,
                [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000])
        else:
            self.capture = cv2.VideoCapture(source, BACKENDS[backend])
        if not self.capture.isOpened():
            self.capture.release()
            raise ValueError('Cannot open source. Check device index or verify local stream playback; no URL is guessed.')
        self.stream_requests = {}
        width, height = profile['image_size_px']
        # DirectShow renegotiates the stream after every setter. Request height
        # before width so a 640x480 default does not transiently become an
        # unsupported 1280x480 mode; apply the transport format only after the
        # complete image size is established. Some C920/USB-port combinations
        # otherwise block indefinitely in the width setter.
        self.stream_requests['height'] = dict(requested=height,
            setter_returned_success=bool(self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)))
        self.stream_requests['width'] = dict(requested=width,
            setter_returned_success=bool(self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)))
        if profile.get('fourcc') is not None:
            value = cv2.VideoWriter_fourcc(*profile['fourcc'])
            self.stream_requests['fourcc'] = dict(requested=profile['fourcc'],
                setter_returned_success=bool(self.capture.set(cv2.CAP_PROP_FOURCC, value)))
        if profile.get('fps') is not None:
            self.stream_requests['fps'] = dict(requested=float(profile['fps']),
                setter_returned_success=bool(self.capture.set(cv2.CAP_PROP_FPS, profile['fps'])))
        requested = dict(profile.get('controls', {}))
        if focus is not None:
            if not np.isfinite(focus):
                self.capture.release()
                raise ValueError('Focus must be finite')
            requested.update(autofocus=0, focus=float(focus))
        self.control_requests = {name: dict(requested=float(value),
             setter_returned_success=bool(self.capture.set(CONTROLS[name], value))) for name, value in requested.items()}
        self.source_kind = ('webcam_index' if isinstance(source, int) else 'network_stream' if '://' in source else 'video_file')
        self.frame_number = 0

    def read(self):
        started = time.monotonic()
        ok, bgr = self.capture.read()
        received = time.monotonic()
        if not ok or bgr is None:
            raise ValueError('Source ended or frame read failed; no previous frame is reused')
        if list(bgr.shape[1::-1]) != self.profile['image_size_px']:
            raise ValueError(f'Actual image size {list(bgr.shape[1::-1])} differs from profile {self.profile["image_size_px"]}; update profile and recapture, never resize silently')
        if bgr.ndim != 3 or bgr.shape[2] != 3 or bgr.dtype != np.uint8:
            raise ValueError('Expected decoded uint8 BGR frames')
        self.frame_number += 1
        return bgr, dict(frame_number=self.frame_number, received_utc=utc_now(),
            received_monotonic_s=received, blocking_read_s=received-started,
            timestamp_source='host_receive_not_sensor_exposure', source_freshness_verified=False)

    def metadata(self):
        controls = {}
        for name, prop in CONTROLS.items():
            value = float(self.capture.get(prop))
            controls[name] = value if np.isfinite(value) else None
        fps = float(self.capture.get(cv2.CAP_PROP_FPS))
        fourcc_raw = float(self.capture.get(cv2.CAP_PROP_FOURCC))
        fourcc = None
        if np.isfinite(fourcc_raw) and fourcc_raw >= 0:
            fourcc_number = int(round(fourcc_raw))
            candidate = ''.join(chr((fourcc_number >> (8 * index)) & 0xff) for index in range(4))
            fourcc = candidate if candidate.isprintable() else None
        warnings = [f'{key}: control setter returned failure; confirm settings through the driver/app'
                    for key, request in self.control_requests.items() if not request['setter_returned_success']]
        warnings.extend(f'{key}: stream-mode setter returned failure; confirm the actual mode'
                        for key, request in self.stream_requests.items() if not request['setter_returned_success'])
        if self.profile.get('fourcc') and fourcc and fourcc != self.profile['fourcc']:
            warnings.append(f'FOURCC readback {fourcc} differs from requested {self.profile["fourcc"]}; '
                            'backend readback can describe the decoded transport, so verify the enumerated device mode')
        if self.profile.get('fps') and np.isfinite(fps) and abs(fps - self.profile['fps']) > .5:
            warnings.append(f'FPS readback {fps:g} differs from requested {self.profile["fps"]:g}')
        backend = self.capture.getBackendName()
        if autofocus_enabled(controls.get('autofocus'), backend):
            warnings.append('Autofocus reports enabled: lock it before calibration/use')
        return dict(source_kind=self.source_kind, backend=backend,
                    camera_identity_source='user_selected_profile; serial not independently verified',
                    profile=self.profile, stream_requests=self.stream_requests,
                    control_requests=self.control_requests, reported_controls=controls,
                    reported_fourcc=fourcc, reported_fps=fps if np.isfinite(fps) else None,
                    warnings=warnings,
                    note='Control readbacks depend on backend; zero may mean unsupported. Network buffering/exposure age cannot be established here. Source URL/credentials are not recorded.')

    def close(self):
        self.capture.release()


def validate_session_match(calibration, profile, camera_metadata=None):
    """Refuse simulation calibration, wrong roles/modes, and known focus changes."""
    if calibration.get('scope') != 'physical_intrinsics':
        raise ValueError('This executable requires physical_intrinsics calibration, never simulation calibration')
    if calibration.get('distortion_model') != 'opencv_brown_conrady_5' or len(calibration.get('distortion_coefficients', [])) != 5:
        raise ValueError('Unsupported distortion model: require the declared OpenCV 5-coefficient pinhole fit')
    saved = calibration.get('device_profile', {})
    for key in ('camera', 'device_label', 'model', 'image_size_px', 'stream_description', 'fourcc', 'fps'):
        if saved.get(key) != profile.get(key):
            raise ValueError(f'Calibration/profile mismatch: {key}')
    if any(calibration.get(key) is not None for key in
           ('T_base_from_camera', 'T_base_from_side_camera', 'T_base_from_wrist_camera', 'T_base_from_overhead_camera')):
        raise ValueError('Stationary camera-frame validation expects no robot-base calibration')
    if camera_metadata:
        saved_serial = calibration.get('capture_metadata', {}).get('serial_number')
        actual_serial = camera_metadata.get('serial_number')
        if saved_serial and actual_serial and saved_serial != actual_serial:
            raise ValueError('Camera SDK serial differs from the intrinsic calibration device')
        old = calibration.get('capture_metadata', {}).get('reported_controls', {})
        new = camera_metadata['reported_controls']
        for key in ('autofocus', 'focus', 'zoom'):
            # Readbacks alone cannot prove lock, but a reported change invalidates
            # the mode match. Unsupported values must be checked outside OpenCV.
            if old.get(key) is not None and new.get(key) is not None and abs(old[key]-new[key]) > .5:
                raise ValueError(f'Camera {key} differs from calibration capture; restore settings or recalibrate')
