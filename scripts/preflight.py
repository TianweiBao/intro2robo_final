"""Preflight: refuse a hardware run unless the physical setup matches the configuration.

Sends NO robot motion. It may open the pipette serial port, which resets the Nano.
It actuates the pipette only with --cycle-pipette plus a typed confirmation.

Checks (see docs/PROJECTJESUS.md step 6):
  config   setup sheet complete; proof camera indices match the cameras found by name
  robot    reachable, 6-DOF, SINGLE_LEVEL_SERVOING, arm state, faults, temperatures,
           Kortex tool transform/payload equal the measured values
  cameras  each camera found by DirectShow NAME/USB id, opens at its profile size,
           and produces a non-blank image
  fiducial a fixed bench ArUco tag is where it was when the calibration was validated
           (catches a bumped side camera)
  pipette  serial port present; poc firmware answers HELLO
  tip      operator jogs the tip onto the pivot point; the tool pose must match it
           (catches a slipped tool or a wrong Kortex tool transform)

  python scripts/preflight.py --list-devices
  python scripts/preflight.py --record-fiducial      # once, right after validating calibration
  python scripts/preflight.py                        # before every hardware run
Exit code: 0 READY, 1 a check FAILED, 2 incomplete (a check was skipped).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import getpass
import glob
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

PASS, WARN, FAIL, SKIP = "PASS", "WARN", "FAIL", "SKIP"
SECTIONS = ("config", "robot", "cameras", "fiducial", "pipette", "tip")


class Report:
    def __init__(self):
        self.checks = []

    def add(self, section, name, status, detail="", **data):
        self.checks.append(dict(section=section, name=name, status=status, detail=detail, **data))
        mark = {PASS: "ok  ", WARN: "warn", FAIL: "FAIL", SKIP: "skip"}[status]
        print(f"  [{mark}] {section:8s} {name}" + (f": {detail}" if detail else ""), flush=True)

    def verdict(self):
        statuses = {c["status"] for c in self.checks}
        if FAIL in statuses:
            return "NOT READY", 1
        if SKIP in statuses or not self.checks:
            return "INCOMPLETE", 2
        return "READY", 0


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ----------------------------------------------------------------- devices

def find_ffmpeg(setup=None):
    candidates = [(setup or {}).get("ffmpeg"), shutil.which("ffmpeg")]
    try:
        import imageio_ffmpeg
        candidates.append(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception:
        pass
    envs = Path(sys.executable).resolve().parent.parent
    candidates += sorted(glob.glob(str(envs/"*/Lib/site-packages/imageio_ffmpeg/binaries/ffmpeg*.exe")))
    return next((c for c in candidates if c and Path(c).exists()), None)


def parse_dshow_devices(text):
    """Video devices in DirectShow enumeration order (= OpenCV CAP_DSHOW index)."""
    devices, section, last = [], None, None
    for line in text.splitlines():
        if "DirectShow video devices" in line:
            section = "video"
        elif "DirectShow audio devices" in line:
            section = "audio"
        elif alternative := re.search(r'Alternative name\s+"([^"]+)"', line):
            if last is not None and last["usb_id"] is None:
                last["usb_id"] = alternative.group(1)
        elif named := re.search(r'\]\s+"([^"]+)"(?:\s+\((video|audio|none)\))?\s*$', line):
            last = None
            if (named.group(2) or section) == "video":
                last = {"index": len(devices), "name": named.group(1), "usb_id": None}
                devices.append(last)
    return devices


def list_video_devices(setup=None):
    ffmpeg = find_ffmpeg(setup)
    if ffmpeg is None:
        raise RuntimeError("No ffmpeg found to read DirectShow camera names. Set \"ffmpeg\" in the setup "
                           "file, or `pip install imageio-ffmpeg` in this environment.")
    result = subprocess.run([ffmpeg, "-hide_banner", "-list_devices", "true", "-f", "dshow", "-i", "dummy"],
                            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=20)
    return parse_dshow_devices(result.stdout+result.stderr)


def resolve_camera(devices, spec):
    """Index of the device matching name and/or USB-id substring; exactly one must match."""
    name, usb = spec.get("device_name"), (spec.get("usb_id_contains") or "").lower()
    if not name and not usb:
        raise ValueError("no device_name or usb_id_contains in the setup file")
    matches = [d for d in devices if (not name or d["name"] == name)
               and (not usb or usb in (d["usb_id"] or "").lower())]
    if len(matches) != 1:
        seen = ", ".join(f"{d['index']}:{d['name']}" for d in devices) or "none"
        raise ValueError(f"{len(matches)} devices match {name or usb!r} (found {seen})")
    return matches[0]


def list_serial_ports():
    try:
        from serial.tools import list_ports
        return [{"port": p.device, "description": p.description, "hwid": p.hwid} for p in list_ports.comports()]
    except Exception:
        return []


# ----------------------------------------------------------------- static config

def check_config(report, setup, resolved):
    robot = setup.get("robot", {})
    for key, label in (("expected_tool_transform", "Kortex tool transform from pivot calibration"),
                       ("expected_payload_mass_kg", "measured payload mass")):
        report.add("config", label, PASS if robot.get(key) is not None else FAIL,
                   "" if robot.get(key) is not None else f"robot.{key} is null (PROJECTJESUS steps 1-2)")
    report.add("config", "tip-check point", PASS if setup.get("tip_check", {}).get("point_base_m") else FAIL,
               "" if setup.get("tip_check", {}).get("point_base_m") else "tip_check.point_base_m is null (pivot result)")
    report.add("config", "pipette port", PASS if setup.get("pipette", {}).get("port") else FAIL,
               "" if setup.get("pipette", {}).get("port") else "pipette.port is null")
    calibration = ROOT/"config/physical_calibration.json"
    mount = json.loads(calibration.read_text(encoding="utf-8"))["transforms"]["T_base_from_side_camera"]
    report.add("config", "side camera registration", PASS if mount.get("status") == "calibrated" else FAIL,
               f"active status {mount.get('status')!r}")
    proof_path = ROOT/setup.get("proof_config", "config/proof_of_concept.json")
    if not proof_path.exists():
        report.add("config", "proof camera indices", SKIP, f"{proof_path} missing")
        return
    proof = json.loads(proof_path.read_text(encoding="utf-8"))
    for role in ("side", "wrist"):
        found = resolved.get(role)
        configured = proof.get(f"{role}_source")
        if found is None:
            report.add("config", f"proof {role}_source", SKIP, "camera not resolved by name")
        elif configured != found["index"]:
            report.add("config", f"proof {role}_source", FAIL,
                       f"{proof_path.name} says {configured}, but {found['name']!r} is index {found['index']}; "
                       f"pass --{role}-source {found['index']} or update the file")
        else:
            report.add("config", f"proof {role}_source", PASS, f"index {configured}")


# ----------------------------------------------------------------- robot

def connect_robot(ip, username):
    from kortex_api import RouterClient, SessionManager, TCPTransport
    from kortex_api.autogen.client_stubs.BaseClientRpc import BaseClient
    from kortex_api.autogen.client_stubs.BaseCyclicClientRpc import BaseCyclicClient
    from kortex_api.autogen.messages import Session_pb2
    password = os.environ.get("KINOVA_PASSWORD") or getpass.getpass(f"Password for {username}@{ip}: ")
    transport = TCPTransport.TCPTransport()
    router = RouterClient.RouterClient(transport, lambda e: print(f"Kortex: {e}", file=sys.stderr))
    sessions = SessionManager.SessionManager(router)
    transport.connect(ip, 10000)
    info = Session_pb2.CreateSessionInfo()
    info.username, info.password = username, password
    info.session_inactivity_timeout, info.connection_inactivity_timeout = 600_000, 2_000
    sessions.CreateSession(info)
    return dict(transport=transport, sessions=sessions, router=router,
                base=BaseClient(router), cyclic=BaseCyclicClient(router))


def close_robot(robot):
    if not robot:
        return
    for action in (lambda: robot["sessions"].CloseSession(), lambda: robot["transport"].disconnect()):
        try:
            action()
        except Exception:
            pass


def compare_tool(actual, expected, tolerance_mm, tolerance_deg):
    """Translation (mm) and largest Euler-angle difference (deg) between two tool transforms."""
    distance = 1000*math.dist([actual[k] for k in ("x_m", "y_m", "z_m")],
                              [expected[k] for k in ("x_m", "y_m", "z_m")])
    angle = max(abs((actual[k]-expected[k]+180.) % 360.-180.) for k in ("theta_x_deg", "theta_y_deg", "theta_z_deg"))
    return distance <= tolerance_mm and angle <= tolerance_deg, distance, angle


def check_robot(report, setup):
    cfg = setup.get("robot", {})
    try:
        robot = connect_robot(cfg.get("ip", "192.168.1.10"), cfg.get("username", "admin"))
    except Exception as exc:
        report.add("robot", "connect", FAIL, f"{exc} (check power, network cable, IP {cfg.get('ip')})")
        return None
    report.add("robot", "connect", PASS, cfg.get("ip", ""))
    base, cyclic = robot["base"], robot["cyclic"]
    from kortex_api.autogen.messages import Base_pb2
    try:
        dof = base.GetProductConfiguration().degree_of_freedom
        report.add("robot", "six-axis Gen3 lite", PASS if dof == 6 else FAIL, f"{dof} DOF")
        mode = base.GetServoingMode().servoing_mode
        report.add("robot", "servoing mode", PASS if mode == Base_pb2.SINGLE_LEVEL_SERVOING else FAIL,
                   Base_pb2.ServoingMode.Name(mode))
    except Exception as exc:
        report.add("robot", "configuration read", FAIL, str(exc))
    try:
        state = base.GetArmState().active_state
        try:
            from kortex_api.autogen.messages import Common_pb2
            name = Common_pb2.ArmState.Name(state)
        except Exception:
            name = str(state)
        status = PASS if "SERVOING_READY" in name else FAIL
        report.add("robot", "arm state", status, name + ("" if status == PASS else "; clear faults in the Web App"))
    except Exception as exc:
        report.add("robot", "arm state", WARN, f"not readable on this firmware: {exc}")
    try:
        feedback = cyclic.RefreshFeedback()
        faults = {k: int(getattr(feedback.base, k, 0)) for k in ("fault_bank_a", "fault_bank_b")}
        report.add("robot", "base faults", PASS if not any(faults.values()) else FAIL, json.dumps(faults))
        warnings = {k: int(getattr(feedback.base, k, 0)) for k in ("warning_bank_a", "warning_bank_b")}
        if any(warnings.values()):
            report.add("robot", "base warnings", WARN, json.dumps(warnings))
        actuator_faults = [i+1 for i, a in enumerate(feedback.actuators)
                           if getattr(a, "fault_bank_a", 0) or getattr(a, "fault_bank_b", 0)]
        report.add("robot", "joint faults", PASS if not actuator_faults else FAIL,
                   f"joints {actuator_faults}" if actuator_faults else "")
        temperatures = [round(float(a.temperature_motor), 1) for a in feedback.actuators]
        limit = cfg.get("motor_temperature_warn_c")
        hot = limit is not None and max(temperatures, default=0.) > limit
        report.add("robot", "motor temperatures", WARN if hot else PASS, f"{temperatures} C",
                   temperatures_c=temperatures)
    except Exception as exc:
        report.add("robot", "cyclic feedback", FAIL, str(exc))
    from scripts.pivot_tcp_calibration import read_tool_configuration
    tool = read_tool_configuration(robot["router"])
    expected = cfg.get("expected_tool_transform")
    if tool is None:
        report.add("robot", "Kortex tool transform", WARN, "not readable here; confirm it in the Web App")
    elif expected is None:
        report.add("robot", "Kortex tool transform", FAIL, "no expected value in the setup file; "
                   f"robot currently reports {json.dumps({k: round(v, 4) for k, v in tool.items() if k.endswith(('_m', '_deg'))})}")
    else:
        ok, mm, deg = compare_tool(tool, expected, cfg.get("tool_tolerance_mm", 1.), cfg.get("tool_tolerance_deg", .5))
        report.add("robot", "Kortex tool transform", PASS if ok else FAIL, f"{mm:.2f} mm / {deg:.2f} deg from expected")
    if tool is not None:
        mass = cfg.get("expected_payload_mass_kg")
        if mass is None:
            report.add("robot", "Kortex payload", FAIL, f"no expected mass; robot reports {tool['payload_mass_kg']:.3f} kg")
        else:
            ok = abs(tool["payload_mass_kg"]-mass) <= cfg.get("payload_tolerance_kg", .02)
            report.add("robot", "Kortex payload", PASS if ok else FAIL,
                       f"robot {tool['payload_mass_kg']:.3f} kg, measured {mass:.3f} kg")
    return robot


# ----------------------------------------------------------------- cameras / fiducial

def open_camera(index, profile_path):
    from pipette_sim.physical_camera import PhysicalCamera, load_profile
    camera = PhysicalCamera(index, load_profile(ROOT/profile_path), backend="dshow")
    frames = []
    for _ in range(5):  # discard start-up frames (exposure settling)
        frames.append(camera.read()[0])
    return camera, frames


def check_cameras(report, setup, resolved):
    opened = {}
    for role, spec in setup.get("cameras", {}).items():
        device = resolved.get(role)
        if device is None:
            continue  # the resolution failure was already reported
        try:
            camera, frames = open_camera(device["index"], spec["profile"])
        except Exception as exc:
            report.add("cameras", f"{role} opens at profile size", FAIL, str(exc))
            continue
        warnings = camera.metadata()["warnings"]
        size = list(frames[-1].shape[1::-1])
        report.add("cameras", f"{role} opens at profile size", WARN if warnings else PASS,
                   f"index {device['index']}, {size[0]}x{size[1]}" + (f"; {warnings[0]}" if warnings else ""))
        spread = float(frames[-1].std())
        report.add("cameras", f"{role} image not blank", PASS if spread > 3. else FAIL,
                   f"pixel std {spread:.1f}" + ("" if spread > 3. else "; lens cap, exposure or wrong device"))
        opened[role] = camera
    return opened


def detect_fiducial(camera, spec, frames):
    import cv2
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, spec.get("aruco_dictionary", "DICT_4X4_50")))
    detector = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())
    found, last = [], None
    for _ in range(frames):
        image = camera.read()[0]
        last = image
        corners, ids, _ = detector.detectMarkers(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
        if ids is not None:
            for c, i in zip(corners, ids.ravel()):
                if int(i) == int(spec["id"]):
                    found.append(c.reshape(4, 2))
    if len(found) < max(3, int(.8*frames)):
        raise ValueError(f"tag {spec['id']} seen in {len(found)}/{frames} frames; clear the view or check lighting")
    return np.median(found, axis=0), len(found), last


def fiducial_shift(reference_corners, corners, marker_length_m):
    """Corner shift in pixels, converted to mm at the tag using its own pixel size."""
    reference, corners = np.asarray(reference_corners, float), np.asarray(corners, float)
    shifts = np.linalg.norm(corners-reference, axis=1)
    side_px = float(np.mean(np.linalg.norm(np.roll(reference, -1, axis=0)-reference, axis=1)))
    mm_per_px = marker_length_m*1000./side_px
    return {"mean_shift_px": float(shifts.mean()), "max_shift_px": float(shifts.max()),
            "tag_side_px": side_px, "mean_shift_mm": float(shifts.mean()*mm_per_px),
            "max_shift_mm": float(shifts.max()*mm_per_px)}


def check_fiducial(report, setup, cameras, output):
    import cv2
    spec = setup.get("bench_fiducial", {})
    camera = cameras.get(spec.get("camera", "side"))
    reference_path = ROOT/spec.get("reference", "config/bench_fiducial_reference.json")
    if camera is None:
        report.add("fiducial", "bench tag unchanged", SKIP, "camera not open")
        return
    if not reference_path.exists():
        report.add("fiducial", "bench tag unchanged", FAIL,
                   f"no reference; run --record-fiducial right after validating the calibration")
        return
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    current_hash = sha256(ROOT/"config/physical_calibration.json")
    if reference.get("physical_calibration_sha256") != current_hash:
        report.add("fiducial", "reference matches active calibration", FAIL,
                   "physical_calibration.json changed since the reference was recorded; validate, then re-record")
    else:
        report.add("fiducial", "reference matches active calibration", PASS)
    try:
        corners, count, image = detect_fiducial(camera, spec, spec.get("frames", 15))
    except Exception as exc:
        report.add("fiducial", "bench tag unchanged", FAIL, str(exc))
        return
    shift = fiducial_shift(reference["corners_px"], corners, spec["marker_length_m"])
    ok = shift["max_shift_mm"] <= spec.get("max_shift_mm", 3.)
    report.add("fiducial", "bench tag unchanged", PASS if ok else FAIL,
               f"max {shift['max_shift_mm']:.2f} mm ({shift['max_shift_px']:.1f} px) from reference"
               + ("" if ok else "; the camera or tag moved: recalibrate before any motion"), **shift)
    annotated = image.copy()
    cv2.polylines(annotated, [np.int32(reference["corners_px"])], True, (0, 255, 255), 2)
    cv2.polylines(annotated, [np.int32(corners)], True, (0, 255, 0) if ok else (0, 0, 255), 2)
    cv2.imwrite(str(output/"fiducial_check.png"), annotated)


def record_fiducial(setup, devices):
    spec = setup["bench_fiducial"]
    path = ROOT/spec.get("reference", "config/bench_fiducial_reference.json")
    if path.exists():
        raise SystemExit(f"{path} exists. Rename it yourself (keep the old one) before recording a new reference.")
    role = spec.get("camera", "side")
    device = resolve_camera(devices, setup["cameras"][role])
    camera, _ = open_camera(device["index"], setup["cameras"][role]["profile"])
    try:
        corners, count, _ = detect_fiducial(camera, spec, max(30, spec.get("frames", 15)))
    finally:
        camera.close()
    reference = {"schema_version": 1, "scope": "bench_fiducial_reference",
                 "recorded_utc": datetime.now(timezone.utc).isoformat(),
                 "camera_role": role, "device_name": device["name"], "device_index": device["index"],
                 "tag_id": spec["id"], "frames_detected": count, "corners_px": corners.tolist(),
                 "physical_calibration_sha256": sha256(ROOT/"config/physical_calibration.json"),
                 "note": "Record only right after the side calibration was validated; preflight compares "
                         "every later run to these corners."}
    write_json(path, reference)
    print(f"Saved {path} (tag {spec['id']}, {count} frames).")


# ----------------------------------------------------------------- pipette / tip

def check_pipette(report, setup, cycle):
    spec = setup.get("pipette", {})
    port, firmware = spec.get("port"), spec.get("firmware", "legacy")
    ports = list_serial_ports()
    if not port:
        report.add("pipette", "serial port", FAIL, f"not set; available: {[p['port'] for p in ports]}")
        return
    match = [p for p in ports if p["port"].upper() == port.upper()]
    if not match:
        report.add("pipette", "serial port", FAIL, f"{port} not present; available: "
                   + ", ".join(f"{p['port']} ({p['description']})" for p in ports))
        return
    report.add("pipette", "serial port", PASS, f"{port} ({match[0]['description']})")
    import serial
    try:
        connection = serial.Serial(port, 9600, timeout=.2, write_timeout=1.)
    except Exception as exc:
        report.add("pipette", "port opens", FAIL, f"{exc} (close the Arduino IDE serial monitor)")
        return
    try:
        time.sleep(2.5)  # opening resets the Nano; wait out the bootloader and setup()
        connection.reset_input_buffer()
        if firmware == "poc":
            connection.write(b"HELLO\n")
            deadline, line = time.monotonic()+5., ""
            while time.monotonic() < deadline and line != "OK HELLO PIPETTE_POC_V1":
                line = connection.readline().decode("ascii", errors="replace").strip()
            report.add("pipette", "firmware identified", PASS if line == "OK HELLO PIPETTE_POC_V1" else FAIL,
                       "servo_reader_poc" if line else "no HELLO reply; wrong firmware or port")
        elif not cycle:
            report.add("pipette", "firmware identified", WARN,
                       "legacy servo_reader cannot be identified without a cycle; use --cycle-pipette (tip in air)")
        else:
            print("\nThe pipette will run ONE press/release cycle. The tip must be in air, out of any liquid.")
            if input("Type CYCLE to run it: ").strip().upper() != "CYCLE":
                report.add("pipette", "legacy cycle", SKIP, "operator declined")
                return
            connection.write(b"1")
            started = time.monotonic()
            line = ""
            while time.monotonic()-started < 12. and line != "Cycle complete":
                line = connection.readline().decode("ascii", errors="replace").strip()
            elapsed = time.monotonic()-started
            report.add("pipette", "legacy cycle", PASS if line == "Cycle complete" else FAIL,
                       f"{elapsed:.2f} s" if line == "Cycle complete" else "no 'Cycle complete' within 12 s")
    finally:
        connection.close()


def check_tip(report, setup, robot, interactive):
    spec = setup.get("tip_check", {})
    point = spec.get("point_base_m")
    if robot is None or point is None:
        report.add("tip", "tip on check point", SKIP, "robot not connected" if robot is None else "no check point")
        return
    if not interactive:
        report.add("tip", "tip on check point", SKIP, "--no-tip-check given")
        return
    from scripts.check_finite_z_move import read_pair
    from scripts.kinova_feedback_z import settled_pose
    print("\nTIP CHECK: jog the pipette tip so it lightly touches the pivot point, release the controls,\n"
          "then press Enter (or type s + Enter to skip).")
    if input("> ").strip().lower() == "s":
        report.add("tip", "tip on check point", SKIP, "operator skipped")
        return
    try:
        pose = settled_pose(lambda: read_pair(robot["cyclic"])[1], lambda _: None, timeout_s=10.)
    except Exception as exc:
        report.add("tip", "tip on check point", FAIL, f"pose did not settle: {exc}")
        return
    error = np.asarray([pose["x_m"], pose["y_m"], pose["z_m"]])-np.asarray(point, float)
    limit = spec.get("max_error_mm", 2.)
    ok = float(np.linalg.norm(error))*1000 <= limit
    report.add("tip", "tip on check point", PASS if ok else FAIL,
               f"reported tool point is {np.round(error*1000, 2).tolist()} mm from the check point"
               + ("" if ok else "; tool slipped or Kortex tool transform is wrong: redo the pivot calibration"),
               measured_pose=pose)


# ----------------------------------------------------------------- main

def load_setup(path):
    if not path.exists():
        raise SystemExit(f"{path} not found. Copy config/hardware_setup.example.json to it and fill it in.")
    setup = json.loads(path.read_text(encoding="utf-8"))
    if setup.get("schema_version") != 1:
        raise SystemExit("Setup file must use schema_version 1")
    return setup


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--setup", type=Path, default=ROOT/"config/hardware_setup.json")
    parser.add_argument("--list-devices", action="store_true", help="print cameras and serial ports, then exit")
    parser.add_argument("--record-fiducial", action="store_true", help="store the bench-tag reference, then exit")
    parser.add_argument("--only", nargs="+", choices=SECTIONS, help="run only these sections (verdict stays partial)")
    parser.add_argument("--no-tip-check", action="store_true", help="skip the interactive tip check (INCOMPLETE)")
    parser.add_argument("--cycle-pipette", action="store_true", help="run one legacy in-air cycle after confirmation")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    if args.list_devices:
        setup = json.loads(args.setup.read_text(encoding="utf-8")) if args.setup.exists() else None
        print("Cameras (DirectShow index = OpenCV --source):")
        for d in list_video_devices(setup):
            print(f"  {d['index']}: {d['name']}\n     {d['usb_id']}")
        print("Serial ports:")
        for p in list_serial_ports():
            print(f"  {p['port']}: {p['description']}  [{p['hwid']}]")
        return 0

    setup = load_setup(args.setup)
    if args.record_fiducial:
        record_fiducial(setup, list_video_devices(setup))
        return 0

    sections = set(args.only or SECTIONS)
    output = args.output_dir or ROOT/"outputs"/("preflight_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    if output.exists():
        parser.error("Choose a new output directory")
    output.mkdir(parents=True)
    report, robot, cameras = Report(), None, {}
    print(f"Preflight ({args.setup.name}); no robot motion is sent.")
    try:
        resolved = {}
        if sections & {"config", "cameras", "fiducial"}:
            try:
                devices = list_video_devices(setup)
            except Exception as exc:
                devices = []
                report.add("cameras", "list devices", FAIL, str(exc))
            for role, spec in setup.get("cameras", {}).items():
                try:
                    resolved[role] = resolve_camera(devices, spec)
                    report.add("cameras", f"{role} found by name", PASS,
                               f"{resolved[role]['name']} -> index {resolved[role]['index']}")
                except ValueError as exc:
                    report.add("cameras", f"{role} found by name", FAIL, str(exc))
            indices = [d["index"] for d in resolved.values()]
            if len(indices) != len(set(indices)):
                report.add("cameras", "distinct devices", FAIL, "two roles resolved to the same camera")
        if "config" in sections:
            check_config(report, setup, resolved)
        if sections & {"robot", "tip"}:
            robot = check_robot(report, setup)
        if sections & {"cameras", "fiducial"}:
            cameras = check_cameras(report, setup, resolved)
        if "fiducial" in sections:
            check_fiducial(report, setup, cameras, output)
        if "pipette" in sections:
            check_pipette(report, setup, args.cycle_pipette)
        if "tip" in sections:
            check_tip(report, setup, robot, not args.no_tip_check)
    except KeyboardInterrupt:
        report.add("preflight", "operator", SKIP, "interrupted")
    finally:
        for camera in cameras.values():
            camera.close()
        close_robot(robot)
    verdict, code = report.verdict()
    if args.only:
        verdict += " (partial: --only)"
        code = code or 2
    write_json(output/"report.json", {"schema_version": 1, "verdict": verdict, "sections": sorted(sections),
                                      "setup_file": str(args.setup), "setup": setup, "checks": report.checks,
                                      "created_utc": datetime.now(timezone.utc).isoformat(),
                                      "motion_command_sent": False})
    failed = [c for c in report.checks if c["status"] in (FAIL, SKIP)]
    print(f"\n{verdict}: {sum(c['status'] == PASS for c in report.checks)} passed, "
          f"{sum(c['status'] == WARN for c in report.checks)} warnings, {len(failed)} failed/skipped")
    for check in failed:
        print(f"  -> {check['section']}/{check['name']}: {check['detail']}")
    print(f"Report: {output/'report.json'}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
