"""Check local Kinova prerequisites and connectivity without commanding motion.

Run on the computer physically connected to the robot. Uses only the standard
library. --telemetry optionally launches the existing read-only SDK diagnostic.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import platform
import socket
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ip", default="192.168.1.10")
    parser.add_argument("--port", type=int, default=10000)
    parser.add_argument("--telemetry", action="store_true",
                        help="read controller state if SDK and TCP connectivity are available")
    args = parser.parse_args()
    report = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "host": platform.node(),
        "platform": platform.platform(),
        "python": sys.version,
        "python_executable": sys.executable,
        "controller": {"ip": args.ip, "port": args.port},
        "modules": {name: importlib.util.find_spec(name) is not None
                    for name in ("kortex_api", "numpy", "mujoco", "cv2", "serial")},
        "motion_command_sent": False,
    }
    try:
        with socket.create_connection((args.ip, args.port), timeout=3):
            report["tcp_reachable"] = True
    except OSError as exc:
        report["tcp_reachable"] = False
        report["connection_error"] = f"{type(exc).__name__}: {exc}"
    ready = report["tcp_reachable"] and report["modules"]["kortex_api"]
    report["ready_for_read_only_telemetry"] = bool(ready)
    folder = ROOT / "outputs" / "arm_bringup"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (datetime.now(timezone.utc).strftime("preflight_%Y%m%dT%H%M%S%fZ.json"))
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Report: {path}")
    if args.telemetry and ready:
        return subprocess.call([
            sys.executable, str(ROOT / "scripts/check_kinova_telemetry.py"),
            "--ip", args.ip, "--port", str(args.port), "--controller-state",
        ], cwd=ROOT)
    if args.telemetry:
        print("Telemetry blocked: restore controller connectivity and the existing Kortex environment.")
    return 0 if ready else 2


if __name__ == "__main__":
    raise SystemExit(main())
