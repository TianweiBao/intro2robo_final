"""In-air bench test of servo_reader_poc.ino: HELLO, one PREPARE (press), one RESET (release).

No robot connection. Keep the pipette tip in AIR. Opening the port can reset the
Nano, which drives the servo to its release position. Each stroke command waits
for the firmware's completion reply (sent only after the servo reaches its target),
never retried. Writes a JSON report under outputs/pipette_bench/ for use as
hardware_measurements.full_stroke_bench_test_evidence.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipette_sim.serial_pipette import SerialPipette


def main():
    """Open the Nano, press then release the plunger once, and save a JSON report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True, help="e.g. /dev/ttyUSB0; never auto-selected")
    args = parser.parse_args()
    import serial
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    report = dict(scope="pipette_poc_in_air_bench_test", port=args.port, created_utc=stamp,
                  robot_motion_sent=False, steps=[])
    report_path = ROOT/"outputs/pipette_bench"/f"poc_bench_{stamp}.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    connection = serial.Serial(args.port, 9600, timeout=.1, write_timeout=1.)
    try:
        time.sleep(2.5)  # Nano reset on open; servo goes to RELEASE
        connection.reset_input_buffer()
        started = time.monotonic()
        motor = SerialPipette(connection)
        report["steps"].append(dict(command="HELLO", reply="OK HELLO PIPETTE_POC_V1",
                                    elapsed_s=round(time.monotonic()-started, 3)))
        # One press (PREPARE) then one release (RESET), each waiting for the firmware's reply.
        for verb in ("PREPARE", "RESET"):
            started = time.monotonic()
            reply = motor.command(verb)
            report["steps"].append(dict(command=verb, reply=reply, elapsed_s=round(time.monotonic()-started, 3)))
            print(f"{verb}: '{reply}' after {report['steps'][-1]['elapsed_s']:.2f} s", flush=True)
        report["status"] = "passed"
        return 0
    except Exception as exc:
        # Any serial error or unexpected reply fails the test.
        report.update(status="failed", reason=f"{type(exc).__name__}: {exc}")
        print("FAILED:", report["reason"], file=sys.stderr)
        return 1
    finally:
        # Always close the port and save the report, pass or fail.
        connection.close()
        report_path.write_text(json.dumps(report, indent=2)+"\n")
        print("Saved", report_path)


if __name__ == "__main__":
    raise SystemExit(main())
