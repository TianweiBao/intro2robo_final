"""Bench check: one servo_reader.ino press/release cycle through the proof's adapter.

No robot connection. Keep the pipette in air (not in liquid). Sends exactly one
'1' and waits for "Cycle complete"; prints the measured cycle time.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipette_sim.serial_pipette import LegacyCyclePipette


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default="COM6")
    args = parser.parse_args()
    import serial
    connection = serial.Serial(args.port, 9600, timeout=.1, write_timeout=1.)
    try:
        time.sleep(2.5)  # opening the port resets the Nano
        connection.reset_input_buffer()
        motor = LegacyCyclePipette(connection)
        motor.prepare()
        record = motor.commands[-1]
        print(f"OK: '{record['reply']}' after {record['elapsed_s']:.2f} s on {args.port}")
        return 0
    except TimeoutError as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return 1
    finally:
        connection.close()


if __name__ == "__main__":
    raise SystemExit(main())
