"""Show or set the Kortex PAYLOAD (mass + centre of mass) only. Never moves the robot.

The tool transform (Z 0.130 m, theta_z 90 for the top-grasp mount) is read and
checked before and after, and is never written. Without --apply this is a dry run.

  python scripts/set_kortex_payload.py --mass-kg 0.25 --com-mm 0 -20 -40          # dry run
  KINOVA_PASSWORD=... python scripts/set_kortex_payload.py --mass-kg 0.25 --com-mm 0 -20 -40 --apply

The centre of mass is passed to the Kortex API unchanged (metres); Kortex defines
it in the tool frame (+Z along the pipette, downward when vertical).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import getpass
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
GEN3_LITE_RATED_PAYLOAD_KG = 0.5
HARD_CAP_KG = 1.0
EXPECTED_TOOL = dict(x=0., y=0., z=.130, theta_x=0., theta_y=0., theta_z=90.)


def tool_dict(tool):
    t = tool.tool_transform
    return dict(x=t.x, y=t.y, z=t.z, theta_x=t.theta_x, theta_y=t.theta_y, theta_z=t.theta_z,
                mass=tool.tool_mass, mass_center=[tool.tool_mass_center.x, tool.tool_mass_center.y, tool.tool_mass_center.z])


def payload_dict(payload):
    c = payload.payload_mass_center
    return dict(mass_kg=payload.payload_mass, mass_center_m=[c.x, c.y, c.z])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mass-kg", type=float, required=True)
    parser.add_argument("--com-mm", type=float, nargs=3, required=True, metavar=("X", "Y", "Z"))
    parser.add_argument("--apply", action="store_true", help="write the payload (otherwise dry run)")
    parser.add_argument("--allow-over-rated", action="store_true",
                        help=f"operator accepts a real load above the {GEN3_LITE_RATED_PAYLOAD_KG} kg rating "
                             f"(the setting then matches reality; hard cap {HARD_CAP_KG} kg)")
    parser.add_argument("--ip", default="192.168.1.10")
    parser.add_argument("--username", default="admin")
    parser.add_argument("--log", type=Path, default=ROOT/"outputs/kortex_payload_changes.jsonl")
    args = parser.parse_args()
    limit = HARD_CAP_KG if args.allow_over_rated else GEN3_LITE_RATED_PAYLOAD_KG
    if not 0 <= args.mass_kg <= limit:
        parser.error(f"Mass must be 0..{limit} kg (Gen3 lite rated payload {GEN3_LITE_RATED_PAYLOAD_KG} kg; "
                     "--allow-over-rated only if the real load really is heavier)")
    over_rated = args.mass_kg > GEN3_LITE_RATED_PAYLOAD_KG
    if over_rated:
        print(f"WARNING: {args.mass_kg} kg exceeds the {GEN3_LITE_RATED_PAYLOAD_KG} kg rated payload "
              "(operator-accepted real load)", file=sys.stderr)
    if any(abs(v) > 300 for v in args.com_mm):
        parser.error("Centre of mass components must be within 300 mm")

    from kortex_api import RouterClient, SessionManager, TCPTransport
    from kortex_api.autogen.client_stubs.ControlConfigClientRpc import ControlConfigClient
    from kortex_api.autogen.messages import ControlConfig_pb2, Session_pb2
    password = os.environ.get("KINOVA_PASSWORD") or getpass.getpass(f"Password for {args.username}@{args.ip}: ")
    transport = TCPTransport.TCPTransport()
    router = RouterClient.RouterClient(transport, lambda error: print("Kortex:", error, file=sys.stderr))
    sessions = SessionManager.SessionManager(router)
    transport.connect(args.ip, 10000)
    info = Session_pb2.CreateSessionInfo()
    info.username, info.password = args.username, password
    info.session_inactivity_timeout, info.connection_inactivity_timeout = 60_000, 2_000
    sessions.CreateSession(info)
    try:
        config = ControlConfigClient(router)
        tool_before = tool_dict(config.GetToolConfiguration())
        if any(abs(tool_before[k]-v) > 1e-3 for k, v in EXPECTED_TOOL.items()):
            raise SystemExit(f"Tool transform is not the expected top-grasp one: {tool_before}; nothing written")
        before = payload_dict(config.GetPayloadInformation())
        payload = ControlConfig_pb2.PayloadInformation()
        payload.payload_mass = args.mass_kg
        payload.payload_mass_center.x, payload.payload_mass_center.y, payload.payload_mass_center.z = \
            [v/1000 for v in args.com_mm]
        print("Tool (unchanged):", tool_before)
        print("Payload now:     ", before)
        print("Payload new:     ", payload_dict(payload))
        if not args.apply:
            print("DRY RUN: nothing written. Add --apply to set the payload.")
            return
        config.SetPayloadInformation(payload)
        after, tool_after = payload_dict(config.GetPayloadInformation()), tool_dict(config.GetToolConfiguration())
        print("Payload readback:", after)
        if any(abs(tool_after[k]-tool_before[k]) > 1e-6 for k in EXPECTED_TOOL):
            print("WARNING: tool transform changed after payload write:", tool_after, file=sys.stderr)
        args.log.parent.mkdir(parents=True, exist_ok=True)
        with args.log.open("a") as handle:
            handle.write(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(), before=before, requested=payload_dict(payload),
                                         readback=after, tool=tool_after, over_rated_operator_accepted=over_rated,
                                         robot_motion_sent=False))+"\n")
        print(f"Logged to {args.log}. No robot motion sent.")
    finally:
        try:
            sessions.CloseSession()
        finally:
            transport.disconnect()


if __name__ == "__main__":
    main()
