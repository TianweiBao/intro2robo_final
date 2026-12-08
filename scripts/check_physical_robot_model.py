"""Offline check: real joint telemetry -> MuJoCo gripper tool FK. No robot SDK.

This verifies the robot reference only. The provisional simulated pipette is
explicitly not treated as the real tip or as validated physical collision CAD.
"""
from pathlib import Path
import argparse
import json
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import mujoco
import numpy as np

from pipette_sim.ik import ARM_JOINTS
from scripts.kinova_pose_bridge import rotation_xyz_extrinsic


def check_model(telemetry):
    q = np.asarray(telemetry["joint_angles_rad_signed"], float)
    pose = telemetry["tool_pose"]
    if q.shape != (6,) or not np.isfinite(q).all():
        raise ValueError("Expected six finite joint angles in signed radians")
    model = mujoco.MjModel.from_xml_path(str(ROOT / "models/scene.xml"))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("ready").id)
    for name, value in zip(ARM_JOINTS, q):
        data.qpos[model.joint(name).qposadr[0]] = value
    mujoco.mj_forward(model, data)
    base, site = data.body("base_link"), data.site("gripper_tool_frame")
    rotation = base.xmat.reshape(3, 3).T
    xyz = rotation @ (site.xpos-base.xpos)
    actual = np.asarray([pose[k] for k in ("x_m", "y_m", "z_m")])
    actual_rotation = np.asarray(rotation_xyz_extrinsic(*(pose[k] for k in ("theta_x_deg", "theta_y_deg", "theta_z_deg"))))
    predicted_rotation = rotation @ site.xmat.reshape(3, 3)
    position_error = float(np.linalg.norm(xyz-actual))
    angle = float(np.degrees(np.arccos(np.clip((np.trace(predicted_rotation.T @ actual_rotation)-1)/2, -1, 1))))
    return {"status": "passed" if position_error <= .003 and angle <= 1. else "failed",
            "position_error_mm": position_error*1000, "orientation_error_deg": angle,
            "predicted_gripper_tool_xyz_m": xyz.tolist(),
            "scope": "robot joint/reference correspondence only; real pipette CAD and collision clearance unverified"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("telemetry", type=Path)
    args = parser.parse_args()
    result = check_model(json.loads(args.telemetry.read_text(encoding="utf-8")))
    print(json.dumps(result, allow_nan=False))
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
