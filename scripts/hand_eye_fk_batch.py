"""MuJoCo-only FK worker for the OpenCV-4 calibration diagnostic process."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import mujoco
import numpy as np


def main():
    manifest = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    model = mujoco.MjModel.from_xml_path(str(ROOT/"models/scene.xml"))
    data = mujoco.MjData(model)
    result = []
    for capture in manifest["captures"]:
        q = (np.radians(capture["robot_pose_before"]["joint_angles_deg"])+np.pi) % (2*np.pi)-np.pi
        for j, angle in enumerate(q, 1):
            data.qpos[model.joint(f"joint_{j}").qposadr[0]] = angle
        mujoco.mj_forward(model, data)
        base, tool = data.body("base_link"), data.site("gripper_tool_frame")
        rotation = base.xmat.reshape(3, 3).T
        pose = np.eye(4)
        pose[:3, :3] = rotation @ tool.xmat.reshape(3, 3)
        pose[:3, 3] = rotation @ (tool.xpos-base.xpos)
        result.append(pose.tolist())
    print(json.dumps(result))


if __name__ == "__main__":
    main()
