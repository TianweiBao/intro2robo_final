"""Robot FK and fixed virtual mounts agree with independent simulation evaluation."""
import unittest

import mujoco
import numpy as np

from pipette_sim.sim import PipetteSim
from pipette_sim.simulation_frames import simulation_frame_graph, GL_FROM_OPTICAL
from pipette_sim.transforms import make_transform_matrix, invert_transform_matrix


class RobotDataOnly:
    """Guard: adapter cannot read object poses or camera runtime truth accidentally."""
    def __init__(self, data):
        self.data = data

    def body(self, name):
        if name != "base_link":
            raise AssertionError(f"Not robot-base FK: {name}")
        return self.data.body(name)

    def site(self, name):
        if name != "flange":
            raise AssertionError(f"Not flange FK: {name}")
        return self.data.site(name)


class SimulationFrameTests(unittest.TestCase):
    def test_snapshot_robot_and_camera_compositions_across_robot_poses(self):
        sim = PipetteSim()
        self.addCleanup(sim.close)
        fixed = None
        for offset in (0., .1):
            sim.reset()
            sim.data.qpos[sim.arm_qadr[0]] += offset
            sim.data.qpos[sim.arm_qadr[2]] -= offset
            mujoco.mj_forward(sim.model, sim.data)
            before = sim.data.qpos.copy()
            graph = sim.coordinate_frames()
            base = sim.data.body("base_link")
            base_from_world = invert_transform_matrix(make_transform_matrix(base.xmat.reshape(3, 3), base.xpos))
            tcp = sim.data.site("tip_end")
            tcp_expected = base_from_world @ make_transform_matrix(tcp.xmat.reshape(3, 3), tcp.xpos)
            np.testing.assert_allclose(graph.resolve(to_frame="base", from_frame="tcp").matrix, tcp_expected, atol=1e-10)
            for name, camera in (("side_camera", "side"), ("wrist_camera", "wrist")):
                cid = sim.model.camera(camera).id
                expected = base_from_world @ make_transform_matrix(sim.data.cam_xmat[cid].reshape(3, 3), sim.data.cam_xpos[cid]) @ GL_FROM_OPTICAL
                np.testing.assert_allclose(graph.resolve(to_frame="base", from_frame=name).matrix, expected, atol=1e-10)
            current = graph.resolve(to_frame="flange", from_frame="wrist_camera").matrix
            if fixed is not None:
                np.testing.assert_array_equal(current, fixed)
            fixed = current
            np.testing.assert_array_equal(sim.data.qpos, before)
            for obj in ("rack", "dish", "tube_1", "tube_4"):
                with self.assertRaises(KeyError):
                    graph.resolve(to_frame="base", from_frame=obj)

    def test_adapter_is_restricted_to_robot_fk_and_ignores_moved_labware(self):
        sim = PipetteSim()
        self.addCleanup(sim.close)
        before = simulation_frame_graph(sim.model, RobotDataOnly(sim.data)).to_dict()
        for name in ("tube_rack", "dish"):
            sim.model.body_pos[sim.model.body(name).id, :2] += [.1, -.05]
        mujoco.mj_forward(sim.model, sim.data)
        after = simulation_frame_graph(sim.model, RobotDataOnly(sim.data)).to_dict()
        self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
