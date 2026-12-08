"""Offline rack-relative arithmetic; no camera or robot connections."""
import unittest

import numpy as np

from pipette_sim.hardware_work import teach_from_rim, targets_from_teach


class RackWorkTests(unittest.TestCase):
    def setUp(self):
        self.rack = np.eye(4)
        self.rack[:3, 3] = [.4, -.1, .18]
        self.slot = [-.025, .025, 0]
        self.pose = dict(x_m=.38, y_m=-.09, z_m=.32,
                         theta_x_deg=91., theta_y_deg=178., theta_z_deg=80.)

    def test_reconstructs_taught_rim_and_thirty_mm_insertion_from_work(self):
        teach = teach_from_rim(self.rack, self.slot, self.pose)
        targets = targets_from_teach(teach, self.rack, self.slot)
        np.testing.assert_allclose(targets["rim_tool_base_xyz_m"], [.38, -.09, .32])
        hover = np.array(targets["above_opening_tool_base_xyz_m"])
        insert = np.array(targets["insertion_tool_base_xyz_m"])
        np.testing.assert_allclose(hover - insert, [0, 0, .03])
        self.assertFalse(targets["motion_command_sent"])

    def test_rack_translation_and_yaw_preserve_fixed_base_tool_offset(self):
        teach = teach_from_rim(self.rack, self.slot, self.pose)
        moved = self.rack.copy()
        moved[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        moved[:3, 3] += [.04, .02, .01]
        target = targets_from_teach(teach, moved, self.slot)
        physical_slot = moved[:3, :3] @ self.slot + moved[:3, 3]
        np.testing.assert_allclose(np.array(target["rim_tool_base_xyz_m"]) - physical_slot,
                                   teach["tool_minus_opening_at_rim_base_xyz_m"])
        self.assertEqual(target["tool_orientation_kortex_deg"], teach["tool_orientation_kortex_deg"])

    def test_rejects_tilt_and_invalid_transforms(self):
        bad = self.rack.copy()
        bad[:3, :3] = [[1, 0, 0], [0, .5, -.8660254038], [0, .8660254038, .5]]
        with self.assertRaises(ValueError):
            teach_from_rim(bad, self.slot, self.pose)
        with self.assertRaises(ValueError):
            teach_from_rim(np.ones((4, 4)), self.slot, self.pose)

    def test_rejects_implausible_frame_compensation(self):
        with self.assertRaisesRegex(ValueError, "base-axis"):
            teach_from_rim(self.rack, self.slot, dict(self.pose, x_m=1.1))


if __name__ == "__main__":
    unittest.main()
