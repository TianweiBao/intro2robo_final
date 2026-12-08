"""Offline vertical trial planning: no robot connections."""
import unittest

from scripts.dry_insert_kinova import VerticalTrial, check_lateral_pose


class DryInsertionTests(unittest.TestCase):
    def setUp(self):
        self.start = dict(x_m=.354, y_m=-.081, z_m=.352,
                          theta_x_deg=91., theta_y_deg=178., theta_z_deg=80.)

    def test_steps_are_absolute_vertical_and_bounded(self):
        trial = VerticalTrial(self.start)
        for step in range(1, 11):
            target = trial.plan("d")
            self.assertAlmostEqual(target["z_m"], self.start["z_m"] - step * .001)
            self.assertEqual({k: v for k, v in target.items() if k != "z_m"},
                             {k: v for k, v in self.start.items() if k != "z_m"})
            trial.command_z = target["z_m"]
        with self.assertRaises(ValueError):
            trial.plan("d")
        self.assertEqual(trial.plan("home"), self.start)

    def test_rim_marker_limits_shallow_insertion(self):
        trial = VerticalTrial(self.start)
        trial.command_z -= .005
        trial.mark_rim(dict(self.start, z_m=trial.command_z))
        with self.assertRaises(ValueError):
            trial.mark_rim(dict(self.start, z_m=trial.command_z))
        for _ in range(2):
            trial.command_z = trial.plan("d")["z_m"]
        with self.assertRaises(ValueError):
            trial.plan("d")
        self.assertGreater(trial.plan("u")["z_m"], trial.command_z)

    def test_raise_never_goes_above_initial_hover(self):
        self.assertEqual(VerticalTrial(self.start).plan("u"), self.start)

    def test_pose_drift_rejected(self):
        with self.assertRaises(ValueError):
            check_lateral_pose(dict(self.start, x_m=.358), self.start)
        with self.assertRaises(ValueError):
            check_lateral_pose(dict(self.start, theta_x_deg=92.), self.start)


if __name__ == "__main__":
    unittest.main()
