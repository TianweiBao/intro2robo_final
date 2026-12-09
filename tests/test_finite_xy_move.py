import math
import unittest

from scripts.check_finite_xy_move import plan_xy, corridor_violation


class FiniteXYPlanTests(unittest.TestCase):
    def setUp(self):
        self.measured = dict(x_m=.130,y_m=-.068,z_m=.236,
                             theta_x_deg=10.,theta_y_deg=178.,theta_z_deg=83.)

    def test_translation_keeps_separate_commanded_and_measured_references(self):
        commanded=dict(self.measured,x_m=.1307,z_m=.2363)
        target,expected=plan_xy(commanded,self.measured,'x',5.)
        self.assertAlmostEqual(target['x_m'],.1357)
        self.assertAlmostEqual(expected['x_m'],.135)
        self.assertEqual(target['z_m'],commanded['z_m'])
        self.assertEqual(expected['z_m'],self.measured['z_m'])
        self.assertEqual(target['theta_y_deg'],commanded['theta_y_deg'])

    def test_rejects_large_invalid_and_vertical_steps(self):
        for axis,mm in [('x',10.001),('x',-10.001),('x',0),('x',math.nan),('z',5)]:
            with self.subTest(axis=axis,mm=mm),self.assertRaises(ValueError):
                plan_xy(self.measured,self.measured,axis,mm)

    def test_rejects_low_start_and_large_reference_gap(self):
        for commanded,measured in [(self.measured,dict(self.measured,z_m=.18)),
                                   (dict(self.measured,x_m=.132),self.measured),
                                   (dict(self.measured,theta_x_deg=12),self.measured)]:
            with self.subTest(commanded=commanded,measured=measured),self.assertRaises(ValueError):
                plan_xy(commanded,measured,'x',5.)

    def test_vertical_corridor_limit_remains_point_seven_five_mm(self):
        _,expected=plan_xy(self.measured,self.measured,'x',5.)
        self.assertIsNone(corridor_violation(dict(self.measured,z_m=.23674),self.measured,expected))
        failure=corridor_violation(dict(self.measured,z_m=.23676),self.measured,expected)
        self.assertEqual(failure['axis'],'z')
        self.assertAlmostEqual(failure['upper_bound_m'],.23675)

    def test_lateral_corridor_records_axis_and_rejects_reverse_excursion(self):
        _,expected=plan_xy(self.measured,self.measured,'x',5.)
        failure=corridor_violation(dict(self.measured,x_m=.1284),self.measured,expected)
        self.assertEqual(failure['axis'],'x')
        self.assertAlmostEqual(failure['lower_bound_m'],.1285)

    def test_nonfinite_motion_sample_cannot_pass_corridor(self):
        _,expected=plan_xy(self.measured,self.measured,'x',5.)
        self.assertIsNotNone(corridor_violation(dict(self.measured,z_m=math.nan),self.measured,expected))


if __name__ == '__main__':
    unittest.main()
