import unittest
import time

from scripts.run_overhead_hover_route import route_points,route_violation,resume_points,RackCamera


class ContinuousHoverRouteTests(unittest.TestCase):
    def setUp(self):
        self.start=dict(x_m=.1812,y_m=-.0685,z_m=.2357,
                        theta_x_deg=10.8,theta_y_deg=177.86,theta_z_deg=82.8)
        self.rim=[468.2725455,-14.0950406,180.]

    def test_complete_route_has_three_continuous_stages_without_descent(self):
        points=route_points(self.start,self.rim)
        self.assertEqual(len(points),4)
        self.assertTrue(all(p[2]==self.start['z_m'] for p in points))
        self.assertAlmostEqual(points[-1][0],.4682725455)
        self.assertAlmostEqual(points[-1][1],-.0140950406)
        self.assertGreater(points[-1][0]-points[-2][0],.26)

    def test_rejects_unreviewed_start_and_target(self):
        for p,r in [(dict(self.start,z_m=.180),self.rim),
                    (dict(self.start,x_m=.4),self.rim),
                    (self.start,[470,-14.095,180])]:
            with self.subTest(p=p,r=r),self.assertRaises(ValueError):
                route_points(p,r)

    def test_original_height_anchor_cannot_drift_between_stages(self):
        previous=dict(self.start,z_m=self.start['z_m']+.0003)
        expected=dict(self.start,x_m=.468)
        bad=dict(previous,z_m=self.start['z_m']+.0008)
        self.assertEqual(route_violation(bad,self.start,previous,expected)['kind'],'global_height')

    def test_lateral_excursion_is_still_rejected_during_long_segment(self):
        expected=dict(self.start,x_m=.468)
        bad=dict(self.start,x_m=.3,y_m=self.start['y_m']+.0016)
        self.assertEqual(route_violation(bad,self.start,self.start,expected)['axis'],'y')

    def test_valid_continuous_progress_and_orientation_guard(self):
        expected=dict(self.start,x_m=.468)
        good=dict(self.start,x_m=.3)
        self.assertIsNone(route_violation(good,self.start,self.start,expected))
        bad=dict(good,theta_x_deg=self.start['theta_x_deg']+1)
        self.assertEqual(route_violation(bad,self.start,self.start,expected)['kind'],'global_orientation')

    def test_nonfinite_orientation_cannot_pass_live_guard(self):
        bad=dict(self.start,theta_x_deg=float('nan'))
        self.assertEqual(route_violation(bad,self.start,self.start,self.start)['kind'],'invalid_pose')

    def test_camera_shift_limit_retained_and_failure_snapshot_saved(self):
        camera=RackCamera.__new__(RackCamera)
        camera.failure=None
        camera.rejected_snapshot=None
        camera.latest=dict(time=time.monotonic(),score=.99,shift_px=[0,-2])
        self.assertEqual(camera.check()['shift_px'],[0,-2])
        camera.latest=dict(time=time.monotonic(),score=.99,shift_px=[1,-3])
        with self.assertRaisesRegex(ValueError,'shift_px='):
            camera.check()
        self.assertEqual(camera.rejected_snapshot['shift_px'],[1,-3])

    def test_hover_override_keeps_metric_and_pixel_limits(self):
        camera=RackCamera.__new__(RackCamera)
        camera.failure=None
        camera.rejected_snapshot=None
        camera.max_shift_px=4
        camera.latest=dict(time=time.monotonic(),score=.99,shift_px=[1,-3],equivalent_target_drift_mm=1.83)
        self.assertEqual(camera.check()['shift_px'],[1,-3])
        camera.latest=dict(time=time.monotonic(),score=.99,shift_px=[4,4],equivalent_target_drift_mm=3.25)
        with self.assertRaises(ValueError):camera.check()
        camera.latest=dict(time=time.monotonic(),score=.99,shift_px=[0,5],equivalent_target_drift_mm=2)
        with self.assertRaises(ValueError):camera.check()

    def test_resume_stays_at_stopped_height_and_rejects_changed_start(self):
        pose=dict(self.start,x_m=.2578,y_m=-.0144)
        prior=dict(scope='supervised_continuous_empty_gripper_hover_attempt',status='stopped',
                   motion_command_sent=True,reason='Rack moved, appearance changed or became occluded',
                   last_guard_pose=pose,stages=[{'status':'settled'},{'status':'settled'},
                   {'expected_endpoint':dict(pose,x_m=.4682725455,y_m=-.0140950406)}])
        points=resume_points(pose,self.rim,prior)
        self.assertEqual(len(points),2)
        self.assertEqual(points[-1][2],pose['z_m'])
        with self.assertRaises(ValueError):resume_points(dict(pose,x_m=.27),self.rim,prior)
        prior['reason']='Motion corridor violation'
        with self.assertRaises(ValueError):resume_points(pose,self.rim,prior)


if __name__=='__main__':
    unittest.main()
