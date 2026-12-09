"""Hover previews must remain tip estimates, never executable tool poses."""
import unittest
import numpy as np
from scripts.preview_overhead_hover import hover_preview


class OverheadHoverPreviewTests(unittest.TestCase):
    def setUp(self):
        self.calibration=dict(camera='overhead',review=dict(passes_pixel_review=True),
            camera_matrix=[[1000.,0,640],[0,1000.,360],[0,0,1]],distortion_coefficients=[0]*5)
        pose=np.eye(4)
        pose[:3,:3]=np.diag([1.,-1.,-1.])
        pose[2,3]=.8
        self.registration=dict(camera='overhead',T_base_from_overhead_camera=pose.tolist(),
                               accepted_for_hardware=False,measurement_review=dict(height_above_plate_mm=180))

    def test_tip_hover_height_not_tool_command_or_motion_authorization(self):
        report=hover_preview([640,360],self.calibration,self.registration,181.61,20)
        np.testing.assert_allclose(report['estimated_rim_base_mm'],[0,0,181.61])
        np.testing.assert_allclose(report['estimated_tip_hover_base_mm'],[0,0,201.61])
        self.assertIsNone(report['robot_tool_origin_target'])
        for flag in ('motion_command_sent','pipette_actuated','robot_motion_authorized','ready_for_execution'):
            self.assertFalse(report[flag])

    def test_rejects_insertion_and_low_clearance(self):
        for height,clearance in [(181.61,-20),(181.61,0),(181.61,10),(-1,20),(float('nan'),20)]:
            with self.subTest(height=height,clearance=clearance),self.assertRaises(ValueError):
                hover_preview([640,360],self.calibration,self.registration,height,clearance)
    def test_higher_clearance_is_preview_only(self):
        report=hover_preview([640,360],self.calibration,self.registration,181.61,100)
        self.assertAlmostEqual(report['estimated_tip_hover_base_mm'][2],281.61)
        self.assertFalse(report['ready_for_execution'])


if __name__=='__main__':
    unittest.main()
