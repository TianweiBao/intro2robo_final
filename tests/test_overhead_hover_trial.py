import copy
import unittest
from scripts.overhead_hover_trial import pose,make_teach,make_plan


class HoverTrialTests(unittest.TestCase):
    def setUp(self):
        self.reference=[.127,-.1016,.20]
        self.robot=pose([150,-100,370,90,0,0])
        self.teach=make_teach(self.reference,self.robot,'new_mount_01')
        self.preview=dict(scope='overhead_manual_selected_opening_hover_preview',
            clearance_above_rim_mm=20,estimated_rim_base_mm=[137,-96.6,180])
        self.settings=dict(max_orientation_difference_deg=.5,max_local_xy_mm=30,max_step_mm=5)

    def test_plan_is_local_xy_only_with_taught_tip_offset(self):
        result=make_plan(self.preview,self.teach,self.robot,'new_mount_01',self.settings)
        self.assertAlmostEqual(result['requested_xy_delta_mm'][0],10)
        self.assertAlmostEqual(result['requested_xy_delta_mm'][1],5)
        self.assertEqual(len(result['steps']),3)
        for step in result['steps']:
            self.assertAlmostEqual(step['tool_xyz_mm'][2],370)
            self.assertEqual(step['orientation_deg'],[90,0,0])
        self.assertEqual(result['z_motion_mm'],0)
        self.assertFalse(result['motion_command_sent'])
        self.assertFalse(result['insertion_authorized'])

    def test_rejects_changed_mount_orientation_low_tip_or_far_target(self):
        for mount,current,preview in [
            ('old_mount',self.robot,self.preview),
            ('new_mount_01',pose([150,-100,370,92,0,0]),self.preview),
            ('new_mount_01',pose([150,-100,360,90,0,0]),self.preview),
            ('new_mount_01',self.robot,dict(self.preview,estimated_rim_base_mm=[300,0,180]))]:
            with self.subTest(mount=mount,current=current),self.assertRaises(ValueError):
                make_plan(preview,self.teach,current,mount,self.settings)

    def test_old_teach_and_nonfinite_inputs_rejected(self):
        with self.assertRaises(ValueError):
            make_plan(self.preview,{'scope':'physical_fixed_orientation_rack_work_teach'},
                      self.robot,'new_mount_01',self.settings)
        with self.assertRaises(ValueError):
            pose([150,-100,float('nan'),90,0,0])
        with self.assertRaises(ValueError):
            make_teach(self.reference,self.robot,'')


if __name__=='__main__':
    unittest.main()
