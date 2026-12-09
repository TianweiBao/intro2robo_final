import copy
import unittest
import numpy as np
from scripts.check_side_working_height import load_inputs,height_result


class SideHeightTests(unittest.TestCase):
    def test_failed_pixel_fit_requires_diagnostic_opt_in_and_is_not_changed(self):
        calibration=dict(review=dict(passes_pixel_review=False))
        registration=dict(camera='side',diagnostic_only=True,T_base_from_side_camera=np.eye(4).tolist())
        original=copy.deepcopy(calibration)
        with self.assertRaises(ValueError): load_inputs(calibration,registration,False)
        np.testing.assert_array_equal(load_inputs(calibration,registration,True),np.eye(4))
        self.assertEqual(calibration,original)

    def test_height_uses_camera_transform_instead_of_forcing_reference(self):
        transform=np.diag([1.,-1.,-1.,1.]); transform[2,3]=.6
        result=height_result([.1,.2,.425],transform,175.5)
        self.assertAlmostEqual(result['predicted_z_mm'],175.)
        self.assertAlmostEqual(result['signed_error_mm'],-.5)
        self.assertAlmostEqual(result['position_base_m'][1],-.2)

    def test_invalid_transform_and_nonfinite_reference_rejected(self):
        with self.assertRaises(ValueError):
            load_inputs(dict(review=dict(passes_pixel_review=True)),dict(camera='side',T_base_from_side_camera=np.zeros((4,4)).tolist()),False)
        with self.assertRaises(ValueError): height_result([0,0,1],np.eye(4),float('nan'))


if __name__=='__main__': unittest.main()
