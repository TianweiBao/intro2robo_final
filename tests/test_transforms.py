"""SE(3) validity, inverse, point direction and noncommutative composition."""
import unittest

import numpy as np

from pipette_sim.transforms import (RigidTransform, compose_transforms, invert_transform,
                                    make_transform_matrix, validate_transform_matrix)


class TransformTests(unittest.TestCase):
    def setUp(self):
        self.rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        self.T_base_from_rack = RigidTransform.from_rotation_translation(
            "base", "rack", rotation=self.rotation, translation=[.3, -.1, .185])

    def test_composition_with_inverse_is_identity_in_both_frames(self):
        pose = self.T_base_from_rack
        base_identity = compose_transforms(pose, invert_transform(pose))
        rack_identity = pose.inverse() @ pose
        self.assertEqual(base_identity.name, "T_base_from_base")
        self.assertEqual(rack_identity.name, "T_rack_from_rack")
        np.testing.assert_allclose(base_identity.matrix, np.eye(4), atol=1e-12)
        np.testing.assert_allclose(rack_identity.matrix, np.eye(4), atol=1e-12)

    def test_points_round_trip_rack_base_rack(self):
        points_rack = np.array([[0., 0., 0.], [.025, -.025, 0.], [.01, .02, -.03]])
        points_base = self.T_base_from_rack.transform_points(points_rack, from_frame="rack")
        actual = self.T_base_from_rack.inverse().transform_points(points_base, from_frame="base")
        np.testing.assert_allclose(actual, points_rack, atol=1e-12)
        np.testing.assert_allclose(points_base[0], [.3, -.1, .185])

    def test_noncommuting_rotation_translation_composition(self):
        T_rack_from_tube_1 = RigidTransform.from_rotation_translation("rack", "tube_1", translation=[.025, 0, 0])
        result = self.T_base_from_rack @ T_rack_from_tube_1
        self.assertEqual(result.name, "T_base_from_tube_1")
        np.testing.assert_allclose(result.transform_points([0, 0, 0], from_frame="tube_1"), [.3, -.075, .185])
        with self.assertRaises(ValueError):
            _ = T_rack_from_tube_1 @ self.T_base_from_rack

    def test_wrong_source_or_raw_matrix_composition_does_not_silently_pass(self):
        with self.assertRaises(ValueError):
            self.T_base_from_rack.transform_points([1, 2, 3], from_frame="base")
        with self.assertRaises(TypeError):
            _ = self.T_base_from_rack @ np.eye(4)
        with self.assertRaises(TypeError):
            self.T_base_from_rack.transform_points([1, 2, 3])

    def test_rejects_invalid_matrices_and_points(self):
        invalid = [np.eye(3), np.full((4, 4), np.nan), np.diag([-1., 1., 1., 1.]),
                   np.diag([2., 1., 1., 1.]), np.diag([1., 1., 1., 2.]), np.eye(4) + 1j]
        for matrix in invalid:
            with self.assertRaises(ValueError):
                validate_transform_matrix(matrix)
        for points in ([1, 2, 3, 1], [[1], [2], [3]], [1, np.inf, 2]):
            with self.assertRaises(ValueError):
                self.T_base_from_rack.transform_points(points, from_frame="rack")
        with self.assertRaises(ValueError):
            make_transform_matrix(translation=[1])
        with self.assertRaises(ValueError):
            RigidTransform("base", "", np.eye(4))

    def test_exported_matrix_is_a_copy(self):
        original = self.T_base_from_rack.matrix
        exported = self.T_base_from_rack.matrix
        exported[:] = np.nan
        np.testing.assert_array_equal(self.T_base_from_rack.matrix, original)


if __name__ == "__main__":
    unittest.main()
