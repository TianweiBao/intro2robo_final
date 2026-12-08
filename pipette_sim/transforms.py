"""Rigid transforms with explicit direction: T_A_from_B maps B points into A.

Use RigidTransform for application code: composition checks the intermediate
frame, and point transforms require the caller to name the point's source frame.
The *_matrix helpers support existing OpenCV/NumPy APIs without frame labels.
Units are meters; rotations and homogeneous points use column-vector convention.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re

import numpy as np


def validate_transform_matrix(T_A_from_B):
    """Validate SE(3), returning a detached float64 copy without repairing input."""
    if np.iscomplexobj(T_A_from_B):
        raise ValueError("Rigid transforms must have real values")
    matrix = np.array(T_A_from_B, dtype=float, copy=True)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError("A rigid transform must be a finite 4x4 matrix")
    rotation = matrix[:3, :3]
    if (not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-9, rtol=0)
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6, rtol=0)
            or not np.isclose(np.linalg.det(rotation), 1., atol=1e-6, rtol=0)):
        raise ValueError("Expected homogeneous row [0,0,0,1] and a proper orthonormal rotation (det=+1)")
    return matrix


def make_transform_matrix(rotation=None, translation=None):
    """Build an unlabeled T_A_from_B; translation is B's origin expressed in A."""
    matrix = np.eye(4)
    if rotation is not None:
        if np.iscomplexobj(rotation):
            raise ValueError("Rotation must have real values")
        rotation = np.asarray(rotation, float)
        if rotation.shape != (3, 3):
            raise ValueError("Rotation must have shape (3,3)")
        matrix[:3, :3] = rotation
    if translation is not None:
        if np.iscomplexobj(translation):
            raise ValueError("Translation must have real values")
        translation = np.asarray(translation, float)
        if translation.shape != (3,):
            raise ValueError("Translation must have shape (3,)")
        matrix[:3, 3] = translation
    return validate_transform_matrix(matrix)


def invert_transform_matrix(T_A_from_B):
    """Return unlabeled T_B_from_A. Prefer invert_transform for frame checking."""
    matrix = validate_transform_matrix(T_A_from_B)
    rotation = matrix[:3, :3].T
    return make_transform_matrix(rotation, -rotation @ matrix[:3, 3])


def transform_points_matrix(T_A_from_B, points_B):
    """Unlabeled NumPy compatibility helper: (...,3) points B -> (...,3) in A."""
    matrix = validate_transform_matrix(T_A_from_B)
    if np.iscomplexobj(points_B):
        raise ValueError("Points must have real coordinates")
    points = np.asarray(points_B, float)
    if points.ndim < 1 or points.shape[-1] != 3 or not np.isfinite(points).all():
        raise ValueError("Points must be finite with shape (3,) or (...,3)")
    return points @ matrix[:3, :3].T + matrix[:3, 3]


@dataclass(frozen=True, init=False, eq=False)
class RigidTransform:
    """A named T_to_frame_from_from_frame; @ accepts only compatible transforms.

    Example:
        T_base_from_rack = T_base_from_side_camera @ T_side_camera_from_rack
        p_base = T_base_from_rack.transform_points(p_rack, from_frame="rack")

    Access .matrix explicitly when interoperating with NumPy/OpenCV. It returns
    a copy, so modifying an exported array cannot invalidate this transform.
    """

    to_frame: str
    from_frame: str
    _matrix: np.ndarray = field(repr=False)

    def __init__(self, to_frame, from_frame, matrix):
        for name in (to_frame, from_frame):
            if not isinstance(name, str) or re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name) is None:
                raise ValueError("Frames must have explicit nonempty identifier names")
        object.__setattr__(self, "to_frame", to_frame)
        object.__setattr__(self, "from_frame", from_frame)
        object.__setattr__(self, "_matrix", validate_transform_matrix(matrix))

    @property
    def name(self):
        return f"T_{self.to_frame}_from_{self.from_frame}"

    @property
    def matrix(self):
        return self._matrix.copy()

    @classmethod
    def from_rotation_translation(cls, to_frame, from_frame, *, rotation=None, translation=None):
        return cls(to_frame, from_frame, make_transform_matrix(rotation, translation))

    def __matmul__(self, other):
        if not isinstance(other, RigidTransform):
            raise TypeError("@ requires another RigidTransform; use transform_points(..., from_frame=...) for points")
        if self.from_frame != other.to_frame:
            raise ValueError(f"Cannot compose {self.name} @ {other.name}: intermediate frames do not match")
        return RigidTransform(self.to_frame, other.from_frame, self._matrix @ other._matrix)

    def inverse(self):
        return RigidTransform(self.from_frame, self.to_frame, invert_transform_matrix(self._matrix))

    def transform_points(self, points_B, *, from_frame):
        if from_frame != self.from_frame:
            raise ValueError(f"{self.name} requires points in {self.from_frame}, got {from_frame}")
        return transform_points_matrix(self._matrix, points_B)

    def to_dict(self):
        return dict(to_frame=self.to_frame, from_frame=self.from_frame, matrix=self._matrix.tolist())


def compose_transforms(*transforms):
    """Left-to-right matrix product: compose(T_A_from_B, T_B_from_C) -> T_A_from_C."""
    if not transforms or not all(isinstance(t, RigidTransform) for t in transforms):
        raise TypeError("Provide one or more RigidTransform instances")
    result = transforms[0]
    for next_transform in transforms[1:]:
        result = result @ next_transform
    return result


def invert_transform(T_A_from_B):
    """Invert a named transform and swap its source/destination frame labels."""
    if not isinstance(T_A_from_B, RigidTransform):
        raise TypeError("Expected RigidTransform")
    return T_A_from_B.inverse()
