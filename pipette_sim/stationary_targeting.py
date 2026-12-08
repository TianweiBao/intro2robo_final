"""Distortion-aware ray/known-height intersection for fixed side/overhead cameras.

A plate-plane homography must not be used unchanged at tube-rim height. Inputs
are explicit candidate calibration and a separately measured/validated plane Z.
"""
import cv2
import numpy as np


def pixel_to_base_plane(pixel_xy, intrinsics, base_from_camera, plane_z_m):
    pixel = np.asarray(pixel_xy, float)
    pose = np.asarray(base_from_camera, float)
    if (pixel.shape != (2,) or not np.isfinite(pixel).all() or not np.isfinite(plane_z_m)
            or pose.shape != (4, 4) or not np.isfinite(pose).all()
            or not np.allclose(pose[3], [0, 0, 0, 1])
            or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(pose[:3, :3]), 1.)):
        raise ValueError("Pixel, plane and rigid camera transform must be finite/valid")
    normalized = cv2.undistortPoints(pixel.reshape(1, 1, 2), np.asarray(intrinsics['camera_matrix'], float),
                                   np.asarray(intrinsics['distortion_coefficients'], float)).ravel()
    direction = pose[:3, :3] @ np.r_[normalized, 1.]
    if abs(direction[2]) < 1e-9:
        raise ValueError("Camera ray is parallel to target plane")
    distance = (plane_z_m-pose[2, 3])/direction[2]
    if distance <= 0:
        raise ValueError("Target plane lies behind the camera")
    return pose[:3, 3]+distance*direction
