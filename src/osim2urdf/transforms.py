"""Rigid-transform helpers shared by every step.

Convention: rpy = (roll, pitch, yaw) with R = Rz(yaw) @ Ry(pitch) @ Rx(roll),
as in URDF.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np


def rpy_to_matrix(rpy) -> np.ndarray:
    r, p, y = rpy
    cr, sr = np.cos(r), np.sin(r)
    cp, sp = np.cos(p), np.sin(p)
    cy, sy = np.cos(y), np.sin(y)

    Rx = np.array([[1, 0, 0],
                   [0, cr, -sr],
                   [0, sr, cr]], dtype=float)
    Ry = np.array([[cp, 0, sp],
                   [0, 1, 0],
                   [-sp, 0, cp]], dtype=float)
    Rz = np.array([[cy, -sy, 0],
                   [sy,  cy, 0],
                   [0,   0,  1]], dtype=float)
    return Rz @ Ry @ Rx


def matrix_to_rpy(R) -> np.ndarray:
    R = np.asarray(R, dtype=float)
    sy = float(np.clip(-R[2, 0], -1.0, 1.0))  # rounding can push |sin(pitch)| past 1
    cy = np.sqrt(1.0 - sy * sy)

    if cy > 1e-9:
        r = np.arctan2(R[2, 1], R[2, 2])
        p = np.arcsin(sy)
        y = np.arctan2(R[1, 0], R[0, 0])
    else:
        # Gimbal lock (pitch = +/-90 deg): roll and yaw are coupled, put it all in roll.
        r = np.arctan2(-R[1, 2], R[1, 1])
        p = np.arcsin(sy)
        y = 0.0

    return np.array([r, p, y], dtype=float)


def axis_angle_to_matrix(axis, angle: float) -> np.ndarray:
    """Rotation of ``angle`` [rad] about ``axis`` (Rodrigues' formula)."""
    x, y, z = normalize_vec(axis)
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]], dtype=float)
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def transform_from_xyz_rpy(xyz, rpy) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = rpy_to_matrix(rpy)
    T[:3, 3] = np.asarray(xyz, dtype=float)
    return T


def invert_transform(T) -> np.ndarray:
    T = np.asarray(T, dtype=float)
    R = T[:3, :3]
    t = T[:3, 3]
    Ti = np.eye(4)
    Ti[:3, :3] = R.T
    Ti[:3, 3] = -(R.T @ t)
    return Ti


def transform_to_xyz_rpy(T) -> Tuple[np.ndarray, np.ndarray]:
    T = np.asarray(T, dtype=float)
    return T[:3, 3].copy(), matrix_to_rpy(T[:3, :3])


def origin_to_transform(origin_elem) -> np.ndarray:
    """4x4 transform of a URDF <origin> element (identity if missing)."""
    T = np.eye(4)
    if origin_elem is None:
        return T
    xyz = np.fromstring(origin_elem.get("xyz", "0 0 0"), sep=" ", dtype=float)
    rpy = np.fromstring(origin_elem.get("rpy", "0 0 0"), sep=" ", dtype=float)
    if xyz.size != 3:
        xyz = np.zeros(3)
    if rpy.size != 3:
        rpy = np.zeros(3)
    T[:3, :3] = rpy_to_matrix(rpy)
    T[:3, 3] = xyz
    return T


def normalize_vec(v, eps: float = 1e-12) -> np.ndarray:
    v = np.asarray(v, dtype=float).reshape(3)
    n = np.linalg.norm(v)
    if n < eps:
        raise ValueError(f"Cannot normalize near-zero vector: {v}")
    return v / n
