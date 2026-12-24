import numpy as np
import pytest

from osim2urdf.transforms import (
    invert_transform, matrix_to_rpy, normalize_vec, origin_to_transform,
    rpy_to_matrix, transform_from_xyz_rpy, transform_to_xyz_rpy,
)

RNG = np.random.default_rng(0)


def random_rpy(n):
    rpy = RNG.uniform(-np.pi, np.pi, size=(n, 3))
    rpy[:, 1] = RNG.uniform(-np.pi / 2 + 1e-3, np.pi / 2 - 1e-3, size=n)  # away from gimbal lock
    return rpy


class FakeOrigin:
    def __init__(self, **attrs):
        self.attrs = attrs

    def get(self, key, default=None):
        return self.attrs.get(key, default)


def test_rotation_is_orthonormal():
    for rpy in random_rpy(50):
        R = rpy_to_matrix(rpy)
        np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-12)
        assert np.linalg.det(R) == pytest.approx(1.0)


def test_rpy_convention_is_z_y_x():
    r, p, y = 0.3, -0.4, 1.1
    Rx = rpy_to_matrix([r, 0, 0]); Ry = rpy_to_matrix([0, p, 0]); Rz = rpy_to_matrix([0, 0, y])
    np.testing.assert_allclose(rpy_to_matrix([r, p, y]), Rz @ Ry @ Rx, atol=1e-14)
    np.testing.assert_allclose(Rz @ [1, 0, 0], [np.cos(y), np.sin(y), 0], atol=1e-14)


def test_rpy_round_trip():
    for rpy in random_rpy(200):
        np.testing.assert_allclose(matrix_to_rpy(rpy_to_matrix(rpy)), rpy, atol=1e-10)


@pytest.mark.parametrize("pitch", [np.pi / 2, -np.pi / 2, np.pi / 2 - 1e-12])
def test_gimbal_lock_gives_same_rotation_and_no_nan(pitch):
    R = rpy_to_matrix([0.4, pitch, -0.7])
    rpy = matrix_to_rpy(R)
    assert np.all(np.isfinite(rpy))
    np.testing.assert_allclose(rpy_to_matrix(rpy), R, atol=1e-6)


def test_matrix_to_rpy_tolerates_rounding_beyond_unit():
    R = rpy_to_matrix([0.0, np.pi / 2, 0.0])
    R[2, 0] = -1.0 - 1e-15  # |sin(pitch)| slightly above 1 after rounding
    assert np.all(np.isfinite(matrix_to_rpy(R)))


def test_invert_transform():
    for rpy in random_rpy(20):
        T = transform_from_xyz_rpy(RNG.normal(size=3), rpy)
        np.testing.assert_allclose(invert_transform(T) @ T, np.eye(4), atol=1e-12)


def test_transform_to_xyz_rpy_round_trip():
    xyz, rpy = np.array([0.1, -0.2, 0.3]), np.array([0.2, 0.3, -0.4])
    xyz2, rpy2 = transform_to_xyz_rpy(transform_from_xyz_rpy(xyz, rpy))
    np.testing.assert_allclose(xyz2, xyz, atol=1e-14)
    np.testing.assert_allclose(rpy2, rpy, atol=1e-12)


def test_origin_to_transform():
    np.testing.assert_array_equal(origin_to_transform(None), np.eye(4))
    T = origin_to_transform(FakeOrigin(xyz="1 2 3", rpy="0 0 1.5707963267948966"))
    np.testing.assert_allclose(T[:3, 3], [1, 2, 3])
    np.testing.assert_allclose(T[:3, :3] @ [1, 0, 0], [0, 1, 0], atol=1e-15)
    # missing or malformed attributes fall back to zero
    np.testing.assert_array_equal(origin_to_transform(FakeOrigin(xyz="1 2")), np.eye(4))


def test_normalize_vec():
    np.testing.assert_allclose(normalize_vec([3, 0, 4]), [0.6, 0, 0.8])
    with pytest.raises(ValueError):
        normalize_vec([0, 0, 0])
