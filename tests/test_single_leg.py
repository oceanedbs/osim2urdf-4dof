import xml.etree.ElementTree as ET

import numpy as np
import pytest

from osim2urdf.single_leg import center_femur_under_pelvis_com
from osim2urdf.urdf_tools import compute_world_transforms

from conftest import joint, link, robot


def test_femur_goes_under_pelvis_com_with_rotated_hip_frame():
    """Only the forward position changes, even if the COM is off the pelvis origin height."""
    r = ET.fromstring(robot(
        "leg", link("pelvis", 10.0, com=(-0.07, 0.03, 0.01)), link("hip"), link("femur_c", 5.0),
        joint("hip_c", "pelvis", "hip", xyz=(-0.05, -0.08, 0.0), rpy=(0.3, 1.2, -0.4)),
        joint("hip_c_childfix", "hip", "femur_c", "fixed", rpy=(0.1, 0.2, 0.3)),
    ))
    before = compute_world_transforms(r)
    center_femur_under_pelvis_com(r)
    after = compute_world_transforms(r)
    np.testing.assert_allclose(after["femur_c"][:3, 3], [-0.07, -0.08, 0], atol=1e-11)
    np.testing.assert_allclose(after["femur_c"][:3, :3], before["femur_c"][:3, :3], atol=1e-12)
    np.testing.assert_allclose(after["hip"], before["hip"], atol=1e-12)


def test_pelvis_without_inertial_is_rejected():
    r = ET.fromstring(robot("leg", link("pelvis"), link("femur_c", 5.0), joint("hip", "pelvis", "femur_c")))
    with pytest.raises(ValueError, match="no inertial"):
        center_femur_under_pelvis_com(r)
