import xml.etree.ElementTree as ET

import numpy as np
import pytest

from osim2urdf.config import load_config
from osim2urdf.urdf_tools import compute_world_transforms
from osim2urdf.validation.plot_com import com_position
from osim2urdf.validation.plot_com_angles import FORWARD_TIP, RIGHT_TIP, ComSweep, plot_com_angles

from conftest import joint, link, robot

ANGLES = np.radians([-20, 0, 15])


def pendulum(path, ankle_axis):
    """1 kg at the pelvis, 1 m above the ankle, foot-rooted, all joints at the ankle."""
    path.write_text(robot(
        "p", link("calcn_c"), link("talus_c"), link("tibia_c"), link("hip"), link("pelvis", 1.0),
        joint("subtalar_c", "calcn_c", "talus_c", axis=(1, 0, 0)),
        joint("ankle_c", "talus_c", "tibia_c", axis=ankle_axis),
        joint("hip_c_rotation2", "tibia_c", "hip", axis=(-1, 0, 0)),
        joint("hip_c_rotation1", "hip", "pelvis", xyz=(0, 1, 0), axis=(0, 0, 1)),
    ))
    return path


@pytest.mark.parametrize("ankle_axis", [(0, 0, 1), (0, 0, -1)])
def test_positive_angles_tip_forward_or_right_whatever_the_joint_sign(tmp_path, ankle_axis):
    s = ComSweep(pendulum(tmp_path / "p.urdf", ankle_axis))
    sin, cos, zero = np.sin(ANGLES), np.cos(ANGLES), 0 * ANGLES
    assert s.direction("ankle_c") is FORWARD_TIP and s.direction("subtalar_c") is RIGHT_TIP
    np.testing.assert_allclose(s.com("ankle_c", ANGLES), np.c_[sin, cos, zero], atol=1e-12)
    np.testing.assert_allclose(s.com("subtalar_c", ANGLES), np.c_[zero, cos, sin], atol=1e-12)
    np.testing.assert_allclose(s.com("hip_c_rotation2", ANGLES), np.c_[zero, cos, sin], atol=1e-12)


def test_unknown_joint_is_rejected(tmp_path):
    r = ET.parse(pendulum(tmp_path / "p.urdf", (0, 0, 1))).getroot()
    with pytest.raises(ValueError, match="'knee' is not a revolute joint"):
        compute_world_transforms(r, {"knee": 0.1})


def test_plot_is_written(tmp_path):
    pytest.importorskip("matplotlib")
    from osim2urdf.cli import main
    out = tmp_path / "angles.png"
    urdf = pendulum(tmp_path / "p.urdf", (0, 0, 1))
    main(["plot-com-angles", str(urdf), "-o", str(out), "--max-angle", "10"])
    assert out.read_bytes().startswith(b"\x89PNG")
    with pytest.raises(ValueError, match="max_angle"):
        plot_com_angles([urdf], out, max_angle=0)


def test_zero_angle_matches_static_com(pipeline_outputs):
    _, files = pipeline_outputs
    for stage in ["full", "4dof_no_aligned", "4dof"]:
        sweep = ComSweep(files[stage])
        for name in load_config().reduce.movable_joints:
            np.testing.assert_allclose(sweep.com(name, [0.0])[0], com_position(files[stage]).from_ankle, atol=1e-10)


def test_flexion_of_the_final_model_stays_in_the_sagittal_plane(pipeline_outputs):
    _, files = pipeline_outputs
    for stage in ["full", "4dof"]:
        for name in ["ankle_c", "hip_c_rotation1"]:
            np.testing.assert_allclose(ComSweep(files[stage]).com(name, ANGLES)[:, 2], 0, atol=1e-6)


def test_moving_kinematics_match_pinocchio(pipeline_outputs):
    pin = pytest.importorskip("pinocchio")
    _, files = pipeline_outputs
    for stage in ["full", "4dof_no_aligned", "4dof"]:
        sweep = ComSweep(files[stage])
        model = pin.buildModelFromUrdf(str(files[stage])); data = model.createData()
        q, angles = pin.neutral(model), {}
        for i, name in enumerate(j for js in sweep.movable.values() for j in js):
            angles[name] = 0.1 * (i + 1) * (-1) ** i
            q[model.joints[model.getJointId(name)].idx_q] = angles[name]
        pin.framesForwardKinematics(model, data, q)
        W = compute_world_transforms(sweep.robot, angles)
        for link_name in [sweep.pelvis, *sweep.feet]:
            T = data.oMf[model.getFrameId(link_name, pin.FrameType.BODY)].homogeneous
            np.testing.assert_allclose(T, W[link_name], atol=1e-10)
