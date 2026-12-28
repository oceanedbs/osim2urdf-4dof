import numpy as np
import pytest

from osim2urdf.validation.plot_com import com_position, plot_com

from conftest import joint, link, robot


def write(path, *elements):
    path.write_text(robot("m", *elements))
    return path


@pytest.fixture
def two_legs(tmp_path):
    """Rooted at the pelvis; ankles at x = 0.1 and 0.3, COM at (0.05, 0, 0)."""
    return write(
        tmp_path / "two.urdf",
        link("pelvis", 2.0), link("talus_r", 1.0), link("talus_l", 1.0, com=(-0.2, 2.0, 0)),
        joint("r", "pelvis", "talus_r", xyz=(0.1, -1.0, 0.1)),
        joint("l", "pelvis", "talus_l", xyz=(0.3, -1.0, -0.1)),
    )


@pytest.fixture
def one_leg(tmp_path):
    """Rooted at the ankle, whose frame is turned 90 deg about x (z up)."""
    return write(
        tmp_path / "one.urdf",
        link("talus_c", 1.0), link("pelvis", 3.0),
        joint("c", "talus_c", "pelvis", xyz=(0.2, 0, 1.0), rpy=(np.pi / 2, 0, 0)),
    )


def test_com_from_pelvis_and_mean_ankle(two_legs):
    p = com_position(two_legs)
    np.testing.assert_allclose(p.from_pelvis, [0.05, 0, 0.0], atol=1e-12)
    np.testing.assert_allclose(p.ankle, [0.2, -1.0, 0], atol=1e-12)
    np.testing.assert_allclose(p.from_ankle, [-0.15, 1.0, 0], atol=1e-12)


def test_com_uses_pelvis_axes_whatever_the_root(one_leg):
    p = com_position(one_leg)
    np.testing.assert_allclose(p.from_pelvis, [-0.05, -0.25, 0], atol=1e-12)
    np.testing.assert_allclose(p.from_ankle, [0.15, 0.75, 0], atol=1e-12)


def test_missing_links_are_reported(two_legs):
    with pytest.raises(ValueError, match="no link 'hip'"):
        com_position(two_legs, ref_link="hip")
    with pytest.raises(ValueError, match="ankle links"):
        com_position(two_legs, ankle_links=["foot"])


def test_plot_is_written(two_legs, one_leg, tmp_path):
    pytest.importorskip("matplotlib")
    from osim2urdf.cli import main
    out = tmp_path / "new" / "com.png"
    main(["plot-com", str(two_legs), str(one_leg), "-o", str(out), "--labels", "two", "one"])
    assert out.read_bytes().startswith(b"\x89PNG")
    with pytest.raises(ValueError, match="1 labels for 2 URDFs"):
        plot_com([two_legs, one_leg], out, labels=["two"])


def test_only_the_single_leg_step_moves_the_com(pipeline_outputs):
    _, files = pipeline_outputs
    ref = com_position(files["single_leg"])
    for stage in ["foot_base", "foot_base_boxes", "4dof_no_aligned", "4dof"]:
        p = com_position(files[stage])
        np.testing.assert_allclose(p.from_pelvis, ref.from_pelvis, atol=1e-10)
        np.testing.assert_allclose(p.from_ankle, ref.from_ankle, atol=1e-10)
