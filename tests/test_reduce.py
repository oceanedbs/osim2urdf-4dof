import xml.etree.ElementTree as ET

import numpy as np
import pytest

from osim2urdf.reduce import InertiaAggregate, parallel_axis_matrix, reduce_urdf
from osim2urdf.transforms import rpy_to_matrix
from osim2urdf.validation.mass_com import urdf_mass_properties

MOVABLE = ["subtalar_c", "ankle_c", "hip_c_rotation2", "hip_c_rotation1"]


def joints_by_type(path):
    r = ET.parse(path).getroot()
    return {j.get("name"): j.get("type") for j in r.findall("joint")}


def link_names(path):
    return {l.get("name") for l in ET.parse(path).getroot().findall("link")}


# -- inertia algebra --------------------------------------------------------

def test_parallel_axis_matrix_matches_point_mass():
    p = np.array([0.3, -0.2, 0.5])
    # inertia of a unit point mass at p about the origin
    expected = np.array([[p[1]**2 + p[2]**2, -p[0]*p[1], -p[0]*p[2]],
                         [-p[0]*p[1], p[0]**2 + p[2]**2, -p[1]*p[2]],
                         [-p[0]*p[2], -p[1]*p[2], p[0]**2 + p[1]**2]])
    np.testing.assert_allclose(parallel_axis_matrix(p), expected)


def test_aggregate_matches_point_cloud():
    """Lumping bodies made of point masses equals treating all points as one body."""
    rng = np.random.default_rng(1)
    clouds = [(rng.uniform(0.1, 1, 6), rng.normal(size=(6, 3))) for _ in range(3)]

    def body(masses, pts):
        m = masses.sum(); c = masses @ pts / m
        I = sum(mi * parallel_axis_matrix(p - c) for mi, p in zip(masses, pts))
        return m, c, I

    agg = InertiaAggregate.zero()
    for masses, pts in clouds:
        agg.add_rigid_body(*body(masses, pts))
    m, c, I = agg.to_com_inertia()

    all_m = np.concatenate([cl[0] for cl in clouds]); all_p = np.vstack([cl[1] for cl in clouds])
    m_ref, c_ref, I_ref = body(all_m, all_p)
    assert m == pytest.approx(m_ref)
    np.testing.assert_allclose(c, c_ref, atol=1e-12)
    np.testing.assert_allclose(I, I_ref, atol=1e-12)


# -- reduce_urdf on a synthetic leg ----------------------------------------

@pytest.mark.parametrize("com_split", [True, False])
def test_reduction_keeps_mass_com_and_inertia(foot_rooted_leg, tmp_path, com_split):
    out = tmp_path / "leg_4dof.urdf"
    reduce_urdf(foot_rooted_leg, out, keep_movable_joints=MOVABLE, add_com_split=com_split)

    before = urdf_mass_properties(foot_rooted_leg, ref_link="pelvis")
    after = urdf_mass_properties(out, ref_link="pelvis")
    assert after.mass == pytest.approx(before.mass, rel=1e-11)
    np.testing.assert_allclose(after.com, before.com, atol=1e-10)
    np.testing.assert_allclose(after.inertia, before.inertia, atol=1e-9)


def test_reduction_keeps_only_requested_movable_joints(foot_rooted_leg, tmp_path):
    out = tmp_path / "leg_4dof.urdf"
    reduce_urdf(foot_rooted_leg, out, keep_movable_joints=MOVABLE)
    types = joints_by_type(out)
    assert {n for n, t in types.items() if t != "fixed"} == set(MOVABLE)
    assert types["knee_c"] == "fixed"          # on the path, frozen at q=0
    assert "world_z_to_calcn_c" in types       # kept by default (foot from config)
    # side branches are lumped and removed; COM split adds two links
    names = link_names(out)
    assert not names & {"toes_c", "patella_c", "torso", "arm"}
    assert {"torso_lower", "torso_upper"} <= names


def test_side_branches_are_lumped_into_nearest_kept_link(foot_rooted_leg, tmp_path):
    out = tmp_path / "leg_4dof.urdf"
    reduce_urdf(foot_rooted_leg, out, keep_movable_joints=MOVABLE, add_com_split=False)
    from osim2urdf.validation.mass_com import link_masses
    m = link_masses(out)
    assert m["calcn_c"] == pytest.approx(1.2 + 0.3)            # + toes
    assert m["tibia_c"] == pytest.approx(3.5 + 0.08)           # + patella
    assert m["pelvis"] == pytest.approx(11.0 + 26.0 + 4.0)     # + torso + arm


def test_com_split_places_upper_body_frame_at_its_com_height(foot_rooted_leg, tmp_path):
    """com_point sits on the world vertical through the pelvis, at the upper-body COM height."""
    out = tmp_path / "leg_4dof.urdf"
    reduce_urdf(foot_rooted_leg, out, keep_movable_joints=MOVABLE, add_com_split=True)
    from osim2urdf.transforms import origin_to_transform
    from osim2urdf.urdf_tools import compute_world_transforms
    from osim2urdf.validation.mass_com import link_masses
    m = link_masses(out)
    assert m["pelvis"] == pytest.approx(11.0)
    assert m["torso_upper"] == pytest.approx(26.0 + 4.0)

    r = ET.parse(out).getroot()
    W = compute_world_transforms(r)
    upper = next(l for l in r.findall("link") if l.get("name") == "torso_upper")
    com_upper = (W["torso_upper"] @ origin_to_transform(upper.find("inertial/origin")))[:3, 3]
    frame, pelvis = W["torso_upper"][:3, 3], W["pelvis"][:3, 3]
    np.testing.assert_allclose(frame[:2], pelvis[:2], atol=1e-10)     # straight above the pelvis origin
    assert frame[2] == pytest.approx(com_upper[2], abs=1e-10)         # at the COM height
    assert frame[2] > pelvis[2]                                       # the upper body is above the pelvis


def test_rename_joints(foot_rooted_leg, tmp_path):
    out = tmp_path / "leg_4dof.urdf"
    reduce_urdf(foot_rooted_leg, out, keep_movable_joints=MOVABLE, rename_joints=True)
    movable = {n for n, t in joints_by_type(out).items() if t != "fixed"}
    assert movable == {"ankle_eversion", "ankle_flexion", "hip_abduction", "hip_flexion"}


def test_movable_joint_off_path_is_rejected(foot_rooted_leg, tmp_path):
    with pytest.raises(RuntimeError, match="not on the root->pelvis path"):
        reduce_urdf(foot_rooted_leg, tmp_path / "x.urdf", keep_movable_joints=MOVABLE + ["shoulder"])
