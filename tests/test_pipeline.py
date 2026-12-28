"""Whole pipeline on a real OpenSim model (see conftest.py to enable)."""
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from osim2urdf.config import load_config
from osim2urdf.transforms import origin_to_transform
from osim2urdf.urdf_tools import compute_world_transforms
from osim2urdf.validation.mass_com import (
    link_masses, osim_total_mass, urdf_mass_properties, welded_to_root,
)

AFTER_SINGLE_LEG = ["foot_base", "foot_base_boxes", "4dof_no_aligned", "4dof"]

# convert.py gives its massless intermediate links 1e-9 kg, and hidden bodies
# get 1e-8 kg, so that every frame stays valid for physics engines.
PLACEHOLDER = 1e-6


def real_masses(path):
    return {k: v for k, v in link_masses(path).items() if v > PLACEHOLDER}


def test_every_output_is_finite(pipeline_outputs):
    _, files = pipeline_outputs
    for path in files.values():
        text = path.read_text().lower()
        assert "nan" not in text and "inf" not in text.replace("inertia", "").replace("inertial", ""), path.name


def test_every_mesh_became_a_box(pipeline_outputs):
    """Fails when a mesh folder is missing (see OSIM2URDF_TEST_GEOMETRY)."""
    _, files = pipeline_outputs
    r = ET.parse(files["foot_base_boxes"]).getroot()
    meshes = [m.get("filename") for m in r.iter("mesh")]
    assert meshes == []


def test_conversion_keeps_total_mass(pipeline_outputs):
    model, files = pipeline_outputs
    assert sum(real_masses(files["full"]).values()) == pytest.approx(osim_total_mass(model), rel=1e-12)
    placeholders = [m for m in link_masses(files["full"]).values() if m <= PLACEHOLDER]
    assert sum(placeholders) < 1e-6


def test_single_leg_masses(pipeline_outputs):
    _, files = pipeline_outputs
    cfg = load_config()
    full, leg = real_masses(files["full"]), real_masses(files["single_leg"])
    for body in cfg.single_leg.bodies:
        assert leg[f"{body}_c"] == pytest.approx(full[f"{body}_r"] + full[f"{body}_l"], rel=1e-12)
    removed = sum(m for name, m in full.items() if name.rsplit("_", 1)[0] in cfg.single_leg.removed_bodies)
    hidden = sum(full[n] for n in cfg.single_leg.hidden_bodies)   # now placeholders
    assert sum(leg.values()) == pytest.approx(sum(full.values()) - removed - hidden, rel=1e-12)


def test_merged_leg_is_the_average_of_both_legs(opensim_model, tmp_path):
    """Leg frames lie midway between left and right ones, and keep their orientation."""
    pytest.importorskip("pyvista")
    from osim2urdf import run
    model, geometry = opensim_model
    cfg = load_config()
    cfg.single_leg.centre_femur_on_pelvis_com = False
    files = run(model, tmp_path, mesh_dir=geometry, name="model", config=cfg)

    def in_pelvis(path):
        W = compute_world_transforms(ET.parse(path).getroot())
        return {name: np.linalg.inv(W["pelvis"]) @ T for name, T in W.items()}

    full, leg = in_pelvis(files["full"]), in_pelvis(files["single_leg"])
    for body in cfg.single_leg.bodies:
        middle = (full[f"{body}_r"][:3, 3] + full[f"{body}_l"][:3, 3]) / 2
        np.testing.assert_allclose(leg[f"{body}_c"][:3, 3], middle, atol=1e-9, err_msg=body)
        np.testing.assert_allclose(leg[f"{body}_c"][:3, :3], full[f"{body}_r"][:3, :3], atol=1e-9)


def test_femur_is_under_the_pelvis_com(pipeline_outputs):
    """Forward position of the pelvis COM, height of the hip joints, on the midline."""
    _, files = pipeline_outputs
    full, leg = (ET.parse(files[k]).getroot() for k in ("full", "single_leg"))
    W_full, W_leg = compute_world_transforms(full), compute_world_transforms(leg)
    pelvis = next(l for l in leg.findall("link") if l.get("name") == "pelvis")
    com = origin_to_transform(pelvis.find("inertial/origin"))[:3, 3]
    hip = (np.linalg.inv(W_full["pelvis"]) @ W_full["femur_r"])[:3, 3]
    femur = (np.linalg.inv(W_leg["pelvis"]) @ W_leg["femur_c"])[:3, 3]
    np.testing.assert_allclose(femur, [com[0], hip[1], 0], atol=1e-9)


@pytest.mark.parametrize("stage", AFTER_SINGLE_LEG)
def test_later_steps_keep_mass_com_and_inertia(pipeline_outputs, stage):
    """Re-rooting, box meshes, reduction and axis alignment must not move any mass."""
    _, files = pipeline_outputs
    ref = urdf_mass_properties(files["single_leg"], ref_link="pelvis")
    p = urdf_mass_properties(files[stage], ref_link="pelvis")
    assert p.mass == pytest.approx(ref.mass, rel=1e-11)
    np.testing.assert_allclose(p.com, ref.com, atol=1e-10)
    np.testing.assert_allclose(p.inertia, ref.inertia, atol=1e-9)


def test_final_model_has_configured_movable_joints(pipeline_outputs):
    _, files = pipeline_outputs
    r = ET.parse(files["4dof"]).getroot()
    movable = {j.get("name") for j in r.findall("joint") if j.get("type") != "fixed"}
    assert movable == set(load_config().reduce.movable_joints)
    assert welded_to_root(files["4dof"])[1] == "calcn_c"


def test_final_model_axes_point_along_configured_world_directions(pipeline_outputs):
    _, files = pipeline_outputs
    r = ET.parse(files["4dof"]).getroot()
    W = compute_world_transforms(r)
    for name, target in load_config().align_axes.items():
        j = next(j for j in r.findall("joint") if j.get("name") == name)
        R = (W[j.find("parent").get("link")] @ origin_to_transform(j.find("origin")))[:3, :3]
        axis = np.array([float(x) for x in j.find("axis").get("xyz").split()])
        np.testing.assert_allclose(R @ axis, target, atol=1e-10)


def test_com_matches_pinocchio_up_to_welded_bodies(pipeline_outputs):
    """Independent check of our forward kinematics, and of the pinocchio caveat."""
    pin = pytest.importorskip("pinocchio")
    _, files = pipeline_outputs
    for key in ["full", "4dof"]:
        path = files[key]
        model = pin.buildModelFromUrdf(str(path)); data = model.createData()
        q = pin.neutral(model)
        com_pin = pin.centerOfMass(model, data, q)
        mass_pin = pin.computeTotalMass(model)

        masses = link_masses(path)
        welded = set(welded_to_root(path))
        root = ET.parse(path).getroot()
        W = compute_world_transforms(root)
        m_tot, mc = 0.0, np.zeros(3)
        for l in root.findall("link"):
            if l.find("inertial") is None or l.get("name") in welded:
                continue
            T = W[l.get("name")] @ origin_to_transform(l.find("inertial/origin"))
            m_tot += masses[l.get("name")]; mc += masses[l.get("name")] * T[:3, 3]
        assert mass_pin == pytest.approx(m_tot, rel=1e-12)
        np.testing.assert_allclose(com_pin, mc / m_tot, atol=1e-10)
