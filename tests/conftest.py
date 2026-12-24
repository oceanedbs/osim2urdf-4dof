"""Shared fixtures.

Integration tests run the whole pipeline on a real OpenSim model. They are
skipped unless OSIM2URDF_TEST_MODEL points to RajagopalLaiUhlrich2023.osim
(shipped with OpenSim 4.x under Models/Rajagopal, and in the opensim-models
repository). OSIM2URDF_TEST_GEOMETRY lists the mesh folders, separated by
os.pathsep (":" on Linux/macOS); by default the Geometry folder next to the
model, then the shared Geometry folder two levels up (opensim-models layout).
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from osim2urdf.transforms import rpy_to_matrix


# ---------------------------------------------------------------------------
# Synthetic URDF builder
# ---------------------------------------------------------------------------

def inertia_attrs(principal, rpy) -> str:
    """URDF inertia attributes of a valid tensor: R diag(principal) R^T."""
    R = rpy_to_matrix(rpy)
    I = (R @ np.diag(principal) @ R.T).tolist()  # plain floats, so repr() is a number
    return (f'ixx="{I[0][0]!r}" iyy="{I[1][1]!r}" izz="{I[2][2]!r}" '
            f'ixy="{I[0][1]!r}" ixz="{I[0][2]!r}" iyz="{I[1][2]!r}"')


def link(name, mass=None, com=(0, 0, 0), rpy=(0, 0, 0), principal=(0.01, 0.02, 0.03), inertia_rpy=(0, 0, 0)) -> str:
    if mass is None:
        return f'  <link name="{name}"/>'
    return (f'  <link name="{name}">\n'
            f'    <inertial>\n'
            f'      <origin xyz="{com[0]!r} {com[1]!r} {com[2]!r}" rpy="{rpy[0]!r} {rpy[1]!r} {rpy[2]!r}"/>\n'
            f'      <mass value="{mass!r}"/>\n'
            f'      <inertia {inertia_attrs(principal, inertia_rpy)}/>\n'
            f'    </inertial>\n'
            f'  </link>')


def joint(name, parent, child, jtype="revolute", xyz=(0, 0, 0), rpy=(0, 0, 0), axis=(0, 0, 1)) -> str:
    extra = ""
    if jtype != "fixed":
        extra = (f'\n    <axis xyz="{axis[0]} {axis[1]} {axis[2]}"/>'
                 f'\n    <limit lower="-1" upper="1" effort="100" velocity="10"/>')
    return (f'  <joint name="{name}" type="{jtype}">\n'
            f'    <parent link="{parent}"/>\n    <child link="{child}"/>\n'
            f'    <origin xyz="{xyz[0]!r} {xyz[1]!r} {xyz[2]!r}" rpy="{rpy[0]!r} {rpy[1]!r} {rpy[2]!r}"/>{extra}\n'
            f'  </joint>')


def robot(name, *elements) -> str:
    return f'<?xml version="1.0"?>\n<robot name="{name}">\n' + "\n".join(elements) + "\n</robot>\n"


@pytest.fixture
def foot_rooted_leg(tmp_path) -> Path:
    """Small single-leg model rooted at the foot, named like the pipeline output.

    Path world_z -> calcn_c -> talus_c -> tibia_c -> femur_c -> hip frames -> pelvis,
    with side branches (toes, patella, torso + arm) to be lumped by the reduction.
    """
    text = robot(
        "test_leg",
        link("world_z"),
        link("calcn_c", 1.2, com=(0.05, 0.01, 0.02), rpy=(0.1, 0.0, 0.3), principal=(0.002, 0.005, 0.006), inertia_rpy=(0.2, 0.1, 0)),
        link("toes_c", 0.3, com=(0.02, 0.0, 0.01), principal=(0.0002, 0.0004, 0.0005), inertia_rpy=(0, 0.3, 0)),
        link("talus_c", 0.1, com=(0, 0, 0.01)),
        link("tibia_c", 3.5, com=(0.0, 0.0, 0.2), rpy=(0, 0.05, 0), principal=(0.05, 0.05, 0.005), inertia_rpy=(0.1, 0, 0.2)),
        link("patella_c", 0.08, com=(0.01, 0, 0)),
        link("femur_c", 9.0, com=(0.0, 0.01, 0.18), principal=(0.15, 0.15, 0.03), inertia_rpy=(0, 0.2, 0.1)),
        link("hip_c_intermediate_1"),
        link("pelvis", 11.0, com=(-0.07, 0.0, 0.02), principal=(0.1, 0.09, 0.06), inertia_rpy=(0.3, 0, 0)),
        link("torso", 26.0, com=(-0.03, 0.0, 0.3), principal=(1.4, 1.2, 0.4), inertia_rpy=(0, 0.1, 0.05)),
        link("arm", 4.0, com=(0, 0.15, 0.1), principal=(0.03, 0.03, 0.004), inertia_rpy=(0.4, 0.2, 0)),
        joint("world_z_to_calcn_c", "world_z", "calcn_c", "fixed", rpy=(1.5707963267948966, 0, 0)),
        joint("mtp_c", "calcn_c", "toes_c", xyz=(0.15, 0.0, -0.01), rpy=(0, 0.1, 0)),
        joint("subtalar_c", "calcn_c", "talus_c", xyz=(0.03, 0.01, 0.04), rpy=(-0.3, 0.2, 0.1), axis=(0.78, 0.6, 0.18)),
        joint("ankle_c", "talus_c", "tibia_c", xyz=(0.0, 0.0, 0.05), rpy=(0.1, -0.2, 0.05), axis=(-0.1, -0.17, 0.98)),
        joint("knee_c", "tibia_c", "femur_c", xyz=(0.0, 0.0, 0.4), rpy=(0.0, 0.05, 0.0)),
        joint("patellar_c", "tibia_c", "patella_c", "fixed", xyz=(0.05, 0.0, 0.38)),
        joint("hip_c_rotation1", "femur_c", "hip_c_intermediate_1", xyz=(0.0, 0.0, 0.42), rpy=(0.02, 0, 0), axis=(0, 1, 0)),
        joint("hip_c_rotation2", "hip_c_intermediate_1", "pelvis", rpy=(0, 0, 0.1), axis=(1, 0, 0)),
        joint("back", "pelvis", "torso", xyz=(-0.1, 0.0, 0.08), rpy=(0, -0.1, 0)),
        joint("shoulder", "torso", "arm", xyz=(0.0, 0.17, 0.4), rpy=(0.2, 0, 0)),
    )
    path = tmp_path / "leg_foot_base_boxes.urdf"
    path.write_text(text)
    return path


# ---------------------------------------------------------------------------
# Real-model integration fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def opensim_model():
    model = os.environ.get("OSIM2URDF_TEST_MODEL")
    if not model or not Path(model).is_file():
        pytest.skip("set OSIM2URDF_TEST_MODEL to RajagopalLaiUhlrich2023.osim to run integration tests")
    model = Path(model)
    if "OSIM2URDF_TEST_GEOMETRY" in os.environ:
        geometry = [Path(d) for d in os.environ["OSIM2URDF_TEST_GEOMETRY"].split(os.pathsep) if d]
    else:
        geometry = [d for d in (model.parent / "Geometry", model.parents[2] / "Geometry") if d.is_dir()]
    missing = [d for d in geometry if not d.is_dir()]
    if not geometry or missing:
        pytest.skip(f"OpenSim Geometry folder(s) not found: {missing or 'none given'}")
    return model, geometry


@pytest.fixture(scope="session")
def pipeline_outputs(opensim_model, tmp_path_factory):
    pytest.importorskip("pyvista")
    from osim2urdf import run
    model, geometry = opensim_model
    out = tmp_path_factory.mktemp("pipeline")
    files = run(model, out, mesh_dir=geometry, name="model")
    return model, files
