import xml.etree.ElementTree as ET

import numpy as np
import pytest
from lxml import etree

from osim2urdf.axes import align_joint_axes
from osim2urdf.transforms import origin_to_transform
from osim2urdf.urdf_tools import build_tree, compute_world_transforms, set_joint_axis_in_world

from conftest import joint, link, robot


def chain():
    return robot(
        "chain",
        link("base"), link("a", 1.0), link("b", 1.0),
        joint("j1", "base", "a", xyz=(1, 0, 0), rpy=(0, 0, 1.5707963267948966)),
        joint("j2", "a", "b", xyz=(1, 0, 0), rpy=(0.3, 0.2, 0.1)),
    )


@pytest.mark.parametrize("parse", [ET.fromstring, lambda s: etree.fromstring(s.encode())])
def test_world_transforms_compose_origins(parse):
    r = parse(chain())
    W = compute_world_transforms(r)
    np.testing.assert_allclose(W["a"][:3, 3], [1, 0, 0], atol=1e-15)
    # j2 moves 1 m along a's x axis, which points along world y
    np.testing.assert_allclose(W["b"][:3, 3], [1, 1, 0], atol=1e-15)


def test_build_tree_finds_root_and_children():
    links, joints, parent_of, children_of, root = build_tree(ET.fromstring(chain()))
    assert root == "base"
    assert parent_of["b"] == "j2" and children_of["a"] == ["j2"]


def test_build_tree_rejects_two_roots():
    text = robot("two", link("a"), link("b"))
    with pytest.raises(RuntimeError, match="exactly one root"):
        build_tree(ET.fromstring(text))


def test_set_joint_axis_in_world():
    r = ET.fromstring(chain())
    set_joint_axis_in_world(r, "j2", [0, 0, 1])
    W = compute_world_transforms(r)
    j2 = next(j for j in r.findall("joint") if j.get("name") == "j2")
    R = (W["a"] @ origin_to_transform(j2.find("origin")))[:3, :3]
    axis = np.array([float(x) for x in j2.find("axis").get("xyz").split()])
    np.testing.assert_allclose(R @ axis, [0, 0, 1], atol=1e-11)


def test_align_joint_axes_file(foot_rooted_leg, tmp_path):
    out = tmp_path / "aligned.urdf"
    targets = {"ankle_c": [1, 0, 0], "subtalar_c": [0, -1, 0]}
    align_joint_axes(foot_rooted_leg, out, targets)
    r = ET.parse(out).getroot()
    W = compute_world_transforms(r)
    for name, target in targets.items():
        j = next(j for j in r.findall("joint") if j.get("name") == name)
        R = (W[j.find("parent").get("link")] @ origin_to_transform(j.find("origin")))[:3, :3]
        axis = np.array([float(x) for x in j.find("axis").get("xyz").split()])
        np.testing.assert_allclose(R @ axis, target, atol=1e-11)
