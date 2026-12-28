"""URDF tree helpers shared by every step (xml.etree.ElementTree elements)."""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from .transforms import axis_angle_to_matrix, normalize_vec, origin_to_transform


def indent(elem, level: int = 0) -> None:
    """Pretty-print an XML tree in place (two-space indent)."""
    i = "\n" + level * "  "
    if len(elem):
        if not elem.text or not elem.text.strip():
            elem.text = i + "  "
        for child in elem:
            indent(child, level + 1)
        if not child.tail or not child.tail.strip():
            child.tail = i
    if level and (not elem.tail or not elem.tail.strip()):
        elem.tail = i


def get_links_and_joints(robot) -> Tuple[Dict[str, object], Dict[str, object]]:
    links = {link.get("name"): link for link in robot.findall("link")}
    joints = {joint.get("name"): joint for joint in robot.findall("joint")}
    return links, joints


def build_tree(robot):
    """Return (links, joints, parent_joint_of_link, child_joints_of_link, root_link)."""
    links, joints = get_links_and_joints(robot)
    parent_joint_of_link: Dict[str, Optional[str]] = {name: None for name in links}
    child_joints_of_link: Dict[str, List[str]] = {name: [] for name in links}

    for joint in robot.findall("joint"):
        parent = joint.find("parent").get("link")
        child = joint.find("child").get("link")
        name = joint.get("name")
        child_joints_of_link[parent].append(name)
        parent_joint_of_link[child] = name

    root_links = [name for name, pj in parent_joint_of_link.items() if pj is None]
    if len(root_links) != 1:
        raise RuntimeError(f"Expected exactly one root link, got: {root_links}")

    return links, joints, parent_joint_of_link, child_joints_of_link, root_links[0]


def joint_transform_at_zero(joint_elem) -> np.ndarray:
    # At q=0, every joint contributes only its URDF origin.
    return origin_to_transform(joint_elem.find("origin"))


def joint_axis(joint_elem) -> np.ndarray:
    """<axis> of a joint, in the joint frame (URDF default: x)."""
    axis = joint_elem.find("axis")
    return np.array([float(v) for v in (axis.get("xyz") if axis is not None else "1 0 0").split()])


def compute_world_transforms(robot, q: Optional[Dict[str, float]] = None) -> Dict[str, np.ndarray]:
    """World pose of every link frame.

    ``q`` gives the angle [rad] of revolute joints by name; the others are at 0.
    """
    links, joints, parent_joint_of_link, child_joints_of_link, root_link = build_tree(robot)
    q = q or {}
    for name in q:
        if name not in joints or joints[name].get("type") not in ("revolute", "continuous"):
            raise ValueError(f"'{name}' is not a revolute joint of the model")
    world_T = {root_link: np.eye(4)}

    stack = [root_link]
    while stack:
        parent = stack.pop()
        T_parent = world_T[parent]
        for joint_name in child_joints_of_link[parent]:
            joint = joints[joint_name]
            child = joint.find("child").get("link")
            T = T_parent @ joint_transform_at_zero(joint)
            if joint_name in q:
                T[:3, :3] = T[:3, :3] @ axis_angle_to_matrix(joint_axis(joint), q[joint_name])
            world_T[child] = T
            stack.append(child)
    return world_T


def set_joint_axis_in_world(robot, joint_name: str, desired_world_axis) -> np.ndarray:
    """Set a joint's <axis> so that, at q=0, it points along a world direction.

    Returns the axis written, expressed in the joint frame.
    """
    desired_world_axis = normalize_vec(desired_world_axis)
    links, joints, _, _, _ = build_tree(robot)

    if joint_name not in joints:
        raise KeyError(f"Joint '{joint_name}' not found in robot.")

    world_T = compute_world_transforms(robot)
    joint = joints[joint_name]
    parent_link = joint.find("parent").get("link")
    T_world_parent = world_T[parent_link]
    T_parent_joint = origin_to_transform(joint.find("origin"))
    R_world_joint = (T_world_parent @ T_parent_joint)[:3, :3]

    axis_local = normalize_vec(R_world_joint.T @ desired_world_axis)

    axis_elem = joint.find("axis")
    if axis_elem is None:
        axis_elem = joint.makeelement("axis", {})
        joint.append(axis_elem)
    axis_elem.set("xyz", f"{axis_local[0]:.12g} {axis_local[1]:.12g} {axis_local[2]:.12g}")
    return axis_local
