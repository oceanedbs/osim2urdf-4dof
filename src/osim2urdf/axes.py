#!/usr/bin/env python3
import argparse
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np



def rpy_to_matrix(rpy):
    r, p, y = rpy
    cr, sr = np.cos(r), np.sin(r)
    cp, sp = np.cos(p), np.sin(p)
    cy, sy = np.cos(y), np.sin(y)

    Rx = np.array(
        [[1, 0, 0],
         [0, cr, -sr],
         [0, sr, cr]],
        dtype=float,
    )
    Ry = np.array(
        [[cp, 0, sp],
         [0, 1, 0],
         [-sp, 0, cp]],
        dtype=float,
    )
    Rz = np.array(
        [[cy, -sy, 0],
         [sy,  cy, 0],
         [0,   0,  1]],
        dtype=float,
    )
    return Rz @ Ry @ Rx


def origin_to_transform(origin_elem):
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


def normalize_vec(v, eps=1e-12):
    v = np.asarray(v, dtype=float).reshape(3)
    n = np.linalg.norm(v)
    if n < eps:
        raise ValueError(f"Cannot normalize near-zero vector: {v}")
    return v / n


def build_tree(robot):
    links = {link.get("name"): link for link in robot.findall("link")}
    joints = {joint.get("name"): joint for joint in robot.findall("joint")}

    parent_joint_of_link = {name: None for name in links}
    child_joints_of_link = {name: [] for name in links}

    for joint in robot.findall("joint"):
        parent = joint.find("parent").get("link")
        child = joint.find("child").get("link")
        name = joint.get("name")
        child_joints_of_link[parent].append(name)
        parent_joint_of_link[child] = name

    root_links = [name for name, pj in parent_joint_of_link.items() if pj is None]
    if len(root_links) != 1:
        raise RuntimeError(f"Expected exactly one root link, got {root_links}")

    return links, joints, parent_joint_of_link, child_joints_of_link, root_links[0]


def compute_world_transforms(robot):
    links, joints, parent_joint_of_link, child_joints_of_link, root_link = build_tree(robot)
    world_T = {root_link: np.eye(4)}

    stack = [root_link]
    while stack:
        parent = stack.pop()
        T_parent = world_T[parent]

        for joint_name in child_joints_of_link[parent]:
            joint = joints[joint_name]
            child = joint.find("child").get("link")
            T_parent_joint = origin_to_transform(joint.find("origin"))
            world_T[child] = T_parent @ T_parent_joint
            stack.append(child)

    return world_T, joints


def set_joint_axis_from_world(robot, joint_name, desired_world_axis):
    desired_world_axis = normalize_vec(desired_world_axis)
    world_T, joints = compute_world_transforms(robot)

    if joint_name not in joints:
        raise KeyError(f"Joint '{joint_name}' not found")

    joint = joints[joint_name]
    parent_link = joint.find("parent").get("link")

    T_world_parent = world_T[parent_link]
    T_parent_joint = origin_to_transform(joint.find("origin"))
    R_world_joint = (T_world_parent @ T_parent_joint)[:3, :3]

    axis_local = normalize_vec(R_world_joint.T @ desired_world_axis)

    axis_elem = joint.find("axis")
    if axis_elem is None:
        axis_elem = ET.SubElement(joint, "axis")

    axis_elem.set("xyz", f"{axis_local[0]:.12g} {axis_local[1]:.12g} {axis_local[2]:.12g}")

    print(f"[OK] {joint_name}: world {desired_world_axis} -> local {axis_local}")


# -----------------------------------------------------------------------------
# Public entry point (was main() in 13_reset_ankle_axis.py)
# -----------------------------------------------------------------------------

def reset_ankle_axis(urdf_in, urdf_out) -> Path:
    """Align the ankle and subtalar joint axes with world axes."""
    urdf_in = Path(urdf_in)
    urdf_out = Path(urdf_out)

    tree = ET.parse(urdf_in)
    robot = tree.getroot()

    # ankle flexion around world x
    set_joint_axis_from_world(robot, "ankle_c", [1.0, 0.0, 0.0])

    # subtalar around world y
    set_joint_axis_from_world(robot, "subtalar_c", [0.0, -1.0, 0.0])

    tree.write(urdf_out, encoding="utf-8", xml_declaration=True)
    print(f"Saved: {urdf_out}")
    return urdf_out
