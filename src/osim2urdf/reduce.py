#!/usr/bin/env python3
"""
Reduce a foot-rooted single-leg URDF (`<name>_single_leg_foot_base_boxes.urdf`) to a 4-DOF model.

Kept movable joints (default mapping for the provided URDF):
    subtalar_c      -> ankle_eversion
    ankle_c         -> ankle_flexion
    hip_c_rotation2 -> hip_abduction
    hip_c_rotation1 -> hip_flexion

What this script does:
1. Keeps only the link/joint path from the root to `pelvis`.
2. Keeps the four selected joints as movable.
3. Converts all other joints on that path to FIXED at q=0.
4. Removes all side branches (arms, torso chain, patella chain, toes chain, etc.).
5. Merges the inertias of removed branches into the nearest surviving path link,
   using rigid transforms at q=0 and the parallel-axis theorem.

Important note:
- The output has 4 MOVABLE joints.
- It may still contain some FIXED joints and helper links from the original URDF,
  because that is the safest way to preserve exact joint origins and frame offsets.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
import numpy as np
import xml.etree.ElementTree as ET

from .transforms import matrix_to_rpy, normalize_vec, origin_to_transform, rpy_to_matrix, transform_to_xyz_rpy
from .config import Config, load_config
from .urdf_tools import build_tree, compute_world_transforms, get_links_and_joints, indent, joint_transform_at_zero


# ---------------------------------------------------------------------
# Basic rigid-transform helpers
# ---------------------------------------------------------------------
def parallel_axis_matrix(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float).reshape(3)
    return (p @ p) * np.eye(3) - np.outer(p, p)


def ensure_origin(elem) -> ET.Element:
    origin = elem.find("origin")
    if origin is None:
        origin = ET.SubElement(elem, "origin")
        origin.set("xyz", "0 0 0")
        origin.set("rpy", "0 0 0")
    return origin


def ensure_inertial(link_elem) -> ET.Element:
    inertial = link_elem.find("inertial")
    if inertial is None:
        inertial = ET.SubElement(link_elem, "inertial")
        origin = ET.SubElement(inertial, "origin")
        origin.set("xyz", "0 0 0")
        origin.set("rpy", "0 0 0")
        mass = ET.SubElement(inertial, "mass")
        mass.set("value", "0")
        inertia = ET.SubElement(inertial, "inertia")
        inertia.set("ixx", "0")
        inertia.set("iyy", "0")
        inertia.set("izz", "0")
        inertia.set("ixy", "0")
        inertia.set("ixz", "0")
        inertia.set("iyz", "0")
    return inertial

def compute_foot_base_of_support_from_csv(csv_path: str) -> Tuple[float, float]:
    """
    Compute foot support box dimensions from marker CSV.

    Expected columns:
      LMT5.X, RMT5.X, LCAL.Y, LTOE.Y, RCAL.Y, RTOE.Y

    Returns
    -------
    foot_width : float
        Mean lateral width between left and right metatarsal markers [m]
    foot_depth : float
        Mean anteroposterior depth, averaged over left and right foot [m]
    """
    try:
        import pandas as pd
    except ImportError as e:
        raise ImportError("Reading a markers CSV needs pandas: pip install 'osim2urdf[markers]'") from e
    df = pd.read_csv(csv_path)

    required_cols = ["LMT5.X", "RMT5.X", "LCAL.Y", "LTOE.Y", "RCAL.Y", "RTOE.Y"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns in CSV: {missing}")

    width = np.abs(df["LMT5.X"] - df["RMT5.X"])
    depth_left = np.abs(df["LCAL.Y"] - df["LTOE.Y"])
    depth_right = np.abs(df["RCAL.Y"] - df["RTOE.Y"])

    foot_width = float(width.mean()) / 1000.0
    foot_depth = float((depth_left.mean() + depth_right.mean()) / 2.0) / 1000.0
    return foot_width, foot_depth

def set_box_size_for_link(link_elem: ET.Element,
                          width: float,
                          length: float,
                          height: Optional[float] = None) -> None:
    """
    Update <box size="x y z"> for calcn_c.

    For this model:
      x = width
      y = height
      z = length

    So we update x and z, and preserve y unless height is explicitly given.
    """
    for parent_tag in ("visual", "collision"):
        for blk in link_elem.findall(parent_tag):
            box = blk.find("./geometry/box")
            if box is None:
                continue

            old_size = np.fromstring(box.get("size", ""), sep=" ", dtype=float)
            if old_size.size != 3:
                continue

            old_x, old_y, old_z = old_size
            new_y = float(old_y) if height is None else float(height)

            # x = width, z = length, keep y = height
            box.set("size", f"{float(length):.12g} {new_y:.12g} {float(width):.12g}")
# ---------------------------------------------------------------------
# Inertia handling
# ---------------------------------------------------------------------
@dataclass
class InertiaAggregate:
    mass: float
    first_moment: np.ndarray   # m * c  in anchor frame
    I_about_anchor: np.ndarray # inertia about anchor-frame origin

    @staticmethod
    def zero() -> "InertiaAggregate":
        return InertiaAggregate(0.0, np.zeros(3), np.zeros((3, 3)))

    def add_rigid_body(self, mass: float, com: np.ndarray, I_com: np.ndarray) -> None:
        if mass <= 0:
            return
        self.mass += mass
        self.first_moment += mass * com
        self.I_about_anchor += I_com + mass * parallel_axis_matrix(com)

    def combine(self, other: "InertiaAggregate") -> None:
        self.mass += other.mass
        self.first_moment += other.first_moment
        self.I_about_anchor += other.I_about_anchor

    def to_com_inertia(self) -> Tuple[float, np.ndarray, np.ndarray]:
        if self.mass <= 0:
            return 0.0, np.zeros(3), np.zeros((3, 3))
        com = self.first_moment / self.mass
        I_com = self.I_about_anchor - self.mass * parallel_axis_matrix(com)
        I_com = 0.5 * (I_com + I_com.T)
        return self.mass, com, I_com


def parse_inertia_tensor(inertia_elem) -> np.ndarray:
    if inertia_elem is None:
        return np.zeros((3, 3))
    ixx = float(inertia_elem.get("ixx", "0"))
    iyy = float(inertia_elem.get("iyy", "0"))
    izz = float(inertia_elem.get("izz", "0"))
    ixy = float(inertia_elem.get("ixy", "0"))
    ixz = float(inertia_elem.get("ixz", "0"))
    iyz = float(inertia_elem.get("iyz", "0"))
    return np.array([
        [ixx, ixy, ixz],
        [ixy, iyy, iyz],
        [ixz, iyz, izz],
    ], dtype=float)


def link_inertia_in_anchor_frame(link_elem, T_anchor_link: np.ndarray) -> InertiaAggregate:
    inertial = link_elem.find("inertial")
    agg = InertiaAggregate.zero()
    if inertial is None:
        return agg

    mass_elem = inertial.find("mass")
    inertia_elem = inertial.find("inertia")
    if mass_elem is None or inertia_elem is None:
        return agg

    mass = float(mass_elem.get("value", "0"))
    if mass <= 0:
        return agg

    T_link_inertial = origin_to_transform(inertial.find("origin"))
    T_anchor_inertial = T_anchor_link @ T_link_inertial

    R = T_anchor_inertial[:3, :3]
    p = T_anchor_inertial[:3, 3]
    I_local = parse_inertia_tensor(inertia_elem)
    I_anchor_com = R @ I_local @ R.T

    agg.add_rigid_body(mass, p, I_anchor_com)
    return agg


# ---------------------------------------------------------------------
# XML / graph helpers
# ---------------------------------------------------------------------
def parse_urdf(path: Path):
    tree = ET.parse(str(path))
    root = tree.getroot()
    return tree, root


def path_links_and_joints(robot, target_link: str) -> Tuple[List[str], List[str]]:
    links, joints, parent_joint_of_link, _, root_link = build_tree(robot)

    if target_link not in links:
        raise KeyError(f"Target link '{target_link}' not in URDF.")

    links_path = [target_link]
    joints_path = []
    cur = target_link
    while cur != root_link:
        pj = parent_joint_of_link[cur]
        if pj is None:
            raise RuntimeError(f"Could not trace path from root to '{target_link}'.")
        joints_path.append(pj)
        parent = joints[pj].find("parent").get("link")
        links_path.append(parent)
        cur = parent

    links_path.reverse()
    joints_path.reverse()
    return links_path, joints_path


def subtree_links_from(link_name: str,
                       child_joints_of_link: Dict[str, List[str]],
                       joints: Dict[str, ET.Element]) -> List[str]:
    out = []
    stack = [link_name]
    while stack:
        link = stack.pop()
        out.append(link)
        for jn in child_joints_of_link.get(link, []):
            child = joints[jn].find("child").get("link")
            stack.append(child)
    return out


def remove_children_by_tag(elem, tag: str) -> None:
    for child in list(elem.findall(tag)):
        elem.remove(child)


def make_fixed_joint_copy(joint_elem: ET.Element) -> ET.Element:
    joint = copy.deepcopy(joint_elem)
    joint.set("type", "fixed")
    remove_children_by_tag(joint, "axis")
    remove_children_by_tag(joint, "limit")
    remove_children_by_tag(joint, "dynamics")
    remove_children_by_tag(joint, "calibration")
    remove_children_by_tag(joint, "mimic")
    remove_children_by_tag(joint, "safety_controller")
    return joint


def make_link(name: str) -> ET.Element:
    return ET.Element("link", {"name": name})


def set_link_inertial_from_aggregate(link_elem: ET.Element, agg: InertiaAggregate, inertial_origin: Optional[np.ndarray] = None) -> None:
    mass, com, I_com = agg.to_com_inertia()
    if inertial_origin is None:
        inertial_origin = com
    inertial_origin = np.asarray(inertial_origin, dtype=float).reshape(3)
    inertial = ensure_inertial(link_elem)
    origin = ensure_origin(inertial)
    origin.set("xyz", f"{inertial_origin[0]:.12g} {inertial_origin[1]:.12g} {inertial_origin[2]:.12g}")
    origin.set("rpy", "0 0 0")

    mass_elem = inertial.find("mass")
    inertia_elem = inertial.find("inertia")
    mass_elem.set("value", f"{mass:.12g}")

    inertia_elem.set("ixx", f"{I_com[0, 0]:.12g}")
    inertia_elem.set("iyy", f"{I_com[1, 1]:.12g}")
    inertia_elem.set("izz", f"{I_com[2, 2]:.12g}")
    inertia_elem.set("ixy", f"{I_com[0, 1]:.12g}")
    inertia_elem.set("ixz", f"{I_com[0, 2]:.12g}")
    inertia_elem.set("iyz", f"{I_com[1, 2]:.12g}")


def make_fixed_joint(name: str, parent_link: str, child_link: str, xyz=(0.0, 0.0, 0.0), rpy=(0.0, 0.0, 0.0)) -> ET.Element:
    joint = ET.Element("joint", {"name": name, "type": "fixed"})
    ET.SubElement(joint, "parent", {"link": parent_link})
    ET.SubElement(joint, "child", {"link": child_link})
    ET.SubElement(joint, "origin", {
        "xyz": f"{xyz[0]:.12g} {xyz[1]:.12g} {xyz[2]:.12g}",
        "rpy": f"{rpy[0]:.12g} {rpy[1]:.12g} {rpy[2]:.12g}",
    })
    return joint

def update_link_inertial(link_elem: ET.Element, agg: InertiaAggregate) -> None:
    mass, com, I_com = agg.to_com_inertia()
    inertial = ensure_inertial(link_elem)
    origin = ensure_origin(inertial)
    origin.set("xyz", f"{com[0]:.12g} {com[1]:.12g} {com[2]:.12g}")
    origin.set("rpy", "0 0 0")

    mass_elem = inertial.find("mass")
    inertia_elem = inertial.find("inertia")
    mass_elem.set("value", f"{mass:.12g}")

    inertia_elem.set("ixx", f"{I_com[0, 0]:.12g}")
    inertia_elem.set("iyy", f"{I_com[1, 1]:.12g}")
    inertia_elem.set("izz", f"{I_com[2, 2]:.12g}")
    inertia_elem.set("ixy", f"{I_com[0, 1]:.12g}")
    inertia_elem.set("ixz", f"{I_com[0, 2]:.12g}")
    inertia_elem.set("iyz", f"{I_com[1, 2]:.12g}")


# ---------------------------------------------------------------------
# Public entry point (was the __main__ block of 12_reduce_urdf.py)
# ---------------------------------------------------------------------

def reduce_urdf(
    input_urdf,
    output_urdf,
    markers_csv=None,
    config: Config | None = None,
    target_link: str | None = None,
    keep_movable_joints=None,
    keep_extra_joints=None,
    rename_joints: bool | None = None,
    add_com_split: bool | None = None,
) -> Path:
    """Reduce a single-leg, foot-rooted URDF to the selected movable joints.

    Removed side branches are lumped into the nearest kept link (rigid
    transforms at q=0, parallel-axis theorem).

    ``config`` defaults to the built-in Rajagopal config; any other argument
    given overrides its ``reduce`` section. ``keep_extra_joints`` defaults to
    the fixed joint between the world frame and the foot.
    """
    input_urdf = Path(input_urdf)
    output_urdf = Path(output_urdf)
    markers_csv = Path(markers_csv) if markers_csv is not None else None
    if config is None:
        config = load_config()
    cfg = config.reduce
    foot_link = config.leg.foot
    if target_link is None:
        target_link = cfg.target_link
    if keep_movable_joints is None:
        keep_movable_joints = list(cfg.movable_joints)
    if keep_extra_joints is None:
        keep_extra_joints = [f"world_z_to_{foot_link}"]
    if rename_joints is None:
        rename_joints = cfg.rename_joints
    if add_com_split is None:
        add_com_split = cfg.com_split

    if not input_urdf.exists():
        raise FileNotFoundError(f"Missing input URDF: {input_urdf}")

    if markers_csv is not None and not markers_csv.exists():
        raise FileNotFoundError(f"Missing markers CSV: {markers_csv}")

    friendly_names = cfg.movable_joints

    tree, robot = parse_urdf(input_urdf)
    links, joints, parent_joint_of_link, child_joints_of_link, root_link = build_tree(robot)
    world_T = compute_world_transforms(robot)

    if markers_csv is not None:
        foot_width, foot_depth = compute_foot_base_of_support_from_csv(str(markers_csv))

        if foot_link not in links:
            raise KeyError(f"Link '{foot_link}' not found in input URDF.")

        # Set the foot box dimensions from foot markers.
        # width  <- distance between feet markers
        # depth  <- heel-to-toe support length
        set_box_size_for_link(links[foot_link], foot_width, foot_depth)

        print(f"[INFO] Updated {foot_link} box from markers CSV:")
        print(f"       width = {foot_width:.6f} m")
        print(f"       depth = {foot_depth:.6f} m")

    path_links, path_joints = path_links_and_joints(robot, target_link)
    path_link_set = set(path_links)
    path_joint_set = set(path_joints)
    keep_movable = set(keep_movable_joints)
    keep_extra_joints = set(keep_extra_joints)

    forced_link_set = set()
    for jn in keep_extra_joints:
        if jn in joints:
            parent = joints[jn].find("parent").get("link")
            child = joints[jn].find("child").get("link")
            forced_link_set.add(parent)
            forced_link_set.add(child)

    missing = keep_movable - path_joint_set
    if missing:
        raise RuntimeError(
            f"Some requested movable joints are not on the root->{target_link} path: {sorted(missing)}"
        )

    # Start inertia aggregates for all kept path links from their own inertials.
    link_aggs: Dict[str, InertiaAggregate] = {}
    for link_name in path_links:
        link_elem = links[link_name]
        agg = InertiaAggregate.zero()
        agg.combine(link_inertia_in_anchor_frame(link_elem, np.eye(4)))
        link_aggs[link_name] = agg

    torso_split_agg = InertiaAggregate.zero()

    # Merge each removed side subtree into the nearest kept ancestor link.
    for anchor_link in path_links:
        T_world_anchor = world_T[anchor_link]
        for child_joint_name in child_joints_of_link.get(anchor_link, []):
            if child_joint_name in path_joint_set:
                continue

            child_link = joints[child_joint_name].find("child").get("link")
            subtree = subtree_links_from(child_link, child_joints_of_link, joints)

            for sub_link in subtree:
                T_anchor_link = np.linalg.inv(T_world_anchor) @ world_T[sub_link]
                sub_agg = link_inertia_in_anchor_frame(links[sub_link], T_anchor_link)
                if add_com_split and anchor_link == target_link:
                    torso_split_agg.combine(sub_agg)
                else:
                    link_aggs[anchor_link].combine(sub_agg)

    # Build reduced robot with only path links/joints.
    new_robot = ET.Element("robot", {"name": robot.get("name", "reduced_urdf") + "_4dof"})

    # Preserve original order as much as possible.
    for child in robot:
        if child.tag == "link":
            name = child.get("name")
            if name in path_link_set or name in forced_link_set:
                new_link = copy.deepcopy(child)
                # Overwrite inertial after all merges
                update_link_inertial(new_link, link_aggs[name])
                new_robot.append(new_link)

        elif child.tag == "joint":
            name = child.get("name")
            if name in path_joint_set or name in keep_extra_joints:
                if name in keep_movable:
                    new_joint = copy.deepcopy(child)
                    if rename_joints and name in friendly_names:
                        new_joint.set("name", friendly_names[name])
                else:
                    new_joint = make_fixed_joint_copy(child)
                new_robot.append(new_joint)

    if add_com_split and torso_split_agg.mass > 0:
        torso_mass, torso_com, torso_I_com = torso_split_agg.to_com_inertia()

        torso_lower = make_link("torso_lower")
        torso_upper = make_link("torso_upper")

        # torso_lower is a massless spacer from the target link to the COM-height split.
        ensure_inertial(torso_lower)

        upper_agg = InertiaAggregate(torso_mass, torso_mass * torso_com, torso_I_com + torso_mass * parallel_axis_matrix(torso_com))
        # Place the torso_upper link frame on the vertical through the target-link
        # origin, at the height of the upper-body COM. "Vertical" is the z axis of
        # the root (world) frame, expressed in the target-link frame. The horizontal
        # COM offset stays in torso_upper's inertial origin.
        up = world_T[target_link][:3, :3].T @ np.array([0.0, 0.0, 1.0])
        com_height = float(up @ torso_com)
        com_point_xyz = com_height * up
        set_link_inertial_from_aggregate(
            torso_upper,
            upper_agg,
            inertial_origin=torso_com - com_point_xyz,
        )

        new_robot.append(torso_lower)
        new_robot.append(torso_upper)
        new_robot.append(make_fixed_joint(f"{target_link}_to_torso_lower", target_link, "torso_lower"))
        new_robot.append(make_fixed_joint("com_point", "torso_lower", "torso_upper", xyz=tuple(float(x) for x in com_point_xyz)))

    indent(new_robot)
    out_tree = ET.ElementTree(new_robot)
    out_tree.write(str(output_urdf), encoding="utf-8", xml_declaration=True)

    print(f"[OK] Wrote reduced URDF: {output_urdf}")
    print(f"[INFO] Root link: {root_link}")
    print(f"[INFO] Path kept to '{target_link}':")
    for ln in path_links:
        print(f"  link:  {ln}")
    for jn in path_joints:
        status = "MOVABLE" if jn in keep_movable else "FIXED"
        shown = friendly_names.get(jn, jn) if (rename_joints and jn in keep_movable) else jn
        print(f"  joint: {shown} ({status})")

    if add_com_split:
        m, c, _ = torso_split_agg.to_com_inertia()
        print(f"[INFO] Torso split added above '{target_link}' with mass {m:.6g} kg and COM in target frame {c}.")

    return output_urdf
