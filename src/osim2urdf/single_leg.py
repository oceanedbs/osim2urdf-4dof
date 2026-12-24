#!/usr/bin/env python3
"""
Convert a full-body URDF with left/right legs into a URDF with a single centered leg.

What this script does:
- keeps the torso/arms/head exactly as they are,
- removes the original left and right leg chains,
- creates one new centered leg attached to the pelvis,
- builds the new leg mostly from the RIGHT leg kinematic structure,
- recenters the leg by forcing the lateral coordinate to 0,
- optionally combines left+right masses into the single leg.

Important limitations:
- This is a structural/topological conversion, not an exact biomechanical reduction.
- Visual/collision meshes are copied from the right leg, so the mesh itself is not a true
  "averaged" geometry of both legs.
- Inertias are combined in a simple approximate way. For accurate dynamics, you should
  recompute inertial parameters afterward.

Tested on OpenSim-generated URDFs with naming like:
    femur_r / femur_l
    hip_r_rotation1 / hip_l_rotation1
    walker_knee_r_rotation1 / walker_knee_l_rotation1
    ankle_r, subtalar_r, mtp_r, ...
"""



from __future__ import annotations

import copy
import re
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np

from .transforms import matrix_to_rpy, origin_to_transform, rpy_to_matrix
from .config import Config, LegNames, load_config
from .meshes import MeshDirs, as_mesh_dirs, find_mesh
from .urdf_tools import indent

def resolve_mesh_path(filename: str, mesh_dirs) -> Path:
    """
    Resolve URDF mesh filename to an actual file path.
    Handles:
      - absolute paths
      - relative and package:// paths (searched in the mesh folders, in order)
    """
    if filename.startswith("package://"):
        filename = filename[len("package://"):]

    p = Path(filename)
    if p.is_absolute():
        return p

    mesh_dirs = as_mesh_dirs(mesh_dirs)
    for d in mesh_dirs:
        if (d / filename).is_file():
            return (d / filename).resolve()
    found = find_mesh(filename, mesh_dirs)
    return found.resolve() if found is not None else p

def shift_origin_xyz(elem: ET.Element, offset):
    origin = elem.find("origin")
    if origin is None:
        origin = ET.SubElement(elem, "origin")
        origin.set("xyz", "0 0 0")
        origin.set("rpy", "0 0 0")

    xyz = parse_xyz(origin.get("xyz", "0 0 0"))
    xyz_new = [a + b for a, b in zip(xyz, offset)]
    origin.set("xyz", format_xyz(xyz_new))

def replace_geometry_with_box(geom_elem, size):
    """
    Replace the contents of <geometry> with <box size="..."/>.
    """
    for child in list(geom_elem):
        geom_elem.remove(child)

    box = ET.SubElement(geom_elem, "box")
    box.set("size", f"{size[0]:.6f} {size[1]:.6f} {size[2]:.6f}")

def parse_scale(scale_text: str | None):
    if not scale_text:
        return [1.0, 1.0, 1.0]

    vals = [float(x) for x in scale_text.split()]
    if len(vals) == 1:
        return [vals[0], vals[0], vals[0]]
    if len(vals) != 3:
        raise ValueError(f"Invalid mesh scale: {scale_text}")
    return vals

def remove_all_children_by_tag(elem: ET.Element, tag: str) -> None:
    for child in list(elem.findall(tag)):
        elem.remove(child)


def hide_and_lighten_link(
    robot: ET.Element,
    link_name: str,
    tiny_mass: float = 1e-8,
    tiny_inertia: float = 1e-10,
) -> None:
    """
    Keep the link in the kinematic chain, but remove all visuals/collisions
    and make it dynamically negligible.
    """
    link = find_link(robot, link_name)
    if link is None:
        print(f"[WARN] Link not found, skipping: {link_name}")
        return

    # Remove geometry
    remove_all_children_by_tag(link, "visual")
    remove_all_children_by_tag(link, "collision")

    # Make inertial negligible but valid
    inertial = link.find("inertial")
    if inertial is None:
        inertial = ET.SubElement(link, "inertial")
        origin = ET.SubElement(inertial, "origin")
        origin.set("xyz", "0 0 0")
        origin.set("rpy", "0 0 0")
        mass = ET.SubElement(inertial, "mass")
        mass.set("value", f"{tiny_mass:.12g}")
        inertia = ET.SubElement(inertial, "inertia")
        inertia.set("ixx", f"{tiny_inertia:.12g}")
        inertia.set("iyy", f"{tiny_inertia:.12g}")
        inertia.set("izz", f"{tiny_inertia:.12g}")
        inertia.set("ixy", "0")
        inertia.set("ixz", "0")
        inertia.set("iyz", "0")
    else:
        mass = inertial.find("mass")
        if mass is None:
            mass = ET.SubElement(inertial, "mass")
        mass.set("value", f"{tiny_mass:.12g}")

        inertia = inertial.find("inertia")
        if inertia is None:
            inertia = ET.SubElement(inertial, "inertia")
        inertia.set("ixx", f"{tiny_inertia:.12g}")
        inertia.set("iyy", f"{tiny_inertia:.12g}")
        inertia.set("izz", f"{tiny_inertia:.12g}")
        inertia.set("ixy", "0")
        inertia.set("ixz", "0")
        inertia.set("iyz", "0")

    print(f"[OK] Hid and lightened link: {link_name}")

def get_root_links(robot: ET.Element) -> list[str]:
    link_names = [link.get("name") for link in robot.findall("link")]
    child_links = set()

    for joint in robot.findall("joint"):
        child = joint.find("child")
        if child is not None:
            child_links.add(child.get("link"))

    return [name for name in link_names if name not in child_links]

def parse_axis_safe(joint: ET.Element):
    axis = joint.find("axis")
    if axis is None:
        return None
    txt = axis.get("xyz", None)
    if txt is None:
        return None
    v = np.fromstring(txt, sep=" ")
    if v.size != 3:
        return None
    n = np.linalg.norm(v)
    if n > 0:
        v = v / n
    return v


def mirror_vector(vec, lateral_index: int):
    out = np.array(vec, dtype=float, copy=True)
    out[lateral_index] *= -1.0
    return out


def set_axis_xyz(joint: ET.Element, vec):
    axis = joint.find("axis")
    if axis is None:
        axis = ET.SubElement(joint, "axis")
    axis.set("xyz", " ".join(f"{x:.12g}" for x in vec))


def add_z_up_world_root(
    urdf_in: Path,
    urdf_out: Path,
    current_root: str,
    new_root_name: str = "world_z",
):
    """
    Add a new fixed root link that rotates the whole robot from Y-up to Z-up.
    Rotation used: +90 deg about X, so y -> z.
    """
    tree = ET.parse(urdf_in)
    robot = tree.getroot()

    if find_link(robot, new_root_name) is not None:
        raise ValueError(f"Link '{new_root_name}' already exists.")

    if find_link(robot, current_root) is None:
        roots = get_root_links(robot)
        raise ValueError(
            f"Current root '{current_root}' not found. Existing root candidates: {roots}"
        )

    world_link = ET.Element("link")
    world_link.set("name", new_root_name)
    robot.insert(0, world_link)

    joint = ET.Element("joint")
    joint.set("name", f"{new_root_name}_to_{current_root}")
    joint.set("type", "fixed")

    parent = ET.SubElement(joint, "parent")
    parent.set("link", new_root_name)

    child = ET.SubElement(joint, "child")
    child.set("link", current_root)

    origin = ET.SubElement(joint, "origin")
    origin.set("xyz", "0 0 0")
    origin.set("rpy", f"{np.pi/2:.12g} 0 {-np.pi/2:.12g}")
    robot.append(joint)

    indent(robot)
    tree.write(urdf_out, encoding="utf-8", xml_declaration=True)
    print(f"[OK] Added z-up world root: {urdf_out}")

def remove_unused_leg_parts(robot: ET.Element, names: LegNames) -> None:
    """Remove the bodies/joints listed as removed in the config (e.g. patella)."""
    to_remove = []

    for child in list(robot):
        tag = child.tag
        name = child.get("name", "")

        if tag == "link":
            if matches_any(name, names.removed_link_patterns):
                to_remove.append(child)

        elif tag == "joint":
            if matches_any(name, names.removed_joint_patterns):
                to_remove.append(child)

    for elem in to_remove:
        robot.remove(elem)

def hide_bodies(robot: ET.Element, link_names) -> None:
    """
    Keep these links in the chain but make them invisible/negligible.
    For the ulna this preserves the elbow + radioulnar joints.
    """
    for name in link_names:
        hide_and_lighten_link(robot, name)

def get_box_and_center_from_vtp(vtp_path: Path, scale=(1.0, 1.0, 1.0), min_size=1e-4):
    """
    Read a VTP mesh, apply URDF mesh scale in the mesh-local frame,
    then return:
      - axis-aligned box size in that local frame
      - box center in that same local frame

    The returned center must be added to the existing visual/collision origin.
    """
    try:
        import pyvista as pv
    except ImportError as e:
        raise ImportError("Converting .vtp meshes to boxes needs pyvista: pip install 'osim2urdf[meshes]'") from e
    mesh = pv.read(str(vtp_path))

    # Work on a copy so we do not modify the original object in-place
    mesh = mesh.copy()

    pts = np.array(mesh.points, dtype=float, copy=True)
    pts[:, 0] *= scale[0]
    pts[:, 1] *= scale[1]
    pts[:, 2] *= scale[2]
    mesh.points = pts

    xmin, xmax, ymin, ymax, zmin, zmax = mesh.bounds

    sx = max(xmax - xmin, min_size)
    sy = max(ymax - ymin, min_size)
    sz = max(zmax - zmin, min_size)

    center = [
        0.5 * (xmin + xmax),
        0.5 * (ymin + ymax),
        0.5 * (zmin + zmax),
    ]

    return (sx, sy, sz), center


def convert_vtp_meshes_to_boxes(urdf_in, urdf_out, mesh_dir: MeshDirs):
    """Replace each .vtp mesh by its bounding box; return the meshes that failed."""
    urdf_in = Path(urdf_in)
    urdf_out = Path(urdf_out)
    mesh_dir = as_mesh_dirs(mesh_dir)
    failed = []

    tree = ET.parse(urdf_in)
    root = tree.getroot()

    n_replaced = 0
    n_failed = 0

    for link in root.findall("link"):
        for tag in ["visual", "collision"]:
            for elem in link.findall(tag):
                geom = elem.find("geometry")
                if geom is None:
                    continue

                mesh = geom.find("mesh")
                if mesh is None:
                    continue

                filename = mesh.get("filename")
                if filename is None or not filename.lower().endswith(".vtp"):
                    continue

                try:
                    mesh_path = resolve_mesh_path(filename, mesh_dir)

                    # Read mesh scale from URDF
                    scale = parse_scale(mesh.get("scale", "1 1 1"))

                    # Compute box in the scaled mesh frame
                    size, center = get_box_and_center_from_vtp(mesh_path, scale=scale)

                    # Replace <mesh> by <box>
                    replace_geometry_with_box(geom, size)

                    # Shift the existing visual/collision origin by the box center
                    # so the box occupies the same place as the scaled mesh
                    shift_origin_xyz(elem, center)

                    n_replaced += 1
                    print(
                        f"[OK] {link.get('name')} {tag}: {filename} "
                        f"scale={scale} -> box {size}, center {center}"
                    )

                except Exception as e:
                    n_failed += 1
                    failed.append(filename)
                    print(f"[FAIL] {link.get('name')} {tag}: {filename} ({e})")

    tree.write(urdf_out, encoding="utf-8", xml_declaration=True)
    print(f"\nSaved: {urdf_out}")
    print(f"Replaced {n_replaced} mesh geometries, failed {n_failed}.")
    if failed:
        missing = sorted({Path(f).name for f in failed})
        warnings.warn(
            f"{n_failed} of {n_replaced + n_failed} meshes could not be turned into boxes and keep "
            f"their mesh geometry ({len(missing)} files, e.g. {', '.join(missing[:5])}). "
            "Add the folder that holds them with another --mesh-dir.",
            stacklevel=2,
        )
    return failed
def transform_to_origin(T, origin_elem):
    xyz = T[:3,3]
    rpy = matrix_to_rpy(T[:3,:3])

    origin_elem.set("xyz", " ".join(map(str, xyz)))
    origin_elem.set("rpy", " ".join(map(str, rpy)))

def invert_joint_simple_fixed(joint):
    parent = joint.find("parent").get("link")
    child = joint.find("child").get("link")

    origin = joint.find("origin")
    T = origin_to_transform(origin)
    T_inv = np.linalg.inv(T)

    joint.find("parent").set("link", child)
    joint.find("child").set("link", parent)
    transform_to_origin(T_inv, origin)
def make_identity_origin():
    origin = ET.Element("origin")
    origin.set("xyz", "0 0 0")
    origin.set("rpy", "0 0 0")
    return origin


def create_massless_link(name: str):
    link = ET.Element("link")
    link.set("name", name)
    return link


def reverse_movable_joint_with_dummy(robot, joint):
    joint_type = joint.get("type")
    if joint_type not in ("revolute", "continuous", "prismatic"):
        invert_joint_simple_fixed(joint)
        return

    old_parent = joint.find("parent").get("link")
    old_child = joint.find("child").get("link")

    origin = joint.find("origin")
    T = origin_to_transform(origin)
    T_inv = np.linalg.inv(T)

    axis_elem = joint.find("axis")
    axis_xyz = "0 0 1" if axis_elem is None else axis_elem.get("xyz", "0 0 1")
    axis = np.fromstring(axis_xyz, sep=" ")
    if axis.size != 3:
        axis = np.array([0.0, 0.0, 1.0])

    if np.linalg.norm(axis) > 0:
        axis = axis / np.linalg.norm(axis)

    axis_rev = -axis

    dummy_name = joint.get("name") + "_reversed_frame"
    dummy_link = create_massless_link(dummy_name)
    robot.append(dummy_link)

    # Reuse the existing joint as the reversed movable joint
    joint.find("parent").set("link", old_child)
    joint.find("child").set("link", dummy_name)

    if joint.find("origin") is None:
        joint.append(make_identity_origin())
    else:
        joint.find("origin").set("xyz", "0 0 0")
        joint.find("origin").set("rpy", "0 0 0")

    if axis_elem is None:
        axis_elem = ET.SubElement(joint, "axis")
    axis_elem.set("xyz", " ".join(f"{x:.12g}" for x in axis_rev))

    # Add fixed joint carrying T^{-1}
    fixed_joint = ET.Element("joint")
    fixed_joint.set("name", joint.get("name") + "_reversed_fixed")
    fixed_joint.set("type", "fixed")

    parent_elem = ET.SubElement(fixed_joint, "parent")
    parent_elem.set("link", dummy_name)

    child_elem = ET.SubElement(fixed_joint, "child")
    child_elem.set("link", old_parent)

    fixed_origin = ET.SubElement(fixed_joint, "origin")
    transform_to_origin(T_inv, fixed_origin)

    robot.append(fixed_joint)

def parse_xyz_safe(elem, default="0 0 0"):
    if elem is None:
        return [0.0, 0.0, 0.0]
    return parse_xyz(elem.get("xyz", default))


def set_origin_xyz(elem: ET.Element, xyz):
    origin = elem.find("origin")
    if origin is None:
        origin = ET.SubElement(elem, "origin")
        origin.set("rpy", "0 0 0")
    origin.set("xyz", format_xyz(xyz))


def mirror_xyz(xyz, lateral_index: int):
    out = list(xyz)
    out[lateral_index] *= -1.0
    return out


def average_right_and_mirrored_left_xyz(
    xyz_r, xyz_l, lateral_index: int, force_center_lateral: bool = True
):
    xyz_lm = mirror_xyz(xyz_l, lateral_index)
    xyz = [(xr + xl) * 0.5 for xr, xl in zip(xyz_r, xyz_lm)]
    if force_center_lateral:
        xyz[lateral_index] = 0.0
    return xyz


def average_joint_origin_from_right_left(
    right_joint: ET.Element,
    left_joint: ET.Element,
    out_joint: ET.Element,
    lateral_index: int,
):
    r_origin = right_joint.find("origin")
    l_origin = left_joint.find("origin")

    xyz_r = parse_xyz_safe(r_origin)
    xyz_l = parse_xyz_safe(l_origin)

    xyz_out = average_right_and_mirrored_left_xyz(xyz_r, xyz_l, lateral_index)
    set_origin_xyz(out_joint, xyz_out)

    # keep right-side orientation for now
    if r_origin is not None and r_origin.get("rpy") is not None:
        out_joint.find("origin").set("rpy", r_origin.get("rpy"))

    # NEW: average right axis with mirrored left axis
    axis_r = parse_axis_safe(right_joint)
    axis_l = parse_axis_safe(left_joint)

    if axis_r is not None and axis_l is not None:
        axis_lm = mirror_vector(axis_l, lateral_index)

        # make signs consistent before averaging
        if np.dot(axis_r, axis_lm) < 0:
            axis_lm = -axis_lm

        axis_out = 0.5 * (axis_r + axis_lm)
        n = np.linalg.norm(axis_out)
        if n > 0:
            axis_out = axis_out / n
            set_axis_xyz(out_joint, axis_out)
            
            
def change_root(urdf_in, urdf_out, new_root="foot"):
    tree = ET.parse(urdf_in)
    root = tree.getroot()

    joints = root.findall("joint")

    # Build graph
    parent_map = {}
    child_map = {}

    for j in joints:
        p = j.find("parent").get("link")
        c = j.find("child").get("link")
        parent_map[c] = (p, j)
        child_map.setdefault(p, []).append((c, j))

    # First collect path
    path_to_reverse = []
    visited = set()
    current = new_root

    while current in parent_map:
        if current in visited:
            raise RuntimeError(f"Cycle detected while tracing path from '{new_root}'")
        visited.add(current)

        parent, joint = parent_map[current]
        path_to_reverse.append((current, parent, joint))
        current = parent

    # Then modify joints
    for child_name, parent_name, joint in path_to_reverse:
        if joint.get("type") == "fixed":
            invert_joint_simple_fixed(joint)
        else:
            reverse_movable_joint_with_dummy(root, joint)

    tree.write(urdf_out)
    print(f"Saved new URDF with root = {new_root}")


def parse_xyz(text: str) -> list[float]:
    return [float(x) for x in text.split()]


def format_xyz(vals: list[float]) -> str:
    return " ".join(f"{v:.12g}" for v in vals)


def find_link(robot: ET.Element, name: str) -> ET.Element | None:
    for elem in robot.findall("link"):
        if elem.get("name") == name:
            return elem
    return None


def find_joint(robot: ET.Element, name: str) -> ET.Element | None:
    for elem in robot.findall("joint"):
        if elem.get("name") == name:
            return elem
    return None
def matches_any(name: str, patterns: list[str]) -> bool:
    return any(re.fullmatch(pat, name) for pat in patterns)

def center_femur_on_pelvis_xy(robot: ET.Element, pelvis: str = "pelvis", femur: str = "femur_c") -> None:
    """Set x, y of the femur's parent-joint origin to the pelvis COM x, y (z kept).

    With the OpenSim y-up convention this moves the femur frame, and the whole leg
    below it, to the pelvis COM in the sagittal plane.
    """
    pelvis_link = find_link(robot, pelvis)
    femur_link = find_link(robot, femur)

    if pelvis_link is None or femur_link is None:
        print(f"[WARN] {pelvis} or {femur} not found")
        return

    # Find the joint that attaches femur_c to its parent
    femur_parent_joint = None
    for joint in robot.findall("joint"):
        child = joint.find("child")
        if child is not None and child.get("link") == femur:
            femur_parent_joint = joint
            break

    if femur_parent_joint is None:
        print(f"[WARN] No parent joint found for {femur}")
        return

    # Use the pelvis inertial origin as reference if available, otherwise [0,0,0]
    pelvis_inertial = pelvis_link.find("inertial")
    pelvis_origin = pelvis_inertial.find("origin") if pelvis_inertial is not None else None
    pelvis_xyz = parse_xyz_safe(pelvis_origin)

    femur_origin = femur_parent_joint.find("origin")
    femur_xyz = parse_xyz_safe(femur_origin)

    # Force femur under pelvis in x and y, keep z unchanged
    femur_xyz[0] = pelvis_xyz[0]
    femur_xyz[1] = pelvis_xyz[1]

    set_origin_xyz(femur_parent_joint, femur_xyz)
    print(f"[OK] Centered {femur} on {pelvis} in x,y: {femur_xyz}")


def remove_ground_pelvis_and_world_elements(robot: ET.Element) -> None:
    to_remove = []

    for child in list(robot):
        tag = child.tag
        name = child.get("name", "")

        if tag == "link":
            if (
                name in {"ground_pelvis", "world", "world_z"}
                or re.fullmatch(r"ground_pelvis_intermediate_[123]", name)
            ):
                to_remove.append(child)

        elif tag == "joint":
            if (
                name.startswith("ground_pelvis")
                or name.startswith("world_")
                or name == "world"
            ):
                to_remove.append(child)

    for elem in to_remove:
        robot.remove(elem)


def remove_leg_elements(robot: ET.Element, names: LegNames) -> None:
    to_remove = []
    for child in list(robot):
        tag = child.tag
        name = child.get("name", "")
        if tag == "link":
            if name in names.body_names or matches_any(name, names.aux_link_patterns):
                to_remove.append(child)
        elif tag == "joint":
            if matches_any(name, names.joint_patterns):
                to_remove.append(child)

    for elem in to_remove:
        robot.remove(elem)


def combine_inertial_properties(
    right_link: ET.Element,
    left_link: ET.Element,
    out_link: ET.Element,
    combine_masses: bool,
    lateral_index: int,
) -> None:
    """
    Merge left/right inertials into one centered link.
    Visual/collision origins are kept exactly as copied from the right link.
    """
    if not combine_masses:
        return

    r_in = right_link.find("inertial")
    l_in = left_link.find("inertial")
    o_in = out_link.find("inertial")
    if r_in is None or l_in is None or o_in is None:
        return

    r_mass = float(r_in.find("mass").get("value"))
    l_mass = float(l_in.find("mass").get("value"))
    total_mass = r_mass + l_mass

    xyz_r = parse_xyz_safe(r_in.find("origin"))
    xyz_l = parse_xyz_safe(l_in.find("origin"))
    xyz_out = average_right_and_mirrored_left_xyz(xyz_r, xyz_l, lateral_index)

    set_origin_xyz(o_in, xyz_out)
    o_in.find("mass").set("value", f"{total_mass:.12g}")

    r_I = r_in.find("inertia")
    l_I = l_in.find("inertia")
    o_I = o_in.find("inertia")
    if r_I is not None and l_I is not None and o_I is not None:
        for key in ["ixx", "iyy", "izz", "ixy", "ixz", "iyz"]:
            val = float(r_I.get(key, "0")) + float(l_I.get(key, "0"))
            o_I.set(key, f"{val:.12g}")


def rename_link_references(joint: ET.Element, name_map: dict) -> None:
    parent = joint.find("parent")
    child = joint.find("child")
    if parent is not None:
        parent_link = parent.get("link")
        if parent_link in name_map:
            parent.set("link", name_map[parent_link])
    if child is not None:
        child_link = child.get("link")
        if child_link in name_map:
            child.set("link", name_map[child_link])


def recenter_origin(elem: ET.Element, lateral_index: int) -> None:
    origin = elem.find("origin")
    if origin is None or origin.get("xyz") is None:
        return
    xyz = parse_xyz(origin.get("xyz"))
    xyz[lateral_index] = 0.0
    origin.set("xyz", format_xyz(xyz))


def recenter_all_local_origins(link: ET.Element, lateral_index: int) -> None:
    # inertial origin
    inertial = link.find("inertial")
    if inertial is not None:
        recenter_origin(inertial, lateral_index)

    # visual origins
    for visual in link.findall("visual"):
        recenter_origin(visual, lateral_index)

    # collision origins
    for collision in link.findall("collision"):
        recenter_origin(collision, lateral_index)


def create_centered_leg(
    robot: ET.Element,
    original: ET.Element,
    names: LegNames,
    combine_masses: bool = True,
    lateral_index: int = 2,
) -> None:
    # 1) Create centered physical links from right-side links.
    for right_name in names.right_links_in_order:
        right_link = find_link(original, right_name)
        if right_link is None:
            raise ValueError(f"Missing expected link: {right_name}")

        new_link = copy.deepcopy(right_link)
        new_link.set("name", names.name_map[right_name])

        # Recenter copied link-local origins so each new single-leg link is centered
        # on the sagittal plane.
        recenter_all_local_origins(new_link, lateral_index)

        # For actual body links, merge left+right inertial properties if requested.
        if right_name in names.right_bodies:
            left_name = names.left_of(right_name)
            left_link = find_link(original, left_name)
            if left_link is None:
                raise ValueError(f"Missing expected link: {left_name}")
            combine_inertial_properties(
                right_link, left_link, new_link, combine_masses, lateral_index
            )

        robot.append(new_link)

    # 2) Create centered joints from right-side joints.
    for right_name in names.right_joints_in_order:
        right_joint = find_joint(original, right_name)
        if right_joint is None:
            raise ValueError(f"Missing expected joint: {right_name}")

        new_joint = copy.deepcopy(right_joint)
        new_joint.set("name", names.name_map[right_name])
        rename_link_references(new_joint, names.name_map)

        left_name = names.left_matching_joint.get(right_name)
        left_joint = find_joint(original, left_name) if left_name else None

        if left_joint is not None:
            average_joint_origin_from_right_left(
                right_joint, left_joint, new_joint, lateral_index
            )

        robot.append(new_joint)


# -----------------------------------------------------------------------------
# Public entry point (was the __main__ block of 11_merge_urdf_legs.py)
# -----------------------------------------------------------------------------

def merge_legs(
    input_urdf,
    output_urdf,
    mesh_dir: MeshDirs = None,
    config: Config | None = None,
    lateral_axis: str | None = None,
    keep_one_leg_mass: bool | None = None,
) -> dict:
    """Merge the left/right legs of a full-body URDF into one centred leg.

    Writes three files:
      - ``output_urdf``                   single centred leg, original root
      - ``<stem>_foot_base.urdf``         re-rooted at the foot (e.g. ``calcn_c``), z-up
      - ``<stem>_foot_base_boxes.urdf``   same, with meshes replaced by boxes
    Returns their paths as a dict.

    ``config`` defaults to the built-in Rajagopal config; ``lateral_axis`` and
    ``keep_one_leg_mass``, when given, override its ``single_leg`` section.
    """
    input_urdf = Path(input_urdf)
    output_urdf = Path(output_urdf)
    mesh_dir = as_mesh_dirs(mesh_dir)
    if config is None:
        config = load_config()
    cfg = config.single_leg
    names = config.leg
    if lateral_axis is None:
        lateral_axis = cfg.lateral_axis
    combine_masses = cfg.combine_masses if keep_one_leg_mass is None else not keep_one_leg_mass

    if not input_urdf.exists():
        raise FileNotFoundError(f"Missing: {input_urdf}")

    lateral_index = {"x": 0, "y": 1, "z": 2}[lateral_axis]

    tree = ET.parse(input_urdf)
    robot = tree.getroot()

    # Keep a full backup tree so we can still access the original leg elements
    # after removing them from the output tree.
    original = copy.deepcopy(robot)
    remove_leg_elements(robot, names)
    remove_ground_pelvis_and_world_elements(robot)
    remove_unused_leg_parts(robot, names)
    create_centered_leg(
        robot,
        original,
        names,
        combine_masses=combine_masses,
        lateral_index=lateral_index,
    )

    if cfg.centre_femur_on_pelvis_com:
        center_femur_on_pelvis_xy(robot, pelvis=cfg.pelvis, femur=names.centred(cfg.bodies[0]))

    # Links listed in hidden_bodies keep their joints but become invisible and near-massless
    hide_bodies(robot, cfg.hidden_bodies)
    robot.set("name", robot.get("name", "robot") + "_single_leg")
    indent(robot)
    tree.write(output_urdf, encoding="utf-8", xml_declaration=True)

    print(f"Wrote: {output_urdf}")
    file_name = output_urdf.stem + "_foot_base" + output_urdf.suffix
    file_path = output_urdf.parent / file_name

    file_name_boxes = output_urdf.stem + "_foot_base_boxes" + output_urdf.suffix
    file_path_boxes = output_urdf.parent / file_name_boxes

    change_root(output_urdf, file_path, new_root=names.foot)
    # Rotate whole model so that "up" is along +Z instead of +Y
    add_z_up_world_root(file_path, file_path, current_root=names.foot)

    convert_vtp_meshes_to_boxes(file_path, file_path_boxes, mesh_dir)

    return {
        "single_leg": output_urdf,
        "foot_base": file_path,
        "foot_base_boxes": file_path_boxes,
    }
