#!/usr/bin/env python3
"""
Convert an OpenSim .osim model to a URDF.

What this script does:
- Parses BodySet and JointSet from an OpenSim XML model
- Exports bodies as URDF links with inertial parameters
- Converts:
    * WeldJoint   -> fixed joint
    * PinJoint    -> revolute joint
    * SliderJoint -> prismatic joint
    * CustomJoint -> serial chain of revolute/prismatic joints from SpatialTransform
- Writes a URDF file

Important limitations:
- OpenSim constraints / muscles / forces are ignored
- Coupled transforms in CustomJoint are approximated as independent 1-DOF joints
- Geometry export is optional and minimal
- Frame conventions in OpenSim are complex; this script uses a reasonable mapping, but
  you must validate COM and kinematics afterward

Usage:
    python osim_to_urdf.py input_model.osim output_model.urdf

Optional:
    python osim_to_urdf.py input_model.osim output_model.urdf --mesh-dir ./Geometry

Recommended validation after conversion:
1. Check total mass equality
2. Check zero-pose COM in OpenSim vs URDF
3. Move one joint at a time and compare segment transforms
"""

from __future__ import annotations

import argparse
import math
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import math
from typing import Dict, List, Optional, Tuple

# -----------------------------------------------------------------------------
# Utilities
# -----------------------------------------------------------------------------

def strip_namespace(tag: str) -> str:
    """Remove XML namespace if present."""
    if "}" in tag:
        return tag.split("}", 1)[1]
    return tag


def find_child(elem: ET.Element, name: str) -> Optional[ET.Element]:
    """Find direct child by tag name ignoring namespace."""
    for child in elem:
        if strip_namespace(child.tag) == name:
            return child
    return None


def findall_children(elem: ET.Element, name: str) -> List[ET.Element]:
    """Find all direct children by tag name ignoring namespace."""
    return [c for c in elem if strip_namespace(c.tag) == name]


def text_of(elem: Optional[ET.Element], default: Optional[str] = None) -> Optional[str]:
    if elem is None or elem.text is None:
        return default
    return elem.text.strip()


def parse_float_list(text: Optional[str], n: Optional[int] = None, default: Optional[List[float]] = None) -> List[float]:
    if text is None:
        if default is not None:
            return default[:]
        raise ValueError("Expected numeric text, got None")
    vals = [float(x) for x in text.replace(",", " ").split()]
    if n is not None and len(vals) != n:
        raise ValueError(f"Expected {n} floats, got {len(vals)} from: {text}")
    return vals


def safe_float(text: Optional[str], default: float = 0.0) -> float:
    if text is None:
        return default
    return float(text.strip())


def rpy_str(v: List[float]) -> str:
    return f"{v[0]:.12g} {v[1]:.12g} {v[2]:.12g}"


def xyz_str(v: List[float]) -> str:
    return f"{v[0]:.12g} {v[1]:.12g} {v[2]:.12g}"


def sanitize_name(name: str) -> str:
    return name.replace(" ", "_").replace("/", "_").replace(":", "_")

def last_path_token(text: str) -> str:
    text = text.strip()
    if not text:
        return ""
    return text.split("/")[-1]


def resolve_body_name_from_frame_ref(ref: Optional[str]) -> str:
    """
    Resolve OpenSim frame/socket reference to a body name.

    Examples:
      /bodyset/pelvis            -> pelvis
      /bodyset/femur_r          -> femur_r
      /jointset/ground_pelvis/ground_offset -> ground
      /ground                   -> ground
      pelvis_offset             -> pelvis   (best-effort fallback)
    """
    if ref is None:
        return ""

    ref = ref.strip()
    if not ref:
        return ""

    ref_lower = ref.lower()

    if ref_lower in {"/ground", "ground"}:
        return "ground"

    parts = [p for p in ref.split("/") if p]
    if not parts:
        return ""

    # Common case: /bodyset/<body_name>
    if "bodyset" in parts:
        idx = parts.index("bodyset")
        if idx + 1 < len(parts):
            return sanitize_name(parts[idx + 1])

    # If it is a ground offset/socket path
    if "ground" in parts:
        return "ground"

    token = parts[-1]

    # Heuristics for names like pelvis_offset, femur_r_offset, etc.
    for suffix in ["_offset", "_frame", "_joint", "_parent_offset", "_child_offset"]:
        if token.endswith(suffix):
            token = token[: -len(suffix)]
            break

    return sanitize_name(token)

def rpy_to_matrix(rpy: List[float]) -> List[List[float]]:
    r, p, y = rpy
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)

    # R = Rz(yaw) @ Ry(pitch) @ Rx(roll)
    return [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp,     cp * sr,                cp * cr],
    ]


def matrix_to_rpy(R: List[List[float]]) -> List[float]:
    # For R = Rz(yaw) @ Ry(pitch) @ Rx(roll)
    if abs(R[2][0]) < 1.0 - 1e-12:
        pitch = math.asin(-R[2][0])
        roll = math.atan2(R[2][1], R[2][2])
        yaw = math.atan2(R[1][0], R[0][0])
    else:
        # Gimbal lock fallback
        pitch = math.pi / 2 if R[2][0] < 0 else -math.pi / 2
        roll = 0.0
        yaw = math.atan2(-R[0][1], R[1][1])
    return [roll, pitch, yaw]


def transform_from_xyz_rpy(xyz: List[float], rpy: List[float]) -> List[List[float]]:
    R = rpy_to_matrix(rpy)
    return [
        [R[0][0], R[0][1], R[0][2], xyz[0]],
        [R[1][0], R[1][1], R[1][2], xyz[1]],
        [R[2][0], R[2][1], R[2][2], xyz[2]],
        [0.0,     0.0,     0.0,     1.0],
    ]


def invert_transform(T: List[List[float]]) -> List[List[float]]:
    R = [row[:3] for row in T[:3]]
    t = [T[0][3], T[1][3], T[2][3]]

    Rt = [
        [R[0][0], R[1][0], R[2][0]],
        [R[0][1], R[1][1], R[2][1]],
        [R[0][2], R[1][2], R[2][2]],
    ]

    tinv = [
        -(Rt[0][0] * t[0] + Rt[0][1] * t[1] + Rt[0][2] * t[2]),
        -(Rt[1][0] * t[0] + Rt[1][1] * t[1] + Rt[1][2] * t[2]),
        -(Rt[2][0] * t[0] + Rt[2][1] * t[1] + Rt[2][2] * t[2]),
    ]

    return [
        [Rt[0][0], Rt[0][1], Rt[0][2], tinv[0]],
        [Rt[1][0], Rt[1][1], Rt[1][2], tinv[1]],
        [Rt[2][0], Rt[2][1], Rt[2][2], tinv[2]],
        [0.0,      0.0,      0.0,      1.0],
    ]


def transform_to_xyz_rpy(T: List[List[float]]) -> Tuple[List[float], List[float]]:
    xyz = [T[0][3], T[1][3], T[2][3]]
    R = [row[:3] for row in T[:3]]
    rpy = matrix_to_rpy(R)
    return xyz, rpy

def parse_joint_parent_child(joint_elem: ET.Element) -> Tuple[str, str]:
    """
    Support both old OpenSim joint tags:
        <parent_body>, <child_body>
    and newer socket/frame style:
        <socket_parent_frame>, <socket_child_frame>
    """
    parent_body = text_of(find_child(joint_elem, "parent_body"))
    child_body = text_of(find_child(joint_elem, "child_body"))

    if parent_body or child_body:
        return (
            sanitize_name(parent_body or "ground"),
            sanitize_name(child_body or ""),
        )

    socket_parent = text_of(find_child(joint_elem, "socket_parent_frame"))
    socket_child = text_of(find_child(joint_elem, "socket_child_frame"))

    parent_resolved = resolve_body_name_from_frame_ref(socket_parent) or "ground"
    child_resolved = resolve_body_name_from_frame_ref(socket_child)

    return parent_resolved, child_resolved

def parse_frame_translation_orientation(frame_elem: Optional[ET.Element]) -> Tuple[List[float], List[float]]:
    if frame_elem is None:
        return [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]

    translation = parse_float_list(
        text_of(find_child(frame_elem, "translation"), "0 0 0"),
        n=3,
        default=[0.0, 0.0, 0.0],
    )
    orientation = parse_float_list(
        text_of(find_child(frame_elem, "orientation"), "0 0 0"),
        n=3,
        default=[0.0, 0.0, 0.0],
    )
    return translation, orientation


def parse_joint_frames(joint_elem: ET.Element) -> Tuple[List[float], List[float], List[float], List[float]]:
    """
    Support both:
      - old style: location_in_parent / orientation_in_parent / ...
      - OpenSim 4.x style with frame/socket references
    """
    # Old-style direct tags first
    lip = text_of(find_child(joint_elem, "location_in_parent"))
    oip = text_of(find_child(joint_elem, "orientation_in_parent"))
    lic = text_of(find_child(joint_elem, "location_in_child"))
    oic = text_of(find_child(joint_elem, "orientation_in_child"))

    if lip is not None or oip is not None or lic is not None or oic is not None:
        location_in_parent = parse_float_list(lip or "0 0 0", n=3, default=[0.0, 0.0, 0.0])
        orientation_in_parent = parse_float_list(oip or "0 0 0", n=3, default=[0.0, 0.0, 0.0])
        location_in_child = parse_float_list(lic or "0 0 0", n=3, default=[0.0, 0.0, 0.0])
        orientation_in_child = parse_float_list(oic or "0 0 0", n=3, default=[0.0, 0.0, 0.0])
        return location_in_parent, orientation_in_parent, location_in_child, orientation_in_child

    # OpenSim 4.x: frame objects referenced by socket names
    socket_parent = text_of(find_child(joint_elem, "socket_parent_frame"), "")
    socket_child = text_of(find_child(joint_elem, "socket_child_frame"), "")

    parent_frame_name = last_path_token(socket_parent)
    child_frame_name = last_path_token(socket_child)

    parent_frame_elem = None
    child_frame_elem = None

    # Search direct children
    for child in joint_elem:
        tag = strip_namespace(child.tag)
        name = child.attrib.get("name", "")
        if tag == "PhysicalOffsetFrame":
            if name == parent_frame_name:
                parent_frame_elem = child
            if name == child_frame_name:
                child_frame_elem = child

    # Search inside <frames> if present
    frames_elem = find_child(joint_elem, "frames")
    if frames_elem is not None:
        for child in frames_elem:
            tag = strip_namespace(child.tag)
            name = child.attrib.get("name", "")
            if tag == "PhysicalOffsetFrame":
                if name == parent_frame_name and parent_frame_elem is None:
                    parent_frame_elem = child
                if name == child_frame_name and child_frame_elem is None:
                    child_frame_elem = child

    location_in_parent, orientation_in_parent = parse_frame_translation_orientation(parent_frame_elem)
    location_in_child, orientation_in_child = parse_frame_translation_orientation(child_frame_elem)

    print(
        f"[JOINT FRAMES] {joint_elem.attrib.get('name', 'unnamed')}: "
        f"parent_frame={parent_frame_name} xyz={location_in_parent} rpy={orientation_in_parent} | "
        f"child_frame={child_frame_name} xyz={location_in_child} rpy={orientation_in_child}"
    )

    return location_in_parent, orientation_in_parent, location_in_child, orientation_in_child

def parse_appearance(mesh_elem: ET.Element) -> Tuple[Optional[List[float]], Optional[float]]:
    appearance = find_child(mesh_elem, "Appearance")
    if appearance is None:
        return None, None

    color = None
    opacity = None

    color_text = text_of(find_child(appearance, "color"))
    if color_text is not None:
        color = parse_float_list(color_text, n=3, default=[1.0, 1.0, 1.0])

    opacity_text = text_of(find_child(appearance, "opacity"))
    if opacity_text is not None:
        opacity = safe_float(opacity_text, 1.0)

    return color, opacity

# -----------------------------------------------------------------------------
# Data classes
# -----------------------------------------------------------------------------

@dataclass
class Body:
    name: str
    mass: float = 0.0
    mass_center: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    inertia: List[float] = field(default_factory=lambda: [0.0] * 6)  # ixx iyy izz ixy ixz iyz
    visuals: List[VisualMesh] = field(default_factory=list)

@dataclass
class VisualMesh:
    mesh_file: str
    scale_factors: List[float] = field(default_factory=lambda: [1.0, 1.0, 1.0])
    translation: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    orientation: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    color: Optional[List[float]] = None   # RGB in [0,1]
    opacity: Optional[float] = None

@dataclass
class JointAxis:
    name: str
    coord_name: Optional[str]
    axis: List[float]
    motion_type: str  # "revolute" or "prismatic"
    default_value: float = 0.0
    lower: Optional[float] = None
    upper: Optional[float] = None
    function_type: Optional[str] = None


@dataclass
class Joint:
    name: str
    joint_type: str
    parent_body: str
    child_body: str
    location_in_parent: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    orientation_in_parent: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    location_in_child: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    orientation_in_child: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    axis: Optional[List[float]] = None
    coord_name: Optional[str] = None
    coord_default: float = 0.0
    coord_lower: Optional[float] = None
    coord_upper: Optional[float] = None
    custom_axes: List[JointAxis] = field(default_factory=list)


# -----------------------------------------------------------------------------
# OpenSim parsing
# -----------------------------------------------------------------------------

def find_component_by_name(root: ET.Element, component_name: str) -> Optional[ET.Element]:
    """Find first XML element whose tag matches component_name, anywhere."""
    for elem in root.iter():
        if strip_namespace(elem.tag) == component_name:
            return elem
    return None


def get_object_list(container_elem: ET.Element) -> List[ET.Element]:
    """
    OpenSim often stores objects inside:
      <BodySet><objects> ... </objects></BodySet>
      <JointSet><objects> ... </objects></JointSet>
    """
    objects = find_child(container_elem, "objects")
    if objects is not None:
        return list(objects)
    return list(container_elem)


def parse_body(body_elem: ET.Element) -> Body:
    name = sanitize_name(body_elem.attrib.get("name", "unnamed_body"))

    mass = safe_float(text_of(find_child(body_elem, "mass")), 0.0)
    mass_center = parse_float_list(
        text_of(find_child(body_elem, "mass_center"), "0 0 0"),
        n=3,
        default=[0.0, 0.0, 0.0],
    )

    # OpenSim commonly stores inertia either as separate fields
    # or as one combined <inertia> entry
    ixx = text_of(find_child(body_elem, "inertia_xx"))
    iyy = text_of(find_child(body_elem, "inertia_yy"))
    izz = text_of(find_child(body_elem, "inertia_zz"))
    ixy = text_of(find_child(body_elem, "inertia_xy"))
    ixz = text_of(find_child(body_elem, "inertia_xz"))
    iyz = text_of(find_child(body_elem, "inertia_yz"))

    if ixx is not None and iyy is not None and izz is not None:
        inertia = [
            float(ixx), float(iyy), float(izz),
            float(ixy or 0.0), float(ixz or 0.0), float(iyz or 0.0),
        ]
    else:
        inertia_combined = text_of(find_child(body_elem, "inertia"))
        if inertia_combined is not None:
            inertia = parse_float_list(inertia_combined, n=6)
        else:
            inertia = [0.0] * 6

    visuals: List[VisualMesh] = []

    attached_geometry = find_child(body_elem, "attached_geometry")
    if attached_geometry is not None:
        for geom in attached_geometry:
            tag = strip_namespace(geom.tag)
            if tag not in {"Mesh", "mesh"}:
                continue

            mesh_file = text_of(find_child(geom, "mesh_file"))
            if not mesh_file:
                continue

            scale_factors = parse_float_list(
                text_of(find_child(geom, "scale_factors"), "1 1 1"),
                n=3,
                default=[1.0, 1.0, 1.0],
            )

            # In many OpenSim body-attached meshes these are absent and should default to identity.
            translation = parse_float_list(
                text_of(find_child(geom, "translation"), "0 0 0"),
                n=3,
                default=[0.0, 0.0, 0.0],
            )
            orientation = parse_float_list(
                text_of(find_child(geom, "orientation"), "0 0 0"),
                n=3,
                default=[0.0, 0.0, 0.0],
            )

            color, opacity = parse_appearance(geom)

            visuals.append(
                VisualMesh(
                    mesh_file=mesh_file,
                    scale_factors=scale_factors,
                    translation=translation,
                    orientation=orientation,
                    color=color,
                    opacity=opacity,
                )
            )

    return Body(
        name=name,
        mass=mass,
        mass_center=mass_center,
        inertia=inertia,
        visuals=visuals,
    )


def parse_coordinate_set(joint_elem: ET.Element) -> Dict[str, Dict[str, float]]:
    """
    Parse coordinate definitions for default value and range.
    Returns dict[name] = {default, lower, upper}
    """
    coords: Dict[str, Dict[str, float]] = {}
    coord_set = find_child(joint_elem, "CoordinateSet")
    if coord_set is None:
        coord_set = find_child(joint_elem, "coordinates")
    if coord_set is None:
        return coords

    objects = find_child(coord_set, "objects")
    coord_elems = list(objects) if objects is not None else list(coord_set)

    for c in coord_elems:
        if strip_namespace(c.tag) != "Coordinate":
            continue
        name = sanitize_name(c.attrib.get("name", "coord"))
        default_val = safe_float(text_of(find_child(c, "default_value")), 0.0)

        range_elem = find_child(c, "range")
        lower = upper = None
        if range_elem is not None:
            vals = parse_float_list(text_of(range_elem), n=2, default=[0.0, 0.0])
            lower, upper = vals[0], vals[1]

        coords[name] = {
            "default": default_val,
            "lower": lower,
            "upper": upper,
        }

    return coords


def parse_pin_or_slider_joint(joint_elem: ET.Element, joint_type: str) -> Joint:
    name = sanitize_name(joint_elem.attrib.get("name", "unnamed_joint"))
    parent_body, child_body = parse_joint_parent_child(joint_elem)

    location_in_parent, orientation_in_parent, location_in_child, orientation_in_child = parse_joint_frames(joint_elem)

    coords = parse_coordinate_set(joint_elem)
    coord_name = None
    coord_default = 0.0
    coord_lower = None
    coord_upper = None
    if coords:
        coord_name = next(iter(coords.keys()))
        coord_default = coords[coord_name]["default"]
        coord_lower = coords[coord_name]["lower"]
        coord_upper = coords[coord_name]["upper"]

    # Default OpenSim PinJoint axis is usually z; SliderJoint often x
    axis = [0.0, 0.0, 1.0] if joint_type == "PinJoint" else [1.0, 0.0, 0.0]

    return Joint(
        name=name,
        joint_type=joint_type,
        parent_body=parent_body,
        child_body=child_body,
        location_in_parent=location_in_parent,
        orientation_in_parent=orientation_in_parent,
        location_in_child=location_in_child,
        orientation_in_child=orientation_in_child,
        axis=axis,
        coord_name=coord_name,
        coord_default=coord_default,
        coord_lower=coord_lower,
        coord_upper=coord_upper,
    )


def parse_weld_joint(joint_elem: ET.Element) -> Joint:
    name = sanitize_name(joint_elem.attrib.get("name", "unnamed_joint"))
    parent_body, child_body = parse_joint_parent_child(joint_elem)

    location_in_parent, orientation_in_parent, location_in_child, orientation_in_child = parse_joint_frames(joint_elem)

    return Joint(
        name=name,
        joint_type="WeldJoint",
        parent_body=parent_body,
        child_body=child_body,
        location_in_parent=location_in_parent,
        orientation_in_parent=orientation_in_parent,
        location_in_child=location_in_child,
        orientation_in_child=orientation_in_child,
    )


def parse_custom_joint(joint_elem: ET.Element) -> Joint:
    KEEP_PELVIS_COORDS = {"pelvis_tilt", "pelvis_rotation", "pelvis_list"}
    name = sanitize_name(joint_elem.attrib.get("name", "unnamed_joint"))
    parent_body, child_body = parse_joint_parent_child(joint_elem)

    location_in_parent, orientation_in_parent, location_in_child, orientation_in_child = parse_joint_frames(joint_elem)

    coord_defs = parse_coordinate_set(joint_elem)

    custom_axes: List[JointAxis] = []
    spatial_transform = find_child(joint_elem, "SpatialTransform")
    if spatial_transform is not None:
        for ta in findall_children(spatial_transform, "TransformAxis"):
            ta_name = sanitize_name(ta.attrib.get("name", "axis"))

            axis = parse_float_list(text_of(find_child(ta, "axis"), "0 0 1"), n=3)
            coordinates = text_of(find_child(ta, "coordinates"))
            coord_name = sanitize_name(coordinates) if coordinates else None

            lname = ta_name.lower()

            if joint_elem.attrib.get("name", "") == "ground_pelvis":
                if coord_name not in KEEP_PELVIS_COORDS:
                    continue

            if "translation" in lname:
                continue
            elif "rotation" in lname:
                motion_type = "revolute"
            else:
                motion_type = "revolute"

            default_value = 0.0
            lower = upper = None
            if coord_name and coord_name in coord_defs:
                default_value = coord_defs[coord_name]["default"]
                lower = coord_defs[coord_name]["lower"]
                upper = coord_defs[coord_name]["upper"]

            custom_axes.append(
                JointAxis(
                    name=ta_name,
                    coord_name=coord_name,
                    axis=axis,
                    motion_type=motion_type,
                    default_value=default_value,
                    lower=lower,
                    upper=upper,
                    # function_type=function_type,
                )
            )

    return Joint(
        name=name,
        joint_type="CustomJoint",
        parent_body=parent_body,
        child_body=child_body,
        location_in_parent=location_in_parent,
        orientation_in_parent=orientation_in_parent,
        location_in_child=location_in_child,
        orientation_in_child=orientation_in_child,
        custom_axes=custom_axes,
    )

def parse_universal_joint(joint_elem: ET.Element) -> Joint:
    name = sanitize_name(joint_elem.attrib.get("name", "unnamed_joint"))
    parent_body, child_body = parse_joint_parent_child(joint_elem)

    location_in_parent, orientation_in_parent, location_in_child, orientation_in_child = parse_joint_frames(joint_elem)

    coords = parse_coordinate_set(joint_elem)
    coord_items = list(coords.items())

    # Approximate UniversalJoint as 2 revolute DOFs
    axes = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ]

    custom_axes: List[JointAxis] = []
    for i in range(2):
        coord_name = None
        default_value = 0.0
        lower = None
        upper = None

        if i < len(coord_items):
            coord_name = coord_items[i][0]
            default_value = coord_items[i][1]["default"]
            lower = coord_items[i][1]["lower"]
            upper = coord_items[i][1]["upper"]

        custom_axes.append(
            JointAxis(
                name=f"rotation{i+1}",
                coord_name=coord_name,
                axis=axes[i],
                motion_type="revolute",
                default_value=default_value,
                lower=lower,
                upper=upper,
                function_type=None,
            )
        )

    return Joint(
        name=name,
        joint_type="CustomJoint",   # reuse CustomJoint export path
        parent_body=parent_body,
        child_body=child_body,
        location_in_parent=location_in_parent,
        orientation_in_parent=orientation_in_parent,
        location_in_child=location_in_child,
        orientation_in_child=orientation_in_child,
        custom_axes=custom_axes,
    )

def parse_joint(joint_elem: ET.Element) -> Optional[Joint]:
    tag = strip_namespace(joint_elem.tag)

    if tag == "WeldJoint":
        return parse_weld_joint(joint_elem)
    if tag == "PinJoint":
        return parse_pin_or_slider_joint(joint_elem, "PinJoint")
    if tag == "SliderJoint":
        return parse_pin_or_slider_joint(joint_elem, "SliderJoint")
    if tag == "CustomJoint":
        return parse_custom_joint(joint_elem)
    if tag == "UniversalJoint":
        return parse_universal_joint(joint_elem)

    print(f"[WARN] Unsupported joint type '{tag}', skipping joint '{joint_elem.attrib.get('name', '')}'", file=sys.stderr)
    return None


def parse_opensim_model(osim_path: Path) -> Tuple[str, Dict[str, Body], List[Joint]]:
    tree = ET.parse(osim_path)
    root = tree.getroot()

    model_elem = find_component_by_name(root, "Model")
    if model_elem is None:
        raise RuntimeError("Could not find <Model> in .osim file")

    model_name = sanitize_name(model_elem.attrib.get("name", osim_path.stem))

    bodyset = find_component_by_name(model_elem, "BodySet")
    jointset = find_component_by_name(model_elem, "JointSet")

    if bodyset is None:
        raise RuntimeError("Could not find <BodySet> in .osim file")
    if jointset is None:
        raise RuntimeError("Could not find <JointSet> in .osim file")

    bodies: Dict[str, Body] = {}
    for body_elem in get_object_list(bodyset):
        if strip_namespace(body_elem.tag) != "Body":
            continue
        body = parse_body(body_elem)
        bodies[body.name] = body

    joints: List[Joint] = []
    for joint_elem in get_object_list(jointset):
        j = parse_joint(joint_elem)
        if j is not None:
            print(f"[PARSED JOINT] {j.name}: {j.parent_body} -> {j.child_body} ({j.joint_type})")
            joints.append(j)

    return model_name, bodies, joints


# -----------------------------------------------------------------------------
# URDF writing
# -----------------------------------------------------------------------------

def indent_xml(elem: ET.Element, level: int = 0) -> None:
    """Pretty-print helper for XML."""
    i = "\n" + level * "  "
    if len(elem):
        if not elem.text or not elem.text.strip():
            elem.text = i + "  "
        for child in elem:
            indent_xml(child, level + 1)
        if not child.tail or not child.tail.strip():
            child.tail = i
    if level and (not elem.tail or not elem.tail.strip()):
        elem.tail = i


def add_origin(parent: ET.Element, xyz: List[float], rpy: List[float]) -> None:
    ET.SubElement(parent, "origin", {"xyz": xyz_str(xyz), "rpy": rpy_str(rpy)})


def add_inertial(link_elem: ET.Element, body: Body) -> None:
    inertial = ET.SubElement(link_elem, "inertial")
    ET.SubElement(inertial, "origin", {"xyz": xyz_str(body.mass_center), "rpy": "0 0 0"})
    ET.SubElement(inertial, "mass", {"value": f"{body.mass:.12g}"})

    ixx, iyy, izz, ixy, ixz, iyz = body.inertia
    ET.SubElement(
        inertial,
        "inertia",
        {
            "ixx": f"{ixx:.12g}",
            "iyy": f"{iyy:.12g}",
            "izz": f"{izz:.12g}",
            "ixy": f"{ixy:.12g}",
            "ixz": f"{ixz:.12g}",
            "iyz": f"{iyz:.12g}",
        },
    )


def add_visual_and_collision(link_elem: ET.Element, body: Body, mesh_dir: Optional[Path]) -> None:
    if not body.visuals:
        return

    for i, vis in enumerate(body.visuals):
        resolved_mesh = vis.mesh_file
        if mesh_dir is not None:
            resolved_mesh = str((mesh_dir / Path(vis.mesh_file).name).as_posix())

        # Visual
        visual = ET.SubElement(link_elem, "visual")
        ET.SubElement(
            visual,
            "origin",
            {
                "xyz": xyz_str(vis.translation),
                "rpy": rpy_str(vis.orientation),
            },
        )

        geometry = ET.SubElement(visual, "geometry")
        ET.SubElement(
            geometry,
            "mesh",
            {
                "filename": resolved_mesh,
                "scale": xyz_str(vis.scale_factors),
            },
        )

        if vis.color is not None or vis.opacity is not None:
            rgba = [
                vis.color[0] if vis.color is not None else 1.0,
                vis.color[1] if vis.color is not None else 1.0,
                vis.color[2] if vis.color is not None else 1.0,
                vis.opacity if vis.opacity is not None else 1.0,
            ]
            material = ET.SubElement(visual, "material", {"name": f"{body.name}_mat_{i}"})
            ET.SubElement(material, "color", {"rgba": xyz_str(rgba[:3]) + f" {rgba[3]:.12g}"})

        # Collision
        collision = ET.SubElement(link_elem, "collision")
        ET.SubElement(
            collision,
            "origin",
            {
                "xyz": xyz_str(vis.translation),
                "rpy": rpy_str(vis.orientation),
            },
        )

        cgeom = ET.SubElement(collision, "geometry")
        ET.SubElement(
            cgeom,
            "mesh",
            {
                "filename": resolved_mesh,
                "scale": xyz_str(vis.scale_factors),
            },
        )


def add_link(robot: ET.Element, body: Body, mesh_dir: Optional[Path]) -> None:
    link_elem = ET.SubElement(robot, "link", {"name": body.name})
    add_inertial(link_elem, body)
    add_visual_and_collision(link_elem, body, mesh_dir)


def add_massless_dummy_link(robot: ET.Element, name: str) -> None:
    link_elem = ET.SubElement(robot, "link", {"name": name})
    inertial = ET.SubElement(link_elem, "inertial")
    ET.SubElement(inertial, "origin", {"xyz": "0 0 0", "rpy": "0 0 0"})
    ET.SubElement(inertial, "mass", {"value": "1e-9"})
    ET.SubElement(
        inertial,
        "inertia",
        {
            "ixx": "1e-12",
            "iyy": "1e-12",
            "izz": "1e-12",
            "ixy": "0",
            "ixz": "0",
            "iyz": "0",
        },
    )


def make_joint_limit(lower: Optional[float], upper: Optional[float], motion_type: str) -> Dict[str, str]:
    # Conservative defaults; edit as needed
    effort = "1000"
    velocity = "100"
    attrs = {"effort": effort, "velocity": velocity}

    if lower is not None:
        attrs["lower"] = f"{lower:.12g}"
    if upper is not None:
        attrs["upper"] = f"{upper:.12g}"

    # If absent, leave limits partially unspecified for now
    return attrs


def add_urdf_joint(
    robot: ET.Element,
    name: str,
    urdf_type: str,
    parent_link: str,
    child_link: str,
    xyz: List[float],
    rpy: List[float],
    axis: Optional[List[float]] = None,
    lower: Optional[float] = None,
    upper: Optional[float] = None,
) -> None:
    print(f"[WRITE JOINT] {name}: {parent_link} -> {child_link} ({urdf_type})")
    joint_elem = ET.SubElement(robot, "joint", {"name": name, "type": urdf_type})
    ET.SubElement(joint_elem, "parent", {"link": parent_link})
    ET.SubElement(joint_elem, "child", {"link": child_link})
    ET.SubElement(joint_elem, "origin", {"xyz": xyz_str(xyz), "rpy": rpy_str(rpy)})

    if axis is not None and urdf_type in {"revolute", "continuous", "prismatic"}:
        ET.SubElement(joint_elem, "axis", {"xyz": xyz_str(axis)})
        if urdf_type != "continuous":
            ET.SubElement(joint_elem, "limit", make_joint_limit(lower, upper, urdf_type))


def write_urdf(
    model_name: str,
    bodies: Dict[str, Body],
    joints: List[Joint],
    urdf_path: Path,
    mesh_dir: Optional[Path] = None,
    root_link_name: str = "pelvis",
) -> None:
    robot = ET.Element("robot", {"name": model_name})

    WORLD_LINK = "world"
    add_massless_dummy_link(robot, WORLD_LINK)

    for body in bodies.values():
        add_link(robot, body, mesh_dir)

    existing_link_names = set(bodies.keys())
    created_dummy_links = {WORLD_LINK}

    def ensure_dummy_link(name: str) -> None:
        if name not in existing_link_names and name not in created_dummy_links:
            add_massless_dummy_link(robot, name)
            created_dummy_links.add(name)

    def map_link(name: str) -> str:
        if name in {"ground", "Ground", ""}:
            return WORLD_LINK
        return name

    for joint in joints:
        parent_link = map_link(joint.parent_body)
        child_link = map_link(joint.child_body)

        if child_link not in bodies:
            print(f"[WARN] Child link '{child_link}' for joint '{joint.name}' not found in bodies. Skipping.", file=sys.stderr)
            continue

        xyz = joint.location_in_parent
        rpy = joint.orientation_in_parent
        if joint.joint_type == "WeldJoint":
            # Parent -> child using parent-side joint frame,
            # then child-side correction is applied by a second fixed joint
            frame_link = f"{joint.name}_frame"
            ensure_dummy_link(frame_link)
            def mat_vec_mul(R, v):
                return [
                    R[0][0]*v[0] + R[0][1]*v[1] + R[0][2]*v[2],
                    R[1][0]*v[0] + R[1][1]*v[1] + R[1][2]*v[2],
                    R[2][0]*v[0] + R[2][1]*v[1] + R[2][2]*v[2],
                ]
            R_joint = rpy_to_matrix(rpy if i == 0 else [0.0, 0.0, 0.0])
            axis_rot = mat_vec_mul(R_joint, ax.axis)
            axis = axis_rot

            add_urdf_joint(
                robot=robot,
                name=f"{joint.name}_parent",
                urdf_type="fixed",
                parent_link=parent_link,
                child_link=frame_link,
                xyz=xyz,
                rpy=rpy,
            )

            add_child_frame_fixed_joint(
                robot=robot,
                parent_link=frame_link,
                child_link=child_link,
                joint_name=f"{joint.name}_childfix",
                location_in_child=joint.location_in_child,
                orientation_in_child=joint.orientation_in_child,
            )

        elif joint.joint_type == "PinJoint":
            frame_link = f"{joint.name}_frame"
            ensure_dummy_link(frame_link)

            add_urdf_joint(
                robot=robot,
                name=joint.name,
                urdf_type="revolute",
                parent_link=parent_link,
                child_link=frame_link,
                xyz=xyz,
                rpy=rpy,
                axis=joint.axis or [0.0, 0.0, 1.0],
                lower=joint.coord_lower,
                upper=joint.coord_upper,
            )

            add_child_frame_fixed_joint(
                robot=robot,
                parent_link=frame_link,
                child_link=child_link,
                joint_name=f"{joint.name}_childfix",
                location_in_child=joint.location_in_child,
                orientation_in_child=joint.orientation_in_child,
            )

        elif joint.joint_type == "SliderJoint":
            frame_link = f"{joint.name}_frame"
            ensure_dummy_link(frame_link)

            add_urdf_joint(
                robot=robot,
                name=joint.name,
                urdf_type="prismatic",
                parent_link=parent_link,
                child_link=frame_link,
                xyz=xyz,
                rpy=rpy,
                axis=joint.axis or [1.0, 0.0, 0.0],
                lower=joint.coord_lower,
                upper=joint.coord_upper,
            )

            add_child_frame_fixed_joint(
                robot=robot,
                parent_link=frame_link,
                child_link=child_link,
                joint_name=f"{joint.name}_childfix",
                location_in_child=joint.location_in_child,
                orientation_in_child=joint.orientation_in_child,
            )

        elif joint.joint_type == "CustomJoint":
            if not joint.custom_axes:
                print(f"[WARN] CustomJoint '{joint.name}' has no SpatialTransform axes. Writing as fixed.", file=sys.stderr)

                frame_link = f"{joint.name}_frame"
                ensure_dummy_link(frame_link)

                add_urdf_joint(
                    robot=robot,
                    name=f"{joint.name}_parent",
                    urdf_type="fixed",
                    parent_link=parent_link,
                    child_link=frame_link,
                    xyz=xyz,
                    rpy=rpy,
                )

                add_child_frame_fixed_joint(
                    robot=robot,
                    parent_link=frame_link,
                    child_link=child_link,
                    joint_name=f"{joint.name}_childfix",
                    location_in_child=joint.location_in_child,
                    orientation_in_child=joint.orientation_in_child,
                )
                continue

            prev_link = parent_link

            for i, ax in enumerate(joint.custom_axes):
                dummy_link = f"{joint.name}_intermediate_{i+1}"
                ensure_dummy_link(dummy_link)

                urdf_type = "revolute" if ax.motion_type == "revolute" else "prismatic"

                if ax.function_type not in {None, "LinearFunction", "MultiplierFunction", "Constant"}:
                    print(
                        f"[WARN] CustomJoint '{joint.name}', axis '{ax.name}' uses function '{ax.function_type}'. "
                        "Exporting as independent DOF.",
                        file=sys.stderr,
                    )

                add_urdf_joint(
                    robot=robot,
                    name=f"{joint.name}_{ax.name}",
                    urdf_type=urdf_type,
                    parent_link=prev_link,
                    child_link=dummy_link,
                    xyz=xyz if i == 0 else [0.0, 0.0, 0.0],
                    rpy=rpy if i == 0 else [0.0, 0.0, 0.0],
                    axis=ax.axis,
                    lower=ax.lower,
                    upper=ax.upper,
                )
                prev_link = dummy_link

            # Final fixed joint from last intermediate frame to real child body
            add_child_frame_fixed_joint(
                robot=robot,
                parent_link=prev_link,
                child_link=child_link,
                joint_name=f"{joint.name}_childfix",
                location_in_child=joint.location_in_child,
                orientation_in_child=joint.orientation_in_child,
            )

        else:
            print(f"[WARN] Unsupported parsed joint type '{joint.joint_type}', skipping.", file=sys.stderr)

    indent_xml(robot)
    tree = ET.ElementTree(robot)
    tree.write(urdf_path, encoding="utf-8", xml_declaration=True)

def add_child_frame_fixed_joint(
    robot: ET.Element,
    parent_link: str,
    child_link: str,
    joint_name: str,
    location_in_child: List[float],
    orientation_in_child: List[float],
) -> None:
    """
    OpenSim gives the joint frame expressed in the child body frame.
    URDF needs the transform from the joint frame to the child link frame.
    That is the inverse of the child-side joint-frame transform.
    """
    print(f"[CHILDFIX] {joint_name}: {parent_link} -> {child_link}")
    T_child_joint = transform_from_xyz_rpy(location_in_child, orientation_in_child)
    T_joint_child = invert_transform(T_child_joint)
    xyz, rpy = transform_to_xyz_rpy(T_joint_child)

    add_urdf_joint(
        robot=robot,
        name=joint_name,
        urdf_type="fixed",
        parent_link=parent_link,
        child_link=child_link,
        xyz=xyz,
        rpy=rpy,
    )

# -----------------------------------------------------------------------------
# Diagnostics
# -----------------------------------------------------------------------------

def summarize_model(model_name: str, bodies: Dict[str, Body], joints: List[Joint]) -> None:
    total_mass = sum(b.mass for b in bodies.values())
    print(f"Model name   : {model_name}")
    print(f"Num bodies   : {len(bodies)}")
    print(f"Num joints   : {len(joints)}")
    print(f"Total mass   : {total_mass:.6f} kg")

    n_custom = sum(1 for j in joints if j.joint_type == "CustomJoint")
    n_weld = sum(1 for j in joints if j.joint_type == "WeldJoint")
    n_pin = sum(1 for j in joints if j.joint_type == "PinJoint")
    n_slider = sum(1 for j in joints if j.joint_type == "SliderJoint")
    print(f"Joint types  : Custom={n_custom}, Weld={n_weld}, Pin={n_pin}, Slider={n_slider}")


# -----------------------------------------------------------------------------
# Public entry point (was main() in 10_osim_to_urdf.py)
# -----------------------------------------------------------------------------

def osim_to_urdf(input_model, output_model, mesh_dir=None) -> Path:
    """Convert an OpenSim .osim model into a full-body URDF."""
    input_model = Path(input_model)
    output_model = Path(output_model)
    mesh_dir = Path(mesh_dir) if mesh_dir else None

    model_name, bodies, joints = parse_opensim_model(input_model)
    summarize_model(model_name, bodies, joints)
    write_urdf(model_name, bodies, joints, output_model, mesh_dir=mesh_dir)
    print(f"[OK] Wrote URDF to: {output_model}")
    return output_model
