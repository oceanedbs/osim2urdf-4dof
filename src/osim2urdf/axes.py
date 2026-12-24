"""Align selected joint axes with world directions (at q=0)."""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

from .transforms import normalize_vec
from .urdf_tools import set_joint_axis_in_world

# Default for the 4-DoF model: ankle flexion about world x,
# ankle eversion (subtalar) about world -y.
DEFAULT_ANKLE_AXES = {
    "ankle_c": [1.0, 0.0, 0.0],
    "subtalar_c": [0.0, -1.0, 0.0],
}


def align_joint_axes(urdf_in, urdf_out, axes=None) -> Path:
    """Rewrite the <axis> of each joint in ``axes`` ({joint: world direction})."""
    urdf_in = Path(urdf_in)
    urdf_out = Path(urdf_out)
    if axes is None:
        axes = DEFAULT_ANKLE_AXES

    tree = ET.parse(urdf_in)
    robot = tree.getroot()

    for joint_name, world_axis in axes.items():
        axis_local = set_joint_axis_in_world(robot, joint_name, world_axis)
        print(f"[OK] {joint_name}: world {normalize_vec(world_axis)} -> local {axis_local}")

    tree.write(urdf_out, encoding="utf-8", xml_declaration=True)
    print(f"Saved: {urdf_out}")
    return urdf_out


def reset_ankle_axis(urdf_in, urdf_out) -> Path:
    """Align the ankle and subtalar joint axes with world x and -y."""
    return align_joint_axes(urdf_in, urdf_out, DEFAULT_ANKLE_AXES)
