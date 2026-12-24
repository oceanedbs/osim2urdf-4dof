"""Mass, centre of mass and inertia of the models at q = 0.

Used to check that each step keeps what it should:

* .osim -> full URDF: total mass;
* single leg: masses of the merged legs; removed / hidden bodies account for
  the rest;
* re-rooting, box meshes, reduction, axis alignment: total mass, COM and
  inertia about the COM, expressed in a common link frame (the pelvis).

Pinocchio note: ``pinocchio.computeTotalMass`` and ``pinocchio.centerOfMass``
leave out bodies rigidly attached to the universe. In the foot-rooted models
that is the foot (and whatever was lumped into it). ``welded_to_root`` lists
those bodies so their mass can be added back.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from ..transforms import origin_to_transform
from ..urdf_tools import build_tree, compute_world_transforms


@dataclass
class MassProperties:
    mass: float
    com: np.ndarray        # (3,) whole-body COM, in the reference frame
    inertia: np.ndarray    # (3, 3) inertia about the COM, in the reference frame
    frame: str             # name of the reference frame ("world" = URDF root)


def _inertia_matrix(elem) -> np.ndarray:
    g = lambda k: float(elem.get(k, "0"))
    return np.array([
        [g("ixx"), g("ixy"), g("ixz")],
        [g("ixy"), g("iyy"), g("iyz")],
        [g("ixz"), g("iyz"), g("izz")],
    ])


def link_masses(urdf) -> Dict[str, float]:
    """Mass of every link that has an <inertial>."""
    robot = ET.parse(urdf).getroot()
    return {
        link.get("name"): float(link.find("inertial/mass").get("value"))
        for link in robot.findall("link")
        if link.find("inertial") is not None
    }


def urdf_mass_properties(urdf, ref_link: Optional[str] = None) -> MassProperties:
    """Whole-body mass properties of a URDF at q = 0.

    Expressed in the frame of ``ref_link`` if given, otherwise in the root frame.
    """
    robot = ET.parse(urdf).getroot()
    world_T = compute_world_transforms(robot)

    items = []  # (mass, com in world, inertia about own COM in world)
    for link in robot.findall("link"):
        inertial = link.find("inertial")
        if inertial is None:
            continue
        m = float(inertial.find("mass").get("value"))
        T = world_T[link.get("name")] @ origin_to_transform(inertial.find("origin"))
        R = T[:3, :3]
        items.append((m, T[:3, 3], R @ _inertia_matrix(inertial.find("inertia")) @ R.T))

    mass = sum(m for m, _, _ in items)
    com = sum(m * c for m, c, _ in items) / mass
    inertia = np.zeros((3, 3))
    for m, c, I in items:
        r = c - com
        inertia += I + m * (np.dot(r, r) * np.eye(3) - np.outer(r, r))

    frame = "world"
    if ref_link is not None:
        T_ref = world_T[ref_link]
        R_ref = T_ref[:3, :3]
        com = R_ref.T @ (com - T_ref[:3, 3])
        inertia = R_ref.T @ inertia @ R_ref
        frame = ref_link

    return MassProperties(mass=mass, com=com, inertia=inertia, frame=frame)


def welded_to_root(urdf) -> List[str]:
    """Links connected to the root link through fixed joints only (root included)."""
    robot = ET.parse(urdf).getroot()
    links, joints, _, child_joints_of_link, root = build_tree(robot)
    welded, stack = [root], [root]
    while stack:
        parent = stack.pop()
        for jn in child_joints_of_link[parent]:
            joint = joints[jn]
            if joint.get("type") == "fixed":
                child = joint.find("child").get("link")
                welded.append(child)
                stack.append(child)
    return welded


def osim_total_mass(osim) -> float:
    """Sum of the <mass> of every <Body> of an OpenSim model."""
    root = ET.parse(osim).getroot()
    return sum(float(body.find("mass").text) for body in root.iter("Body"))


def report(osim, urdfs, ref_link: str = "pelvis") -> str:
    """Table of mass / COM / welded mass for an .osim and a list of URDFs."""
    lines = [f"OpenSim model: total mass {osim_total_mass(osim):.6f} kg", ""]
    header = f"{'URDF':45s} {'mass [kg]':>11s}   {'COM in ' + ref_link + ' frame [m]':>36s}   {'welded to root [kg]':>19s}"
    lines += [header, "-" * len(header)]
    for urdf in urdfs:
        urdf = Path(urdf)
        p = urdf_mass_properties(urdf, ref_link=ref_link)
        masses = link_masses(urdf)
        welded = sum(masses.get(n, 0.0) for n in welded_to_root(urdf))
        com = " ".join(f"{x:+.6f}" for x in p.com)
        lines.append(f"{urdf.name:45s} {p.mass:11.6f}   {com:>36s}   {welded:19.6f}")
    lines += ["", "'welded to root' mass is not counted by pinocchio.computeTotalMass / centerOfMass."]
    return "\n".join(lines)
