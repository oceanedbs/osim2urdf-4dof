"""Plot of the whole-body COM against the angle of each movable joint.

One joint moves at a time, the others stay at 0, and the foot is fixed. The COM
is given from the position of the ankle at q = 0, along the pelvis axes at q = 0
(OpenSim: x forward, y up, z right).

Angles are signed by what the body does over the fixed foot, so they compare
between models whatever the direction of their joints: positive tips it forward
(joints whose axis is mostly lateral) or to the right (mostly forward axis).

A two-leg model moves both legs by the same angle in the same direction. Its COM
is computed from each foot and averaged, which is what the merged leg stands for.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from ..config import Config, load_config
from ..transforms import invert_transform, normalize_vec, origin_to_transform
from ..urdf_tools import build_tree, compute_world_transforms, joint_axis
from .plot_com import ANKLE_LINKS, AXES

FORWARD_TIP = np.array([0.0, 0.0, -1.0])   # rotation axes, pelvis frame
RIGHT_TIP = np.array([1.0, 0.0, 0.0])


def _com(robot, world_T) -> np.ndarray:
    total, moment = 0.0, np.zeros(3)
    for link in robot.findall("link"):
        inertial = link.find("inertial")
        if inertial is None:
            continue
        m = float(inertial.find("mass").get("value"))
        total += m
        moment += m * (world_T[link.get("name")] @ origin_to_transform(inertial.find("origin")))[:3, 3]
    return moment / total


class ComSweep:
    """COM of one URDF as its movable joints turn over the fixed foot."""

    def __init__(self, urdf, config: Optional[Config] = None):
        config = config or load_config()
        self.urdf = urdf
        self.robot = ET.parse(urdf).getroot()
        self.pelvis = config.single_leg.pelvis
        self.world_T = compute_world_transforms(self.robot)
        _, self.joints, self._parent_joint, _, _ = build_tree(self.robot)

        names = config.leg
        foot, centre = config.single_leg.foot, names.centre
        self.sides = [centre] if f"{foot}_{centre}" in self.world_T else [names.right, names.left]
        self.feet = [f"{foot}_{s}" for s in self.sides]
        ankles = [f"{ANKLE_LINKS[0].rsplit('_', 1)[0]}_{s}" for s in self.sides]
        for link in [self.pelvis, *self.feet, *ankles]:
            if link not in self.world_T:
                raise ValueError(f"{urdf}: no link '{link}'")

        # Model joints behind each configured movable joint (one per leg).
        to_right = {c: r for r, c in names.name_map.items()}
        self.movable: Dict[str, List[str]] = {}
        for name, new_name in config.reduce.movable_joints.items():
            if self.sides == [centre]:
                found = [name if name in self.joints else new_name]
            else:
                found = [to_right[name], names.left_matching_joint[to_right[name]]]
            for joint in found:
                if joint not in self.joints:
                    raise ValueError(f"{urdf}: no joint '{joint}'")
            self.movable[name] = found

        # Per foot: frame with pelvis axes at the ankle at q = 0, attached to the foot.
        self._foot_to_ref = []
        for foot_link, ankle in zip(self.feet, ankles):
            T = self.world_T[self.pelvis].copy()
            T[:3, 3] = self.world_T[ankle][:3, 3]
            self._foot_to_ref.append(invert_transform(self.world_T[foot_link]) @ T)

    def body_axis(self, joint_name: str) -> np.ndarray:
        """Axis about which a positive angle turns the pelvis over the foot (pelvis frame, q = 0)."""
        joint = self.joints[joint_name]
        child = joint.find("child").get("link")
        R = self.world_T[child][:3, :3]   # at q = 0 the child frame is the joint frame
        axis = normalize_vec(self.world_T[self.pelvis][:3, :3].T @ R @ joint_axis(joint))
        link = self.pelvis
        while link != child:
            above = self._parent_joint[link]
            if above is None:             # the foot is on the child side
                return -axis
            link = self.joints[above].find("parent").get("link")
        return axis

    def direction(self, name: str) -> np.ndarray:
        """FORWARD_TIP or RIGHT_TIP, whichever a movable joint is closest to."""
        axis = self.body_axis(self.movable[name][0])
        return max((FORWARD_TIP, RIGHT_TIP), key=lambda d: abs(d @ axis))

    def com(self, name: str, angles, direction: Optional[np.ndarray] = None) -> np.ndarray:
        """(n, 3) COM [m] for angles [rad] of one movable joint, positive along ``direction``."""
        if direction is None:
            direction = self.direction(name)
        signs = {j: 1.0 if self.body_axis(j) @ direction > 0 else -1.0 for j in self.movable[name]}
        out = []
        for angle in angles:
            W = compute_world_transforms(self.robot, {j: s * angle for j, s in signs.items()})
            com = np.append(_com(self.robot, W), 1.0)
            out.append(np.mean([(invert_transform(W[f] @ T) @ com)[:3]
                                for f, T in zip(self.feet, self._foot_to_ref)], axis=0))
        return np.array(out)


def plot_com_angles(urdfs, output, labels: Optional[Sequence[str]] = None, max_angle: float = 20.0,
                    config: Optional[Config] = None, title: Optional[str] = None) -> Path:
    """Write a figure of the COM (rows: forward, up, right) against each movable joint (columns)."""
    try:
        from matplotlib import colormaps
        from matplotlib.figure import Figure
    except ImportError as exc:
        raise ImportError('COM plots need matplotlib: pip install "osim2urdf[plots]"') from exc

    urdfs = list(urdfs)
    if not urdfs:
        raise ValueError("no URDF given")
    if labels is None:
        labels = [Path(u).stem for u in urdfs]
    if len(labels) != len(urdfs):
        raise ValueError(f"{len(labels)} labels for {len(urdfs)} URDFs")
    if not 0 < max_angle < 180:
        raise ValueError("max_angle must be between 0 and 180 degrees")
    config = config or load_config()
    sweeps = [ComSweep(u, config) for u in urdfs]
    degrees = np.linspace(-max_angle, max_angle, 41)

    movable = config.reduce.movable_joints
    fig = Figure(figsize=(3.4 * len(movable) + 0.6, 8.4), layout="constrained")
    grid = fig.subplots(3, len(movable), sharex=True, sharey="row", squeeze=False)
    styles = ["-", "--", ":", "-."]
    for column, (name, new_name) in enumerate(movable.items()):
        direction = sweeps[-1].direction(name)   # same sign convention for every model
        towards = "forward" if direction is FORWARD_TIP else "right"
        for i, (sweep, label) in enumerate(zip(sweeps, labels)):
            com = 1000 * sweep.com(name, np.radians(degrees), direction)
            for k in range(3):
                grid[k][column].plot(degrees, com[:, k], color=colormaps["tab10"](i % 10),
                                     ls=styles[i % 4], lw=2, label=label)
        grid[0][column].set_title(new_name.replace("_", " "), fontsize=11)
        grid[2][column].set_xlabel(f"angle [deg], + tips body {towards}", fontsize=9)
    for k, row in enumerate(grid):
        row[0].set_ylabel(f"COM {AXES[k]} [mm]")
        for ax in row:
            ax.axvline(0, color="0.8", lw=0.8, zorder=0)
            ax.grid(color="0.93")
            ax.spines[["top", "right"]].set_visible(False)
    handles, names = grid[0][0].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside lower center", ncol=len(labels), frameon=False)
    fig.suptitle(title or "Whole-body COM from the ankle, one joint moving, foot fixed", fontsize=12)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=130)
    return output
