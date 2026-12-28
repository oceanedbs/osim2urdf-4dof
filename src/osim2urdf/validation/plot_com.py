"""Plots of the whole-body COM of several versions of the model at q = 0.

The COM is shown relative to two origins, because the steps can move the leg
with respect to the pelvis:

* the pelvis frame: where the mass is with respect to the trunk;
* the ankle (midpoint of both ankles in a two-leg model): where the mass is
  with respect to the support, which is what matters for balance.

Both use the axes of the pelvis frame (OpenSim: x forward, y up, z right), so
models with different root links can be compared. All bodies are counted,
including those welded to the root. Needs matplotlib (``[plots]`` extra).
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

from ..urdf_tools import build_tree, compute_world_transforms
from .mass_com import urdf_mass_properties

ANKLE_LINKS = ("talus_c", "talus_r", "talus_l")
AXES = ("forward (x)", "up (y)", "right (z)")


@dataclass
class ComPosition:
    label: str
    from_pelvis: np.ndarray   # (3,) COM in the pelvis frame [m]
    from_ankle: np.ndarray    # (3,) COM minus ankle position, pelvis axes [m]
    ankle: np.ndarray         # (3,) ankle position in the pelvis frame [m]
    segments: List[Tuple[np.ndarray, np.ndarray]]  # parent/child link origins, pelvis frame


def com_position(urdf, label: Optional[str] = None, ref_link: str = "pelvis",
                 ankle_links: Sequence[str] = ANKLE_LINKS) -> ComPosition:
    """COM of a URDF at q = 0. The ankle is the mean origin of the ``ankle_links`` present."""
    robot = ET.parse(urdf).getroot()
    world_T = compute_world_transforms(robot)
    if ref_link not in world_T:
        raise ValueError(f"{urdf}: no link '{ref_link}'")
    present = [name for name in ankle_links if name in world_T]
    if not present:
        raise ValueError(f"{urdf}: none of the ankle links {list(ankle_links)} found")

    T_ref_inv = np.linalg.inv(world_T[ref_link])
    pos = {name: (T_ref_inv @ T)[:3, 3] for name, T in world_T.items()}
    _, joints, _, _, _ = build_tree(robot)
    segments = [(pos[j.find("parent").get("link")], pos[j.find("child").get("link")])
                for j in joints.values()]

    com = urdf_mass_properties(urdf, ref_link=ref_link).com
    ankle = np.mean([pos[name] for name in present], axis=0)
    return ComPosition(label or Path(urdf).stem, com, com - ankle, ankle, segments)


def plot_com(urdfs, output, labels: Optional[Sequence[str]] = None, ref_link: str = "pelvis",
             ankle_links: Sequence[str] = ANKLE_LINKS, title: Optional[str] = None) -> Path:
    """Write a figure comparing the COM of ``urdfs``; the first one is the baseline.

    Left: sagittal view of the models superimposed at the origin of the row.
    Right: COM displacement from the baseline along each axis, one line per model.
    """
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
    models = [com_position(u, l, ref_link, ankle_links) for u, l in zip(urdfs, labels)]

    n = len(models)
    colors = [colormaps["tab10"](i % 10) for i in range(n)]
    rows = [(f"{ref_link} frame", [m.from_pelvis for m in models], [np.zeros(3)] * n),
            ("ankle", [m.from_ankle for m in models], [m.ankle for m in models])]
    shifts = [1000 * (np.array(coms) - coms[0]) for _, coms, _ in rows]
    # Same scale everywhere, so the panels can be compared by eye.
    reach = max(1.0, max(np.abs(s).max() for s in shifts)) * 1.45

    fig = Figure(figsize=(14, 2 * max(3.6, 1.6 + 0.4 * n)), layout="constrained")
    grid = fig.subplots(2, 4, width_ratios=[1.1, 1, 1, 1])
    y = np.arange(n)
    for (origin, coms, offsets), shift, axes in zip(rows, shifts, grid):
        side = axes[0]
        for i, (m, com, offset) in enumerate(zip(models, coms, offsets)):
            for a, b in m.segments:
                side.plot([a[0] - offset[0], b[0] - offset[0]], [a[1] - offset[1], b[1] - offset[1]],
                          color=colors[i], lw=1.2, alpha=0.5)
            # Shrinking rings keep coincident COMs visible.
            side.scatter([com[0]], [com[1]], s=20 + 28 * (n - 1 - i), facecolors="none",
                         edgecolors=[colors[i]], linewidths=1.8, zorder=5)
        side.plot([0], [0], "k+", ms=10, zorder=6)
        side.set_aspect("equal", adjustable="datalim")
        side.set_title(f"Relative to the {origin} (+)", fontsize=10)
        side.set_xlabel("forward (x) [m]")
        side.set_ylabel("up (y) [m]")

        for k, ax in enumerate(axes[1:]):
            ax.axvline(0, color="0.7", lw=1, zorder=0)
            ax.hlines(y, 0, shift[:, k], color=colors, lw=2)
            ax.scatter(shift[:, k], y, color=colors, s=35, zorder=3)
            for i, d in enumerate(shift[:, k]):
                right = d >= 0
                ax.annotate(f"{round(d, 1) + 0.0:+.1f}" if i else f"{1000 * coms[0][k]:.1f} mm",
                            (d, i), xytext=(7 if right else -7, 0), textcoords="offset points",
                            ha="left" if right else "right", va="center", fontsize=8)
            ax.set_xlim(-reach, reach)
            ax.set_ylim(n - 0.5, -0.5)
            ax.set_yticks(y, labels if k == 0 else [""] * n, fontsize=8)
            ax.set_title(f"COM shift, {AXES[k]}", fontsize=10)
            ax.set_xlabel(f"shift from '{labels[0]}' [mm]", fontsize=8)
            ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle(title or "Whole-body COM at q = 0 (first line: baseline position)", fontsize=12)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=130)
    return output
