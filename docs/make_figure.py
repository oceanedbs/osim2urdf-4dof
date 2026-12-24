"""Draw docs/pipeline.png: the model at q = 0 after each step, sagittal view.

    python docs/make_figure.py <out_dir> <name>

where <out_dir>/<name>_*.urdf come from `osim2urdf run`. Needs matplotlib.
Links are drawn as segments between link frames, in the pelvis frame
(OpenSim convention: x forward, y up), so all stages share one frame.
"""
from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from osim2urdf.config import load_config
from osim2urdf.urdf_tools import build_tree, compute_world_transforms
from osim2urdf.validation.mass_com import urdf_mass_properties

STAGES = [
    ("full", "Full body (from .osim)"),
    ("single_leg", "One centred leg"),
    ("single_leg_4dof", "4-DoF model, rooted at the foot"),
]


def draw(ax, urdf: Path, title: str, highlight=()):
    robot = ET.parse(urdf).getroot()
    links, joints, _, _, _ = build_tree(robot)
    W = compute_world_transforms(robot)
    T_pelvis_inv = np.linalg.inv(W["pelvis"])
    pos = {name: (T_pelvis_inv @ T)[:3, 3] for name, T in W.items()}

    n_movable = 0
    for name, joint in joints.items():
        parent = joint.find("parent").get("link")
        child = joint.find("child").get("link")
        a, b = pos[parent], pos[child]
        ax.plot([a[0], b[0]], [a[1], b[1]], color="0.35", lw=1.6, solid_capstyle="round")
        if joint.get("type") != "fixed":
            n_movable += 1
            style = dict(s=70, color="tab:red", zorder=4) if name in highlight else dict(s=14, color="0.2", zorder=3)
            ax.scatter([b[0]], [b[1]], **style)

    com = urdf_mass_properties(urdf, ref_link="pelvis").com
    ax.scatter([com[0]], [com[1]], marker="x", s=90, color="tab:blue", lw=2.5, zorder=5)
    ax.set_title(f"{title}\n{n_movable} movable joints", fontsize=10)
    ax.set_aspect("equal")
    ax.axis("off")


def main(out_dir: str, name: str) -> None:
    out_dir = Path(out_dir)
    highlight = set(load_config().reduce.movable_joints)
    fig, axes = plt.subplots(1, len(STAGES), figsize=(10, 5.2), sharey=True)
    for ax, (stage, title) in zip(axes, STAGES):
        draw(ax, out_dir / f"{name}_{stage}.urdf", title, highlight if stage.endswith("4dof") else ())
    axes[0].scatter([], [], marker="x", color="tab:blue", label="whole-body COM")
    axes[0].scatter([], [], s=70, color="tab:red", label="kept movable joints")
    fig.legend(loc="lower center", ncol=2, frameon=False, fontsize=9)
    fig.suptitle("RajagopalLaiUhlrich2023 model at q = 0, sagittal view (pelvis frame)", fontsize=11)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    target = Path(__file__).with_name("pipeline.png")
    fig.savefig(target, dpi=130)
    print(f"Wrote {target}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
