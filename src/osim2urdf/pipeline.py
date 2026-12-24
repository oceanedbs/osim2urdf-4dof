"""Full .osim -> 4-DoF URDF pipeline (replaces build_urdf.sh)."""
from __future__ import annotations

from pathlib import Path

from .axes import reset_ankle_axis
from .convert import osim_to_urdf
from .reduce import reduce_urdf
from .single_leg import merge_legs


def run(osim_path, out_dir, mesh_dir, markers_csv=None, name: str | None = None) -> dict:
    """Run every step and return the paths of all files written.

    Output files in ``out_dir`` (``name`` defaults to the .osim stem without
    a trailing ``_scaled``):
      <name>_scaled.urdf                      full-body URDF
      <name>_single_leg.urdf                  single centred leg
      <name>_single_leg_foot_base.urdf        re-rooted at the foot, z-up
      <name>_single_leg_foot_base_boxes.urdf  same, meshes as boxes
      <name>_single_leg_4dof_no_aligned.urdf  reduced to 4 movable joints
      <name>_single_leg_4dof.urdf             final model, ankle axes aligned
    """
    osim_path = Path(osim_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if name is None:
        name = osim_path.stem.removesuffix("_scaled")

    full = osim_to_urdf(osim_path, out_dir / f"{name}_scaled.urdf", mesh_dir=mesh_dir)
    legs = merge_legs(full, out_dir / f"{name}_single_leg.urdf", mesh_dir=mesh_dir)
    no_aligned = reduce_urdf(
        legs["foot_base_boxes"],
        out_dir / f"{name}_single_leg_4dof_no_aligned.urdf",
        markers_csv=markers_csv,
        add_com_split=True,
    )
    final = reset_ankle_axis(no_aligned, out_dir / f"{name}_single_leg_4dof.urdf")

    return {"full": full, **legs, "4dof_no_aligned": no_aligned, "4dof": final}
