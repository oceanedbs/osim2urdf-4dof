"""Full .osim -> 4-DoF URDF pipeline (replaces build_urdf.sh)."""
from __future__ import annotations

from pathlib import Path

from .axes import align_joint_axes
from .config import Config, load_config
from .convert import osim_to_urdf
from .reduce import reduce_urdf
from .single_leg import merge_legs


def run(osim_path, out_dir, mesh_dir, markers_csv=None, name: str | None = None,
        config: Config | str | Path | None = None) -> dict:
    """Run every step and return the paths of all files written.

    ``mesh_dir`` is one folder or a list of folders searched for the .vtp
    meshes, in order.

    Output files in ``out_dir`` (``name`` defaults to the .osim stem without
    a trailing ``_scaled``). ``config`` is a Config, a YAML path or a built-in
    config name (default: rajagopal_4dof):
      <name>_full.urdf                        full-body URDF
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
    if not isinstance(config, Config):
        config = load_config(config)

    full = osim_to_urdf(osim_path, out_dir / f"{name}_full.urdf", mesh_dir=mesh_dir)
    legs = merge_legs(full, out_dir / f"{name}_single_leg.urdf", mesh_dir=mesh_dir, config=config)
    no_aligned = reduce_urdf(
        legs["foot_base_boxes"],
        out_dir / f"{name}_single_leg_4dof_no_aligned.urdf",
        markers_csv=markers_csv,
        config=config,
    )
    final = align_joint_axes(no_aligned, out_dir / f"{name}_single_leg_4dof.urdf", config.align_axes)

    return {"full": full, **legs, "4dof_no_aligned": no_aligned, "4dof": final}
