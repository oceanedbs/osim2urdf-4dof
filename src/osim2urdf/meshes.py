"""Locating OpenSim mesh files (.vtp).

Like OpenSim, several folders can be searched: typically the model's own
Geometry folder first, then a shared one. The first folder that contains a
mesh wins.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence, Union

MeshDirs = Union[None, str, Path, Sequence[Union[str, Path]]]


def as_mesh_dirs(mesh_dir: MeshDirs) -> List[Path]:
    """Normalise None / one folder / several folders to a list of Paths."""
    if mesh_dir is None:
        return []
    if isinstance(mesh_dir, (str, Path)):
        return [Path(mesh_dir)]
    return [Path(d) for d in mesh_dir]


def find_mesh(filename: str, mesh_dirs: Sequence[Path]) -> Optional[Path]:
    """Path of ``filename`` (its base name) in the first folder that has it.

    Falls back to the first folder when no folder has it, so that the URDF
    still names a path; None when no folder is given.
    """
    if not mesh_dirs:
        return None
    name = Path(filename).name
    for d in mesh_dirs:
        if (d / name).is_file():
            return d / name
    return mesh_dirs[0] / name
