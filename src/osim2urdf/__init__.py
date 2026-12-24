"""Convert a scaled OpenSim model into a reduced, subject-specific 4-DoF URDF."""

from .convert import osim_to_urdf
from .single_leg import merge_legs
from .reduce import reduce_urdf
from .axes import reset_ankle_axis
from .pipeline import run

from .axes import align_joint_axes
from .config import Config, load_config

__all__ = ["osim_to_urdf", "merge_legs", "reduce_urdf", "align_joint_axes", "reset_ankle_axis", "run", "Config", "load_config"]
__version__ = "0.1.0.dev0"
