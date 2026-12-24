"""Model description: which bodies and joints each step works on.

A config is a YAML file (see ``configs/rajagopal_4dof.yaml``). ``load_config()``
without arguments returns the built-in Rajagopal 4-DoF config.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Dict, List

BUILTIN_CONFIGS = {"rajagopal_4dof": "rajagopal_4dof.yaml"}


@dataclass
class Sides:
    right: str = "r"
    left: str = "l"
    centre: str = "c"


@dataclass
class SingleLegConfig:
    lateral_axis: str = "z"
    combine_masses: bool = True
    pelvis: str = "pelvis"
    bodies: List[str] = field(default_factory=lambda: ["femur", "tibia", "talus", "calcn", "toes"])
    custom_joints: List[str] = field(default_factory=lambda: ["hip", "walker_knee"])
    pin_joints: List[str] = field(default_factory=lambda: ["ankle", "subtalar", "mtp"])
    removed_bodies: List[str] = field(default_factory=lambda: ["patella"])
    removed_custom_joints: List[str] = field(default_factory=lambda: ["patellofemoral"])
    hidden_bodies: List[str] = field(default_factory=lambda: ["ulna_r", "ulna_l"])
    foot: str = "calcn"
    centre_femur_on_pelvis_com: bool = True


@dataclass
class ReduceConfig:
    target_link: str = "pelvis"
    movable_joints: Dict[str, str] = field(default_factory=lambda: {
        "subtalar_c": "ankle_eversion",
        "ankle_c": "ankle_flexion",
        "hip_c_rotation2": "hip_abduction",
        "hip_c_rotation1": "hip_flexion",
    })
    rename_joints: bool = False
    com_split: bool = True


@dataclass
class Config:
    sides: Sides = field(default_factory=Sides)
    single_leg: SingleLegConfig = field(default_factory=SingleLegConfig)
    reduce: ReduceConfig = field(default_factory=ReduceConfig)
    align_axes: Dict[str, List[float]] = field(default_factory=lambda: {
        "ankle_c": [1.0, 0.0, 0.0],
        "subtalar_c": [0.0, -1.0, 0.0],
    })

    @property
    def leg(self) -> "LegNames":
        return LegNames(self.single_leg, self.sides)


def _build(cls, data: dict, where: str):
    known = set(cls.__dataclass_fields__)
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"Unknown key(s) in config section '{where}': {sorted(unknown)}")
    return cls(**data)


def load_config(path_or_name=None) -> Config:
    """Load a YAML config from a path, or a built-in one by name (default: rajagopal_4dof)."""
    import yaml

    if path_or_name is None:
        path_or_name = "rajagopal_4dof"
    if str(path_or_name) in BUILTIN_CONFIGS:
        text = resources.files("osim2urdf").joinpath("configs", BUILTIN_CONFIGS[str(path_or_name)]).read_text()
    else:
        text = Path(path_or_name).read_text()

    data = yaml.safe_load(text) or {}
    _build(Config, data, "top level")
    return Config(
        sides=_build(Sides, data.get("sides", {}), "sides"),
        single_leg=_build(SingleLegConfig, data.get("single_leg", {}), "single_leg"),
        reduce=_build(ReduceConfig, data.get("reduce", {}), "reduce"),
        align_axes={k: [float(x) for x in v] for k, v in data.get("align_axes", Config().align_axes).items()},
    )


class LegNames:
    """URDF link / joint names of the leg, derived from a SingleLegConfig.

    The naming follows convert.py: a CustomJoint J gives joints J_rotation1..3,
    J_childfix and links J_intermediate_1..3; a PinJoint J gives joints J,
    J_childfix and link J_frame.
    """

    def __init__(self, cfg: SingleLegConfig, sides: Sides):
        self.cfg = cfg
        r, l, c = sides.right, sides.left, sides.centre
        self.right, self.left, self.centre = r, l, c
        side = f"[{re.escape(r)}{re.escape(l)}]"
        e = re.escape

        # Leg bodies on both sides.
        self.body_names = [f"{b}_{s}" for b in cfg.bodies for s in (r, l)]
        self.right_bodies = [f"{b}_{r}" for b in cfg.bodies]

        # Regex patterns of everything removed from the full-body model.
        self.aux_link_patterns = (
            [rf"{e(j)}_{side}_intermediate_[123]" for j in cfg.custom_joints + cfg.removed_custom_joints]
            + [rf"{e(j)}_{side}_frame" for j in cfg.pin_joints]
        )
        self.removed_link_patterns = (
            [rf"{e(b)}_{side}" for b in cfg.removed_bodies]
            + [rf"{e(j)}_{side}_intermediate_[123]" for j in cfg.removed_custom_joints]
        )
        self.removed_joint_patterns = [
            p for j in cfg.removed_custom_joints
            for p in (rf"{e(j)}_{side}_rotation[123]", rf"{e(j)}_{side}_childfix")
        ]
        self.joint_patterns = [
            p for j in cfg.custom_joints + cfg.removed_custom_joints
            for p in (rf"{e(j)}_{side}_rotation[123]", rf"{e(j)}_{side}_childfix")
        ] + [
            p for j in cfg.pin_joints
            for p in (rf"{e(j)}_{side}", rf"{e(j)}_{side}_childfix")
        ]

        # Right-side elements copied into the centred leg, in output order.
        def joints_of(s: str) -> List[str]:
            out = []
            for j in cfg.custom_joints:
                out += [f"{j}_{s}_rotation{k}" for k in (1, 2, 3)] + [f"{j}_{s}_childfix"]
            for j in cfg.pin_joints:
                out += [f"{j}_{s}", f"{j}_{s}_childfix"]
            return out

        def aux_links_of(s: str) -> List[str]:
            return (
                [f"{j}_{s}_intermediate_{k}" for j in cfg.custom_joints for k in (1, 2, 3)]
                + [f"{j}_{s}_frame" for j in cfg.pin_joints]
            )

        self.right_links_in_order = self.right_bodies + aux_links_of(r)
        self.right_joints_in_order = joints_of(r)
        self.left_matching_joint = dict(zip(joints_of(r), joints_of(l)))
        self.name_map = dict(zip(
            self.right_links_in_order + self.right_joints_in_order,
            [f"{b}_{c}" for b in cfg.bodies] + aux_links_of(c) + joints_of(c),
        ))

    def left_of(self, right_body: str) -> str:
        return right_body[: -len(self.right)] + self.left

    def centred(self, base: str) -> str:
        return f"{base}_{self.centre}"

    @property
    def foot(self) -> str:
        return self.centred(self.cfg.foot)
