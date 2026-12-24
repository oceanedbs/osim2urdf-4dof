import pytest

from osim2urdf.config import Config, SingleLegConfig, Sides, LegNames, load_config

from data import original_leg_tables as orig


def test_builtin_yaml_equals_dataclass_defaults():
    assert load_config() == Config()
    assert load_config("rajagopal_4dof") == Config()


def test_generated_names_equal_original_tables():
    n = load_config().leg
    assert n.body_names == orig.LEG_LINK_NAMES
    assert n.aux_link_patterns == orig.LEG_AUX_LINK_PATTERNS
    assert n.removed_link_patterns == orig.PATELLA_LINK_PATTERNS
    assert n.removed_joint_patterns == orig.PATELLA_JOINT_PATTERNS
    assert n.joint_patterns == orig.LEG_JOINT_PATTERNS
    assert list(n.left_matching_joint.items()) == list(orig.LEFT_MATCHING_JOINT.items())
    assert list(n.name_map.items()) == list(orig.NAME_MAP.items())
    assert n.right_links_in_order == orig.RIGHT_LEG_LINKS_IN_ORDER
    assert n.right_joints_in_order == orig.RIGHT_LEG_JOINTS_IN_ORDER
    assert n.foot == "calcn_c"


def test_names_for_another_model():
    # gait2392-like: one CustomJoint (hip), knee as a pin joint, other side suffixes
    cfg = SingleLegConfig(bodies=["femur", "tibia", "talus", "calcn", "toes"],
                          custom_joints=["hip"], pin_joints=["knee", "ankle"],
                          removed_bodies=[], removed_custom_joints=[], foot="calcn")
    n = LegNames(cfg, Sides(right="R", left="L", centre="M"))
    assert n.right_joints_in_order == ["hip_R_rotation1", "hip_R_rotation2", "hip_R_rotation3", "hip_R_childfix",
                                       "knee_R", "knee_R_childfix", "ankle_R", "ankle_R_childfix"]
    assert n.name_map["knee_R"] == "knee_M" and n.name_map["femur_R"] == "femur_M"
    assert n.left_matching_joint["knee_R"] == "knee_L"
    assert n.left_of("tibia_R") == "tibia_L"
    assert n.removed_link_patterns == [] and n.foot == "calcn_M"


def test_load_from_file_with_partial_sections(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("reduce:\n  rename_joints: true\nalign_axes:\n  ankle_c: [0, 0, 1]\n")
    cfg = load_config(p)
    assert cfg.reduce.rename_joints is True
    assert cfg.reduce.target_link == "pelvis"            # untouched defaults
    assert cfg.align_axes == {"ankle_c": [0.0, 0.0, 1.0]}
    assert cfg.single_leg == SingleLegConfig()


@pytest.mark.parametrize("text, where", [
    ("single_leg:\n  feet: calcn\n", "single_leg"),
    ("reduction:\n  target_link: pelvis\n", "top level"),
])
def test_unknown_keys_are_rejected(tmp_path, text, where):
    p = tmp_path / "bad.yaml"
    p.write_text(text)
    with pytest.raises(ValueError, match=f"Unknown key.*'{where}'"):
        load_config(p)
