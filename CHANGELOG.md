# Changelog

## 0.1.0 (unreleased)

First public version, extracted from the research code used to build the
subject-specific 4-DoF models.

Differences from the models built by the original research scripts:

- the ulnae keep their mass (1.215 kg in the generic model); they were made
  near-massless before;
- the `com_point` frame of the upper body is placed on the vertical through the
  pelvis, at the upper-body COM height; it was offset along the pelvis z axis
  (left-right in OpenSim models), so it sat at the pelvis origin. Mass, COM and
  inertia of the model are unchanged by this;
- the merged leg keeps the forward offset of the knee: left and right joint
  positions are averaged in the pelvis frame. They were averaged in each joint's
  local frame, which put the shank and foot 8.3 mm too far back (and 1.4 mm to
  the side) in the generic model;
- `centre_femur_on_pelvis_com` puts the femur directly under the pelvis COM, at
  hip height. The COM position was added to the hip joint position, which put
  the leg 5.6 cm behind the pelvis COM in the generic model.

Together, the two leg changes move the whole-body COM of the generic model
2.3 cm forward relative to the pelvis and 4.2 cm backward relative to the ankle
(now 1.5 cm behind it, was 2.7 cm in front), and change the inertia. Before
them, with `hidden_bodies: [ulna_r, ulna_l]`, all outputs other than `com_point`
were numerically identical to the original scripts'.

- `osim2urdf run`: .osim -> full-body URDF -> single centred leg rooted at the
  foot -> 4 movable joints -> joint axes aligned with world directions.
- Model described by a YAML config (built-in: RajagopalLaiUhlrich2023).
- `osim2urdf check`: mass, COM and root-welded mass of each stage.
- `osim2urdf plot-com`: figure comparing the COM of several URDFs, relative to
  the pelvis and to the ankle.
- `osim2urdf plot-com-angles`: the same against the angle of each movable joint.
- Several mesh folders can be searched; missing meshes raise one warning.
- Fixed: `matrix_to_rpy` could return NaN near pitch = ±90°.
