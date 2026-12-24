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
  inertia of the model are unchanged by this.

With `hidden_bodies: [ulna_r, ulna_l]`, all other outputs are numerically
identical to the original scripts'.

- `osim2urdf run`: .osim -> full-body URDF -> single centred leg rooted at the
  foot -> 4 movable joints -> joint axes aligned with world directions.
- Model described by a YAML config (built-in: RajagopalLaiUhlrich2023).
- `osim2urdf check`: mass, COM and root-welded mass of each stage.
- Several mesh folders can be searched; missing meshes raise one warning.
- Fixed: `matrix_to_rpy` could return NaN near pitch = ±90°.
