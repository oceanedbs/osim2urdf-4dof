# Changelog

## 0.1.0 (unreleased)

First public version, extracted from the research code used to build the
subject-specific 4-DoF models. The generated URDFs are numerically identical
to those of the original scripts.

- `osim2urdf run`: .osim -> full-body URDF -> single centred leg rooted at the
  foot -> 4 movable joints -> joint axes aligned with world directions.
- Model described by a YAML config (built-in: RajagopalLaiUhlrich2023).
- `osim2urdf check`: mass, COM and root-welded mass of each stage.
- Several mesh folders can be searched; missing meshes raise one warning.
- Fixed: `matrix_to_rpy` could return NaN near pitch = ±90°.
