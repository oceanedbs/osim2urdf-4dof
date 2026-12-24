# osim2urdf-4dof

Convert a scaled OpenSim model into a reduced, subject-specific URDF with
4 movable joints (ankle flexion, ankle eversion, hip flexion, hip abduction),
rooted at the foot, for use with robotics tools (Pinocchio, MuJoCo, ...).

> **Status: work in progress (step 1 of 4).** The code has been moved out of a
> research project without changing its logic; the generated URDFs are
> byte-identical to those of the original scripts. Clean-up, configuration,
> tests and documentation come next.

## Pipeline

| Step | Command | Output |
|---|---|---|
| 1. Convert | `osim2urdf convert` | full-body URDF |
| 2. Single leg | `osim2urdf single-leg` | left/right legs merged into one centred leg, re-rooted at the foot (z-up), meshes as boxes |
| 3. Reduce | `osim2urdf reduce` | 4 movable joints; removed branches lumped into the nearest kept link (parallel-axis theorem); upper body split at its COM height |
| 4. Align axes | `osim2urdf align-axes` | ankle axis on world x, subtalar axis on world −y |

Or everything at once:

```bash
pip install -e .
osim2urdf run model_scaled.osim out/ --mesh-dir <OpenSim>/Geometry [--markers-csv feet.csv]
```

`--mesh-dir` is the `Geometry` folder of your OpenSim installation; meshes are
not redistributed here. `osim2urdf compare model.osim model.urdf` prints the
joint frames of both models side by side.

## Expected input

The joint and body names currently assumed are those of the Rajagopal-family
full-body OpenSim model (`hip_r`, `walker_knee_r`, `ankle_r`, `subtalar_r`,
`patella_r`, ...). The optional markers CSV needs the columns
`LMT5.X, RMT5.X, LCAL.Y, LTOE.Y, RCAL.Y, RTOE.Y` in millimetres.

## Roadmap

- [x] Step 1: move code, function entry points, single CLI, byte-identical outputs
- [ ] Step 2: model-specific names in a YAML config, shared transform helpers, optional pyvista/pandas
- [ ] Step 3: tests (mass and COM preserved .osim → 4-DoF), validation script
- [ ] Step 4: figures, example on the generic OpenSim model, CI, licence, Zenodo DOI
