# osim2urdf-4dof

Convert a scaled OpenSim model into a reduced, subject-specific URDF with
4 movable joints (ankle flexion, ankle eversion, hip flexion, hip abduction),
rooted at the foot, for use with robotics tools (Pinocchio, MuJoCo, ...).

> **Status: work in progress (step 3 of 4).** The code has been moved out of a
> research project, cleaned up without changing its results, and tested.
> Documentation, an example and CI come next.

## Pipeline

| Step | Command | Output |
|---|---|---|
| 1. Convert | `osim2urdf convert` | full-body URDF |
| 2. Single leg | `osim2urdf single-leg` | left/right legs merged into one centred leg, re-rooted at the foot (z-up), meshes as boxes |
| 3. Reduce | `osim2urdf reduce` | 4 movable joints; removed branches lumped into the nearest kept link (parallel-axis theorem); upper body split at its COM height |
| 4. Align axes | `osim2urdf align-axes` | joint axes set to world directions (default: ankle on x, subtalar on −y) |

Or everything at once:

```bash
pip install -e .
osim2urdf run model_scaled.osim out/ --mesh-dir <OpenSim>/Geometry [--markers-csv feet.csv]
```

`--mesh-dir` is the `Geometry` folder of your OpenSim installation; meshes are
not redistributed here. `osim2urdf compare model.osim model.urdf` prints the
joint frames of both models side by side.

Optional extras: `pip install -e ".[meshes]"` (pyvista, needed to turn the
`.vtp` meshes into boxes in the single-leg step) and `".[markers]"` (pandas,
for `--markers-csv`).

## Model config

Which bodies and joints are merged, removed, kept movable and re-oriented is
described in a YAML file. The built-in
[`rajagopal_4dof.yaml`](src/osim2urdf/configs/rajagopal_4dof.yaml) matches the
Rajagopal-family full-body OpenSim model and is used by default; pass
`--config my_model.yaml` to any command to use another one. Unknown keys are
rejected.

From Python:

```python
from osim2urdf import load_config, run
cfg = load_config()                       # or load_config("my_model.yaml")
cfg.reduce.rename_joints = True
run("model_scaled.osim", "out/", mesh_dir="<OpenSim>/Geometry", config=cfg)
```

## Modelling choices to be aware of

- `centre_femur_on_pelvis_com` (default `true`) moves the femur frame, and the
  leg below it, to the pelvis centre of mass in the sagittal plane. In the
  Rajagopal model this places the leg 7.07 cm behind the hip joint centre.
- The two legs are merged into one centred leg built from the right leg's
  structure, with left/right joint origins averaged and masses summed.
- `align_axes` forces joint axes onto world directions at q = 0.

## Checking a model

```bash
osim2urdf check model_scaled.osim out/*.urdf
```

prints the total mass and the whole-body centre of mass (in the pelvis frame,
at q = 0) of each URDF. From the single-leg model on, every step keeps mass,
COM and inertia unchanged.

**Pinocchio users:** `pinocchio.computeTotalMass` and `pinocchio.centerOfMass`
do not count bodies rigidly attached to the root. In the foot-rooted models
that is the foot (calcn, plus the toes lumped into it in the 4-DoF model). The
`welded to root` column of `osim2urdf check` gives that mass.

## Expected markers CSV

The optional markers CSV needs the columns
`LMT5.X, RMT5.X, LCAL.Y, LTOE.Y, RCAL.Y, RTOE.Y` in millimetres.

## Tests

```bash
pip install -e ".[all,test]"
pytest                                   # unit tests
OSIM2URDF_TEST_MODEL=<OpenSim>/Models/Rajagopal/RajagopalLaiUhlrich2023.osim pytest   # + whole pipeline
```

The integration tests run the pipeline on the generic RajagopalLaiUhlrich2023
model shipped with OpenSim 4.x (meshes from the `Geometry` folder next to it,
or `OSIM2URDF_TEST_GEOMETRY`). They check that the conversion keeps the total
mass, that the merged leg carries both legs' masses, that later steps keep
mass, COM and inertia, the final movable joints and axes, and our forward
kinematics against pinocchio.

## Roadmap

- [x] Step 1: move code, function entry points, single CLI, byte-identical outputs
- [x] Step 2: model-specific names in a YAML config, shared transform helpers, optional pyvista/pandas
- [x] Step 3: tests (mass and COM preserved .osim → 4-DoF), validation script
- [ ] Step 4: figures, example on the generic OpenSim model, CI, licence, Zenodo DOI
