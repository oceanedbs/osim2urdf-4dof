# osim2urdf-4dof

[![tests](https://github.com/oceanedbs/osim2urdf-4dof/actions/workflows/tests.yml/badge.svg)](https://github.com/oceanedbs/osim2urdf-4dof/actions/workflows/tests.yml)

Turn a scaled OpenSim model into a subject-specific URDF with 4 movable joints
(ankle flexion, ankle eversion, hip flexion, hip abduction), rooted at the foot,
for robotics tools such as Pinocchio or MuJoCo. Segment lengths, masses and
inertias come from the scaled OpenSim model, so each subject gets their own
reduced model.

![The generic RajagopalLaiUhlrich2023 model after each step](docs/pipeline.png)

## What it does

| Step | Command | Result |
|---|---|---|
| 1. Convert | `osim2urdf convert` | full-body URDF; OpenSim custom joints become chains of revolute joints |
| 2. Single leg | `osim2urdf single-leg` | left and right legs merged into one centred leg (masses summed, joint origins averaged), model re-rooted at the foot with z up, meshes replaced by boxes |
| 3. Reduce | `osim2urdf reduce` | 4 movable joints kept, all others fixed at q = 0; removed branches (arms, torso, toes, …) lumped into the nearest kept link with the parallel-axis theorem |
| 4. Align axes | `osim2urdf align-axes` | joint axes set to world directions (default: ankle flexion on x, eversion on −y) |

From step 2 on, every step keeps the total mass, centre of mass and inertia of
the model at q = 0 (checked by the tests).

## Install

```bash
git clone https://github.com/oceanedbs/osim2urdf-4dof
cd osim2urdf-4dof
pip install -e ".[all]"
```

The core needs only numpy and pyyaml. The extras add pyvista (`[meshes]`,
needed to turn the `.vtp` meshes into boxes) and pandas (`[markers]`, for
`--markers-csv`).

## Quick start

```bash
bash examples/run_example.sh
```

downloads the generic RajagopalLaiUhlrich2023 model from
[opensim-models](https://github.com/opensim-org/opensim-models) and builds its
4-DoF model in `examples/out/`. For your own scaled model:

```bash
osim2urdf run subject01_scaled.osim out/ \
    --mesh-dir <OpenSim>/Models/Rajagopal/Geometry --mesh-dir <OpenSim>/Geometry \
    --markers-csv subject01_markers.csv
```

| Output in `out/` | Content |
|---|---|
| `subject01_full.urdf` | full-body model |
| `subject01_single_leg.urdf` | one centred leg, original root |
| `subject01_single_leg_foot_base.urdf` | re-rooted at the foot, z up |
| `subject01_single_leg_foot_base_boxes.urdf` | same, meshes replaced by boxes |
| `subject01_single_leg_4dof_no_aligned.urdf` | reduced to 4 movable joints |
| `subject01_single_leg_4dof.urdf` | **final model**, joint axes aligned |

`--mesh-dir` can be repeated: the first folder that contains a mesh is used, as
in OpenSim. If some meshes are not found, a warning lists them and their links
keep the mesh instead of a box. `--markers-csv` (optional) sizes the foot
support box from the markers `LMT5`, `RMT5`, `LCAL`, `LTOE`, `RCAL`, `RTOE`
(columns `<marker>.X` / `<marker>.Y`, in millimetres).

The steps can also be run one at a time (`osim2urdf <step> --help`) or from
Python:

```python
from osim2urdf import load_config, run

cfg = load_config()                 # built-in Rajagopal config, or load_config("my_model.yaml")
cfg.reduce.rename_joints = True     # ankle_flexion, hip_abduction, ... instead of OpenSim names
files = run("subject01_scaled.osim", "out/", mesh_dir=["Geometry"], config=cfg)
```

## Input models

The input is an OpenSim 4.x `.osim` file (with a `<JointSet>`; OpenSim 3 files
must first be opened and saved in OpenSim 4). The built-in config,
[`rajagopal_4dof.yaml`](src/osim2urdf/configs/rajagopal_4dof.yaml), matches the
full-body Rajagopal family of models, including RajagopalLaiUhlrich2023. Other
models need their own config: it lists the leg bodies and joints, what to
remove, which joints stay movable and how axes are aligned. Unknown keys are
rejected.

## Checking a model

```bash
osim2urdf check subject01_scaled.osim out/*.urdf
```

prints the total mass, the whole-body centre of mass (in the pelvis frame, at
q = 0) and the mass rigidly attached to the root for each URDF.

**Pinocchio users:** `pinocchio.computeTotalMass` and `pinocchio.centerOfMass`
do not count bodies rigidly attached to the root. In the foot-rooted models
this is the foot (calcn, plus the toes lumped into it in the 4-DoF model,
2.9 kg for the generic model). The `welded to root` column gives that mass.

## Modelling choices

These are deliberate simplifications. Check that they suit your use:

- **Femur on the pelvis COM.** `centre_femur_on_pelvis_com` (default `true`)
  moves the femur frame, and the leg below it, to the pelvis centre of mass in
  the sagittal plane. In the Rajagopal model this puts the leg 7.07 cm behind
  the hip joint centre and moves the whole-body COM 2.9 cm backward relative
  to the pelvis. Set it to `false` to keep the leg under the hip joint centre.
- **One leg for two.** The merged leg follows the right leg's structure, with
  left/right joint origins averaged and left + right masses summed.
- **Removed and hidden bodies.** The patellae are removed (0.17 kg). The ulnae
  stay in the arm chains for kinematics but get a near-zero mass (1.2 kg less
  in total). The converter's intermediate frames carry 1e-9 kg each so physics
  engines accept them.
- **Upper-body split.** With `com_split: true` the lumped upper body hangs on
  `pelvis -> torso_lower -> com_point -> torso_upper`. The `com_point` offset is
  taken along the pelvis z axis, which is the left-right axis in OpenSim models,
  so the `torso_upper` frame sits at the pelvis origin; the upper-body COM is
  carried by its inertial origin. Mass properties are correct, but the frame
  itself does not mark the upper-body COM.
- **Axis alignment.** `align_axes` sets joint axes to exact world directions at
  q = 0, replacing the slightly oblique OpenSim axes.

## Tests

```bash
pip install -e ".[all,test]"
pytest                                   # unit tests
OSIM2URDF_TEST_MODEL=<opensim-models>/Models/Rajagopal/RajagopalLaiUhlrich2023.osim pytest
```

With `OSIM2URDF_TEST_MODEL` set, the whole pipeline runs on the generic model
(meshes from the `Geometry` folder next to it and the shared one two levels
up, or the folders listed in `OSIM2URDF_TEST_GEOMETRY`, separated by `:`). The
tests check that the conversion keeps the total mass, that the merged leg
carries both legs' masses, that later steps keep mass, COM and inertia, the
final movable joints and axes, and the forward kinematics against Pinocchio
when it is installed. CI runs them on every push.

## Citing

If you use this software, please cite it (see [`CITATION.cff`](CITATION.cff);
GitHub's "Cite this repository" button gives the formatted reference). Please
also cite the OpenSim model you start from; for the Rajagopal family:

- Rajagopal A., Dembia C.L., DeMers M.S., Delp D.D., Hicks J.L., Delp S.L. (2016).
  Full-body musculoskeletal model for muscle-driven simulation of human gait.
  *IEEE Transactions on Biomedical Engineering*.
  [doi:10.1109/TBME.2016.2586891](https://doi.org/10.1109/TBME.2016.2586891)
- Lai A.K.M., Arnold A.S., Wakeling J.M. (2017). Why are antagonist muscles
  co-activated in my simulation? A musculoskeletal model for analysing human
  locomotor tasks. *Annals of Biomedical Engineering*.
  [doi:10.1007/s10439-017-1920-7](https://doi.org/10.1007/s10439-017-1920-7)
- Uhlrich S.D., Jackson R.W., Seth A., Kolesar J.A., Delp S.L. (2022). Muscle
  coordination retraining inspired by musculoskeletal simulations reduces knee
  contact force. *Scientific Reports*.
  [doi:10.1038/s41598-022-13386-9](https://doi.org/10.1038/s41598-022-13386-9)

## Licence

[Apache-2.0](LICENSE). OpenSim models and meshes are not included in this
repository; the example and the tests download them from
[opensim-models](https://github.com/opensim-org/opensim-models), and they
remain under their own terms.
