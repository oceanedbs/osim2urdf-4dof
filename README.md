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
needed to turn the `.vtp` meshes into boxes), pandas (`[markers]`, for
`--markers-csv`) and matplotlib (`[plots]`, for `plot-com`
and `plot-com-angles`).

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

### Comparing the centre of mass

```bash
osim2urdf plot-com out/subject01_full.urdf out/subject01_single_leg.urdf \
    out/subject01_single_leg_4dof.urdf --labels "full body" "single leg" "4-DoF" -o com.png
```

plots the whole-body COM of any number of URDFs at q = 0 as a shift from the
first one, relative to the pelvis (top) and to the ankle (bottom; midpoint of
both ankles for a two-leg model). All bodies are counted, including those welded
to the root. For the generic model:

![COM of the generic model after each step, relative to the pelvis and to the ankle](docs/com_position.png)

Only the single-leg step moves the COM: 0.6 cm backward relative to the pelvis,
and 0.9 cm forward relative to the ankle, from 2.3 cm to 1.5 cm
behind it. With `centre_femur_on_pelvis_com: false` both shifts are below 0.1 mm
(the COM is 1 mm higher, as the patellae are removed).

The later steps only match at q = 0. To compare the models as they move:

```bash
osim2urdf plot-com-angles out/subject01_full.urdf out/subject01_single_leg_4dof_no_aligned.urdf \
    out/subject01_single_leg_4dof.urdf --labels "full body" "not aligned" "final" -o angles.png
```

turns one joint at a time over a fixed foot (±20° by default, `--max-angle`).
Positive angles tip the body forward or to the right in every model, whatever
the sign of its joints. In a two-leg model both legs turn by the same angle in
the same direction, and the COM is averaged over the two feet.

![COM of the generic model against each joint angle](docs/com_angles.png)

Without axis alignment, ankle flexion also moves the COM sideways (up to 4 cm at
20°), because the merged leg keeps the oblique axes of the right leg. Alignment
removes this, but eversion then moves the COM sideways about 11 % more than in
the full-body model.

## Modelling choices

The reduced model makes these choices (all set in the config):

- **Leg centred on the pelvis COM.** `centre_femur_on_pelvis_com` (default
  `true`) places the femur frame, and the leg below it, directly under
  the pelvis centre of mass at q = 0, at the height of the hip joint centre. In
  the Rajagopal model this puts the leg 1.4 cm behind the hip joint centre and
  moves the whole-body COM 0.6 cm backward relative to the pelvis. Set it to
  `false` to keep the leg under the hip joint centre.
- **One leg for two.** The merged leg follows the right leg's structure, with
  left/right joint positions averaged at q = 0 (in the pelvis frame) and
  left + right masses summed.
- **Removed bodies.** The patellae are removed (0.17 kg), so the model is that
  much lighter than the OpenSim model. Links listed in `hidden_bodies` (none by
  default) keep their joints but become invisible and near-massless. The
  converter's intermediate frames carry 1e-9 kg each so that physics engines
  accept them.
- **Upper body at its COM.** With `com_split: true` the lumped upper body
  (trunk, head, arms) hangs on `pelvis -> torso_lower -> com_point ->
  torso_upper`. The `com_point` frame lies on the vertical through the pelvis
  origin, at the height of the upper-body COM; its horizontal offset is kept in
  the inertial origin of `torso_upper`.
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
also cite the OpenSim model you start from; for the Rajagopal model:

> Rajagopal A., Dembia C.L., DeMers M.S., Delp D.D., Hicks J.L., Delp S.L. (2016).
> Full-body musculoskeletal model for muscle-driven simulation of human gait.
> *IEEE Transactions on Biomedical Engineering*.
> [doi:10.1109/TBME.2016.2586891](https://doi.org/10.1109/TBME.2016.2586891)

## Licence

[Apache-2.0](LICENSE). OpenSim models and meshes are not included in this
repository; the example and the tests download them from
[opensim-models](https://github.com/opensim-org/opensim-models), and they
remain under their own terms.
