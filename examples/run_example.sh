#!/usr/bin/env bash
# Build the 4-DoF model of the generic RajagopalLaiUhlrich2023 OpenSim model.
#
#   pip install -e ".[all]"
#   bash examples/run_example.sh
#
# Downloads the model and its meshes (~18 MB) from the opensim-models
# repository, then writes examples/out/rajagopal_*.urdf.
set -euo pipefail
cd "$(dirname "$0")"

MODELS=opensim-models
COMMIT=d9b05d470b1a481c222372c85b75772faf8f7792

if [ ! -d "$MODELS" ]; then
  git clone --quiet --filter=blob:none --no-checkout https://github.com/opensim-org/opensim-models "$MODELS"
  git -C "$MODELS" sparse-checkout set Models/Rajagopal Geometry
  git -C "$MODELS" checkout --quiet "$COMMIT"
fi

# Meshes: the model's own Geometry folder first, then the shared one.
osim2urdf run "$MODELS/Models/Rajagopal/RajagopalLaiUhlrich2023.osim" out \
  --name rajagopal \
  --mesh-dir "$MODELS/Models/Rajagopal/Geometry" \
  --mesh-dir "$MODELS/Geometry" > out.log

osim2urdf check "$MODELS/Models/Rajagopal/RajagopalLaiUhlrich2023.osim" \
  out/rajagopal_full.urdf out/rajagopal_single_leg.urdf out/rajagopal_single_leg_4dof.urdf

osim2urdf plot-com out/rajagopal_full.urdf out/rajagopal_single_leg.urdf \
  out/rajagopal_single_leg_foot_base.urdf out/rajagopal_single_leg_foot_base_boxes.urdf \
  out/rajagopal_single_leg_4dof_no_aligned.urdf out/rajagopal_single_leg_4dof.urdf \
  --labels "full body" "single leg" "foot base" "foot base, boxes" "4-DoF, not aligned" "4-DoF, final" \
  -o out/com_position.png

osim2urdf plot-com-angles out/rajagopal_full.urdf out/rajagopal_single_leg_4dof_no_aligned.urdf \
  out/rajagopal_single_leg_4dof.urdf --labels "full body" "4-DoF, not aligned" "4-DoF, final" \
  -o out/com_angles.png

echo
echo "Final model: examples/out/rajagopal_single_leg_4dof.urdf (log: examples/out.log)"
