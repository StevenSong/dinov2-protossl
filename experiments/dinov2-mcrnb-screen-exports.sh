#!/usr/bin/env bash
# The DINOv2 MCRNB screen's trajectories (protossl-rad, handoff thread 2026-12-20-dinov2-mcrnb-control 07): each arm of
# experiments/dinov2-mcrnb-screen.sh at epochs 2, 4 ... 20, iterations epoch x 973 - 1 = 1,945 ... 19,459 (10), each as
# its backbone (backbone_training_<it>.pth) and its DINO head (dino_head_training_<it>.pth), as v1-34054's
# (experiments/dinov2-mcrnb-trajectory-exports.sh). Iteration 19,459 is where the arms stopped, so it is also each run's
# own backbone.pth. Published as pretrain/dinov2-mcrnb-screen-<arm>/trajectory-exports/<version>, with sha256.txt.
#
# One CPU job per arm, on the node that held the run's rank 0 and so its teacher checkpoints: kg35-nvl01 for base and
# momentum, kg35-nvl03 for centering and lr (slurm/export_checkpoints.sh, which first checks that all 10 are there).
# Run from a host with the Slurm client, at a pushed commit:
#
#   experiments/dinov2-mcrnb-screen-exports.sh [<arm>...]    all arms, or these
set -euo pipefail
cd "$(dirname "$0")/.."

PRETRAIN=/shared/gpudata/songs1/protossl-dino-shared/runs/seed0/pretrain
declare -A version=([base]=v1-34068 [centering]=v1-34069 [momentum]=v1-34070 [lr]=v1-34071)
declare -A node=([base]=kg35-nvl01 [centering]=kg35-nvl03 [momentum]=kg35-nvl01 [lr]=kg35-nvl03)
its=()
for epoch in $(seq 2 2 20); do its+=($((epoch * 973 - 1))); done

arms=("$@")
(($#)) || arms=(base centering momentum lr)
for arm in "${arms[@]}"; do
  [[ -v version[$arm] ]] || { echo "no arm $arm (base, centering, momentum, lr)" >&2; exit 1; }
done
for arm in "${arms[@]}"; do
  dir=$PRETRAIN/dinov2-mcrnb-screen-$arm
  j=$(slurm/submit.sh --parsable --nodelist=${node[$arm]} --cpus-per-task=16 --mem=64G -- \
    slurm/export_checkpoints.sh --heads $dir/learn-backbone/${version[$arm]} \
    $dir/trajectory-exports/${version[$arm]} "${its[@]}")
  echo "$arm: trajectory exports $j on ${node[$arm]}"
done
