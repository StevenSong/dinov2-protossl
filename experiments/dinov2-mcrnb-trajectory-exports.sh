#!/usr/bin/env bash
# DINOv2 MCRNB's trajectory (protossl-rad, handoff thread 2026-12-20-dinov2-mcrnb-control 01 and 03): v1-34054's
# teacher checkpoints every 2 epochs, epochs 2 ... 98, iterations epoch x 1,295 - 1 = 2,589 ... 126,909 (49), each as
# its backbone (backbone_training_<it>.pth, as the run's backbone.pth) and its DINO head (dino_head_training_<it>.pth,
# for the per-epoch head-prototype readout). The final is the run's own backbone.pth and teacher_checkpoint.pth. One CPU
# job on kg35-nvl03, which held 34054's rank 0 and so its teacher checkpoints (slurm/export_checkpoints.sh). Run from
# a host with the Slurm client, at a pushed commit.
set -euo pipefail
cd "$(dirname "$0")/.."

SHARED=/shared/gpudata/songs1/protossl-dino-shared
RUN=$SHARED/runs/seed0/pretrain/dinov2-mcrnb/learn-backbone/v1-34054
OUT=$SHARED/runs/seed0/pretrain/dinov2-mcrnb/trajectory-exports/v1-34054
its=()
for epoch in $(seq 2 2 98); do its+=($((epoch * 1295 - 1))); done

j=$(slurm/submit.sh --parsable --nodelist=kg35-nvl03 --cpus-per-task=16 --mem=64G -- \
  slurm/export_checkpoints.sh --heads $RUN $OUT "${its[@]}")
echo "trajectory exports $j"
