#!/usr/bin/env bash
# ProtoSSL MCRN's checkpoint-selection candidates besides the final (protossl-rad's rule, handoff thread
# 2026-12-14-mcrn-bank-projector 12): the exports of v1-33107's teacher checkpoints every 2 epochs, epochs 2 ... 48,
# iterations epoch x 1,885 - 1 = 3,769 ... 90,479 (24). The 25th candidate is v1-33107's own protossl_export.pth.
# One CPU job on kg35-nvl03, which held 33107's rank 0 and so its teacher checkpoints (slurm/export_checkpoints.sh).
# Run from a host with the Slurm client, at a pushed commit.
set -euo pipefail
cd "$(dirname "$0")/.."

SHARED=/shared/gpudata/songs1/protossl-dino-shared
RUN=$SHARED/runs/seed0/pretrain/protossl-mcrn/learn-prototypes/v1-33107
OUT=$SHARED/runs/seed0/pretrain/protossl-mcrn/trajectory-exports/v1-33107
its=()
for epoch in $(seq 2 2 48); do its+=($((epoch * 1885 - 1))); done

j=$(slurm/submit.sh --parsable --nodelist=kg35-nvl03 --cpus-per-task=16 --mem=64G -- \
  slurm/export_checkpoints.sh $RUN $OUT "${its[@]}")
echo "trajectory exports $j"
