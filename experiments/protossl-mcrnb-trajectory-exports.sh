#!/usr/bin/env bash
# ProtoSSL MCRNB's checkpoint-selection candidates besides the final (protossl-rad's rule, handoff thread
# 2026-12-17-rad-dino-budget-pretraining 08): the exports of v2-33744's teacher checkpoints every 2 epochs, epochs
# 2 ... 98, iterations epoch x 1,295 - 1 = 2,589 ... 126,909 (49). The 50th candidate is v2-33744's own
# protossl_export.pth. One CPU job on kg35-nvl03, which held 33744's rank 0 and so its teacher checkpoints
# (slurm/export_checkpoints.sh). Run from a host with the Slurm client, at a pushed commit.
set -euo pipefail
cd "$(dirname "$0")/.."

SHARED=/shared/gpudata/songs1/protossl-dino-shared
RUN=$SHARED/runs/seed0/pretrain/protossl-mcrnb/learn-prototypes/v2-33744
OUT=$SHARED/runs/seed0/pretrain/protossl-mcrnb/trajectory-exports/v2-33744
its=()
for epoch in $(seq 2 2 98); do its+=($((epoch * 1295 - 1))); done
note="v2-33744 resumed v1-33627 (job 33627, cancelled at iteration 53,370) from its checkpoint at 50,504, so the \
teacher checkpoints up to 49,209 were written by 33627 and those from 51,799 on by 33744. They are one training run."

j=$(slurm/submit.sh --parsable --nodelist=kg35-nvl03 --cpus-per-task=16 --mem=64G -- \
  slurm/export_checkpoints.sh --note "$note" $RUN $OUT "${its[@]}")
echo "trajectory exports $j"
