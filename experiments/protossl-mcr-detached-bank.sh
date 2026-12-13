#!/usr/bin/env bash
# ProtoSSL MCR with a detached bank, a diagnostic for ProtoSSL MCR (experiments/protossl-mcr.sh): its recipe unchanged
# except proto.backbone_grad_scale=0, so the bank still learns on the tokens but sends them no gradient, and only the
# CLS and patch iBOT heads (and the token KoLeo) train the backbone. Asks whether the bank objective holds the backbone
# back: ProtoSSL MCR's block 11 plateaus by ~3k iterations far below RAD-DINO's and SupProto's. Same schedule (8 GPUs
# x 40, here on 2 whole nodes, nvl03 + nvl04), init, data (mcr-v2's training images) and seed, so its teacher
# checkpoints line up with ProtoSSL MCR's (every 3,070 iterations), as stage learn-prototypes of
# pretrain/protossl-mcr-detached-bank at seed 0 (slurm/train.sh). Skipped if its latest run has the same options,
# inputs and code. Last, verify_runs checks the export against the inputs it recorded. Run from a host with the Slurm
# client, at a pushed commit.
set -euo pipefail
cd "$(dirname "$0")/.."

s() { slurm/submit.sh --parsable --kill-on-invalid-dep=yes "$@"; }
SHARED=/shared/gpudata/songs1/protossl-dino-shared
SEED=0
RUN=pretrain/protossl-mcr-detached-bank
MCR_V2=/shared/gpudata/songs1/protossl-rad-shared/data-manifests/mcr-v2
DATA="CXRPretrain:split=train:data_manifest=$MCR_V2:mimic-cxr=/opt/gpudata/cxr/mimic-cxr"
DATA+=":chexpertplus=/opt/gpudata/cxr/chexpertplus:rexgradient=/opt/gpudata/cxr/rexgradient"
DINOV2=/opt/gpudata/models/dinov2/dinov2_vitb14_pretrain.pth
[ -d $MCR_V2 ] || { echo "no data manifest $MCR_V2 (protossl-rad experiments/data-manifests.sh)" >&2; exit 1; }

t=$(s -N2 --nodelist=kg35-nvl03,kg35-nvl04 --ntasks-per-node=4 --gres=gpu:4 -- slurm/train.sh $RUN $SEED \
  --config-file dinov2/configs/train/vitb14_cxr.yaml train.dataset_path=$DATA student.pretrained_weights=$DINOV2 \
  proto.backbone_grad_scale=0)
v=$(s -d afterok:$t --cpus-per-task=16 --mem=64G -- python -m protossl_rad.tools.verify_runs \
  $SHARED/runs/seed$SEED/$RUN/learn-prototypes/latest)
echo "learn-prototypes $t verify $v"
