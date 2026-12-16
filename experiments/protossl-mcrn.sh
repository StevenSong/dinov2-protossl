#!/usr/bin/env bash
# ProtoSSL MCRN, ProtoSSL's self-supervised arm on data manifest mcrn-v1's training images: mcr-v2's (MIMIC, CheXpert+,
# ReXGradient) plus all of NIH ChestX-ray14 (603,176 images, SupProto MCRN's, without labels). The recipe is the
# screen's usage-1 arm (experiments/protossl-mcr-screen.sh, extended to 24,559 as v3-32828): the bank's image-level
# and iBOT activations each through a DINOv2-head-shaped projector, the only DINO / iBOT losses (full gradient through
# the bank), no CLS / patch heads, the usage term at weight 1, token KoLeo 0.1, drop path 0.1 linear by depth; the
# rest is dinov2/configs/train/vitb14_cxr.yaml from the ImageNet DINOv2 ViT-B/14, 8 GPUs x 40 on 2 whole nodes,
# nvl03 + nvl04. Started fresh, not resumed from the screen. NIH is a 4th source of the per-source Sinkhorn-Knopp and
# the usage term (CXRPretrain's source ids follow the dataset order below: NIH = 3).
# The schedule is 50 epochs of mcrn-v1: the config's keys set in iterations follow the dataset, here
# train.OFFICIAL_EPOCH_LENGTH = ceil(603,176 / 320) = 1,885 (94,250 iterations, ~30.2M images seen; the warmups, the
# cosine and the heads' teacher temperature warmup to 28,275 are in epochs) and a teacher checkpoint every 2 epochs,
# 3,770 iterations. Stage learn-prototypes of pretrain/protossl-mcrn at seed 0 (slurm/train.sh), skipped if its latest
# run has the same options, inputs and code; verify_runs then checks its export. Run from a host with the Slurm client,
# at a pushed commit.
set -euo pipefail
cd "$(dirname "$0")/.."

s() { slurm/submit.sh --parsable --kill-on-invalid-dep=yes "$@"; }
SHARED=/shared/gpudata/songs1/protossl-dino-shared
SEED=0
RUN=pretrain/protossl-mcrn
MCRN_V1=/shared/gpudata/songs1/protossl-rad-shared/data-manifests/mcrn-v1
DATA="CXRPretrain:split=train:data_manifest=$MCRN_V1:mimic-cxr=/opt/gpudata/cxr/mimic-cxr"
DATA+=":chexpertplus=/opt/gpudata/cxr/chexpertplus:rexgradient=/opt/gpudata/cxr/rexgradient"
DATA+=":chestx-ray14=/opt/gpudata/cxr/chestx-ray14"
DINOV2=/opt/gpudata/models/dinov2/dinov2_vitb14_pretrain.pth
[ -d $MCRN_V1 ] || { echo "no data manifest $MCRN_V1 (protossl-rad experiments/data-manifests.sh)" >&2; exit 1; }

schedule=(train.OFFICIAL_EPOCH_LENGTH=1885 evaluation.eval_period_iterations=3770)
recipe=(student.drop_path_rate=0.1 student.drop_path_uniform=false
  proto.projector=true proto.cls_head=false proto.patch_ibot_head=false dino.koleo_loss_weight=0
  proto.usage_temp=0.005 proto.usage_loss_weight=1)

t=$(s -N2 --nodelist=kg35-nvl03,kg35-nvl04 --ntasks-per-node=4 --gres=gpu:4 -- slurm/train.sh $RUN $SEED \
  --config-file dinov2/configs/train/vitb14_cxr.yaml train.dataset_path=$DATA student.pretrained_weights=$DINOV2 \
  "${schedule[@]}" "${recipe[@]}")
v=$(s -d afterok:$t --cpus-per-task=16 --mem=64G -- python -m protossl_rad.tools.verify_runs \
  $SHARED/runs/seed$SEED/$RUN/learn-prototypes/latest)
echo "learn-prototypes $t verify $v"
