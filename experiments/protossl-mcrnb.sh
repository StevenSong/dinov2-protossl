#!/usr/bin/env bash
# ProtoSSL MCRNB, ProtoSSL's self-supervised arm on data manifest mcrnb-v1's training images: mcrn-v1's datasets in
# every view (frontal, lateral, untagged) plus all of BRAX (828,501 images, SupProto MCRNB's, without labels; report
# filter kept). The recipe is ProtoSSL MCRN's (experiments/protossl-mcrn.sh: the bank's image-level and iBOT activations
# each through a DINOv2-head-shaped projector, the usage term at weight 1, token KoLeo 0.1, drop path 0.1 linear by
# depth) with a 2,000-prototype bank (SupProto MCRNB's 10 labels x 200, user decision 2026-12-17), from the ImageNet
# DINOv2 ViT-B/14, 8 GPUs x 80 = batch 640 on 2 whole nodes, nvl03 + nvl04. BRAX is a 5th source of the per-source
# Sinkhorn-Knopp and the usage term (CXRPretrain's source ids follow the dataset order below: BRAX = 4).
# The schedule is 100 epochs of mcrnb-v1 on the full schedule (the final is annealed), about RAD-DINO's released
# checkpoint's ~101 epochs: train.OFFICIAL_EPOCH_LENGTH = ceil(828,501 / 640) = 1,295 (129,500 iterations, ~82.9M
# images seen), lr warmup 5 epochs, the projectors' teacher temperature warmup 30 epochs (30% of training, as before),
# peak lr 7.9e-4 from base_lr 1e-3 by the square-root rule at 640, and a teacher checkpoint every 2 epochs (2,590
# iterations, 50 in all). Stage learn-prototypes of pretrain/protossl-mcrnb at seed 0 (slurm/train.sh), skipped if its
# latest run has the same options, inputs and code; verify_runs then checks its export. Run from a host with the Slurm
# client, at a pushed commit:
#
#   experiments/protossl-mcrnb.sh [--resume-from <version dir>]
#
# --resume-from continues a run of the stage that didn't finish (cancelled or failed) from its last checkpoint
# (slurm/train.sh), on the same nodes.
set -euo pipefail
cd "$(dirname "$0")/.."
resume=()
if (($#)); then
  [[ $# == 2 && $1 == --resume-from ]] || { echo "usage: $0 [--resume-from <version dir>]" >&2; exit 1; }
  resume=("$@")
fi

s() { slurm/submit.sh --parsable --kill-on-invalid-dep=yes "$@"; }
SHARED=/shared/gpudata/songs1/protossl-dino-shared
SEED=0
RUN=pretrain/protossl-mcrnb
MCRNB_V1=/shared/gpudata/songs1/protossl-rad-shared/data-manifests/mcrnb-v1
DATA="CXRPretrain:split=train:data_manifest=$MCRNB_V1:mimic-cxr=/opt/gpudata/cxr/mimic-cxr"
DATA+=":chexpertplus=/opt/gpudata/cxr/chexpertplus:rexgradient=/opt/gpudata/cxr/rexgradient"
DATA+=":chestx-ray14=/opt/gpudata/cxr/chestx-ray14:brax=/opt/gpudata/cxr/brax"
DINOV2=/opt/gpudata/models/dinov2/dinov2_vitb14_pretrain.pth
[ -d $MCRNB_V1 ] || { echo "no data manifest $MCRNB_V1 (protossl-rad experiments/data-manifests.sh)" >&2; exit 1; }

schedule=(train.batch_size_per_gpu=80 train.OFFICIAL_EPOCH_LENGTH=1295 optim.epochs=100 optim.warmup_epochs=5
  teacher.warmup_teacher_temp_epochs=30 evaluation.eval_period_iterations=2590)
recipe=(student.drop_path_rate=0.1 student.drop_path_uniform=false
  proto.projector=true proto.cls_head=false proto.patch_ibot_head=false dino.koleo_loss_weight=0
  proto.usage_temp=0.005 proto.usage_loss_weight=1 proto.n_prototypes=2000)

t=$(s -N2 --nodelist=kg35-nvl03,kg35-nvl04 --ntasks-per-node=4 --gres=gpu:4 -- \
  slurm/train.sh $RUN $SEED "${resume[@]}" --config-file dinov2/configs/train/vitb14_cxr.yaml \
  train.dataset_path=$DATA student.pretrained_weights=$DINOV2 \
  "${schedule[@]}" "${recipe[@]}")
v=$(s -d afterok:$t --cpus-per-task=16 --mem=64G -- python -m protossl_rad.tools.verify_runs \
  $SHARED/runs/seed$SEED/$RUN/learn-prototypes/latest)
echo "learn-prototypes $t verify $v"
