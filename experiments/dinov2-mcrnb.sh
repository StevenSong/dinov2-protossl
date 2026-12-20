#!/usr/bin/env bash
# DINOv2 MCRNB, the control for ProtoSSL MCRNB (handoff thread 2026-12-20-dinov2-mcrnb-control 01, user 2026-12-20):
# ProtoSSL MCRNB's v2-33744 run (experiments/protossl-mcrnb.sh) with the prototype bank replaced by DINOv2's own
# objective, so a gap between their backbones is the objective's, not the regime's. Same data (mcrnb-v1), init
# (ImageNet DINOv2 ViT-B/14), crops, batch (8 GPUs x 80 = 640 on nvl03 + nvl04), schedule (100 epochs of 1,295
# iterations, lr warmup 5 epochs, teacher temperature warmup 30), lr, weight decay, teacher momentum, drop path (0.1
# linear by depth) and centering (per-source Sinkhorn-Knopp, BRAX = source 4). The objective:
# - proto.enabled=false: no bank, so none of its losses, projectors, token KoLeo, usage term, coherence or separation.
#   The other proto.* options stay v2-33744's (unused without the bank), so the config differs from v2-33744's only
#   in what this run changes.
# - DINOv2's DINO CLS head and iBOT patch head (shared, ibot.separate_head false), loss weights 1.0, CLS KoLeo 0.1
#   (DINOv2's and RAD-DINO's), 16,384 outputs each: vitb14_cxr.yaml's, the width of v2-33744's projectors. DINOv2's
#   65,536 runs out of memory at 80 per GPU (smoke 2026-12-20: 135 GB at step 0 in the iBOT loss, whose fused xformers
#   cross entropy is gone from xformers 0.0.30, so it takes the plain torch fallback).
# - The heads' teacher temperature 0.04 -> 0.07 over 30 epochs: v2-33744's for its DINO-head-shaped projectors
#   (proto.head_*teacher_temp), which this config sets through teacher.*_temp (v2-33744's 0.01 there was the bank's
#   Sinkhorn-Knopp temperature; the plain path has only the heads').
# A teacher checkpoint (with the heads) every 2 epochs, as v2-33744's, for the trajectory exports. Stage learn-backbone
# of pretrain/dinov2-mcrnb at seed 0 (slurm/train.sh): its export is backbone.pth, the teacher backbone as a plain ViT
# state dict with dinov2_vitb14_pretrain.pth's key names (dinov2/train/export_backbone.py, which checks it loads in
# protossl_rad's ViT strictly). No verify_runs job: it reads only exports with a provenance meta; the run's run.json
# records the inputs and the outputs' sha256. Run from a host with the Slurm client, at a pushed commit:
#
#   experiments/dinov2-mcrnb.sh [--resume-from <version dir>]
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
SEED=0
RUN=pretrain/dinov2-mcrnb
MCRNB_V1=/shared/gpudata/songs1/protossl-rad-shared/data-manifests/mcrnb-v1
DATA="CXRPretrain:split=train:data_manifest=$MCRNB_V1:mimic-cxr=/opt/gpudata/cxr/mimic-cxr"
DATA+=":chexpertplus=/opt/gpudata/cxr/chexpertplus:rexgradient=/opt/gpudata/cxr/rexgradient"
DATA+=":chestx-ray14=/opt/gpudata/cxr/chestx-ray14:brax=/opt/gpudata/cxr/brax"
DINOV2=/opt/gpudata/models/dinov2/dinov2_vitb14_pretrain.pth
[ -d $MCRNB_V1 ] || { echo "no data manifest $MCRNB_V1 (protossl-rad experiments/data-manifests.sh)" >&2; exit 1; }

# experiments/protossl-mcrnb.sh's
schedule=(train.batch_size_per_gpu=80 train.OFFICIAL_EPOCH_LENGTH=1295 optim.epochs=100 optim.warmup_epochs=5
  teacher.warmup_teacher_temp_epochs=30 evaluation.eval_period_iterations=2590)
recipe=(student.drop_path_rate=0.1 student.drop_path_uniform=false
  proto.projector=true proto.cls_head=false proto.patch_ibot_head=false
  proto.usage_temp=0.005 proto.usage_loss_weight=1 proto.n_prototypes=2000)
# what this run changes
objective=(proto.enabled=false dino.koleo_loss_weight=0.1 teacher.warmup_teacher_temp=0.04 teacher.teacher_temp=0.07)

t=$(s -N2 --nodelist=kg35-nvl03,kg35-nvl04 --ntasks-per-node=4 --gres=gpu:4 -- \
  slurm/train.sh $RUN $SEED "${resume[@]}" --config-file dinov2/configs/train/vitb14_cxr.yaml \
  train.dataset_path=$DATA student.pretrained_weights=$DINOV2 \
  "${schedule[@]}" "${recipe[@]}" "${objective[@]}")
echo "learn-backbone $t"
