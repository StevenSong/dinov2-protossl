#!/usr/bin/env bash
# ProtoSSL MCRNB at 224 px (handoff thread 2026-12-30-224px-pretraining 01): the 20ep-m0.998 run of
# experiments/protossl-mcrnb-short.sh (frontal views only, data manifest mcrnb-frontal-v1, 20 complete epochs of 973
# iterations, teacher momentum 0.998) with global crops of 224 px instead of 518 and local crops of 98 instead of 196,
# on ONE node x 4 GPUs x 160 (the same global batch of 640, so the same lr and 19,460 iterations). Does a ProtoSSL
# bank trained at 224 px keep the findings of the one trained at 518?
#
# Only these change from the 20ep-m0.998 run: crops.global_crops_size 224, crops.local_crops_size 98,
# train.batch_size_per_gpu 160, and student.pos_embed_img_size 518. The ViT keeps the ImageNet weights' 37 x 37 position
# embedding and interpolates it in every forward pass (bicubic, no antialiasing, offset 0.1, as in B and the released
# DINOv2 models at other sizes), so it starts from the same weights; the export has vit.img_size 518 and
# preprocessing.image_size 224. Blur and bank radius stay as they were, though they now cover more of the chest.
#
# Stage learn-prototypes of pretrain/protossl-mcrnb-frontal-20ep-m0.998-224px at seed 0 (slurm/train.sh), skipped if its
# latest run has the same options, inputs and code. After it succeeds, a CPU job on the same node exports all of its teacher
# checkpoints (iterations epoch x 973 - 1, every 2 epochs, the last one the run's own final) to trajectory-exports/<version>
# with sha256.txt, then checks the run with verify_runs. The training leaves 16 CPUs free for it. The node needs an image
# cache of the manifest that protossl_rad.tools.check_cxr_cache accepts (experiments/dinov2-mcrnb-screen.sh checked
# nvl01's and nvl02's, 2026-12-22); default nvl01. Run from a host with the Slurm client, at a pushed commit:
#
#   experiments/protossl-mcrnb-224px.sh [<node>]                      the run (on kg35-nvl01 or <node>)
#   experiments/protossl-mcrnb-224px.sh <node> --resume-from <version>  continue an unfinished run on the same node
set -euo pipefail
cd "$(dirname "$0")/.."

s() { slurm/submit.sh --parsable --kill-on-invalid-dep=yes "$@"; }
SHARED=/shared/gpudata/songs1/protossl-dino-shared
SEED=0
RUN=pretrain/protossl-mcrnb-frontal-20ep-m0.998-224px
FRONTAL=/shared/gpudata/songs1/protossl-rad-shared/data-manifests/mcrnb-frontal-v1
DATA="CXRPretrain:split=train:data_manifest=$FRONTAL:mimic-cxr=/opt/gpudata/cxr/mimic-cxr"
DATA+=":chexpertplus=/opt/gpudata/cxr/chexpertplus:rexgradient=/opt/gpudata/cxr/rexgradient"
DATA+=":chestx-ray14=/opt/gpudata/cxr/chestx-ray14:brax=/opt/gpudata/cxr/brax"
DINOV2=/opt/gpudata/models/dinov2/dinov2_vitb14_pretrain.pth
[ -d $FRONTAL ] || { echo "no data manifest $FRONTAL (protossl-rad experiments/data-manifests.sh)" >&2; exit 1; }

# experiments/protossl-mcrnb-short.sh's 20ep-m0.998, except the batch per GPU
schedule=(train.OFFICIAL_EPOCH_LENGTH=973 evaluation.eval_period_iterations=1946
  optim.epochs=20 optim.warmup_epochs=1 teacher.warmup_teacher_temp_epochs=6 optim.freeze_last_layer_epochs=0.2
  teacher.momentum_teacher=0.998)
recipe=(student.drop_path_rate=0.1 student.drop_path_uniform=false
  proto.projector=true proto.cls_head=false proto.patch_ibot_head=false dino.koleo_loss_weight=0
  proto.usage_temp=0.005 proto.usage_loss_weight=1 proto.n_prototypes=2000)
# 4 GPUs x 160 = 640
change=(train.batch_size_per_gpu=160 crops.global_crops_size=224 crops.local_crops_size=98 student.pos_embed_img_size=518)

# the CPU job after the run (sent with declare -f): <experiment dir> <epochs>
export_and_verify() {
  set -euo pipefail
  local run out epoch its=()
  run=$(realpath "$1/learn-prototypes/latest")
  out=$1/trajectory-exports/$(basename "$run")
  for ((epoch = 2; epoch <= $2; epoch += 2)); do its+=($((epoch * 973 - 1))); done
  if [[ -e $out ]]; then echo "$out exists"; else slurm/export_checkpoints.sh "$run" "$out" "${its[@]}"; fi
  python -m protossl_rad.tools.verify_runs "$run"
}

node=${1:-kg35-nvl01}
resume=()
if (($# > 1)); then
  [[ $# == 3 && $2 == --resume-from ]] || { echo "usage: $0 [<node> [--resume-from <version dir>]]" >&2; exit 1; }
  resume=("$2" "$3")
fi
t=$(s -N1 --nodelist=$node --ntasks-per-node=4 --gres=gpu:4 --cpus-per-task=68 -- \
  slurm/train.sh $RUN $SEED "${resume[@]}" \
  --config-file dinov2/configs/train/vitb14_cxr.yaml train.dataset_path=$DATA student.pretrained_weights=$DINOV2 \
  "${schedule[@]}" "${recipe[@]}" "${change[@]}")
e=$(s -d afterok:$t --nodelist=$node --cpus-per-task=16 --mem=64G -- \
  bash -c "$(declare -f export_and_verify); export_and_verify \"\$@\"" export-and-verify $SHARED/runs/seed$SEED/$RUN 20)
echo "learn-prototypes $t on $node, exports and verify $e"
