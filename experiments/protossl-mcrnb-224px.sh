#!/usr/bin/env bash
# ProtoSSL MCRNB at 224 px (frontal views only, data manifest mcrnb-frontal-v1), two runs one after another on one node
# x 4 GPUs. Each changes one thing:
#   b640    the 20ep-m0.998 run of experiments/protossl-mcrnb-short.sh with global crops of 224 px instead of 518 and
#           local crops of 98 instead of 196 (handoff thread 2026-12-30-224px-pretraining): does a bank trained at 224
#           px keep the findings of the one trained at 518? 4 GPUs x 160, the same global batch of 640, so the same lr
#           (7.9e-4) and 19,460 iterations. Published as pretrain/protossl-mcrnb-frontal-20ep-m0.998-224px
#   b1280   b640 with twice the global batch, 4 GPUs x 320 (user, 2026-12-30): the Sinkhorn targets are balanced over
#           the batch, and a larger one makes them steadier. Published as
#           pretrain/protossl-mcrnb-frontal-20ep-m0.996-224px-b1280
#
# The ViT keeps the ImageNet weights' 37 x 37 position embedding (student.pos_embed_img_size 518) and interpolates it in
# every forward pass, so both start from the 518 px run's weights; the exports have vit.img_size 518 and
# preprocessing.image_size 224.
#
# b1280 sees the same images (20 epochs) in half the iterations: 487 an epoch, 9,740 in all. The lr follows from the batch
# (sqrt rule: 1.12e-3), the warmups and the freeze are in epochs, and what is counted in iterations is rescaled to span
# the same number of images:
#   teacher.momentum_teacher              0.998 -> 0.996
#   proto.usage_momentum                  0.99 -> 0.98
#   proto.token_koleo_tokens_per_image    8 -> 4    the token KoLeo looks for neighbors within a GPU's batch: 1,280
#                                                   tokens per crop in both (the 518 px run, at 80 per GPU: 640)
#
# All on nvl03, whose image cache of the manifest is the one the other nodes' were checked against
# (experiments/dinov2-mcrnb-screen.sh). b1280 starts when b640 ends, also if that failed. Each is stage learn-prototypes at
# seed 0 (slurm/train.sh), skipped if its latest run has the same options, inputs and code. After a run succeeds, a CPU
# job on the node exports its teacher checkpoints of every 2nd epoch (the last one the run's own final) to
# trajectory-exports/<version> with sha256.txt, then checks the run with verify_runs. The training leaves 16 CPUs free,
# so this can run next to the following one. Run from a host with the Slurm client, at a pushed commit:
#
#   experiments/protossl-mcrnb-224px.sh [<run>...]                      both runs (or these), in this order
#   experiments/protossl-mcrnb-224px.sh <run> --resume-from <version>   continue an unfinished run
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

s() { slurm/submit.sh --parsable --kill-on-invalid-dep=yes "$@"; }
SHARED=/shared/gpudata/songs1/protossl-dino-shared
SEED=0
NODE=kg35-nvl03
FRONTAL=/shared/gpudata/songs1/protossl-rad-shared/data-manifests/mcrnb-frontal-v1
DATA="CXRPretrain:split=train:data_manifest=$FRONTAL:mimic-cxr=/opt/gpudata/cxr/mimic-cxr"
DATA+=":chexpertplus=/opt/gpudata/cxr/chexpertplus:rexgradient=/opt/gpudata/cxr/rexgradient"
DATA+=":chestx-ray14=/opt/gpudata/cxr/chestx-ray14:brax=/opt/gpudata/cxr/brax"
DINOV2=/opt/gpudata/models/dinov2/dinov2_vitb14_pretrain.pth
[ -d $FRONTAL ] || { echo "no data manifest $FRONTAL (protossl-rad experiments/data-manifests.sh)" >&2; exit 1; }

# experiments/protossl-mcrnb-short.sh's 20ep-m0.998
schedule=(optim.epochs=20 optim.warmup_epochs=1 teacher.warmup_teacher_temp_epochs=6 optim.freeze_last_layer_epochs=0.2)
recipe=(student.drop_path_rate=0.1 student.drop_path_uniform=false
  proto.projector=true proto.cls_head=false proto.patch_ibot_head=false dino.koleo_loss_weight=0
  proto.usage_temp=0.005 proto.usage_loss_weight=1 proto.n_prototypes=2000)
size=(crops.global_crops_size=224 crops.local_crops_size=98 student.pos_embed_img_size=518)
order=(b640 b1280)
declare -A name=(
  [b640]=protossl-mcrnb-frontal-20ep-m0.998-224px
  [b1280]=protossl-mcrnb-frontal-20ep-m0.996-224px-b1280
)
# iterations an epoch: ceil(622,482 / global batch)
declare -A epoch_length=([b640]=973 [b1280]=487)
declare -A change=(
  [b640]="train.batch_size_per_gpu=160 teacher.momentum_teacher=0.998"
  [b1280]="train.batch_size_per_gpu=320 teacher.momentum_teacher=0.996 proto.usage_momentum=0.98
    proto.token_koleo_tokens_per_image=4"
)

# sets overrides to a run's options: <run> <iterations an epoch>
set_overrides() {
  local changes
  read -rd '' -a changes <<<"${change[$1]}" || true
  overrides=(--config-file dinov2/configs/train/vitb14_cxr.yaml train.dataset_path=$DATA
    student.pretrained_weights=$DINOV2 train.OFFICIAL_EPOCH_LENGTH=$2 evaluation.eval_period_iterations=$((2 * $2))
    "${schedule[@]}" "${recipe[@]}" "${size[@]}" "${changes[@]}")
}

# the CPU job after a run (sent with declare -f): <experiment dir> <epochs> <iterations an epoch>
export_and_verify() {
  set -euo pipefail
  local run out epoch its=()
  run=$(realpath "$1/learn-prototypes/latest")
  out=$1/trajectory-exports/$(basename "$run")
  for ((epoch = 2; epoch <= $2; epoch += 2)); do its+=($((epoch * $3 - 1))); done
  if [[ -e $out ]]; then echo "$out exists"; else slurm/export_checkpoints.sh "$run" "$out" "${its[@]}"; fi
  python -m protossl_rad.tools.verify_runs "$run"
}

main() {
  local selected=() resume=() dep before= run t e
  while (($#)); do
    if [[ $1 == --resume-from ]]; then
      [[ $# == 2 && ${#selected[@]} == 1 ]] ||
        { echo "--resume-from <version dir> follows exactly one run" >&2; exit 1; }
      resume=("$1" "$2")
      break
    fi
    [[ -v change[$1] ]] || { echo "no run $1 (${order[*]})" >&2; exit 1; }
    selected+=("$1")
    shift
  done
  ((${#selected[@]})) || selected=("${order[@]}")

  for run in "${order[@]}"; do
    [[ " ${selected[*]} " == *" $run "* ]] || continue
    set_overrides $run ${epoch_length[$run]}
    dep=()
    [[ -z $before ]] || dep=(-d "afterany:$before")
    t=$(s -N1 --nodelist=$NODE --ntasks-per-node=4 --gres=gpu:4 --cpus-per-task=68 "${dep[@]}" -- \
      slurm/train.sh pretrain/${name[$run]} $SEED "${resume[@]}" "${overrides[@]}")
    e=$(s -d afterok:$t --nodelist=$NODE --cpus-per-task=16 --mem=64G -- \
      bash -c "$(declare -f export_and_verify); export_and_verify \"\$@\"" export-and-verify \
      $SHARED/runs/seed$SEED/pretrain/${name[$run]} 20 ${epoch_length[$run]})
    echo "$run: learn-prototypes $t${before:+ after $before}, exports and verify $e"
    before=$t
  done
}
# sourced (by a smoke test, for the options and export_and_verify): nothing is submitted
[[ ${BASH_SOURCE[0]} != "$0" ]] || main "$@"
