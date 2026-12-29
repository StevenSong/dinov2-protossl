#!/usr/bin/env bash
# ProtoSSL MCRNB (frontal views only, data manifest mcrnb-frontal-v1, 622,482 training images) with complete short
# schedules (handoff thread 2026-12-20-dinov2-mcrnb-control 09, user go 2026-12-29): does a slower teacher keep the
# bank's finding prototypes, and does it do more than train less. Three runs, one after another:
#   20ep-m0.992   20 epochs, teacher.momentum_teacher 0.992 (ProtoSSL MCRNB-all's): the reference
#   20ep-m0.998   20 epochs, 0.998
#   10ep-m0.992   10 epochs, 0.992: the control for "0.998 only trains less"
# Everything else is ProtoSSL MCRNB-all's v2-33744 (experiments/protossl-mcrnb.sh: 8 GPUs x 80 = 640, peak lr 7.9e-4,
# 2,000 prototypes, both projectors, usage term at weight 1), with its schedule shrunk as a whole: lr, weight decay and
# teacher momentum reach their end values at the last iteration, and what that run did over a share of its 100 epochs
# takes the same share here:
#   optim.warmup_epochs                  5%   1 / 0.5 epochs
#   teacher.warmup_teacher_temp_epochs   30%  6 / 3    the projectors' teacher temperature, 0.04 -> 0.07
#   optim.freeze_last_layer_epochs       1%   0.2 / 0.1    the bank and the projectors' last layers
# An epoch is ceil(622,482 / 640) = 973 iterations; a teacher checkpoint every 2 epochs.
#
# All on nvl01 + nvl02, whose image caches of the manifest experiments/dinov2-mcrnb-screen.sh checked. Each run starts
# when the one before ends, also if that failed. Each is stage learn-prototypes of pretrain/protossl-mcrnb-frontal-<run>
# at seed 0 (slurm/train.sh), skipped if its latest run has the same options, inputs and code. After a run succeeds, a
# CPU job on nvl01 (rank 0's node, which has the teacher checkpoints) exports all of them (iterations epoch x 973 - 1,
# the last one the run's own final) to trajectory-exports/<version> with sha256.txt, then checks the run with
# verify_runs. The training leaves 16 CPUs per node free so this can run next to the following one. Run from a host with
# the Slurm client, at a pushed commit:
#
#   experiments/protossl-mcrnb-short.sh [<run>...]                    all runs (or these), in this order
#   experiments/protossl-mcrnb-short.sh <run> --resume-from <version>  continue an unfinished run
set -euo pipefail
cd "$(dirname "$0")/.."

s() { slurm/submit.sh --parsable --kill-on-invalid-dep=yes "$@"; }
SHARED=/shared/gpudata/songs1/protossl-dino-shared
SEED=0
FRONTAL=/shared/gpudata/songs1/protossl-rad-shared/data-manifests/mcrnb-frontal-v1
DATA="CXRPretrain:split=train:data_manifest=$FRONTAL:mimic-cxr=/opt/gpudata/cxr/mimic-cxr"
DATA+=":chexpertplus=/opt/gpudata/cxr/chexpertplus:rexgradient=/opt/gpudata/cxr/rexgradient"
DATA+=":chestx-ray14=/opt/gpudata/cxr/chestx-ray14:brax=/opt/gpudata/cxr/brax"
DINOV2=/opt/gpudata/models/dinov2/dinov2_vitb14_pretrain.pth
[ -d $FRONTAL ] || { echo "no data manifest $FRONTAL (protossl-rad experiments/data-manifests.sh)" >&2; exit 1; }

schedule=(train.batch_size_per_gpu=80 train.OFFICIAL_EPOCH_LENGTH=973 evaluation.eval_period_iterations=1946)
# experiments/protossl-mcrnb.sh's
recipe=(student.drop_path_rate=0.1 student.drop_path_uniform=false
  proto.projector=true proto.cls_head=false proto.patch_ibot_head=false dino.koleo_loss_weight=0
  proto.usage_temp=0.005 proto.usage_loss_weight=1 proto.n_prototypes=2000)
epochs20="optim.epochs=20 optim.warmup_epochs=1 teacher.warmup_teacher_temp_epochs=6 optim.freeze_last_layer_epochs=0.2"
epochs10="optim.epochs=10 optim.warmup_epochs=0.5 teacher.warmup_teacher_temp_epochs=3 optim.freeze_last_layer_epochs=0.1"
order=(20ep-m0.992 20ep-m0.998 10ep-m0.992)
declare -A change=(
  [20ep-m0.992]="$epochs20 teacher.momentum_teacher=0.992"
  [20ep-m0.998]="$epochs20 teacher.momentum_teacher=0.998"
  [10ep-m0.992]="$epochs10 teacher.momentum_teacher=0.992"
)

# the CPU job after a run (sent with declare -f): <experiment dir> <epochs>
export_and_verify() {
  set -euo pipefail
  local run out epoch its=()
  run=$(realpath "$1/learn-prototypes/latest")
  out=$1/trajectory-exports/$(basename "$run")
  for ((epoch = 2; epoch <= $2; epoch += 2)); do its+=($((epoch * 973 - 1))); done
  if [[ -e $out ]]; then echo "$out exists"; else slurm/export_checkpoints.sh "$run" "$out" "${its[@]}"; fi
  python -m protossl_rad.tools.verify_runs "$run"
}

selected=() resume=()
while (($#)); do
  if [[ $1 == --resume-from ]]; then
    [[ $# == 2 && ${#selected[@]} == 1 ]] || { echo "--resume-from <version dir> follows exactly one run" >&2; exit 1; }
    resume=("$1" "$2")
    break
  fi
  [[ -v change[$1] ]] || { echo "no run $1 (${order[*]})" >&2; exit 1; }
  selected+=("$1")
  shift
done
((${#selected[@]})) || selected=("${order[@]}")

before=
for run in "${order[@]}"; do
  [[ " ${selected[*]} " == *" $run "* ]] || continue
  read -ra overrides <<<"${change[$run]}"
  dep=()
  [[ -z $before ]] || dep=(-d "afterany:$before")
  t=$(s -N2 --nodelist=kg35-nvl01,kg35-nvl02 --ntasks-per-node=4 --gres=gpu:4 --cpus-per-task=68 "${dep[@]}" -- \
    slurm/train.sh pretrain/protossl-mcrnb-frontal-$run $SEED "${resume[@]}" \
    --config-file dinov2/configs/train/vitb14_cxr.yaml train.dataset_path=$DATA student.pretrained_weights=$DINOV2 \
    "${schedule[@]}" "${recipe[@]}" "${overrides[@]}")
  e=$(s -d afterok:$t --nodelist=kg35-nvl01 --cpus-per-task=16 --mem=64G -- \
    bash -c "$(declare -f export_and_verify); export_and_verify \"\$@\"" export-and-verify \
    $SHARED/runs/seed$SEED/pretrain/protossl-mcrnb-frontal-$run ${run%%ep*})
  echo "$run: learn-prototypes $t${before:+ after $before}, exports and verify $e"
  before=$t
done
