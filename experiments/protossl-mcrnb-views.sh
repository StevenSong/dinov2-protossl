#!/usr/bin/env bash
# ProtoSSL MCRNB (frontal views only, data manifest mcrnb-frontal-v1) with other views: the run of
# experiments/protossl-mcrnb-no-token-koleo.sh (v1-34118), two runs one after another, one change each:
#   style-aug          every crop gets a random monotone tone curve and random gains on its spatial frequencies (p=0.8
#                      each), the two properties that carry most of what the bank reads about the scanner; brightness /
#                      contrast jitter can't change either. at these strengths two views of an image differ by about as
#                      much as the average images of two scanners. does the bank read the scanner less, at the same
#                      findings?
#   global-scale-0.8   global crops cover 80 to 100 % of the image, not 50 to 100 %: both show a costophrenic angle in
#                      88 % of the images instead of 28 %, an apex in 96 % instead of 54 %. do findings at the edges of
#                      the lungs gain? (local crops can't do this: one that spans 60 % of a side reaches one border or
#                      the other)
#
# All on nvl01 + nvl02, as the run they are compared to. global-scale-0.8 starts when style-aug ends, also if that
# failed. Each is stage learn-prototypes at seed 0 (slurm/train.sh), published as
# pretrain/protossl-mcrnb-frontal-20ep-m0.998-no-token-koleo-<run>, and skipped if its latest run has the same options,
# inputs and code. After a run succeeds, a CPU job on rank 0's node exports its teacher checkpoints of every 2nd epoch
# (iterations epoch x 973 - 1, the last one the run's own final) to trajectory-exports/<version> with sha256.txt, then
# runs verify_runs and check_collapse. The training leaves 16 CPUs free, so this can run next to the following one. Run
# from a host with the Slurm client, at a pushed commit:
#
#   experiments/protossl-mcrnb-views.sh [<run>...]                      both runs (or these), in this order
#   experiments/protossl-mcrnb-views.sh <run> --resume-from <version>   continue an unfinished run
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

s() { slurm/submit.sh --parsable --kill-on-invalid-dep=yes "$@"; }
SHARED=/shared/gpudata/songs1/protossl-dino-shared
SEED=0
FRONTAL=/shared/gpudata/songs1/protossl-rad-shared/data-manifests/mcrnb-frontal-v1
DATA="CXRPretrain:split=train:data_manifest=$FRONTAL:mimic-cxr=/opt/gpudata/cxr/mimic-cxr"
DATA+=":chexpertplus=/opt/gpudata/cxr/chexpertplus:rexgradient=/opt/gpudata/cxr/rexgradient"
DATA+=":chestx-ray14=/opt/gpudata/cxr/chestx-ray14:brax=/opt/gpudata/cxr/brax"
DINOV2=/opt/gpudata/models/dinov2/dinov2_vitb14_pretrain.pth
[ -d $FRONTAL ] || { echo "no data manifest $FRONTAL (protossl-rad experiments/data-manifests.sh)" >&2; exit 1; }

# experiments/protossl-mcrnb-no-token-koleo.sh's
schedule=(train.batch_size_per_gpu=80 train.OFFICIAL_EPOCH_LENGTH=973 evaluation.eval_period_iterations=1946
  optim.epochs=20 optim.warmup_epochs=1 teacher.warmup_teacher_temp_epochs=6 optim.freeze_last_layer_epochs=0.2
  teacher.momentum_teacher=0.998)
recipe=(student.drop_path_rate=0.1 student.drop_path_uniform=false
  proto.projector=true proto.cls_head=false proto.patch_ibot_head=false dino.koleo_loss_weight=0
  proto.usage_temp=0.005 proto.usage_loss_weight=1 proto.n_prototypes=2000 proto.token_koleo_loss_weight=0)
order=(style-aug global-scale-0.8)
declare -A change=(
  [style-aug]="train.cxr_tone_curve_sd=0.4 train.cxr_spectrum_sd=0.3"
  [global-scale-0.8]="crops.global_crops_scale=[0.8,1.0]"
)

# sets overrides to a run's options: <run>
set_overrides() {
  local changes
  read -ra changes <<<"${change[$1]}"
  overrides=(--config-file dinov2/configs/train/vitb14_cxr.yaml train.dataset_path=$DATA
    student.pretrained_weights=$DINOV2 "${schedule[@]}" "${recipe[@]}" "${changes[@]}")
}

# the CPU job's functions (sent with declare -f). <experiment dir>: fails if its latest run's teacher collapsed, by the
# means of its last 100 iterations
check_collapse() {
  python - "$(realpath "$1/learn-prototypes/latest")/training_metrics.json" <<'PY'
import json
import math
import sys

# metric: (limit, which side of it is a collapse, what it says)
LIMITS = {
    # RAD-DINO's, the bank-free runs' and the ImageNet init's are 0.7 to 0.8
    "diag_token_alignment": (0.95, ">", "an image's patch tokens point one way"),
    # ln(16384) = 9.7 when every target is uniform
    "diag_teacher_entropy": (9.2, ">", "the image targets are uniform"),
    "diag_bank_batch_winners": (5, "<", "the batch's crops share a few prototypes"),
}
rows = [json.loads(line) for line in open(sys.argv[1])]
print("iteration".rjust(10), *(k.removeprefix("diag_").rjust(20) for k in LIMITS))
for r in rows[:: max(1, len(rows) // 20)] + rows[-1:]:
    print(f"{r['iteration']:10d}", *(f"{r[k]:20.3f}" for k in LIMITS))
last = [r for r in rows if r["iteration"] > rows[-1]["iteration"] - 100]
failed = False
for k, (limit, side, meaning) in LIMITS.items():
    mean = sum(r[k] for r in last) / len(last)
    bad = not math.isfinite(mean) or (mean > limit if side == ">" else mean < limit)
    failed |= bad
    print(f"{k} {mean:.3f}: {f'COLLAPSED ({side} {limit}), {meaning}' if bad else f'ok (collapse {side} {limit})'}")
sys.exit(failed)
PY
}
# <experiment dir> <epochs>
export_and_verify() {
  set -euo pipefail
  local run out epoch its=()
  run=$(realpath "$1/learn-prototypes/latest")
  out=$1/trajectory-exports/$(basename "$run")
  for ((epoch = 2; epoch <= $2; epoch += 2)); do its+=($((epoch * 973 - 1))); done
  if [[ -e $out ]]; then echo "$out exists"; else slurm/export_checkpoints.sh "$run" "$out" "${its[@]}"; fi
  python -m protossl_rad.tools.verify_runs "$run"
  check_collapse "$1"
}

main() {
  local selected=() resume=() dep before= run name t e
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
    set_overrides $run
    name=pretrain/protossl-mcrnb-frontal-20ep-m0.998-no-token-koleo-$run
    dep=()
    [[ -z $before ]] || dep=(-d "afterany:$before")
    t=$(s -N2 --nodelist=kg35-nvl01,kg35-nvl02 --ntasks-per-node=4 --gres=gpu:4 --cpus-per-task=68 "${dep[@]}" -- \
      slurm/train.sh $name $SEED "${resume[@]}" "${overrides[@]}")
    e=$(s -d afterok:$t --nodelist=kg35-nvl01 --cpus-per-task=16 --mem=64G -- \
      bash -c "$(declare -f check_collapse export_and_verify); export_and_verify \"\$@\"" export-and-verify \
      $SHARED/runs/seed$SEED/$name 20)
    echo "$run: learn-prototypes $t${before:+ after $before}, exports and verify $e"
    before=$t
  done
}
# sourced (by a smoke test, for the options): nothing is submitted
[[ ${BASH_SOURCE[0]} != "$0" ]] || main "$@"
