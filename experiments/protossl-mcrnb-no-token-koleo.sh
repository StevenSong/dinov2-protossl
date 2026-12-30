#!/usr/bin/env bash
# ProtoSSL MCRNB (frontal views only, data manifest mcrnb-frontal-v1) without the token KoLeo: the 20ep-m0.998 run of
# experiments/protossl-mcrnb-short.sh with proto.token_koleo_loss_weight 0.1 -> 0 and nothing else changed. The token
# KoLeo pushes sampled patch tokens apart, those of one image too, and leaves neighboring patches unrelated; neither
# DINOv2 (KoLeo on CLS tokens only) nor SupProto has it. Does the bank keep more of its backbone without it?
#
# It was there to keep the backbone from mapping every token to one vector, so the run is gated:
#   check   the run's first 2 epochs (same schedule, 8 GPUs x 80, stopped by train.stop_iteration), as
#           pretrain/protossl-mcrnb-frontal-20ep-m0.998-no-token-koleo-check, then check_collapse on its metrics
#   full    the 20 epochs from scratch, only if the check passed, as
#           pretrain/protossl-mcrnb-frontal-20ep-m0.998-no-token-koleo; then, on rank 0's node, all teacher checkpoints
#           (iterations epoch x 973 - 1) exported to trajectory-exports/<version> with sha256.txt, verify_runs and
#           check_collapse on the whole run
#
# All on nvl01 + nvl02, as the run it is compared to. Each is stage learn-prototypes at seed 0 (slurm/train.sh), skipped
# if its latest run has the same options, inputs and code. Run from a host with the Slurm client, at a pushed commit:
#
#   experiments/protossl-mcrnb-no-token-koleo.sh                           check, then full
#   experiments/protossl-mcrnb-no-token-koleo.sh --resume-from <version>   continue an unfinished full run
set -euo pipefail
cd "$(dirname "$0")/.."

s() { slurm/submit.sh --parsable --kill-on-invalid-dep=yes "$@"; }
SHARED=/shared/gpudata/songs1/protossl-dino-shared
SEED=0
RUN=pretrain/protossl-mcrnb-frontal-20ep-m0.998-no-token-koleo
FRONTAL=/shared/gpudata/songs1/protossl-rad-shared/data-manifests/mcrnb-frontal-v1
DATA="CXRPretrain:split=train:data_manifest=$FRONTAL:mimic-cxr=/opt/gpudata/cxr/mimic-cxr"
DATA+=":chexpertplus=/opt/gpudata/cxr/chexpertplus:rexgradient=/opt/gpudata/cxr/rexgradient"
DATA+=":chestx-ray14=/opt/gpudata/cxr/chestx-ray14:brax=/opt/gpudata/cxr/brax"
DINOV2=/opt/gpudata/models/dinov2/dinov2_vitb14_pretrain.pth
[ -d $FRONTAL ] || { echo "no data manifest $FRONTAL (protossl-rad experiments/data-manifests.sh)" >&2; exit 1; }

# experiments/protossl-mcrnb-short.sh's 20ep-m0.998
schedule=(train.batch_size_per_gpu=80 train.OFFICIAL_EPOCH_LENGTH=973 evaluation.eval_period_iterations=1946
  optim.epochs=20 optim.warmup_epochs=1 teacher.warmup_teacher_temp_epochs=6 optim.freeze_last_layer_epochs=0.2
  teacher.momentum_teacher=0.998)
recipe=(student.drop_path_rate=0.1 student.drop_path_uniform=false
  proto.projector=true proto.cls_head=false proto.patch_ibot_head=false dino.koleo_loss_weight=0
  proto.usage_temp=0.005 proto.usage_loss_weight=1 proto.n_prototypes=2000)
change=(proto.token_koleo_loss_weight=0)

# the jobs' functions (sent with declare -f). <experiment dir>: fails if its latest run's teacher collapsed, by the means
# of its last 100 iterations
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

train() { # <run> <slurm/train.sh's --resume-from and overrides after the recipe's>, with its sbatch options in dep
  local run=$1 resume=()
  shift
  if [[ ${1:-} == --resume-from ]]; then resume=("$1" "$2"); shift 2; fi
  s -N2 --nodelist=kg35-nvl01,kg35-nvl02 --ntasks-per-node=4 --gres=gpu:4 --cpus-per-task=68 "${dep[@]}" -- \
    slurm/train.sh $run $SEED "${resume[@]}" \
    --config-file dinov2/configs/train/vitb14_cxr.yaml train.dataset_path=$DATA student.pretrained_weights=$DINOV2 \
    "${schedule[@]}" "${recipe[@]}" "${change[@]}" "$@"
}
after() { # <training job> <function> <its arguments>: a CPU job on rank 0's node, after the training succeeded
  local job=$1 f=$2
  shift 2
  s -d afterok:$job --nodelist=kg35-nvl01 --cpus-per-task=16 --mem=64G -- \
    bash -c "$(declare -f check_collapse export_and_verify); $f \"\$@\"" $f "$@"
}

dep=() resume=()
if (($#)); then
  [[ $# == 2 && $1 == --resume-from ]] || { echo "usage: $0 [--resume-from <version dir>]" >&2; exit 1; }
  resume=("$@")
else
  c=$(train $RUN-check train.stop_iteration=1945)
  g=$(after $c check_collapse $SHARED/runs/seed$SEED/$RUN-check)
  echo "check: learn-prototypes $c, collapse check $g"
  dep=(-d "afterok:$g")
fi
t=$(train $RUN "${resume[@]}")
e=$(after $t export_and_verify $SHARED/runs/seed$SEED/$RUN 20)
echo "full: learn-prototypes $t${g:+ after $g}, exports and verify $e"
