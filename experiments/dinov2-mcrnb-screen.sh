#!/usr/bin/env bash
# DINOv2 MCRNB screen (handoff thread 2026-12-20-dinov2-mcrnb-control 06, user go in 07, 2026-12-22): which of our
# settings that differ from RAD-DINO's makes the DINO head lose finding structure, without the bank. Each arm is DINOv2
# MCRNB-all's v1-34054 (experiments/dinov2-mcrnb.sh: DINOv2's heads at 16,384 outputs, CLS KoLeo 0.1, teacher
# temperature 0.04 -> 0.07 over 30 epochs, drop path 0.1 linear by depth, 8 GPUs x 80 = 640, lr warmup 5 epochs, its
# crops and view pipeline, per-source Sinkhorn-Knopp) on frontal views only, mcrnb-frontal-v1 (622,482 training
# images; user 2026-12-21), with one change:
#   base       none: frontal-only on its own, the reference the others are read against
#   centering  train.centering=centering, DINO's softmax centering (RAD-DINO's): the per-source equal-usage prior
#   momentum   teacher.momentum_teacher 0.992 -> 0.998 (final still 1): a teacher window of ~320k images, not ~80k
#              (0.992^(1/4), RAD-DINO's at 2,560 per batch)
#   lr         optim.base_lr 1e-3 -> 5e-4 (peak 7.9e-4 -> 4.0e-4): how far the backbone drifts per image
# The schedule is the full 100 epochs of 973 iterations (ceil(622,482 / 640)), stopped at epoch 20 (train.stop_iteration
# 19,459), so the lr sits at its peak from epoch 5 to 20 as where v1-34054's head lost findings, epoch for epoch, and
# a winning arm can resume into its full run (from the full checkpoint train.py saves at the stop). A teacher
# checkpoint (with the heads) every 2 epochs (1,945 ... 19,459) for the trajectory exports, and train.head_usage logs
# per epoch how many head outputs win and how much the winner gives away the source (head_usage.json).
#
# Two waves of two 2-node jobs: base on nvl01 + nvl02 and centering on nvl03 + nvl04, then momentum and lr on the
# same pairs once those succeed. An arm's checkpoints stay on its nodes' local disks, so its resume (slurm/train.sh
# --resume-from) must run there: the pair is fixed per arm. Each is stage learn-backbone of
# pretrain/dinov2-mcrnb-screen-<arm> at seed 0 (slurm/train.sh), skipped if its latest run has the same options,
# inputs and code.
#
# First, on each node of the arms' pairs, a CPU job checks that node's image cache of mcrnb-frontal-v1
# (protossl_rad.tools.check_cxr_cache: complete, no partial files, a sample equal to a fresh preprocess) and that its
# digests equal nvl03's (checked 2026-12-22 from the dev container: BRAX had never trained on nvl01 / nvl02). An arm
# starts only once both of its nodes pass. Run from a host with the Slurm client, at a pushed commit:
#
#   experiments/dinov2-mcrnb-screen.sh [<arm>...]                    all arms (or these), in their waves
#   experiments/dinov2-mcrnb-screen.sh <arm> --resume-from <version>  continue an unfinished run of the arm
set -euo pipefail
cd "$(dirname "$0")/.."

s() { slurm/submit.sh --parsable --kill-on-invalid-dep=yes "$@"; }
SEED=0
FRONTAL=/shared/gpudata/songs1/protossl-rad-shared/data-manifests/mcrnb-frontal-v1
DATA="CXRPretrain:split=train:data_manifest=$FRONTAL:mimic-cxr=/opt/gpudata/cxr/mimic-cxr"
DATA+=":chexpertplus=/opt/gpudata/cxr/chexpertplus:rexgradient=/opt/gpudata/cxr/rexgradient"
DATA+=":chestx-ray14=/opt/gpudata/cxr/chestx-ray14:brax=/opt/gpudata/cxr/brax"
DINOV2=/opt/gpudata/models/dinov2/dinov2_vitb14_pretrain.pth
[ -d $FRONTAL ] || { echo "no data manifest $FRONTAL (protossl-rad experiments/data-manifests.sh)" >&2; exit 1; }

# experiments/dinov2-mcrnb.sh's, at 973 iterations per epoch
schedule=(train.batch_size_per_gpu=80 train.OFFICIAL_EPOCH_LENGTH=973 optim.epochs=100 optim.warmup_epochs=5
  teacher.warmup_teacher_temp_epochs=30 evaluation.eval_period_iterations=1946 train.stop_iteration=19459)
recipe=(student.drop_path_rate=0.1 student.drop_path_uniform=false
  proto.projector=true proto.cls_head=false proto.patch_ibot_head=false
  proto.usage_temp=0.005 proto.usage_loss_weight=1 proto.n_prototypes=2000)
objective=(proto.enabled=false dino.koleo_loss_weight=0.1 teacher.warmup_teacher_temp=0.04 teacher.teacher_temp=0.07)
logging=(train.head_usage=true)

# nvl03's cache of mcrnb-frontal-v1 (check_cxr_cache all OK, 2026-12-22): digests of the manifest's cached images'
# paths and sizes
CACHE_DIGESTS="brax=472385b12a9b686281fbdc7319cd2f2a chestx-ray14=971fdece3e42576aa3ff0f65ede97668
chexpertplus=4a03759154e5e9d6dd7608a36d7530b8 mimic-cxr=79670800604b547ee2618750b21131e0
rexgradient=d828531925eae4bbafe847d5844ce58e"
cache_args=(--data-manifest $FRONTAL --dataset mimic-cxr /opt/gpudata/cxr/mimic-cxr
  --dataset chexpertplus /opt/gpudata/cxr/chexpertplus --dataset rexgradient /opt/gpudata/cxr/rexgradient
  --dataset chestx-ray14 /opt/gpudata/cxr/chestx-ray14 --dataset brax /opt/gpudata/cxr/brax --num-workers 16)
# the check job (sent with declare -f): the check, which fails on an incomplete or stale cache, then its digests
# against the expected ones ($1); its stdout has a "<dataset> (<root>)" and a "  digest <md5>" line per dataset
check_cache() {
  set -euo pipefail
  local expected out got
  expected=$(tr -s ' \n' '\n' <<<"$1" | sort)
  shift
  out=$(python -m protossl_rad.tools.check_cxr_cache "$@" | tee /dev/stderr)
  got=$(sed -nE 's/^([a-z0-9-]+) \(\/.*\)$/\1/p; s/^  digest ([0-9a-f]+)$/\1/p' <<<"$out" | paste -d= - - | sort)
  if [[ $got != "$expected" ]]; then
    echo "$(hostname): cache digests differ from nvl03's" >&2
    diff <(echo "$expected") <(echo "$got") >&2 || true
    return 1
  fi
  echo "$(hostname): cache digests equal nvl03's"
}

declare -A change=(
  [base]=""
  [centering]="train.centering=centering"
  [momentum]="teacher.momentum_teacher=0.998"
  [lr]="optim.base_lr=5e-4"
)
declare -A nodes=([base]=kg35-nvl01,kg35-nvl02 [centering]=kg35-nvl03,kg35-nvl04
  [momentum]=kg35-nvl01,kg35-nvl02 [lr]=kg35-nvl03,kg35-nvl04)
declare -A after=([momentum]=base [lr]=centering)  # wave 2 follows wave 1 on the same pair

selected=(base centering momentum lr) resume=()
if (($#)); then
  selected=()
  while (($#)); do
    if [[ $1 == --resume-from ]]; then
      [[ $# == 2 && ${#selected[@]} == 1 ]] || { echo "--resume-from <version dir> follows exactly one arm" >&2; exit 1; }
      resume=("$1" "$2")
      break
    fi
    selected+=("$1")
    shift
  done
fi
for arm in "${selected[@]}"; do
  [[ -v change[$arm] ]] || { echo "no arm $arm (base, centering, momentum, lr)" >&2; exit 1; }
done

declare -A check=()
for arm in "${selected[@]}"; do
  for node in ${nodes[$arm]//,/ }; do
    [[ -v check[$node] ]] && continue
    check[$node]=$(s --nodelist=$node --cpus-per-task=32 --mem=64G -- \
      bash -c "$(declare -f check_cache); check_cache \"\$@\"" check-cache "$CACHE_DIGESTS" "${cache_args[@]}")
    echo "$node: cache check ${check[$node]}"
  done
done

declare -A job=()
for arm in base centering momentum lr; do
  [[ " ${selected[*]} " == *" $arm "* ]] || continue
  read -ra overrides <<<"${change[$arm]}"
  waits=()
  for node in ${nodes[$arm]//,/ }; do waits+=("${check[$node]}"); done
  if [[ -v after[$arm] && -v job[${after[$arm]}] ]]; then waits+=("${job[${after[$arm]}]}"); fi
  dep=(-d "afterok:$(IFS=:; echo "${waits[*]}")")
  job[$arm]=$(s -N2 --nodelist=${nodes[$arm]} --ntasks-per-node=4 --gres=gpu:4 "${dep[@]}" -- \
    slurm/train.sh pretrain/dinov2-mcrnb-screen-$arm $SEED "${resume[@]}" \
    --config-file dinov2/configs/train/vitb14_cxr.yaml train.dataset_path=$DATA student.pretrained_weights=$DINOV2 \
    "${schedule[@]}" "${recipe[@]}" "${objective[@]}" "${logging[@]}" "${overrides[@]}")
  echo "$arm: learn-backbone ${job[$arm]} on ${nodes[$arm]} after ${dep[1]}"
done
