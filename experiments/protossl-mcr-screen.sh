#!/usr/bin/env bash
# Screen for the next ProtoSSL MCR recipe: the bank under DINOv2 projector heads, with a usage term on the bank. Each
# arm is ProtoSSL MCR's recipe (experiments/protossl-mcr.sh: 8 GPUs x 40 on 2 whole nodes, nvl03 + nvl04, so the arms
# queue one after another; its schedule, init, data mcr-v2 and seed) with drop path 0.1 linear by depth, stopped at iteration 9,209 (train.stop_iteration, the schedules
# still those of the full 76,750) so its teacher checkpoints (3,069 / 6,139 / 9,209) line up with ProtoSSL MCR's and
# the detached-bank run's, and 9,209 is also a full checkpoint the arms we extend can resume from. Each is stage
# learn-prototypes of pretrain/protossl-mcr-screen-<arm> at seed 0 (slurm/train.sh), skipped if its latest run has
# the same options, inputs and code; verify_runs then checks its export. Run from a host with the Slurm client, at a
# pushed commit. Arms:
#   projector       the bank's image-level and iBOT activations each through a DINOv2-head-shaped projector (the
#                   only DINO / iBOT losses, full gradient through the bank), no usage term (its entropies logged):
#                   does round 7's usage collapse happen at this recipe?
#   usage-0.1       projector + the usage term at weight 0.1: the proposed design
#   usage-1         projector + the usage term at weight 1 (MSN's): how much the weight matters
#   usage-0.1-heads usage-0.1 + DINOv2's CLS DINO head (CLS KoLeo) and patch iBOT head: can those heads go?
#   drop-path       ProtoSSL MCR's recipe with only drop path 0.1 added: the reference the others are read against
#
#   experiments/protossl-mcr-screen.sh                   all arms, to 9,209
#   experiments/protossl-mcr-screen.sh --extend <arm>... continue those arms' latest runs to 24,559 (past the bank's
#     dip at ~11-12k and the end of the heads' teacher temperature warmup at 23,025), on the nodes they ran on
set -euo pipefail
cd "$(dirname "$0")/.."

s() { slurm/submit.sh --parsable --kill-on-invalid-dep=yes "$@"; }
SHARED=/shared/gpudata/songs1/protossl-dino-shared
SEED=0
MCR_V2=/shared/gpudata/songs1/protossl-rad-shared/data-manifests/mcr-v2
DATA="CXRPretrain:split=train:data_manifest=$MCR_V2:mimic-cxr=/opt/gpudata/cxr/mimic-cxr"
DATA+=":chexpertplus=/opt/gpudata/cxr/chexpertplus:rexgradient=/opt/gpudata/cxr/rexgradient"
DINOV2=/opt/gpudata/models/dinov2/dinov2_vitb14_pretrain.pth
[ -d $MCR_V2 ] || { echo "no data manifest $MCR_V2 (protossl-rad experiments/data-manifests.sh)" >&2; exit 1; }

common=(student.drop_path_rate=0.1 student.drop_path_uniform=false)
SCREEN_STOP=9209 EXTEND_STOP=24559
# the usage softmax at 0.005 spreads an image over ~4 prototypes of ProtoSSL MCR's bank: near its winner, with
# gradient for the runners-up
projector=(proto.projector=true proto.cls_head=false proto.patch_ibot_head=false dino.koleo_loss_weight=0
  proto.usage_temp=0.005)
heads=(proto.cls_head=true proto.patch_ibot_head=true dino.koleo_loss_weight=0.1)
declare -A arms=(
  [projector]="${projector[*]} proto.usage_loss_weight=0"
  [usage-0.1]="${projector[*]} proto.usage_loss_weight=0.1"
  [usage-1]="${projector[*]} proto.usage_loss_weight=1"
  [usage-0.1-heads]="${projector[*]} proto.usage_loss_weight=0.1 ${heads[*]}"
  [drop-path]=""
)

extend=0
selected=(projector usage-0.1 usage-1 usage-0.1-heads drop-path)
if [[ ${1:-} == --extend ]]; then
  extend=1
  selected=("${@:2}")
  ((${#selected[@]})) || { echo "--extend needs arm names" >&2; exit 1; }
fi
for arm in "${selected[@]}"; do
  [[ -v arms[$arm] ]] || { echo "no arm $arm" >&2; exit 1; }
done

for arm in "${selected[@]}"; do
  run=pretrain/protossl-mcr-screen-$arm
  read -ra overrides <<<"${arms[$arm]}"
  where=(--nodelist=kg35-nvl03,kg35-nvl04) resume=() stop=$SCREEN_STOP
  if ((extend)); then
    # the screen run's checkpoints are rank-sharded on its nodes' local disks
    version=$(readlink -f $SHARED/runs/seed$SEED/$run/learn-prototypes/latest)
    job=${version##*-}
    nodes=$(sacct -n -X -j "$job" -o NodeList%200 | tr -d ' ')
    [[ -n $nodes ]] || { echo "$arm: no node list for job $job" >&2; exit 1; }
    where=(--nodelist="$nodes") resume=(--resume-from "$version") stop=$EXTEND_STOP
    echo "$arm: resuming $version on $nodes"
  fi
  t=$(s -N2 --ntasks-per-node=4 --gres=gpu:4 "${where[@]}" -- slurm/train.sh $run $SEED "${resume[@]}" \
    --config-file dinov2/configs/train/vitb14_cxr.yaml train.dataset_path=$DATA student.pretrained_weights=$DINOV2 \
    "${common[@]}" "${overrides[@]}" train.stop_iteration=$stop)
  v=$(s -d afterok:$t --cpus-per-task=16 --mem=64G -- python -m protossl_rad.tools.verify_runs \
    $SHARED/runs/seed$SEED/$run/learn-prototypes/latest)
  echo "$arm: learn-prototypes $t verify $v"
done
