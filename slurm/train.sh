#!/usr/bin/env bash
# ProtoSSL MCR pretraining with dinov2/train/train.py, one srun task per GPU of the job, as stage learn-prototypes of
# <dataset>/<experiment> at <seed> (dinov2.train.stage_run on protossl_rad.tools.stage_runs; experiments/ submits
# it), or as stage learn-backbone for a run without the prototype bank (proto.enabled false, DINOv2's own heads). Run
# it through slurm/submit.sh:
#
#   8 GPUs x 40 = the config's global batch of 320, on 2 whole nodes (both rails, see below):
#     slurm/submit.sh -N2 --ntasks-per-node=4 --gres=gpu:4 -- slurm/train.sh pretrain/protossl-mcr 0 \
#       --config-file dinov2/configs/train/vitb14_cxr.yaml <key=value overrides...>
#   or on 4 nodes on one rail:
#     slurm/submit.sh -N4 --ntasks-per-node=2 --gres=gpu:h200_rail0:2 -- slurm/train.sh ...
#   1 whole node, 4 GPUs (with train.batch_size_per_gpu=80 for the same global batch):
#     slurm/submit.sh -N1 --ntasks-per-node=4 --gres=gpu:4 -- slurm/train.sh ...
#
# The rails aren't routed to each other, and NCCL rings that cross between nodes from one
# rail to the other hang. On one rail (pick it by hand: scontrol show node -> GresUsed), NCCL
# is limited to that rail's NIC. On whole nodes (an even count), NCCL uses rings only and
# every other node lists its GPUs in reverse, so each inter-node hop stays on one rail; this
# needs NCCL >= 2.30.7 (pinned in pyproject.toml), older NCCL still builds cross-rail rings
# (NVIDIA/nccl#2345). A hung collective aborts
# the job after torch's NCCL timeout (10 min). Single-node jobs need no network.
# Global batch = GPUs x train.batch_size_per_gpu; the config's schedule assumes 320, so override
# it with other GPU counts (see the config).
#
# <seed> is train.seed. The stage's run dir is
# PROTOSSL_DINO_SHARED_ROOT/runs/seed<seed>/<dataset>/<experiment>/<stage>/: if its latest run has the same
# options (the resolved config, the GPU count), inputs (the weights, the data manifest) and code, the job only prints
# SKIP. Otherwise output_dir is node-local, ~/protossl-dino-run/staging/<job-id>/<stage>/ on every node
# (FSDP checkpoints are rank-sharded). When the job ends, rank 0's node publishes, read-only, to the run dir's
# v<N>-<job-id>/: the config, metrics (with train.head_usage, also head_usage.json) and data record, also when
# training fails. Only after training succeeds: the last teacher checkpoint (with the heads) as teacher_checkpoint.pth
# and its export, protossl_export.pth
# (learn-prototypes: dinov2/train/export_protossl.py) or backbone.pth (learn-backbone: dinov2/train/export_backbone.py,
# the teacher backbone as a plain state dict); then it checks that training used the recorded config, writes run.json
# and points latest there.
#
# --resume-from <version dir>: continue a run of this stage that stopped earlier, with the same options otherwise,
# inputs and code (stage_run checks): one that finished at an earlier train.stop_iteration, or one that didn't finish
# (cancelled or failed; resubmit with the same options), from its last checkpoint. Every node starts from a copy of
# that job's node-local output dir, taken back to that checkpoint, so the job must run on the same nodes (--nodelist),
# which hold its ranks' checkpoints; the earlier job must have ended (on whole nodes, Slurm won't start this one
# before).
set -euo pipefail

[[ -n ${SLURM_JOB_ID:-} && -n ${PROTOSSL_DINO_COMMIT:-} ]] ||
  { echo "run through slurm/submit.sh (needs a Slurm job and slurm/job.sh's env)" >&2; exit 1; }
usage="usage: slurm/train.sh <dataset>/<experiment> <seed> [--resume-from <version dir>] --config-file <yaml> \
  [key=value ...] (overrides without train.seed and train.output_dir)"
(($# >= 4)) || { echo "$usage" >&2; exit 1; }
run=$1 seed=$2
shift 2
resume=()
if [[ $1 == --resume-from ]]; then
  [[ -f ${2:-}/run.json || -f ${2:-}/.run.json.pending ]] ||
    { echo "--resume-from needs a version dir of this stage's runs, got ${2:-}" >&2; exit 1; }
  resume=(--resume-from "$2")
  shift 2
fi
(($# >= 2)) || { echo "$usage" >&2; exit 1; }
[[ $run =~ ^[a-z0-9.-]+/[a-z0-9.-]+$ ]] || { echo "bad <dataset>/<experiment> $run" >&2; exit 1; }
[[ $seed =~ ^[0-9]+$ ]] || { echo "bad seed $seed" >&2; exit 1; }
[[ $1 == --config-file && -n $2 ]] || { echo "$usage" >&2; exit 1; }
for a in "${@:3}"; do
  [[ $a =~ ^[A-Za-z0-9_.]+= && $a != train.seed=* && $a != train.output_dir=* ]] ||
    { echo "$usage (got $a)" >&2; exit 1; }
done
args=("$@" "train.seed=$seed")

root=${PROTOSSL_DINO_RUN_ROOT:-$HOME/protossl-dino-run}
shared=${PROTOSSL_DINO_SHARED_ROOT:-/shared/gpudata/songs1/protossl-dino-shared}
nodes=$SLURM_JOB_NUM_NODES

# One task per GPU, the same count on every node.
[[ $SLURM_TASKS_PER_NODE =~ ^([0-9]+)(\(x[0-9]+\))?$ ]] ||
  { echo "uneven tasks per node ($SLURM_TASKS_PER_NODE); use --ntasks-per-node" >&2; exit 1; }
tasks_per_node=${BASH_REMATCH[1]}
gpus_per_node=${SLURM_GPUS_ON_NODE:-0}
((tasks_per_node == gpus_per_node)) ||
  { echo "need one task per GPU: $tasks_per_node tasks, $gpus_per_node GPUs per node" >&2; exit 1; }
((SLURM_NTASKS <= 8)) || { echo "at most 8 GPUs per job (cluster policy)" >&2; exit 1; }

# the stage (learn-prototypes or learn-backbone) follows from the config: dest is <run dir>/<stage>/<version>
res=$(python -m dinov2.train.stage_run begin "$shared/runs/seed$seed/$run" \
  --world-size "$SLURM_NTASKS" "${resume[@]}" "${args[@]}" | tail -n 1)
read -r action dest resume_job <<<"$res"
stage=$(basename "$(dirname "$dest")")
if [[ $action == skip ]]; then
  echo "$stage: SKIP, $dest ran with these options, inputs and code"
  exit 0
fi
[[ $action == run && -d $dest ]] || { echo "unexpected stage_run begin output: $res" >&2; exit 1; }
case $stage in
  learn-prototypes) export_name=protossl_export.pth ;;
  learn-backbone) export_name=backbone.pth ;;
  *) echo "unexpected stage $stage in stage_run begin output: $res" >&2; exit 1 ;;
esac
out=$root/staging/$SLURM_JOB_ID/$stage
echo "$stage: publishing to $dest"

publish() { # src, name: one read-only copy, visible only once complete
  cp "$1" "$dest/.$2.tmp"
  chmod a-w "$dest/.$2.tmp"
  mv "$dest/.$2.tmp" "$dest/$2"
  echo "published $dest/$2"
}
# Also when training fails: what there is of the config, metrics and data record. Only a run that succeeded is
# finished: run.json, and latest points at it.
publish_run() {
  local rc=$? f
  for f in config.yaml training_metrics.json head_usage.json data_manifest.json; do
    if [[ -f $out/$f ]]; then publish "$out/$f" "$f" || rc=1; fi
  done
  if ((rc == 0)); then python -m protossl_rad.tools.stage_runs finish "$dest" || rc=$?; fi
  exit "$rc"
}
trap publish_run EXIT

# Rail GRES types (gres.conf) -> that rail's RoCE NIC (the OOB NIC must never carry NCCL).
declare -A rail_nic=([h200_rail0]=rocep80s0 [h200_rail1]=rocep203s0)
reverse_odd_nodes=0
if ((nodes > 1)); then
  # The GRES as requested, e.g. gres/gpu:h200_rail0:2 (untyped: gres/gpu:4).
  tres=$(scontrol show job "$SLURM_JOB_ID" | grep -o 'TresPerNode=[^ ]*' | cut -d= -f2)
  if [[ $tres =~ gres/gpu:(h200_rail[01]):2$ ]]; then
    nics=${rail_nic[${BASH_REMATCH[1]}]}
    echo "rail ${BASH_REMATCH[1]}"
  elif [[ $tres =~ gres/gpu:4$ ]] && ((nodes % 2 == 0)); then
    nics=${rail_nic[h200_rail0]},${rail_nic[h200_rail1]}
    export NCCL_ALGO=Ring
    reverse_odd_nodes=1
    echo "whole nodes on both rails: NCCL_ALGO=Ring, GPUs reversed on odd nodes"
  else
    echo "multi-node needs --gres=gpu:h200_rail0:2 (or rail1), or --gres=gpu:4 on an even number of" \
      "nodes; got $tres on $nodes nodes: cross-rail rings hang" >&2
    exit 1
  fi
  IFS=, read -ra nic_list <<<"$nics"
  for nic in "${nic_list[@]}"; do
    [[ -e /sys/class/infiniband/$nic ]] || { echo "no NIC $nic on $(hostname)" >&2; exit 1; }
  done
  export NCCL_IB_HCA="=$nics" # exact match: only these NICs
  echo "NCCL_IB_HCA=$NCCL_IB_HCA"
fi
# A hung collective tears the process down after the NCCL timeout, and srun then the job,
# instead of holding the GPUs (no time limits here).
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
echo "$SLURM_NTASKS GPUs on $nodes node(s), output_dir $out on each node"

# One torch thread per physical core of the task's CPU share.
export OMP_NUM_THREADS=$((SLURM_CPUS_PER_TASK / 2)) OPENBLAS_NUM_THREADS=$((SLURM_CPUS_PER_TASK / 2))
# CUDA device indices = nvidia-smi indices = Slurm's CUDA_VISIBLE_DEVICES (PCI bus order).
export CUDA_DEVICE_ORDER=PCI_BUS_ID

# Runs as each srun task. DINOv2 takes rank/world size from SLURM_* and uses CUDA device
# SLURM_LOCALID among the node's visible GPUs; the task is pinned to that GPU's socket.
train_task() {
  local out=$1 reverse=$2 resume_iteration=$3
  shift 3
  local gpus idx bus first pkg cpus i
  IFS=, read -ra gpus <<<"$CUDA_VISIBLE_DEVICES"
  if ((reverse && SLURM_NODEID % 2)); then
    # the node's GPUs in reverse order (see the multi-node block above)
    local reversed=()
    for ((i = ${#gpus[@]} - 1; i >= 0; i--)); do reversed+=("${gpus[i]}"); done
    gpus=("${reversed[@]}")
    CUDA_VISIBLE_DEVICES=$(IFS=,; echo "${gpus[*]}")
    export CUDA_VISIBLE_DEVICES
  fi
  idx=${gpus[$SLURM_LOCALID]}
  bus=$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader -i "$idx") # 00000000:1B:00.0
  bus=${bus,,}
  bus=${bus#0000} # sysfs has a 4-digit domain
  first=$(cut -d, -f1 "/sys/bus/pci/devices/$bus/local_cpulist" | cut -d- -f1)
  pkg=$(cat "/sys/devices/system/cpu/cpu$first/topology/physical_package_id")
  cpus=$(grep -lx "$pkg" /sys/devices/system/cpu/cpu[0-9]*/topology/physical_package_id |
    sed -E 's|.*/cpu([0-9]+)/.*|\1|' | sort -n | paste -sd,)
  echo "$(hostname) rank $SLURM_PROCID: GPU $idx ($bus), socket $pkg, CUDA_VISIBLE_DEVICES $CUDA_VISIBLE_DEVICES"
  mkdir -p "$out"
  # train.py would silently start over without this rank's checkpoint (another node order than the resumed job's), or
  # mix iterations if it resumed from another one than rank 0's
  if [[ -n $resume_iteration ]]; then
    local ckpt
    ckpt=$(printf 'model_%07d.rank_%d.pth' "$resume_iteration" "$SLURM_PROCID")
    if [[ $(cat "$out/last_checkpoint.rank_$SLURM_PROCID" 2>/dev/null) != "$ckpt" || ! -f $out/$ckpt ]]; then
      echo "$(hostname) rank $SLURM_PROCID: no checkpoint $ckpt as this rank's last in $out to resume from" >&2
      exit 1
    fi
  fi
  exec taskset -c "$cpus" python dinov2/train/train.py --output-dir "$out" "$@"
}

resume_iteration=
if [[ -n ${resume_job:-} ]]; then
  echo "resuming job $resume_job's run from its output dir on every node"
  # one task per node: a copy (not links) of the earlier job's output dir, whose files train.py appends to, without
  # that job's export (export_protossl.py won't overwrite it with this job's: 32828). -n explicitly, as in
  # slurm/job.sh: srun reads the job's SLURM_NTASKS (one task per GPU) as its -n otherwise
  srun -N "$nodes" -n "$nodes" --ntasks-per-node=1 --kill-on-bad-exit=1 bash -c "set -euo pipefail
    src=$(printf %q "$root/staging/$resume_job/$stage")
    [[ -d \$src ]] || { echo \"\$(hostname): no \$src\" >&2; exit 1; }
    mkdir -p $(printf %q "$(dirname "$out")")
    cp -a \"\$src\" $(printf %q "$out")
    rm -f $(printf %q "$out/$export_name")"
  # rank 0's node (the batch step's): without the metrics and teacher checkpoints past the last checkpoint, which an
  # unfinished run trained beyond
  resume_iteration=$(python -m dinov2.train.stage_run rewind "$out" | tail -n 1)
  echo "resuming from iteration $resume_iteration's checkpoint"
fi

srun --kill-on-bad-exit=1 --cpu-bind=none \
  bash -c "set -euo pipefail; $(declare -f train_task); train_task $(printf '%q ' "$out" "$reverse_odd_nodes" "$resume_iteration" "${args[@]}")"

# The batch step runs on the first node, which holds rank 0 and so the teacher checkpoints.
last=$(find "$out/eval" -mindepth 1 -maxdepth 1 -type d | sort -V | tail -1)
[[ -n $last ]] || { echo "no teacher checkpoint under $out/eval" >&2; exit 1; }
echo "last teacher checkpoint: $last"
publish "$last/teacher_checkpoint.pth" teacher_checkpoint.pth
export_file=$out/$export_name
if [[ $stage == learn-prototypes ]]; then
  python dinov2/train/export_protossl.py \
    --config-file "$out/config.yaml" --checkpoint "$last/teacher_checkpoint.pth" \
    --data-record "$out/data_manifest.json" --output "$export_file"
else
  python dinov2/train/export_backbone.py \
    --config-file "$out/config.yaml" --checkpoint "$last/teacher_checkpoint.pth" --output "$export_file"
fi
publish "$export_file" "$export_name"
python -m dinov2.train.stage_run check "$dest" "$out/config.yaml"
