#!/usr/bin/env bash
# Pretrain with dinov2/train/train.py, one srun task per GPU of the job. Run it through
# slurm/submit.sh:
#
#   1 whole node, 4 GPUs x 80 = the config's global batch of 320:
#     slurm/submit.sh -N1 --ntasks-per-node=4 --gres=gpu:4 -- slurm/train.sh \
#       --config-file dinov2/configs/train/vitb14_cxr.yaml <key=value overrides...>
#   8 GPUs, preferably on 4 nodes on one rail:
#     slurm/submit.sh -N4 --ntasks-per-node=2 --gres=gpu:h200_rail0:2 -- slurm/train.sh ...
#   or on 2 whole nodes (both rails, see below):
#     slurm/submit.sh -N2 --ntasks-per-node=4 --gres=gpu:4 -- slurm/train.sh ...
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
# output_dir is node-local, ~/protossl-dino-run/train/<job-id>/ on every node (FSDP checkpoints
# are rank-sharded). When training ends, rank 0's node publishes config, metrics, the data
# record and the last teacher checkpoint to PROTOSSL_DINO_SHARED_ROOT/train/<job-id>/, then
# exports that checkpoint, checks the export against it (dinov2/train/check_export.py) and
# publishes it too.
set -euo pipefail

[[ -n ${SLURM_JOB_ID:-} && -n ${PROTOSSL_DINO_COMMIT:-} ]] ||
  { echo "run through slurm/submit.sh (needs a Slurm job and slurm/job.sh's env)" >&2; exit 1; }
(($#)) || { echo "usage: slurm/train.sh --config-file <yaml> [key=value ...]" >&2; exit 1; }

root=${PROTOSSL_DINO_RUN_ROOT:-$HOME/protossl-dino-run}
shared=${PROTOSSL_DINO_SHARED_ROOT:-/shared/gpudata/songs1/protossl-dino-shared}
out=$root/train/$SLURM_JOB_ID
nodes=$SLURM_JOB_NUM_NODES

# One task per GPU, the same count on every node.
[[ $SLURM_TASKS_PER_NODE =~ ^([0-9]+)(\(x[0-9]+\))?$ ]] ||
  { echo "uneven tasks per node ($SLURM_TASKS_PER_NODE); use --ntasks-per-node" >&2; exit 1; }
tasks_per_node=${BASH_REMATCH[1]}
gpus_per_node=${SLURM_GPUS_ON_NODE:-0}
((tasks_per_node == gpus_per_node)) ||
  { echo "need one task per GPU: $tasks_per_node tasks, $gpus_per_node GPUs per node" >&2; exit 1; }
((SLURM_NTASKS <= 8)) || { echo "at most 8 GPUs per job (cluster policy)" >&2; exit 1; }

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
  local out=$1 reverse=$2
  shift 2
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
  exec taskset -c "$cpus" python dinov2/train/train.py --output-dir "$out" "$@"
}

srun --kill-on-bad-exit=1 --cpu-bind=none \
  bash -c "set -euo pipefail; $(declare -f train_task); train_task $(printf '%q ' "$out" "$reverse_odd_nodes" "$@")"

# The batch step runs on the first node, which holds rank 0 and so the teacher checkpoints.
last=$(find "$out/eval" -mindepth 1 -maxdepth 1 -type d | sort -V | tail -1)
[[ -n $last ]] || { echo "no teacher checkpoint under $out/eval" >&2; exit 1; }
iter=${last##*/}

dest=$shared/train/$SLURM_JOB_ID
mkdir -p "$dest"
publish() { # src, name: one copy, visible only once complete
  cp "$1" "$dest/.$2.tmp"
  mv "$dest/.$2.tmp" "$dest/$2"
  echo "published $dest/$2"
}
# The run's results first, so a failed export or check doesn't hold them back.
publish "$out/config.yaml" config.yaml
publish "$out/training_metrics.json" training_metrics.json
publish "$out/data_manifest.json" data_manifest.json
publish "$last/teacher_checkpoint.pth" "teacher_checkpoint_$iter.pth"

export_file=$out/protossl_export_$iter.pth
[[ -e $export_file ]] || python dinov2/train/export_protossl.py \
  --config-file "$out/config.yaml" --checkpoint "$last/teacher_checkpoint.pth" \
  --data-record "$out/data_manifest.json" --output "$export_file"
# On the batch step's GPU: the export (protossl_rad) gives the teacher's outputs (dinov2).
python dinov2/train/check_export.py \
  --config-file "$out/config.yaml" --checkpoint "$last/teacher_checkpoint.pth" --export "$export_file"
publish "$export_file" "${export_file##*/}"
