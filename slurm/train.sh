#!/usr/bin/env bash
# Pretrain with dinov2/train/train.py, one srun task per GPU of the job. Run it through
# slurm/submit.sh:
#
#   4 nodes on one rail (preferred: 8 GPUs x 80 = the config's global batch of 640):
#     slurm/submit.sh -N4 --ntasks-per-node=2 --gres=gpu:h200_rail0:2 -- slurm/train.sh \
#       --config-file dinov2/configs/train/vitb14_cxr.yaml <key=value overrides...>
#   one whole node, when no rail is free on 4 nodes:
#     slurm/submit.sh -N1 --ntasks-per-node=4 --gres=gpu:4 -- slurm/train.sh ...
#
# Pick the rail by hand (scontrol show node -> GresUsed). Multi-node jobs must use a rail
# GRES with 2 GPUs per node: NCCL is limited to that rail's NIC, because the rails aren't
# routed to each other and rings across them hang. Single-node jobs need no network.
# Global batch = GPUs x train.batch_size_per_gpu; the config's OFFICIAL_EPOCH_LENGTH and lr
# assume 640, so override them with fewer GPUs.
#
# output_dir is node-local, ~/protossl-dino-run/train/<job-id>/ on every node (FSDP checkpoints
# are rank-sharded). When training ends, rank 0's node publishes config, metrics and the last
# teacher checkpoint to PROTOSSL_DINO_SHARED_ROOT/train/<job-id>/, then exports that checkpoint,
# checks the export against it (dinov2/train/check_export.py) and publishes it too.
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

if ((nodes > 1)); then
  # The GRES as requested, e.g. gres/gpu:h200_rail0:2 (untyped: gres/gpu:4).
  tres=$(scontrol show job "$SLURM_JOB_ID" | grep -o 'TresPerNode=[^ ]*' | cut -d= -f2)
  [[ $tres =~ gres/gpu:(h200_rail[01]):2$ ]] ||
    { echo "multi-node needs --gres=gpu:h200_rail0:2 (or rail1), got $tres: cross-rail rings hang" >&2; exit 1; }
  # Rail GRES types (gres.conf) -> that rail's RoCE NIC.
  declare -A rail_nic=([h200_rail0]=rocep80s0 [h200_rail1]=rocep203s0)
  nic=${rail_nic[${BASH_REMATCH[1]}]}
  [[ -e /sys/class/infiniband/$nic ]] || { echo "no NIC $nic on $(hostname)" >&2; exit 1; }
  export NCCL_IB_HCA="=$nic" # exact match: only this rail's NIC
  echo "rail ${BASH_REMATCH[1]}: NCCL_IB_HCA=$NCCL_IB_HCA"
fi
echo "$SLURM_NTASKS GPUs on $nodes node(s), output_dir $out on each node"

# One torch thread per physical core of the task's CPU share.
export OMP_NUM_THREADS=$((SLURM_CPUS_PER_TASK / 2)) OPENBLAS_NUM_THREADS=$((SLURM_CPUS_PER_TASK / 2))
# CUDA device indices = nvidia-smi indices = Slurm's CUDA_VISIBLE_DEVICES (PCI bus order).
export CUDA_DEVICE_ORDER=PCI_BUS_ID

# Runs as each srun task. DINOv2 takes rank/world size from SLURM_* and uses CUDA device
# SLURM_LOCALID among the node's visible GPUs; the task is pinned to that GPU's socket.
train_task() {
  local out=$1
  shift
  local gpus idx bus first pkg cpus
  IFS=, read -ra gpus <<<"$CUDA_VISIBLE_DEVICES"
  idx=${gpus[$SLURM_LOCALID]}
  bus=$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader -i "$idx") # 00000000:1B:00.0
  bus=${bus,,}
  bus=${bus#0000} # sysfs has a 4-digit domain
  first=$(cut -d, -f1 "/sys/bus/pci/devices/$bus/local_cpulist" | cut -d- -f1)
  pkg=$(cat "/sys/devices/system/cpu/cpu$first/topology/physical_package_id")
  cpus=$(grep -lx "$pkg" /sys/devices/system/cpu/cpu[0-9]*/topology/physical_package_id |
    sed -E 's|.*/cpu([0-9]+)/.*|\1|' | sort -n | paste -sd,)
  echo "$(hostname) rank $SLURM_PROCID: GPU $idx ($bus), socket $pkg"
  mkdir -p "$out"
  exec taskset -c "$cpus" python dinov2/train/train.py --output-dir "$out" "$@"
}

srun --kill-on-bad-exit=1 --cpu-bind=none \
  bash -c "set -euo pipefail; $(declare -f train_task); train_task $(printf '%q ' "$out" "$@")"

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
publish "$last/teacher_checkpoint.pth" "teacher_checkpoint_$iter.pth"

export_file=$out/protossl_export_$iter.pth
[[ -e $export_file ]] || python dinov2/train/export_protossl.py \
  --config-file "$out/config.yaml" --checkpoint "$last/teacher_checkpoint.pth" --output "$export_file"
# On the batch step's GPU: the export (protossl_rad) gives the teacher's outputs (dinov2).
python dinov2/train/check_export.py \
  --config-file "$out/config.yaml" --checkpoint "$last/teacher_checkpoint.pth" --export "$export_file"
publish "$export_file" "${export_file##*/}"
