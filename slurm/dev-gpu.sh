#!/usr/bin/env bash
# Hold GPUs for the dev container, which runs on kg35-nvl03 and has no Slurm client. Submit
# by hand from nvl03's host shell; scancel the job to give the GPUs back.
#
#   sbatch slurm/dev-gpu.sh     (1 GPU, 16 CPUs, 64 GB for 8 hours; override with --gres /
#                                --cpus-per-task / --mem / --time)
#
# The lease ~/protossl-dino-run/dev-gpu/<job-id> names the GPUs by UUID and the CPU count and
# memory for slurm/with-gpu.sh, which holds commands to them (Slurm has no cgroups here);
# touched every minute and removed on exit, so a dead job's lease goes stale.
#SBATCH --job-name=dev-gpu
#SBATCH --nodelist=kg35-nvl03
#SBATCH --gres=gpu:1
#SBATCH --time=8:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --output=/tmp/dev-gpu-%j.out
set -euo pipefail

[[ -n ${SLURM_JOB_ID:-} && -n ${CUDA_VISIBLE_DEVICES:-} ]] ||
  { echo "submit with sbatch and --gres=gpu:N" >&2; exit 1; }

dir=${PROTOSSL_DINO_RUN_ROOT:-$HOME/protossl-dino-run}/dev-gpu
lease=$dir/$SLURM_JOB_ID
mkdir -p "$dir"

# nvidia-smi -i and Slurm's CUDA_VISIBLE_DEVICES share PCI bus order here.
uuids=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$CUDA_VISIBLE_DEVICES" | paste -sd,)
# MB; --mem-per-cpu sets the per-CPU variable instead.
mem=${SLURM_MEM_PER_NODE:-$((${SLURM_MEM_PER_CPU:?no --mem or --mem-per-cpu} * SLURM_CPUS_PER_TASK))}
# 0 = no time limit.
end=${SLURM_JOB_END_TIME:-$(date -d "$(squeue -h -j "$SLURM_JOB_ID" -o %e)" +%s 2>/dev/null || echo 0)}

cleanup() { rm -f "$lease" "$lease.tmp"; }
trap cleanup EXIT
trap 'exit 0' TERM INT

printf 'job_id=%s\nnode=%s\ngpu_index=%s\ngpu_uuid=%s\ncpus=%s\nmem_mb=%s\nend_time=%s\n' \
  "$SLURM_JOB_ID" "$(hostname)" "$CUDA_VISIBLE_DEVICES" "$uuids" "$SLURM_CPUS_PER_TASK" "$mem" "$end" >"$lease.tmp"
mv "$lease.tmp" "$lease"
echo "job $SLURM_JOB_ID on $(hostname): GPUs $CUDA_VISIBLE_DEVICES ($uuids)," \
  "$SLURM_CPUS_PER_TASK CPUs, $mem MB leased in $lease"

# Backgrounded so the TERM trap runs as soon as Slurm signals, not after the sleep.
while :; do
  sleep 60 &
  wait $!
  touch "$lease"
done
