#!/usr/bin/env bash
# Run a command in the dev container on the GPUs of a slurm/dev-gpu.sh lease, and no
# others (the container sees every GPU; the GPU monitor only checks some job holds it).
# Slurm has no cgroups here, so the lease's CPUs and memory are held to by this script:
# the command and its children are pinned to as many CPUs as the lease has (whole cores
# near the first GPU), and stopped if their memory (anonymous PSS + /dev/shm in use)
# exceeds the lease's.
#
#   slurm/with-gpu.sh [--job <id>] <command> [args...]
#   slurm/with-gpu.sh --status
#
# Without --job there must be exactly one live lease.
set -euo pipefail

usage="usage: slurm/with-gpu.sh [--job <id>] <command> [args...] | --status"
dir=${PROTOSSL_DINO_RUN_ROOT:-$HOME/protossl-dino-run}/dev-gpu
max_age=180 # seconds since the job last touched its lease (it does so every 60)

# Sets job_id node gpu_index gpu_uuid cpus mem_mb end_time state left from lease file $1.
read_lease() {
  job_id='' node='' gpu_index='' gpu_uuid='' cpus='' mem_mb='' end_time=0
  local k v
  while IFS='=' read -r k v; do
    case $k in job_id | node | gpu_index | gpu_uuid | cpus | mem_mb | end_time) printf -v "$k" %s "$v" ;; esac
  done <"$1"
  local now age
  now=$(date +%s)
  age=$((now - $(stat -c %Y "$1")))
  if ((end_time > 0 && now >= end_time)); then
    state=expired
  elif ((age > max_age)); then
    state="stale (last heartbeat ${age}s ago)"
  else
    state=live
  fi
  if ((end_time > 0)); then
    left=$(((end_time - now) / 3600))h$(((end_time - now) % 3600 / 60))m
  else
    left=unlimited
  fi
}

leases=()
[[ -d $dir ]] && for f in "$dir"/*; do [[ -f $f && $f != *.tmp ]] && leases+=("$f"); done

if [[ ${1:-} == --status ]]; then
  ((${#leases[@]})) || { echo "no leases in $dir"; exit 0; }
  for f in "${leases[@]}"; do
    read_lease "$f"
    echo "job $job_id on $node: GPU $gpu_index ($gpu_uuid), ${cpus:-?} CPUs, ${mem_mb:-?} MB, $state, $left left"
  done
  exit 0
fi

want=''
if [[ ${1:-} == --job ]]; then
  want=${2:?$usage}
  shift 2
fi
(($#)) || { echo "$usage" >&2; exit 1; }
[[ -e /dev/nvidiactl ]] || { echo "this container has no GPU access (devcontainer runArgs --gpus)" >&2; exit 1; }

live=()
for f in "${leases[@]}"; do
  read_lease "$f"
  [[ -n $want && $job_id != "$want" ]] && continue
  [[ $state == live ]] && live+=("$f")
done
if ((${#live[@]} != 1)); then
  if ((${#live[@]} == 0)); then
    echo "no live lease${want:+ for job $want} in $dir; ask Steven to submit slurm/dev-gpu.sh" >&2
  else
    echo "${#live[@]} live leases; pick one with --job (see --status)" >&2
  fi
  exit 1
fi

read_lease "${live[0]}"
[[ $cpus =~ ^[0-9]+$ && $mem_mb =~ ^[0-9]+$ ]] ||
  { echo "lease $job_id has no CPU count / memory (older dev-gpu.sh); ask Steven to resubmit it" >&2; exit 1; }

# "0-23,144-167" -> one CPU per line
expand_cpus() {
  local part
  local parts
  IFS=, read -ra parts <<<"$1"
  for part in "${parts[@]}"; do
    if [[ $part == *-* ]]; then seq "${part%-*}" "${part#*-}"; else echo "$part"; fi
  done
}
# $cpus CPUs as whole cores: the first GPU's NUMA node, then its socket, then any.
pick_cpus() {
  local bus first pkg c s
  bus=$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader -i "${gpu_uuid%%,*}")
  bus=${bus,,}
  bus=${bus#0000} # sysfs has a 4-digit domain
  local near
  near=$(expand_cpus "$(cat "/sys/bus/pci/devices/$bus/local_cpulist")")
  first=${near%%$'\n'*}
  pkg=$(cat "/sys/devices/system/cpu/cpu$first/topology/physical_package_id")
  local socket
  socket=$(grep -lx "$pkg" /sys/devices/system/cpu/cpu[0-9]*/topology/physical_package_id |
    sed -E 's|.*/cpu([0-9]+)/.*|\1|' | sort -n)
  local -A seen=()
  local picked=()
  for c in $near $socket $(expand_cpus "$(cat /sys/devices/system/cpu/online)"); do
    [[ -n ${seen[$c]:-} ]] && continue
    for s in $(expand_cpus "$(cat "/sys/devices/system/cpu/cpu$c/topology/thread_siblings_list")"); do
      seen[$s]=1
      ((${#picked[@]} < cpus)) && picked+=("$s")
    done
    ((${#picked[@]} < cpus)) || break
  done
  local IFS=,
  echo "${picked[*]}"
}
# $1 and its descendants, one pid per line
tree_pids() {
  ps -e -o pid=,ppid= | awk -v root="$1" '{ parent[$1] = $2 }
    END {
      for (p in parent) {
        q = p
        while (q != root && q in parent && q > 1) q = parent[q]
        if (q == root) print p
      }
    }'
}
# MB: anonymous PSS of $1's tree (shared pages split between the processes sharing them) + /dev/shm
# in use (DataLoader batches; tmpfs, so RAM, and shmem isn't in Pss_Anon)
mem_used_mb() {
  local pss shm
  pss=$(tree_pids "$1" | sed 's|.*|/proc/&/smaps_rollup|' | xargs -r cat 2>/dev/null |
    awk '/^Pss_Anon:/ { kb += $2 } END { print int(kb) }') || true
  shm=$(df -k --output=used /dev/shm | tail -1)
  echo $(((${pss:-0} + shm) / 1024))
}
kill_tree() { # signal
  local pids
  pids=$(tree_pids "$child")
  [[ -n $pids ]] && kill "-$1" $pids 2>/dev/null || true
}

cpu_list=$(pick_cpus)
echo "with-gpu: job $job_id, GPU $gpu_index ($gpu_uuid), CPUs $cpu_list, $mem_mb MB, $left left" >&2
export CUDA_VISIBLE_DEVICES=$gpu_uuid CUDA_DEVICE_ORDER=PCI_BUS_ID

# Not exec'd, so the watchdog can run; signals to this script reach the whole tree.
taskset -c "$cpu_list" "$@" &
child=$!
trap 'kill_tree TERM; wait "$child" || true; exit 143' TERM INT HUP
peak=0
while kill -0 "$child" 2>/dev/null; do
  used=$(mem_used_mb "$child")
  ((used > peak)) && peak=$used
  if ((used > mem_mb)); then
    echo "with-gpu: ${used} MB in use, over the lease's $mem_mb MB: stopping the command" >&2
    kill_tree TERM
    for _ in {1..30}; do kill -0 "$child" 2>/dev/null || break; sleep 1; done
    kill_tree KILL
    break
  fi
  sleep 5 &
  wait $!
done
rc=0
wait "$child" || rc=$?
echo "with-gpu: peak memory $peak MB of $mem_mb (sampled every 5 s), exit $rc" >&2
exit "$rc"
