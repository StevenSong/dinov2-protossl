#!/usr/bin/env bash
# Run one protossl_rad tool that writes a JSON report (prototype_usage, linear_probe), then
# publish the report. Run it through slurm/submit.sh, with the tool's arguments minus --output:
#
#   slurm/submit.sh --gres=gpu:1 --cpus-per-task=16 -- slurm/tool.sh prototype_usage \
#     --export <export.pth> --dataset mimic-cxr=<root> --dataset chexpertplus=<root> ... --device cuda
#   slurm/submit.sh --gres=gpu:1 --cpus-per-task=16 -- slurm/tool.sh linear_probe \
#     --dataset-path <chexpertplus root> --features-dir <node-local dir> --model <name>=<path> ... --device cuda
#
# The report is written node-local to ~/protossl-dino-run/tools/<job-id>/<tool>.json, then
# published to PROTOSSL_DINO_SHARED_ROOT/tools/<job-id>/<tool>.json; the printed summary is in
# the job log.
set -euo pipefail

[[ -n ${SLURM_JOB_ID:-} && -n ${PROTOSSL_DINO_COMMIT:-} ]] ||
  { echo "run through slurm/submit.sh (needs a Slurm job and slurm/job.sh's env)" >&2; exit 1; }
usage="usage: slurm/tool.sh <protossl_rad tool> [tool args, without --output...]"
tool=${1:?$usage}
shift
[[ $tool =~ ^[a-z_]+$ ]] || { echo "not a tool name: $tool" >&2; exit 1; }
for arg in "$@"; do
  [[ $arg == --output* ]] && { echo "--output is set by slurm/tool.sh" >&2; exit 1; }
done

root=${PROTOSSL_DINO_RUN_ROOT:-$HOME/protossl-dino-run}
shared=${PROTOSSL_DINO_SHARED_ROOT:-/shared/gpudata/songs1/protossl-dino-shared}
out=$root/tools/$SLURM_JOB_ID
mkdir -p "$out"
python -m "protossl_rad.tools.$tool" "$@" --output "$out/$tool.json"

# One copy to shared storage, visible only once complete (atomic rename).
dest=$shared/tools/$SLURM_JOB_ID
mkdir -p "$dest"
cp "$out/$tool.json" "$dest/.$tool.json.tmp"
mv "$dest/.$tool.json.tmp" "$dest/$tool.json"
echo "published $dest/$tool.json"
