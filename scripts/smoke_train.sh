#!/usr/bin/env bash
# Smoke test of ProtoSSL pretraining: a few iterations of the real config, one process per GPU in
# CUDA_VISIBLE_DEVICES (torchrun, one node), then the export of the last teacher checkpoint and check_export.py on it.
# In the dev container, on a slurm/dev-gpu.sh lease:
#
#   slurm/with-gpu.sh scripts/smoke_train.sh <new output dir> [--config-file <yaml>] \
#     train.dataset_path=CXRPretrain:split=train:data_manifest=<dir>:mimic-cxr=<root>:chexpertplus=<root>:rexgradient=<root> \
#     student.pretrained_weights=/opt/gpudata/models/dinov2/dinov2_vitb14_pretrain.pth [key=value ...]
#
# 3 epochs of 10 iterations: lr warmup and the frozen bank (optim.freeze_last_layer_epochs) in the first, a teacher
# checkpoint every 10. Later key=value pairs override these. The config defaults to
# dinov2/configs/train/vitb14_cxr.yaml.
set -euo pipefail

usage="usage: scripts/smoke_train.sh <new output dir> [--config-file <yaml>] key=value ..."
out=${1:?$usage}
shift
config=dinov2/configs/train/vitb14_cxr.yaml
if [[ ${1:-} == --config-file ]]; then
  config=${2:?$usage}
  shift 2
fi
# train.py would resume from an existing output dir
[[ ! -e $out ]] || { echo "$out exists, give a new output dir" >&2; exit 1; }
cd "$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)"

overrides=(train.OFFICIAL_EPOCH_LENGTH=10 optim.epochs=3 optim.warmup_epochs=1 teacher.warmup_teacher_temp_epochs=1
  evaluation.eval_period_iterations=10)
[[ -n ${CUDA_VISIBLE_DEVICES:-} ]] ||
  { echo "CUDA_VISIBLE_DEVICES is unset, run through slurm/with-gpu.sh" >&2; exit 1; }
IFS=, read -ra gpus <<<"$CUDA_VISIBLE_DEVICES"
# DataLoader workers per rank: the CPUs this runs on (nproc = with-gpu.sh's pinning) less one for each rank's main
# process and one for its pin-memory thread
workers=$(($(nproc) / ${#gpus[@]} - 2))
# workers hand batches over in /dev/shm, and one batch (~0.4 GB at 80 x 518 px) doesn't fit a default container's
# 64 MB (Bus error)
shm_kb=$(df -k --output=size /dev/shm | tail -1)
if ((shm_kb < 1024 * 1024)); then
  echo "/dev/shm is $((shm_kb / 1024)) MB: loading data in the main process"
  workers=0
fi
((workers >= 0)) || workers=0
overrides+=(train.num_workers=$workers)
echo "${#gpus[@]} GPU(s) x train.batch_size_per_gpu, $(nproc) CPUs, $workers DataLoader workers per GPU"

torchrun --standalone --nproc-per-node "${#gpus[@]}" dinov2/train/train.py \
  --config-file "$config" --output-dir "$out" "${overrides[@]}" "$@"

last=$(find "$out/eval" -mindepth 1 -maxdepth 1 -type d | sort -V | tail -1)
[[ -n $last ]] || { echo "no teacher checkpoint under $out/eval" >&2; exit 1; }
export_file=$out/protossl_export_${last##*/}.pth
python dinov2/train/export_protossl.py \
  --config-file "$out/config.yaml" --checkpoint "$last/teacher_checkpoint.pth" \
  --data-record "$out/data_manifest.json" --output "$export_file"
python dinov2/train/check_export.py \
  --config-file "$out/config.yaml" --checkpoint "$last/teacher_checkpoint.pth" --export "$export_file"

# The last logged metrics, and the full run's time at this per-GPU speed (more GPUs add communication).
python - "$out" "$config" <<'EOF'
import json, sys
from omegaconf import OmegaConf

out = sys.argv[1]
with open(f"{out}/training_metrics.json") as f:
    last = json.loads(f.readlines()[-1])
for key, value in last.items():
    print(f"{key}: {value:.4g}")
compute = last["iter_time"] - last["data_time"]
cfg, full = OmegaConf.load(f"{out}/config.yaml"), OmegaConf.load(sys.argv[2])
iters = full.optim.epochs * full.train.OFFICIAL_EPOCH_LENGTH
print(f"compute {compute:.3f} s/iteration (iter_time - data_time) at {cfg.train.batch_size_per_gpu}/GPU"
      f" -> {iters} iterations take >= {compute * iters / 3600:.1f} h if data loading keeps up")
EOF
grep -o 'max mem: [0-9]*' "$out/logs/log.txt" | tail -1 | sed 's/$/ MB (torch.cuda.max_memory_allocated)/' || true
