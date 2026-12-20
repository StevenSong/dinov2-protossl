#!/usr/bin/env bash
# Export teacher checkpoints of a finished learn-prototypes stage run besides its final one (e.g. a checkpoint
# selection's candidates), all in one read-only directory on shared storage. Run through slurm/submit.sh on the node
# that held the run's rank 0: only its staging dir, ~/protossl-dino-run/staging/<job>/learn-prototypes/eval/, has the
# teacher checkpoints.
#
#   slurm/export_checkpoints.sh [--note <text>] <stage run version dir> <output dir> <iteration>...
#
# The exports are made with the run's own commit (from its run.json; its env under ~/protossl-dino-run/commits/ must
# still be on this node), so they come from the same code as the run's protossl_export.pth and carry the same meta:
# commit and slurm_job_id are the run's, meta.checkpoint names the source checkpoint and so its iteration. All files
# go to a hidden <output dir>.partial first; the output dir appears, read-only, only once every export and
# sha256.txt are written. --note adds a line to the README (e.g. which job of a resumed run wrote which checkpoints).
set -euo pipefail

usage="usage: slurm/export_checkpoints.sh [--note <text>] <stage run version dir> <output dir> <iteration>..."
note=
if [[ ${1:-} == --note ]]; then
  note=${2:?$usage}
  shift 2
fi
(($# >= 3)) || { echo "$usage" >&2; exit 1; }
run=$(realpath "$1")
out=$2
shift 2
its=("$@")
partial=$(dirname "$out")/.$(basename "$out").partial
[[ ! -e $out ]] || { echo "$out exists" >&2; exit 1; }

read -r commit job < <(python3 -c 'import json, sys; r = json.load(open(sys.argv[1])); print(r["commit"], r["slurm_job_id"])' "$run/run.json")
root=${PROTOSSL_DINO_RUN_ROOT:-$HOME/protossl-dino-run}
code=$root/commits/$commit
staging=$root/staging/$job/learn-prototypes
[[ -x $code/.venv/bin/python ]] || { echo "no env for the run's commit at $code on $(hostname)" >&2; exit 1; }
for it in "${its[@]}"; do
  [[ -f $staging/eval/training_$it/teacher_checkpoint.pth ]] ||
    { echo "no teacher checkpoint for iteration $it under $staging/eval on $(hostname)" >&2; exit 1; }
done

mkdir -p "$partial"
for it in "${its[@]}"; do
  file=$partial/protossl_export_training_$it.pth
  [[ -f $file ]] && continue
  rm -f "$file.tmp"
  echo "== iteration $it ($(date +%H:%M:%S))"
  (cd "$code" && PROTOSSL_DINO_COMMIT=$commit SLURM_JOB_ID=$job PYTHONPATH=$code "$code/.venv/bin/python" \
    -m dinov2.train.export_protossl --config-file "$staging/config.yaml" \
    --checkpoint "$staging/eval/training_$it/teacher_checkpoint.pth" --data-record "$staging/data_manifest.json" \
    --output "$file.tmp")
  mv "$file.tmp" "$file"
done

cd "$partial"
for it in "${its[@]}"; do echo "protossl_export_training_$it.pth"; done | xargs sha256sum > sha256.txt
[[ -n ${SLURM_JOB_ID:-} ]] && where="Slurm job $SLURM_JOB_ID" || where="run outside Slurm"
cat > README.md <<EOF
# Teacher checkpoint exports of $(basename "$run")

Made by the dinov2-protossl session with slurm/export_checkpoints.sh at commit ${PROTOSSL_DINO_COMMIT:-?}, $where
on $(hostname), finished $(date '+%Y-%m-%d %H:%M %Z'). Only dinov2-protossl moves or deletes them.

- Run: $run (job $job, commit $commit).
- Source: $staging/eval/training_<iteration>/teacher_checkpoint.pth on $(hostname), the run's teacher checkpoints.
- Code: the run's own commit $commit and its env, so the same export code as the run's protossl_export.pth.
  meta: commit and slurm_job_id are the run's; meta.checkpoint is the source checkpoint (its iteration is in the path).
- Files: protossl_export_training_<iteration>.pth (format protossl-vit-v1, the teacher's backbone and bank), sha256
  in sha256.txt. The run's final checkpoint is not here: it is the run's own protossl_export.pth.
- Iterations (${#its[@]}): ${its[*]}
EOF
[[ -z $note ]] || echo "- Note: $note" >> README.md
chmod a-w ./*
chmod a-w .
mv "$partial" "$out"
echo "published $out"
cat "$out/sha256.txt"
