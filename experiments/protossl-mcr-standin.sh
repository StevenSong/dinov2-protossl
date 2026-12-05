#!/usr/bin/env bash
# One-time, deleted in the next commit: archives protossl-dino-shared's old layout and publishes full run 31391 as
# pretrain/protossl-mcr's learn-prototypes v1-31391 at seed 0, a stand-in for brax-transfer until
# experiments/protossl-mcr.sh's run on mcr-v2 finishes (see experiments/_protossl_mcr_standin.py). Submit it once, at
# the commit that adds it, before experiments/protossl-mcr.sh. Run from a host with the Slurm client.
set -euo pipefail
cd "$(dirname "$0")/.."

j=$(slurm/submit.sh --parsable --cpus-per-task=16 --mem=64G -- python experiments/_protossl_mcr_standin.py)
echo "standin $j"
