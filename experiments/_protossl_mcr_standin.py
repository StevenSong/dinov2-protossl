"""One-time, deleted in the next commit (experiments/protossl-mcr-standin.sh submits it once, at the commit that adds
it). Moves protossl-dino-shared's layout before stage runs (train/, probe/, tools/) to archive/, then publishes full
run 31391 as stage learn-prototypes' v1-31391 of pretrain/protossl-mcr at seed 0: a stand-in that protossl-rad's
experiments/brax-transfer.sh starts from during dev work, until experiments/protossl-mcr.sh's run on mcr-v2 finishes.

31391 trained before data manifests and stage runs, on all 501,688 frontal >= 518 px images of the three pretraining
datasets, not on mcr-v2 (SupProto MCR's 491,056). Its record is stage_runs' own (begin_resolved, then finish), with
what it actually ran: its config.yaml on 4 GPUs as the options, the DINOv2 weights as its only input (no data
manifest), commit 33005cc and that commit's code fingerprint. None of them match protossl-mcr.sh's run, so that run
isn't skipped, and it replaces latest. standin.json, one of the version's outputs, says so. Its export's meta predates
the stage keys, so verify_runs can't check this version itself; downstream chains check it as their starting point.
"""

import json
import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from omegaconf import OmegaConf
from protossl_rad.datasets import file_sha256
from protossl_rad.tools.stage_runs import begin_resolved, code_fingerprint, file_input, finish

from dinov2.train.stage_run import CODE_PATHS, MODULE, STAGE, config_options

SHARED = Path("/shared/gpudata/songs1/protossl-dino-shared")
JOB, COMMIT, ITERATION, WORLD_SIZE = "31391", "33005cc3e488b0527ba6715a8c4b8f6312566d39", 78399, 4
URL = "https://github.com/StevenSong/dinov2-protossl"
STAGE_DIR = SHARED / "runs" / "seed0" / "pretrain" / "protossl-mcr" / STAGE
# 31391's published files -> their names in a stage run
FILES = {
    f"protossl_export_training_{ITERATION}.pth": "protossl_export.pth",
    f"teacher_checkpoint_training_{ITERATION}.pth": "teacher_checkpoint.pth",
    "config.yaml": "config.yaml",
    "training_metrics.json": "training_metrics.json",
}


def archive() -> None:
    (SHARED / "archive").mkdir(exist_ok=True)
    for name in ("train", "probe", "tools"):
        src, dst = SHARED / name, SHARED / "archive" / name
        if dst.exists():
            raise FileExistsError(dst)
        if src.exists():
            os.rename(src, dst)
            print(f"archived {src} -> {dst}")


def code_at(commit: str) -> dict:
    # job clones are shallow, so the commit is fetched into a scratch repo
    with tempfile.TemporaryDirectory() as repo:
        subprocess.run(["git", "init", "-q", repo], check=True)
        subprocess.run(["git", "-C", repo, "fetch", "-q", "--depth", "1", URL, commit], check=True)
        return code_fingerprint(Path(repo), commit, CODE_PATHS)


def publish(src: Path, version: Path, name: str) -> None:
    tmp = version / f".{name}.tmp"
    shutil.copyfile(src, tmp)
    tmp.chmod(0o444)
    os.replace(tmp, version / name)
    if file_sha256(version / name) != file_sha256(src):
        raise ValueError(f"{version / name} differs from {src} after copying")
    print(f"published {version / name}")


def main() -> None:
    if STAGE_DIR.exists() and any(STAGE_DIR.iterdir()):
        raise FileExistsError(f"{STAGE_DIR} has runs already")
    archive()
    src = SHARED / "archive" / "train" / JOB
    cfg = OmegaConf.load(src / "config.yaml")
    # it ran on 4 GPUs: the lr its config was scaled to
    lr = cfg.optim.base_lr * math.sqrt(cfg.train.batch_size_per_gpu * WORLD_SIZE / 1024.0)
    if not math.isclose(cfg.optim.lr, lr, rel_tol=1e-9):
        raise ValueError(f"{src}/config.yaml has lr {cfg.optim.lr}, not {lr} as on {WORLD_SIZE} GPUs")
    inputs = {"pretrained_weights": file_input(cfg.student.pretrained_weights)}
    if inputs["pretrained_weights"]["sha256"] != cfg.student.pretrained_weights_sha256:
        raise ValueError(f"{cfg.student.pretrained_weights} isn't the weights {JOB} checked")
    action, version = begin_resolved(
        STAGE_DIR, MODULE, config_options(cfg, WORLD_SIZE), inputs, JOB, COMMIT, code_at(COMMIT)
    )
    if action != "run" or version.name != f"v1-{JOB}":
        raise ValueError(f"expected a first run v1-{JOB}, got {action} {version}")
    for name, new_name in FILES.items():
        publish(src / name, version, new_name)
    note = {
        "standin": "trained before data manifests and stage runs, on all 501,688 frontal >= 518 px images of the "
        "pretraining datasets, not on mcr-v2; published as this stage's first run for brax-transfer during dev work, "
        "until experiments/protossl-mcr.sh's run on mcr-v2 replaces latest",
        "from": {new_name: str(src / name) for name, new_name in FILES.items()},
        "published_by": {"commit": os.environ.get("PROTOSSL_DINO_COMMIT"), "slurm_job_id": os.environ.get("SLURM_JOB_ID")},
    }
    tmp = version / ".standin.json.tmp"
    tmp.write_text(json.dumps(note, indent=2) + "\n")
    tmp.chmod(0o444)
    os.replace(tmp, version / "standin.json")
    record = finish(version)
    print(f"finished {version}: {', '.join(record['outputs'])}")


if __name__ == "__main__":
    main()
