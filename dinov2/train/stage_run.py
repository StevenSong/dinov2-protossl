# ProtoSSL MCR pretraining as a stage run of protossl_rad.tools.stage_runs (protossl-rad README "Stage runs"): stage
# learn-prototypes of <dataset>/<experiment> at a seed, under PROTOSSL_DINO_SHARED_ROOT/runs/. slurm/train.sh calls
#
#   python -m dinov2.train.stage_run begin <stage dir> --world-size <N> [--resume-from <version dir>] \
#       --config-file <yaml> [key=value ...]
#
# before training: prints "skip <latest's dir>" when latest's run.json has the same options, inputs and code, else
# makes the next version and prints "run <its dir>", or with --resume-from "run <its dir> <that run's job id>": a
# finished run of the same options but an earlier train.stop_iteration, inputs and code, which this one continues
# from that job's node-local checkpoints (its teacher checkpoint is then an input too). The options are the config train.py will write (defaults, file and
# overrides, the lr scaled for N processes) without train.output_dir, plus N; the inputs are
# student.pretrained_weights and the data manifest of train.dataset_path; the code is CODE_PATHS' git objects at
# PROTOSSL_DINO_COMMIT. After training,
#
#   python -m dinov2.train.stage_run check <version dir> <output_dir>/config.yaml
#
# checks that the run trained on the config begin recorded, then `python -m protossl_rad.tools.stage_runs finish`.

import argparse
import json
import os
import sys
from pathlib import Path

from omegaconf import OmegaConf

from dinov2.configs import dinov2_default_config
from dinov2.data.loaders import _parse_dataset_str
from dinov2.utils.config import apply_scaling_rules_to_cfg

MODULE = "dinov2.train.train"
STAGE = "learn-prototypes"
REPO = Path(__file__).resolve().parents[2]
# what the pretraining computes depends on: the dinov2 package (with its configs) and the locked dependencies,
# protossl_rad's pin among them. not slurm/, scripts/, experiments/, tests/ or docs
CODE_PATHS = ("dinov2", "pyproject.toml", "uv.lock")


def config_options(cfg, world_size: int) -> dict:
    """a run's options from its config as train.py writes it (config.yaml)"""
    config = OmegaConf.to_container(cfg, resolve=True)
    del config["train"]["output_dir"]
    return {"config": config, "world_size": world_size}


def resolve_config(config_file: str, opts: list[str], world_size: int):
    # as dinov2.utils.config.setup, before the run: same merge, the lr scaled for world_size processes
    cfg = OmegaConf.merge(
        OmegaConf.create(dinov2_default_config), OmegaConf.load(config_file), OmegaConf.from_cli(list(opts))
    )
    return apply_scaling_rules_to_cfg(cfg, world_size=world_size)


def stage_inputs(cfg) -> dict:
    from protossl_rad.tools.stage_runs import data_manifest_input, file_input

    if not cfg.student.pretrained_weights:
        raise ValueError("a stage run starts from student.pretrained_weights")
    inputs = {"pretrained_weights": file_input(os.path.abspath(cfg.student.pretrained_weights))}
    _, kwargs = _parse_dataset_str(cfg.train.dataset_path)
    if "data_manifest" in kwargs:
        inputs["data_manifest"] = data_manifest_input(kwargs["data_manifest"])
    return inputs


def resume_input(resume_from: Path, options: dict, inputs: dict, code: dict) -> tuple[dict, str]:
    """
    checks that the run to resume (a finished version dir) is this one stopped earlier: the same options but a lower
    train.stop_iteration, the same inputs and code. returns its teacher checkpoint's input record and its job id
    """
    from protossl_rad.tools.stage_runs import file_input, read_record

    record = read_record(resume_from)
    if record is None:
        raise ValueError(f"{resume_from} is not a finished run")
    earlier = json.loads(json.dumps(record["options"]))
    later = json.loads(json.dumps(options))
    stops = earlier["config"]["train"].pop("stop_iteration"), later["config"]["train"].pop("stop_iteration")
    if earlier != later:
        raise ValueError(f"{resume_from} has other options than this run (besides train.stop_iteration)")
    if stops[0] is None or (stops[1] is not None and stops[1] <= stops[0]):
        raise ValueError(f"{resume_from} stopped at {stops[0]}, this run must stop later (got {stops[1]})")
    if {k: v["sha256"] for k, v in record["inputs"].items()} != {k: v["sha256"] for k, v in inputs.items()}:
        raise ValueError(f"{resume_from} has other inputs than this run")
    if record.get("code") != code:
        raise ValueError(f"{resume_from} ran other code than this run: resuming would mix the two")
    return file_input(str((resume_from / "teacher_checkpoint.pth").resolve())), str(record["slurm_job_id"])


def begin(
    stage_dir: Path,
    config_file: str,
    opts: list[str],
    world_size: int,
    job_id: str,
    commit: str,
    code: dict,
    resume_from: Path | None = None,
) -> tuple[str, Path, str | None]:
    """returns (action, version dir, the job id to resume from or None), see the module docstring"""
    from protossl_rad.tools.stage_runs import begin_resolved

    cfg = resolve_config(config_file, opts, world_size)
    options = config_options(cfg, world_size)
    inputs = stage_inputs(cfg)
    resume_job = None
    if resume_from is not None:
        inputs["resumed_from"], resume_job = resume_input(resume_from, options, inputs, code)
    action, version = begin_resolved(stage_dir, MODULE, options, inputs, job_id, commit, code)
    return action, version, resume_job


def check(version: Path, config_yaml: str) -> None:
    from protossl_rad.tools.stage_runs import PENDING

    recorded = json.loads((version / PENDING).read_text())["options"]
    trained = config_options(OmegaConf.load(config_yaml), recorded["world_size"])
    if trained != recorded:
        raise ValueError(f"{config_yaml} isn't the config {version} recorded")


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(prog="python -m dinov2.train.stage_run")
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("begin")
    b.add_argument("stage_dir", type=Path)
    b.add_argument("--world-size", type=int, required=True, help="the run's process count (GPUs)")
    b.add_argument("--resume-from", type=Path, help="a finished version dir of this run with an earlier stop")
    b.add_argument("--config-file", required=True)
    b.add_argument("opts", nargs="*", help="key=value config overrides, as train.py's")
    c = sub.add_parser("check")
    c.add_argument("version", type=Path)
    c.add_argument("config_yaml")
    # argparse fills both of begin's positionals at the first run of positional words, so the overrides after
    # --world-size / --config-file (slurm/train.sh's order) come back unrecognized: they are the overrides
    args, rest = parser.parse_known_args(argv)
    if rest:
        if args.command != "begin" or any(a.startswith("-") or "=" not in a for a in rest):
            parser.error(f"unrecognized arguments: {' '.join(rest)}")
        args.opts += rest
    if args.command == "begin":
        from protossl_rad.tools.stage_runs import code_fingerprint

        job_id, commit = os.environ.get("SLURM_JOB_ID"), os.environ.get("PROTOSSL_DINO_COMMIT")
        if not job_id or not commit:
            raise SystemExit("begin runs in a job of slurm/submit.sh (SLURM_JOB_ID, PROTOSSL_DINO_COMMIT)")
        code = code_fingerprint(REPO, commit, CODE_PATHS)
        action, path, resume_job = begin(
            args.stage_dir, args.config_file, args.opts, args.world_size, job_id, commit, code, args.resume_from
        )
        print(action, path, *([resume_job] if action == "run" and resume_job else []))
    else:
        check(args.version, args.config_yaml)
        print(f"{args.config_yaml} is the config {args.version} recorded")


if __name__ == "__main__":
    main()
