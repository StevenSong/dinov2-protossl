# ProtoSSL MCR pretraining as a stage run of protossl_rad.tools.stage_runs (protossl-rad README "Stage runs"): stage
# learn-prototypes of <dataset>/<experiment> at a seed, under PROTOSSL_DINO_SHARED_ROOT/runs/, or learn-backbone for a
# run without the prototype bank (proto.enabled false: DINOv2's own heads, e.g. the DINOv2 MCRNB control; its export is
# the backbone alone). slurm/train.sh calls
#
#   python -m dinov2.train.stage_run begin <runs>/seed<N>/<dataset>/<experiment> --world-size <N> \
#       [--resume-from <version dir>] --config-file <yaml> [key=value ...]
#
# before training, in the config's stage (stage_name) under that dir: prints "skip <latest's dir>" when latest's run.json has the same options, inputs and code, else
# makes the next version and prints "run <its dir>", or with --resume-from "run <its dir> <that run's job id>": the
# run this one continues from that job's node-local checkpoints, either finished at an earlier train.stop_iteration
# (its teacher checkpoint is then an input too) or unfinished, cancelled or failed (with the same train.stop_iteration;
# its begin record is then the input), of the same options otherwise and inputs, and of the same code but for
# RECORD_KEEPING. The options are the config train.py will write (defaults, file and overrides, the lr scaled for N
# processes) without train.output_dir, plus N; the inputs are student.pretrained_weights and the data manifest of
# train.dataset_path; the code is CODE_PATHS' git objects at PROTOSSL_DINO_COMMIT. Before a resumed job trains,
#
#   python -m dinov2.train.stage_run rewind <output_dir>
#
# takes its copy of the earlier job's output dir back to that job's last checkpoint and prints its iteration. After
# training,
#
#   python -m dinov2.train.stage_run check <version dir> <output_dir>/config.yaml
#
# checks that the run trained on the config begin recorded, then `python -m protossl_rad.tools.stage_runs finish`.

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from omegaconf import OmegaConf

from dinov2.configs import dinov2_default_config
from dinov2.data.loaders import _parse_dataset_str
from dinov2.utils.config import apply_scaling_rules_to_cfg

MODULE = "dinov2.train.train"
# the stage of a run with the prototype bank, and of one without (proto.enabled false)
STAGES = ("learn-prototypes", "learn-backbone")
REPO = Path(__file__).resolve().parents[2]
# what the pretraining computes depends on: the dinov2 package (with its configs) and the locked dependencies,
# protossl_rad's pin among them. not slurm/, scripts/, experiments/, tests/ or docs
CODE_PATHS = ("dinov2", "pyproject.toml", "uv.lock")
# files under CODE_PATHS that only keep the records and don't change what the pretraining computes: a resumed run may
# differ from the run it continues in these
RECORD_KEEPING = ("dinov2/train/stage_run.py",)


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


def stage_name(cfg) -> str:
    return STAGES[0] if cfg.proto.enabled else STAGES[1]


def stage_inputs(cfg) -> dict:
    from protossl_rad.tools.stage_runs import data_manifest_input, file_input

    if not cfg.student.pretrained_weights:
        raise ValueError("a stage run starts from student.pretrained_weights")
    inputs = {"pretrained_weights": file_input(os.path.abspath(cfg.student.pretrained_weights))}
    _, kwargs = _parse_dataset_str(cfg.train.dataset_path)
    if "data_manifest" in kwargs:
        inputs["data_manifest"] = data_manifest_input(kwargs["data_manifest"])
    return inputs


def changed_code(repo: Path, repo_url: str, earlier: str, commit: str) -> list[str]:
    """
    the files under CODE_PATHS that differ between the commits. repo, a job's shallow clone, has only commit: the
    earlier one is fetched from repo_url into a scratch repo that borrows repo's objects (repo stays as it is)
    """
    with tempfile.TemporaryDirectory() as scratch:
        git = ["git", "-C", scratch]
        subprocess.run(["git", "init", "-q", "--template=", scratch], check=True)
        objects = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "--path-format=absolute", "--git-path", "objects"],
            check=True, capture_output=True, text=True,
        ).stdout.strip()
        (Path(scratch) / ".git/objects/info").mkdir(parents=True, exist_ok=True)
        (Path(scratch) / ".git/objects/info/alternates").write_text(objects + "\n")
        env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
        subprocess.run(git + ["fetch", "-q", "--depth", "1", repo_url, earlier], check=True, env=env)
        return subprocess.run(
            git + ["diff", "--name-only", earlier, commit, "--", *CODE_PATHS],
            check=True, capture_output=True, text=True,
        ).stdout.split()


def resume_input(
    resume_from: Path, options: dict, inputs: dict, code: dict, commit: str, repo_url: str | None
) -> tuple[dict, str]:
    """
    checks that the run to resume is this one stopped earlier: finished at a lower train.stop_iteration, or unfinished
    (cancelled or failed) with the same; the same options otherwise and inputs; the same code but for RECORD_KEEPING.
    returns its input record (a finished run's teacher checkpoint, an unfinished run's begin record) and its job id
    """
    from protossl_rad.tools.stage_runs import PENDING, file_input, read_record

    record = read_record(resume_from)
    unfinished = record is None and (resume_from / PENDING).is_file()
    if unfinished:
        record = json.loads((resume_from / PENDING).read_text())
    elif record is None:
        raise ValueError(f"{resume_from} is no run of a stage, finished or unfinished")
    earlier = json.loads(json.dumps(record["options"]))
    later = json.loads(json.dumps(options))
    stops = earlier["config"]["train"].pop("stop_iteration"), later["config"]["train"].pop("stop_iteration")
    if earlier != later:
        raise ValueError(f"{resume_from} has other options than this run (besides train.stop_iteration)")
    if unfinished and stops[1] != stops[0]:
        raise ValueError(f"{resume_from} is unfinished: this run continues it to its train.stop_iteration {stops[0]}")
    if not unfinished and (stops[0] is None or (stops[1] is not None and stops[1] <= stops[0])):
        raise ValueError(f"{resume_from} stopped at {stops[0]}, this run must stop later (got {stops[1]})")
    # the earlier run's own resumed_from aside (a run that continued another)
    recorded = {k: v["sha256"] for k, v in record["inputs"].items() if k != "resumed_from"}
    if recorded != {k: v["sha256"] for k, v in inputs.items()}:
        raise ValueError(f"{resume_from} has other inputs than this run")
    if record.get("code") != code:
        if repo_url is None:
            raise ValueError(f"{resume_from} ran other code than this run, and there is no repo URL to compare them")
        changed = changed_code(REPO, repo_url, record["commit"], commit)
        if not set(changed) <= set(RECORD_KEEPING):
            changed = ", ".join(changed)
            raise ValueError(f"{resume_from} ran other code than this run ({changed}): resuming would mix them")
    if unfinished:
        return file_input(str((resume_from / PENDING).resolve())), str(record["slurm_job_id"])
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
    repo_url: str | None = None,
) -> tuple[str, Path, str | None]:
    """returns (action, version dir, the job id to resume from or None), see the module docstring"""
    from protossl_rad.tools.stage_runs import begin_resolved

    cfg = resolve_config(config_file, opts, world_size)
    options = config_options(cfg, world_size)
    inputs = stage_inputs(cfg)
    resume_job = None
    if resume_from is not None:
        inputs["resumed_from"], resume_job = resume_input(resume_from, options, inputs, code, commit, repo_url)
    action, version = begin_resolved(stage_dir, MODULE, options, inputs, job_id, commit, code)
    return action, version, resume_job


def check(version: Path, config_yaml: str) -> None:
    from protossl_rad.tools.stage_runs import PENDING

    recorded = json.loads((version / PENDING).read_text())["options"]
    trained = config_options(OmegaConf.load(config_yaml), recorded["world_size"])
    if trained != recorded:
        raise ValueError(f"{config_yaml} isn't the config {version} recorded")


def _drop_lines_after(metrics: Path, iteration: int) -> None:
    # a file of JSON lines with an "iteration" key, without the lines past iteration
    lines = metrics.read_text().splitlines(keepends=True)
    kept = []
    for n, line in enumerate(lines):
        try:
            logged = json.loads(line)["iteration"]
        except json.JSONDecodeError:
            if n < len(lines) - 1:
                raise
            break  # the last line, cut off when the job was killed
        if logged <= iteration:
            kept.append(line)
    if len(kept) < len(lines):
        tmp = metrics.with_name(f".{metrics.name}.tmp")
        tmp.write_text("".join(kept))
        os.replace(tmp, metrics)


def rewind(output_dir: Path) -> int:
    """
    a resumed job's copy of the earlier job's output dir, back to rank 0's last checkpoint, where train.py continues:
    without the metrics and teacher checkpoints of later iterations (an unfinished run trained past it). returns the
    checkpoint's iteration
    """
    name = (output_dir / "last_checkpoint.rank_0").read_text().strip()
    m = re.fullmatch(r"model_(\d+)\.rank_0\.pth", name)
    if m is None or not (output_dir / name).is_file():
        raise ValueError(f"{output_dir}/last_checkpoint.rank_0 names no checkpoint there: {name}")
    iteration = int(m.group(1))
    for metrics in (output_dir / "training_metrics.json", output_dir / "head_usage.json"):
        if metrics.is_file():
            _drop_lines_after(metrics, iteration)
    for d in (output_dir / "eval").glob("training_*"):
        if int(d.name.removeprefix("training_")) > iteration:
            shutil.rmtree(d)
    return iteration


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(prog="python -m dinov2.train.stage_run")
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("begin")
    b.add_argument("run_dir", type=Path, help="<runs>/seed<N>/<dataset>/<experiment>: the stage follows from the config")
    b.add_argument("--world-size", type=int, required=True, help="the run's process count (GPUs)")
    b.add_argument("--resume-from", type=Path, help="a version dir of this run: finished earlier, or unfinished")
    b.add_argument("--config-file", required=True)
    b.add_argument("opts", nargs="*", help="key=value config overrides, as train.py's")
    c = sub.add_parser("check")
    c.add_argument("version", type=Path)
    c.add_argument("config_yaml")
    r = sub.add_parser("rewind")
    r.add_argument("output_dir", type=Path)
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
        if args.run_dir.name in STAGES:
            parser.error(f"begin takes the run dir, without the stage: {args.run_dir}")
        code = code_fingerprint(REPO, commit, CODE_PATHS)
        stage_dir = args.run_dir / stage_name(resolve_config(args.config_file, args.opts, args.world_size))
        action, path, resume_job = begin(
            stage_dir, args.config_file, args.opts, args.world_size, job_id, commit, code, args.resume_from,
            os.environ.get("PROTOSSL_DINO_REPO_URL"),
        )
        print(action, path, *([resume_job] if action == "run" and resume_job else []))
    elif args.command == "rewind":
        print(rewind(args.output_dir))
    else:
        check(args.version, args.config_yaml)
        print(f"{args.config_yaml} is the config {args.version} recorded")


if __name__ == "__main__":
    main()
