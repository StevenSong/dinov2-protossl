# CPU tests of ProtoSSL MCR as a stage run (dinov2.train.stage_run on protossl_rad.tools.stage_runs): the recorded
# options are the config train.py writes, and a stage is skipped only when options, inputs and code are all the same
import argparse
import json
import subprocess

import pytest
from omegaconf import OmegaConf
from protossl_rad.tools.stage_runs import LATEST, finish

from dinov2.train import stage_run
from dinov2.utils.config import apply_scaling_rules_to_cfg, get_cfg_from_args, write_config

CONFIG = "dinov2/configs/train/vitb14_cxr.yaml"
CODE = {"dinov2": "a" * 40, "pyproject.toml": "b" * 40, "uv.lock": "c" * 40}


@pytest.fixture
def run_inputs(tmp_path):
    weights = tmp_path / "weights.pth"
    weights.write_bytes(b"weights")
    manifest = tmp_path / "manifest"
    manifest.mkdir()
    (manifest / "provenance.json").write_text("{}")
    opts = [
        f"train.dataset_path=CXRPretrain:split=train:data_manifest={manifest}:mimic-cxr=/x",
        f"student.pretrained_weights={weights}",
        "train.seed=0",
    ]
    return opts, weights, manifest


def begin(stage_dir, opts, world_size=4, job="1", code=CODE, resume_from=None, repo_url=None):
    action, version, resume_job = stage_run.begin(
        stage_dir, CONFIG, opts, world_size, job, "commit", code, resume_from, repo_url
    )
    assert (resume_job is not None) == (resume_from is not None)
    return action, version


def finished(version):
    (version / "protossl_export.pth").write_bytes(b"export")
    (version / "teacher_checkpoint.pth").write_bytes(b"teacher " + version.name.encode())
    finish(version)
    return version


def test_options_are_the_config_train_py_writes(tmp_path, run_inputs):
    opts, weights, _ = run_inputs
    action, version = begin(tmp_path / "stage", opts)
    assert action == "run" and version.name == "v1-1"
    # as dinov2.utils.config.setup on 4 processes
    args = argparse.Namespace(config_file=CONFIG, output_dir=str(tmp_path / "out"), opts=list(opts))
    cfg = apply_scaling_rules_to_cfg(get_cfg_from_args(args), world_size=4)
    (tmp_path / "out").mkdir()
    config_yaml = write_config(cfg, str(tmp_path / "out"))
    stage_run.check(version, config_yaml)
    record = json.loads((version / ".run.json.pending").read_text())
    assert "output_dir" not in record["options"]["config"]["train"] and record["options"]["world_size"] == 4
    assert record["module"] == "dinov2.train.train" and record["code"] == CODE
    assert sorted(record["inputs"]) == ["data_manifest", "pretrained_weights"]
    # another lr (another GPU count) isn't the recorded config
    other = OmegaConf.load(config_yaml)
    other.optim.lr *= 2
    OmegaConf.save(other, tmp_path / "other.yaml")
    with pytest.raises(ValueError, match="isn't the config"):
        stage_run.check(version, str(tmp_path / "other.yaml"))


def test_skipped_only_when_options_inputs_and_code_are_the_same(tmp_path, run_inputs):
    opts, weights, manifest = run_inputs
    stage = tmp_path / "stage"
    v1 = finished(begin(stage, opts)[1])
    assert begin(stage, opts, job="2") == ("skip", v1)
    # each of these runs again, as the next version
    changed = [
        lambda: begin(stage, opts[:-1] + ["train.seed=1"], job="3"),
        lambda: begin(stage, opts, world_size=8, job="4"),
        lambda: begin(stage, opts, job="5", code={**CODE, "dinov2": "d" * 40}),
    ]
    for n, run in enumerate(changed, start=3):
        action, version = run()
        assert action == "run" and version.name == f"v{n - 1}-{n}"
    # an unfinished run leaves latest; a changed input runs again
    assert (stage / LATEST).resolve() == v1
    weights.write_bytes(b"other weights")
    assert begin(stage, opts, job="6")[0] == "run"
    weights.write_bytes(b"weights")
    (manifest / "provenance.json").write_text('{"other": 1}')
    assert begin(stage, opts, job="7")[0] == "run"


def test_needs_pretrained_weights(tmp_path, run_inputs):
    opts, _, _ = run_inputs
    with pytest.raises(ValueError, match="pretrained_weights"):
        begin(tmp_path / "stage", [opts[0], "student.pretrained_weights="])


def test_cli_takes_slurm_train_sh_argument_order(tmp_path, run_inputs, monkeypatch, capsys):
    # slurm/train.sh: begin <run dir> --world-size <n> --config-file <yaml> key=value ...; the stage is the config's
    opts, _, _ = run_inputs
    import protossl_rad.tools.stage_runs as stage_runs

    calls = []
    monkeypatch.setenv("SLURM_JOB_ID", "9")
    monkeypatch.setenv("PROTOSSL_DINO_COMMIT", "commit")
    monkeypatch.setenv("PROTOSSL_DINO_REPO_URL", "https://example.org/repo")
    monkeypatch.setattr(stage_runs, "code_fingerprint", lambda repo, commit, paths: CODE)
    monkeypatch.setattr(stage_run, "begin", lambda *a: calls.append(a) or ("run", tmp_path, a[-2] and "5"))
    argv = ["begin", str(tmp_path / "run"), "--world-size", "8", "--config-file", CONFIG, *opts]
    stage_run.main(argv)
    stage = tmp_path / "run" / "learn-prototypes"
    assert calls == [(stage, CONFIG, opts, 8, "9", "commit", CODE, None, "https://example.org/repo")]
    assert capsys.readouterr().out.split() == ["run", str(tmp_path)]
    # with --resume-from, also the job to resume from
    stage_run.main(argv[:4] + ["--resume-from", str(tmp_path / "v1-5")] + argv[4:])
    assert calls[-1][-2] == tmp_path / "v1-5"
    assert capsys.readouterr().out.split() == ["run", str(tmp_path), "5"]
    for bad in ["--no-such-flag", "not-an-override"]:
        with pytest.raises(SystemExit):
            stage_run.main(argv + [bad])
    # without the bank, the stage is learn-backbone
    stage_run.main(argv + ["proto.enabled=false"])
    assert calls[-1][0] == tmp_path / "run" / "learn-backbone"
    capsys.readouterr()
    # the run dir, not a stage dir (slurm/train.sh before learn-backbone)
    with pytest.raises(SystemExit):
        stage_run.main(["begin", str(stage), *argv[2:]])


def test_resume_from_an_earlier_stop(tmp_path, run_inputs):
    # a run continues another of the same options but an earlier train.stop_iteration, inputs and code; the earlier
    # run's teacher checkpoint becomes an input, so the same continuation is skipped once it finished
    opts, _, _ = run_inputs
    stage = tmp_path / "stage"
    screen = finished(begin(stage, opts + ["train.stop_iteration=3069"])[1])
    longer = opts + ["train.stop_iteration=6139"]
    action, version, resume_job = stage_run.begin(stage, CONFIG, longer, 4, "2", "commit", CODE, screen)
    assert action == "run" and resume_job == "1"
    inputs = json.loads((version / ".run.json.pending").read_text())["inputs"]
    assert sorted(inputs) == ["data_manifest", "pretrained_weights", "resumed_from"]
    assert inputs["resumed_from"]["path"] == str((screen / "teacher_checkpoint.pth").resolve())
    finished(version)
    assert begin(stage, longer, job="3", resume_from=screen) == ("skip", version)
    # resuming into the schedule's end (no stop) is a later stop too
    assert begin(stage, opts, job="4", resume_from=screen)[0] == "run"
    bad = {
        "other options": lambda: begin(stage, longer + ["optim.base_lr=1e-4"], job="5", resume_from=screen),
        "stop later": lambda: begin(stage, opts + ["train.stop_iteration=3069"], job="6", resume_from=screen),
        "other code": lambda: begin(stage, longer, job="7", resume_from=screen, code={**CODE, "uv.lock": "e" * 40}),
        "other GPUs": lambda: begin(stage, longer, world_size=8, job="8", resume_from=screen),
        "not a finished run": lambda: begin(stage, longer, job="9", resume_from=tmp_path / "nothing"),
    }
    for name, attempt in bad.items():
        with pytest.raises(ValueError):
            attempt()
        print("rejected:", name)


def test_resume_an_unfinished_run(tmp_path, run_inputs, monkeypatch):
    # a run that didn't finish (cancelled, failed) is continued with the same options, inputs and code (but for the
    # records' code); its begin record becomes the input
    opts, _, _ = run_inputs
    stage = tmp_path / "stage"
    killed = begin(stage, opts)[1]
    action, version, resume_job = stage_run.begin(stage, CONFIG, opts, 4, "2", "commit", CODE, killed)
    assert action == "run" and version.name == "v2-2" and resume_job == "1"
    inputs = json.loads((version / ".run.json.pending").read_text())["inputs"]
    assert inputs["resumed_from"]["path"] == str((killed / ".run.json.pending").resolve())
    # a continuation that didn't finish either is continued in turn
    assert stage_run.begin(stage, CONFIG, opts, 4, "3", "commit", CODE, version)[2] == "2"
    # code that changed only in RECORD_KEEPING, between the recorded commit and this one
    records = "dinov2/train/stage_run.py"
    diffs = {"records": [records], "training": [records, "dinov2/train/train.py"]}
    seen = []
    monkeypatch.setattr(
        stage_run, "changed_code", lambda repo, url, earlier, commit: seen.append((url, earlier)) or diffs[commit]
    )
    other_code = {**CODE, "dinov2": "d" * 40}
    action, _, _ = stage_run.begin(stage, CONFIG, opts, 4, "4", "records", other_code, killed, "url")
    assert action == "run" and seen == [("url", "commit")]
    bad = {
        "other code": lambda: stage_run.begin(stage, CONFIG, opts, 4, "5", "training", other_code, killed, "url"),
        "no repo URL": lambda: stage_run.begin(stage, CONFIG, opts, 4, "6", "records", other_code, killed, None),
        "another stop": lambda: begin(stage, opts + ["train.stop_iteration=3069"], job="7", resume_from=killed),
        "other options": lambda: begin(stage, opts + ["optim.base_lr=1e-4"], job="8", resume_from=killed),
        "no run": lambda: begin(stage, opts, job="9", resume_from=stage / "v99-99"),
    }
    for name, attempt in bad.items():
        with pytest.raises(ValueError):
            attempt()
        print("rejected:", name)


def test_changed_code_between_commits(tmp_path):
    # a job's shallow clone of the later commit; the earlier one is fetched from the repo URL
    def git(repo, *args):
        done = subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True)
        return done.stdout.strip()

    origin = tmp_path / "origin"
    git(tmp_path, "init", "-q", str(origin))
    git(origin, "config", "user.email", "t@example.org")
    git(origin, "config", "user.name", "t")
    commits = []
    for files in [{"dinov2/train/stage_run.py": "a", "dinov2/train/train.py": "a", "uv.lock": "a", "slurm/x": "a"},
                  {"dinov2/train/stage_run.py": "b", "slurm/x": "b"}]:
        for name, text in files.items():
            (origin / name).parent.mkdir(parents=True, exist_ok=True)
            (origin / name).write_text(text)
        git(origin, "add", "-A")
        git(origin, "commit", "-q", "-m", "c")
        commits.append(git(origin, "rev-parse", "HEAD"))
    clone = tmp_path / "clone"
    git(tmp_path, "init", "-q", str(clone))
    git(clone, "fetch", "-q", "--depth", "1", f"file://{origin}", commits[1])
    git(clone, "-c", "advice.detachedHead=false", "checkout", "-q", "FETCH_HEAD")  # as slurm/job.sh
    assert stage_run.changed_code(clone, f"file://{origin}", *commits) == ["dinov2/train/stage_run.py"]
    assert git(clone, "rev-list", "--all").split() == [commits[1]]  # the clone is left as it was


def test_rewind_to_the_last_checkpoint(tmp_path):
    out = tmp_path / "out"
    (out / "eval").mkdir(parents=True)
    for it in [49209, 51799]:
        (out / "eval" / f"training_{it}").mkdir()
    (out / "model_0050504.rank_0.pth").write_bytes(b"ckpt")
    (out / "last_checkpoint.rank_0").write_text("model_0050504.rank_0.pth")
    lines = [json.dumps({"iteration": it, "total_loss": 1.0}) + "\n" for it in [50490, 50500, 50510, 50520]]
    (out / "training_metrics.json").write_text("".join(lines) + '{"iteration": 505')  # cut off by the kill
    usage = [json.dumps({"iteration": it, "winners": 9.0}) + "\n" for it in [48599, 51299]]  # train.head_usage
    (out / "head_usage.json").write_text("".join(usage))
    assert stage_run.rewind(out) == 50504
    assert (out / "training_metrics.json").read_text() == "".join(lines[:2])
    assert (out / "head_usage.json").read_text() == usage[0]
    assert sorted(p.name for p in (out / "eval").iterdir()) == ["training_49209"]
    assert stage_run.rewind(out) == 50504  # nothing past it any more
    (out / "last_checkpoint.rank_0").write_text("model_0046619.rank_0.pth")
    with pytest.raises(ValueError, match="names no checkpoint"):
        stage_run.rewind(out)
