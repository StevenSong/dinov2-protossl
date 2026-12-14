# CPU tests of ProtoSSL MCR as a stage run (dinov2.train.stage_run on protossl_rad.tools.stage_runs): the recorded
# options are the config train.py writes, and a stage is skipped only when options, inputs and code are all the same
import argparse
import json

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


def begin(stage_dir, opts, world_size=4, job="1", code=CODE, resume_from=None):
    action, version, resume_job = stage_run.begin(
        stage_dir, CONFIG, opts, world_size, job, "commit", code, resume_from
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
    # slurm/train.sh: begin <stage_dir> --world-size <n> --config-file <yaml> key=value ...
    opts, _, _ = run_inputs
    import protossl_rad.tools.stage_runs as stage_runs

    calls = []
    monkeypatch.setenv("SLURM_JOB_ID", "9")
    monkeypatch.setenv("PROTOSSL_DINO_COMMIT", "commit")
    monkeypatch.setattr(stage_runs, "code_fingerprint", lambda repo, commit, paths: CODE)
    monkeypatch.setattr(stage_run, "begin", lambda *a: calls.append(a) or ("run", tmp_path, a[-1] and "5"))
    argv = ["begin", str(tmp_path / "stage"), "--world-size", "8", "--config-file", CONFIG, *opts]
    stage_run.main(argv)
    assert calls == [(tmp_path / "stage", CONFIG, opts, 8, "9", "commit", CODE, None)]
    assert capsys.readouterr().out.split() == ["run", str(tmp_path)]
    # with --resume-from, also the job to resume from
    stage_run.main(argv[:4] + ["--resume-from", str(tmp_path / "v1-5")] + argv[4:])
    assert calls[-1][-1] == tmp_path / "v1-5"
    assert capsys.readouterr().out.split() == ["run", str(tmp_path), "5"]
    for bad in ["--no-such-flag", "not-an-override"]:
        with pytest.raises(SystemExit):
            stage_run.main(argv + [bad])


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
