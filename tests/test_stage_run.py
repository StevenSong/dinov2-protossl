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


def begin(stage_dir, opts, world_size=4, job="1", code=CODE):
    return stage_run.begin(stage_dir, CONFIG, opts, world_size, job, "commit", code)


def finished(version):
    (version / "protossl_export.pth").write_bytes(b"export")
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
    monkeypatch.setattr(stage_run, "begin", lambda *a: calls.append(a) or ("run", tmp_path))
    argv = ["begin", str(tmp_path / "stage"), "--world-size", "8", "--config-file", CONFIG, *opts]
    stage_run.main(argv)
    assert calls == [(tmp_path / "stage", CONFIG, opts, 8, "9", "commit", CODE)]
    assert capsys.readouterr().out.split() == ["run", str(tmp_path)]
    for bad in ["--no-such-flag", "not-an-override"]:
        with pytest.raises(SystemExit):
            stage_run.main(argv + [bad])
