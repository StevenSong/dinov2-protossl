# CPU tests of the DINO head export of runs without the prototype bank (dinov2.train.export_head): the teacher
# checkpoint without the backbone, same key names and tensors. run from the repo root:
#   python -m pytest tests
import pytest
import torch
from omegaconf import OmegaConf

from dinov2.train.export_head import export_head, get_args_parser, main
from test_export_backbone import plain_cfg
from test_export_protossl import make_cfg, make_teacher


def test_export_roundtrip(tmp_path):
    cfg = plain_cfg()
    state_dict = make_teacher(cfg).state_dict()
    checkpoint, config_file, output = tmp_path / "teacher_checkpoint.pth", tmp_path / "config.yaml", tmp_path / "out.pth"
    torch.save({"teacher": state_dict}, checkpoint)
    OmegaConf.save(cfg, config_file)
    args = ["--config-file", str(config_file), "--checkpoint", str(checkpoint), "--output", str(output)]
    main(get_args_parser().parse_args(args))

    head = torch.load(output, map_location="cpu", weights_only=True)
    assert list(head) == ["teacher"]
    expected = {k: v for k, v in state_dict.items() if k.startswith("dino_head.")}
    # the names protossl-rad's readout loads (weight-normed last layer: weight_g and weight_v)
    assert {"dino_head.mlp.0.weight", "dino_head.last_layer.weight_v", "dino_head.last_layer.weight_g"} <= set(expected)
    assert list(head["teacher"]) == list(expected)
    for k, v in expected.items():
        assert torch.equal(head["teacher"][k], v)
    assert [p.name for p in tmp_path.iterdir() if p.name.startswith(".")] == []

    with pytest.raises(FileExistsError):
        main(get_args_parser().parse_args(args))


def test_export_rejects_proto_runs_separate_heads_and_mismatched_checkpoints():
    with pytest.raises(ValueError, match="export_protossl"):
        export_head(make_cfg(), {})
    cfg = plain_cfg(ibot={"separate_head": True})
    with pytest.raises(ValueError, match="separate_head"):
        export_head(cfg, make_teacher(cfg).state_dict())
    cfg = plain_cfg()
    state_dict = make_teacher(cfg).state_dict()
    with pytest.raises(ValueError, match="besides them"):
        export_head(cfg, {**state_dict, "ibot_head.last_layer.weight_v": torch.zeros(1)})
    with pytest.raises(ValueError, match="besides them"):
        export_head(cfg, {k: v for k, v in state_dict.items() if not k.startswith("dino_head.")})
