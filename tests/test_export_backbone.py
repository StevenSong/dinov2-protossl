# CPU tests of the backbone export of runs without the prototype bank (dinov2.train.export_backbone): a plain ViT state
# dict with the released weights' flat keys that protossl_rad's ViT loads strictly and computes the teacher's features
# with. run from the repo root:
#   python -m pytest tests
import pytest
import torch
from omegaconf import OmegaConf

from dinov2.models.vision_transformer import vit_small
from dinov2.train.export_backbone import export_backbone, get_args_parser, main
from protossl_rad.models import VisionTransformer
from test_export_protossl import GLOBAL, PATCH, SIZES, assert_same_features, make_cfg, make_teacher

HEADS = {"dino": {"head_n_prototypes": 16, "head_hidden_dim": 32, "head_bottleneck_dim": 8},
         "ibot": {"head_n_prototypes": 12, "head_hidden_dim": 32, "head_bottleneck_dim": 8}}


def plain_cfg(**overrides):
    cfg = make_cfg(proto={"enabled": False}, **HEADS)
    return OmegaConf.merge(cfg, OmegaConf.create(overrides))


@torch.no_grad()
@pytest.mark.parametrize("separate_head", [False, True])
def test_export_roundtrip(tmp_path, separate_head):
    cfg = plain_cfg(ibot={"separate_head": separate_head})
    teacher = make_teacher(cfg)
    assert any(k.startswith("dino_head.") for k in teacher.state_dict())
    assert any(k.startswith("ibot_head.") for k in teacher.state_dict()) == separate_head
    # the run's init, as the released weights: flat keys
    init = tmp_path / "init.pth"
    torch.save(vit_small(patch_size=PATCH, img_size=GLOBAL, init_values=1e-5, block_chunks=0).state_dict(), init)
    cfg.student.pretrained_weights = str(init)
    checkpoint, config_file, output = tmp_path / "teacher_checkpoint.pth", tmp_path / "config.yaml", tmp_path / "out.pth"
    torch.save({"teacher": teacher.state_dict()}, checkpoint)
    OmegaConf.save(cfg, config_file)
    args = ["--config-file", str(config_file), "--checkpoint", str(checkpoint), "--output", str(output)]
    main(get_args_parser().parse_args(args))

    state = torch.load(output, map_location="cpu", weights_only=True)
    assert set(state) == set(torch.load(init, weights_only=True))
    _, vit_kwargs = export_backbone(cfg, teacher.state_dict())
    vit = VisionTransformer(**vit_kwargs)
    vit.load_state_dict(state, strict=True)
    vit.eval()
    for size in SIZES:
        x = torch.randn(2, 3, *size)
        assert_same_features(teacher.backbone.forward_features(x), vit.forward_features(x))
    assert [p.name for p in tmp_path.iterdir() if p.name.startswith(".")] == []

    with pytest.raises(FileExistsError):
        main(get_args_parser().parse_args(args))


def test_export_checks_against_the_init(tmp_path):
    # an init of another shape (here: another position embedding grid) fails the check, and no output is left behind
    cfg = plain_cfg()
    init = tmp_path / "init.pth"
    torch.save(vit_small(patch_size=PATCH, img_size=GLOBAL + PATCH, init_values=1e-5).state_dict(), init)
    cfg.student.pretrained_weights = str(init)
    checkpoint, config_file, output = tmp_path / "teacher_checkpoint.pth", tmp_path / "config.yaml", tmp_path / "out.pth"
    torch.save({"teacher": make_teacher(plain_cfg()).state_dict()}, checkpoint)
    OmegaConf.save(cfg, config_file)
    with pytest.raises(ValueError, match="other keys or shapes"):
        main(get_args_parser().parse_args(
            ["--config-file", str(config_file), "--checkpoint", str(checkpoint), "--output", str(output)]))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["config.yaml", "init.pth", "teacher_checkpoint.pth"]


def test_export_rejects_proto_runs_and_mismatched_checkpoints():
    with pytest.raises(ValueError, match="export_protossl"):
        export_backbone(make_cfg(), {})
    cfg = plain_cfg()
    state_dict = make_teacher(cfg).state_dict()
    with pytest.raises(ValueError, match="besides them"):
        export_backbone(cfg, {**state_dict, "cls_head.last_layer.weight": torch.zeros(1)})
    with pytest.raises(ValueError, match="besides them"):
        export_backbone(cfg, {k: v for k, v in state_dict.items() if not k.startswith("backbone.")})
    # the checkpoint has LayerScale, the config doesn't
    with pytest.raises(RuntimeError, match="Unexpected key"):
        export_backbone(plain_cfg(student={"layerscale": None}), state_dict)
