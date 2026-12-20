# export a teacher's backbone alone, as a plain ViT state dict with the released dinov2_vitb14_pretrain.pth's key names,
# for runs without a prototype bank (DINOv2's own heads, proto.enabled false):
#   python -m dinov2.train.export_backbone --config-file <output_dir>/config.yaml \
#       --checkpoint <output_dir>/eval/<iteration>/teacher_checkpoint.pth --output <backbone>.pth
# protossl_rad.models.VisionTransformer loads it with strict=True (protossl_rad.tools.linear_probe takes its ViT config
# and preprocessing from a reference export); checked here before it is written. The heads and the student are not
# exported, they are only kept in the teacher and training checkpoints

import argparse
import os

import torch
from omegaconf import OmegaConf

from dinov2.configs import dinov2_default_config
from dinov2.train.export_protossl import check_vit, flat_backbone

# the teacher state dict keys of DINOv2's heads (ibot_head only with ibot.separate_head)
HEAD_PREFIXES = ("dino_head.", "ibot_head.")


def export_backbone(cfg, teacher_state_dict: dict[str, torch.Tensor]) -> tuple[dict[str, torch.Tensor], dict]:
    """
    training config + a teacher state dict as saved by train.do_test -> (flat backbone state dict, the
    protossl_rad.models.VisionTransformer kwargs it loads in)
    """
    if cfg.proto.enabled:
        raise ValueError("a ProtoSSL run (proto.enabled): export it with dinov2.train.export_protossl")
    check_vit(cfg)
    backbone = {k.removeprefix("backbone."): v for k, v in teacher_state_dict.items() if k.startswith("backbone.")}
    others = sorted(k for k in teacher_state_dict if not k.startswith(("backbone.", *HEAD_PREFIXES)))
    if others or not backbone:
        raise ValueError(f"expected the backbone and DINOv2's heads in the teacher state dict, besides them: {others}")
    return flat_backbone(cfg, backbone)


def check_loads(path: str, vit: dict, like: str | None = None) -> None:
    """
    the written file loads strictly in protossl_rad's ViT; with like (e.g. the run's pretrained weights), it has like's
    keys and shapes
    """
    from protossl_rad.models import VisionTransformer

    state = torch.load(path, map_location="cpu", weights_only=True)
    VisionTransformer(**vit).load_state_dict(state, strict=True)
    if like is not None:
        ref = torch.load(like, map_location="cpu", weights_only=True)
        shapes = {k: tuple(v.shape) for k, v in state.items()}
        if shapes != {k: tuple(v.shape) for k, v in ref.items()}:
            raise ValueError(f"{path} has other keys or shapes than {like}")


def get_args_parser():
    parser = argparse.ArgumentParser("Export a teacher's backbone (plain ViT state dict)")
    parser.add_argument("--config-file", required=True, help="config.yaml written to the training output_dir")
    parser.add_argument("--checkpoint", required=True, help="teacher_checkpoint.pth written by train.do_test")
    parser.add_argument("--output", required=True, help="export path, must not exist")
    return parser


def main(args):
    if os.path.exists(args.output):
        raise FileExistsError(args.output)
    # defaults first, for configs saved before newer keys existed
    cfg = OmegaConf.merge(OmegaConf.create(dinov2_default_config), OmegaConf.load(args.config_file))
    teacher = torch.load(args.checkpoint, map_location="cpu", weights_only=True)["teacher"]
    backbone, vit = export_backbone(cfg, teacher)
    # written under a temporary name, so the output exists only once it is checked
    tmp = os.path.join(os.path.dirname(os.path.abspath(args.output)), f".{os.path.basename(args.output)}.tmp")
    torch.save(backbone, tmp)
    try:
        check_loads(tmp, vit, cfg.student.pretrained_weights or None)
    except BaseException:
        os.remove(tmp)
        raise
    os.replace(tmp, args.output)
    print(f"Exported {args.checkpoint}'s backbone to {args.output}")


if __name__ == "__main__":
    main(get_args_parser().parse_args())
