# export a ProtoSSL teacher (ViT + prototype bank) for downstream use without dinov2, see protossl_rad.models:
#   python -m dinov2.train.export_protossl --config-file <output_dir>/config.yaml \
#       --checkpoint <output_dir>/eval/<iteration>/teacher_checkpoint.pth \
#       [--data-record <output_dir>/data_manifest.json] --output <export>.pth
# the student is not exported, it is only kept in the training checkpoints

import argparse
import json
import os

import torch
from omegaconf import OmegaConf

from dinov2.configs import dinov2_default_config
from dinov2.data.cxr.augmentations import RAD_DINO_MEAN, RAD_DINO_STD
from dinov2.data.transforms import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from dinov2.models import build_model_from_cfg, vit_img_size
from dinov2.utils.utils import _flat_block_key

BANK_KEY = "dino_head.last_layer.prototypes"


def training_only_prefixes(cfg) -> tuple[str, ...]:
    # the teacher state dict keys of the training-only heads the run enabled, which aren't exported
    enabled = {
        "dino_head.projectors.": cfg.proto.projector,
        "cls_head.": cfg.proto.cls_head,
        "ibot_head.": cfg.proto.patch_ibot_head,
    }
    return tuple(prefix for prefix, on in enabled.items() if on)


def _normalization(cfg):
    # the mean / std the training augmentation normalized with
    if cfg.train.cxr_augmentation:
        return RAD_DINO_MEAN, RAD_DINO_STD
    if cfg.train.cell_augmentation:
        raise NotImplementedError("export of cell_augmentation runs")
    return IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD


def check_vit(cfg) -> None:
    student = cfg.student
    if student.num_register_tokens or student.ffn_layer != "mlp" or student.channel_adaptive:
        raise NotImplementedError("protossl_rad's ViT has no register tokens, SwiGLU FFN or channel-adaptive input")


def flat_backbone(cfg, backbone: dict[str, torch.Tensor]) -> tuple[dict[str, torch.Tensor], dict]:
    """
    the teacher's backbone entries (without the "backbone." prefix) -> the same state dict with DINOv2's native flat
    keys (as the released dinov2_vitb14_pretrain.pth), and the protossl_rad.models.VisionTransformer kwargs it loads in
    """
    check_vit(cfg)
    student = cfg.student
    # the training layout (e.g. block_chunks), checked strictly against the run's config
    model, embed_dim = build_model_from_cfg(cfg, only_teacher=True)
    model.load_state_dict(backbone, strict=True)
    backbone = {_flat_block_key(k): v for k, v in backbone.items()}
    vit = {
        "img_size": vit_img_size(cfg),
        "patch_size": student.patch_size,
        "embed_dim": embed_dim,
        "depth": model.n_blocks,
        "num_heads": model.num_heads,
        "mlp_ratio": backbone["blocks.0.mlp.fc1.weight"].shape[0] / embed_dim,
        "in_chans": student.in_chans,
        "qkv_bias": student.qkv_bias,
        "proj_bias": student.proj_bias,
        "ffn_bias": student.ffn_bias,
        "layerscale": student.layerscale,
        "interpolate_antialias": student.interpolate_antialias,
        "interpolate_offset": student.interpolate_offset,
    }
    return backbone, vit


def export_protossl(cfg, teacher_state_dict: dict[str, torch.Tensor], meta: dict | None = None) -> dict:
    """
    training config + a teacher state dict as saved by train.do_test -> protossl_rad.models export dict
    """
    # imported here so dinov2 doesn't require protossl_rad unless the prototype head is used
    from protossl_rad.models import make_export

    if not cfg.proto.enabled:
        raise ValueError("not a ProtoSSL run (proto.enabled is false)")
    check_vit(cfg)
    backbone = {k.removeprefix("backbone."): v for k, v in teacher_state_dict.items() if k.startswith("backbone.")}
    others = sorted(
        k
        for k in set(teacher_state_dict) - {f"backbone.{k}" for k in backbone}
        if not k.startswith(training_only_prefixes(cfg))
    )
    if others != [BANK_KEY]:
        raise ValueError(f"expected the backbone and {BANK_KEY} in the teacher state dict, besides the backbone: {others}")
    backbone, vit = flat_backbone(cfg, backbone)

    mean, std = _normalization(cfg)
    return make_export(
        backbone=backbone,
        prototypes=teacher_state_dict[BANK_KEY],
        vit=vit,
        radius=cfg.proto.radius,
        preprocessing={"image_size": cfg.crops.global_crops_size, "mean": list(mean), "std": list(std)},
        meta={**(meta or {}), "train_config": OmegaConf.to_yaml(cfg)},
    )


def get_args_parser():
    parser = argparse.ArgumentParser("Export a ProtoSSL teacher (ViT + prototype bank)")
    parser.add_argument("--config-file", required=True, help="config.yaml written to the training output_dir")
    parser.add_argument("--checkpoint", required=True, help="teacher_checkpoint.pth written by train.do_test")
    parser.add_argument(
        "--data-record",
        help="data_manifest.json written to the training output_dir (CXRPretrain runs): its keys go into the meta",
    )
    parser.add_argument("--output", required=True, help="export path, must not exist")
    return parser


def main(args):
    if os.path.exists(args.output):
        raise FileExistsError(args.output)
    # defaults first, for configs saved before newer keys existed
    cfg = OmegaConf.merge(OmegaConf.create(dinov2_default_config), OmegaConf.load(args.config_file))
    teacher = torch.load(args.checkpoint, map_location="cpu", weights_only=True)["teacher"]
    # the stage's provenance under protossl_rad trainer's key names, which protossl_rad.tools.verify_runs reads; the
    # weights' sha256 is the config's, which training checked them against
    meta = {
        "pipeline_stage": "learn-prototypes",
        "pretrained_weights": os.path.abspath(cfg.student.pretrained_weights) if cfg.student.pretrained_weights else None,
        "pretrained_weights_sha256": cfg.student.pretrained_weights_sha256 or None,
        "checkpoint": os.path.abspath(args.checkpoint),
        "config_file": os.path.abspath(args.config_file),
        "commit": os.environ.get("PROTOSSL_DINO_COMMIT"),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    }
    if args.data_record is not None:
        with open(args.data_record) as f:
            meta.update(json.load(f))
    export = export_protossl(cfg, teacher, meta=meta)
    torch.save(export, args.output)
    print(f"Exported {args.checkpoint} to {args.output}")


if __name__ == "__main__":
    main(get_args_parser().parse_args())
