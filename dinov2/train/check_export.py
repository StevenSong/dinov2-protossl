# check a ProtoSSL export against the teacher checkpoint it was made from, on GPU:
#   python -m dinov2.train.check_export --config-file <output_dir>/config.yaml \
#       --checkpoint <output_dir>/eval/<iteration>/teacher_checkpoint.pth --export <export>.pth
# the teacher runs in dinov2 (xformers attention), the export in protossl_rad (SDPA). both run in fp32 with TF32 off,
# so the attention kernels are the only intended difference. exits 1 if a max abs difference exceeds --atol

import argparse
import sys

import torch
from omegaconf import OmegaConf
from torch import nn

from dinov2.configs import dinov2_default_config
from dinov2.models import build_model_from_cfg
from dinov2.train.export_protossl import training_only_prefixes

FEATURES = ("x_norm_clstoken", "x_norm_patchtokens")


def load_teacher(cfg, checkpoint: str) -> nn.ModuleDict:
    # imported here so dinov2 doesn't require protossl_rad unless the prototype head is used
    from dinov2.layers.prototype_head import PrototypeHead

    backbone, embed_dim = build_model_from_cfg(cfg, only_teacher=True)
    head = PrototypeHead(
        n_prototypes=cfg.proto.n_prototypes,
        n_subprototypes=cfg.proto.n_subprototypes,
        dim=embed_dim,
        radius=cfg.proto.radius,
        chunk_size=cfg.proto.chunk_size,
    )
    teacher = nn.ModuleDict({"backbone": backbone, "dino_head": head})
    state_dict = torch.load(checkpoint, map_location="cpu", weights_only=True)["teacher"]
    state_dict = {k: v for k, v in state_dict.items() if not k.startswith(training_only_prefixes(cfg))}
    teacher.load_state_dict(state_dict, strict=True)
    return teacher


@torch.no_grad()
def max_differences(teacher, vit, bank, sizes, *, batch_size: int, seed: int) -> dict[str, float]:
    """
    random images of each (H, W) -> max abs difference of the features and prototype activations
    """
    from protossl_rad.prototypes import subtract_cls

    device = next(vit.parameters()).device
    generator = torch.Generator(device).manual_seed(seed)
    diffs = {}
    for h, w in sizes:
        x = torch.randn(batch_size, 3, h, w, generator=generator, device=device)
        grid = (h // vit.patch_size, w // vit.patch_size)
        ref, out = teacher.backbone.forward_features(x), vit.forward_features(x)
        ref_tokens = subtract_cls(ref["x_norm_clstoken"], ref["x_norm_patchtokens"])
        tokens = subtract_cls(out["x_norm_clstoken"], out["x_norm_patchtokens"])
        ref_act = teacher.dino_head({"x": (ref_tokens, grid)})["x"]
        act = bank(tokens, grid).activations
        for key in FEATURES:
            diffs[f"{key} {h}x{w}"] = (ref[key] - out[key]).abs().max().item()
        diffs[f"activations {h}x{w}"] = (ref_act - act).abs().max().item()
    return diffs


def get_args_parser():
    parser = argparse.ArgumentParser("Check a ProtoSSL export against its teacher checkpoint")
    parser.add_argument("--config-file", required=True, help="config.yaml written to the training output_dir")
    parser.add_argument("--checkpoint", required=True, help="teacher_checkpoint.pth written by train.do_test")
    parser.add_argument("--export", required=True, help="export_protossl.py's output for that checkpoint")
    parser.add_argument("--atol", type=float, default=1e-3, help="max abs difference allowed (default: %(default)s)")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    return parser


def main(args) -> int:
    from dinov2.layers.attention import XFORMERS_AVAILABLE
    from protossl_rad.models import load_pretrained

    if not torch.cuda.is_available():
        raise RuntimeError("needs a GPU (xformers attention is CUDA-only)")
    if not XFORMERS_AVAILABLE:
        raise RuntimeError("dinov2 is not using xformers (XFORMERS_DISABLED set or xformers missing)")
    # TF32 would add its own error to both sides
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    # defaults first, for configs saved before newer keys existed
    cfg = OmegaConf.merge(OmegaConf.create(dinov2_default_config), OmegaConf.load(args.config_file))
    device = torch.device("cuda")
    teacher = load_teacher(cfg, args.checkpoint).to(device).eval()
    vit, bank, _ = load_pretrained(args.export, chunk_size=cfg.proto.chunk_size)
    vit, bank = vit.to(device).eval(), bank.to(device)

    size, patch = cfg.crops.global_crops_size, cfg.student.patch_size
    # the native grid, and a non-square one that interpolates pos_embed
    sizes = [(size, size), (size - 4 * patch, size + 2 * patch)]
    diffs = max_differences(teacher, vit, bank, sizes, batch_size=args.batch_size, seed=args.seed)
    for name, diff in diffs.items():
        print(f"{name}: max abs difference {diff:.2e}{'  > atol' if diff > args.atol else ''}")
    failed = any(diff > args.atol for diff in diffs.values())
    print(f"{'FAILED' if failed else 'OK'}: {args.export} vs {args.checkpoint} (atol {args.atol:g})")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main(get_args_parser().parse_args()))
