# export a teacher's DINO head alone, for runs without a prototype bank (DINOv2's own heads, proto.enabled false):
#   python -m dinov2.train.export_head --config-file <output_dir>/config.yaml \
#       --checkpoint <output_dir>/eval/<iteration>/teacher_checkpoint.pth --output <dino_head>.pth
# the file is the teacher checkpoint without the backbone, {"teacher": {"dino_head.<...>": tensor}}, under the
# checkpoint's own key names (mlp.{0,2,4}.{weight,bias}, last_layer.weight_g/weight_v), so its prototypes can be read
# out per checkpoint as the bank's are. Only for runs whose iBOT loss shares this head (ibot.separate_head false)

import argparse
import os

import torch
from omegaconf import OmegaConf

from dinov2.configs import dinov2_default_config

PREFIX = "dino_head."


def export_head(cfg, teacher_state_dict: dict[str, torch.Tensor]) -> dict[str, dict[str, torch.Tensor]]:
    """
    training config + a teacher state dict as saved by train.do_test -> {"teacher": the dino_head.* tensors}
    """
    if cfg.proto.enabled:
        raise ValueError("a ProtoSSL run (proto.enabled): export its bank with dinov2.train.export_protossl")
    if cfg.ibot.separate_head:
        raise ValueError("ibot.separate_head: the iBOT loss has its own head, which this export would leave out")
    head = {k: v for k, v in teacher_state_dict.items() if k.startswith(PREFIX)}
    others = sorted(k for k in teacher_state_dict if not k.startswith(("backbone.", PREFIX)))
    if others or not head:
        raise ValueError(f"expected the backbone and the DINO head in the teacher state dict, besides them: {others}")
    return {"teacher": head}


def get_args_parser():
    parser = argparse.ArgumentParser("Export a teacher's DINO head (teacher checkpoint without the backbone)")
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
    head = export_head(cfg, teacher)
    # written under a temporary name, so the output exists only once it is complete
    tmp = os.path.join(os.path.dirname(os.path.abspath(args.output)), f".{os.path.basename(args.output)}.tmp")
    torch.save(head, tmp)
    os.replace(tmp, args.output)
    print(f"Exported {args.checkpoint}'s DINO head to {args.output}")


if __name__ == "__main__":
    main(get_args_parser().parse_args())
