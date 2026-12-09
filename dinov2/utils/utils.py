# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

import hashlib
import logging
import os
import random
import re
import subprocess
from urllib.parse import urlparse

import numpy as np
import torch
from torch import nn


logger = logging.getLogger("dinov2")


def load_pretrained_weights(model, pretrained_weights, checkpoint_key):
    if urlparse(pretrained_weights).scheme:  # If it looks like an URL
        kwargs = {}
        # See https://github.com/pytorch/pytorch/releases/tag/v2.1.0 (Misc / #98479)
        if torch.__version__ >= (2, 1):
            kwargs["weights_only"] = True
        state_dict = torch.hub.load_state_dict_from_url(pretrained_weights, map_location="cpu", **kwargs)
    else:
        state_dict = torch.load(pretrained_weights, map_location="cpu")
    if checkpoint_key is not None and checkpoint_key in state_dict:
        logger.info(f"Take key {checkpoint_key} in provided checkpoint dict")
        state_dict = state_dict[checkpoint_key]
    # remove `module.` prefix
    state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
    # remove `backbone.` prefix induced by multicrop wrapper
    state_dict = {k.replace("backbone.", ""): v for k, v in state_dict.items()}
    msg = model.load_state_dict(state_dict, strict=False)
    logger.info("Pretrained weights found at {} and loaded with msg: {}".format(pretrained_weights, msg))


def _flat_block_key(key):
    # blocks.{chunk}.{i}.* (block_chunks > 0) -> blocks.{i}.*; flat keys are unchanged
    return re.sub(r"^blocks\.\d+\.(\d+)\.", r"blocks.\1.", key)


def file_sha256(path, chunk_size=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def load_backbone_weights(model, path, sha256):
    """
    Strictly load a backbone-only state dict (e.g. the released dinov2_vitb14_pretrain.pth) into a
    DinoVisionTransformer. Block keys are remapped between flat and chunked layouts, so the checkpoint and
    the model may use different block_chunks. Any missing/unexpected key or shape mismatch raises.
    The file must have the given sha256 (weights are pre-pulled per node, so check the copy actually read).
    """
    actual = file_sha256(path)
    if actual != sha256:
        raise ValueError(f"sha256 of {path} is {actual}, expected {sha256}")
    state_dict = torch.load(path, map_location="cpu", weights_only=True)
    flat_to_model = {_flat_block_key(k): k for k in model.state_dict()}
    state_dict = {flat_to_model.get(_flat_block_key(k), k): v for k, v in state_dict.items()}
    model.load_state_dict(state_dict, strict=True)
    logger.info(f"Loaded backbone weights from {path}")


def load_head_weights(head, path, sha256):
    """
    Strictly load a DINOHead state dict (e.g. RAD-DINO's released dino_head.safetensors, a .safetensors file, or a
    torch state dict) into a DINOHead. The file must have the given sha256, as load_backbone_weights.
    """
    actual = file_sha256(path)
    if actual != sha256:
        raise ValueError(f"sha256 of {path} is {actual}, expected {sha256}")
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file

        state_dict = load_file(path)
    else:
        state_dict = torch.load(path, map_location="cpu", weights_only=True)
    head.load_state_dict(state_dict, strict=True)
    logger.info(f"Loaded head weights from {path}")


def fix_random_seeds(seed=31):
    """
    Fix random seeds.
    """
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


def get_sha():
    cwd = os.path.dirname(os.path.abspath(__file__))

    def _run(command):
        return subprocess.check_output(command, cwd=cwd).decode("ascii").strip()

    sha = "N/A"
    diff = "clean"
    branch = "N/A"
    try:
        sha = _run(["git", "rev-parse", "HEAD"])
        subprocess.check_output(["git", "diff"], cwd=cwd)
        diff = _run(["git", "diff-index", "HEAD"])
        diff = "has uncommitted changes" if diff else "clean"
        branch = _run(["git", "rev-parse", "--abbrev-ref", "HEAD"])
    except Exception:
        pass
    message = f"sha: {sha}, status: {diff}, branch: {branch}"
    return message


class CosineScheduler(object):
    def __init__(self, base_value, final_value, total_iters, warmup_iters=0, start_warmup_value=0, freeze_iters=0):
        super().__init__()
        self.final_value = final_value
        self.total_iters = total_iters

        freeze_schedule = np.zeros((freeze_iters))

        warmup_schedule = np.linspace(start_warmup_value, base_value, warmup_iters)

        iters = np.arange(total_iters - warmup_iters - freeze_iters)
        schedule = final_value + 0.5 * (base_value - final_value) * (1 + np.cos(np.pi * iters / len(iters)))
        self.schedule = np.concatenate((freeze_schedule, warmup_schedule, schedule))

        assert len(self.schedule) == self.total_iters

    def __getitem__(self, it):
        if it >= self.total_iters:
            return self.final_value
        else:
            return self.schedule[it]


def has_batchnorms(model):
    bn_types = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)
    for name, module in model.named_modules():
        if isinstance(module, bn_types):
            return True
    return False
