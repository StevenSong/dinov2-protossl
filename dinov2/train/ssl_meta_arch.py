# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

from functools import partial
import logging
import math
import random

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.distributed.fsdp._traversal_utils import _get_fsdp_states

from dinov2.loss import DINOLoss, iBOTPatchLoss, KoLeoLoss
from dinov2.loss.sinkhorn_knopp import _all_reduce, sinkhorn_knopp
from dinov2.models import build_model_from_cfg
from dinov2.layers import DINOHead
from dinov2.utils.utils import has_batchnorms, load_backbone_weights, load_head_weights
from dinov2.utils.param_groups import get_params_groups_with_decay, fuse_params_groups
from dinov2.fsdp import get_fsdp_wrapper, ShardedGradScaler, get_fsdp_modules, reshard_fsdp_model

from dinov2.models.vision_transformer import BlockChunk


try:
    from xformers.ops import fmha
except ImportError:
    raise AssertionError("xFormers is required for training")


logger = logging.getLogger("dinov2")

_FSDP_STREAM_ATTRS = (
    "_default_stream",
    "_unshard_stream",
    "_post_backward_stream",
    "_pre_unshard_stream",
    "_all_reduce_stream",
)


def _random_window(tokens, grid_size, window_size):
    # (B, h * w, D) row-major tokens -> (B, wh * ww, D) tokens of one random wh x ww window, the same for every image
    (h, w), (wh, ww) = grid_size, (min(window_size[0], grid_size[0]), min(window_size[1], grid_size[1]))
    top, left = random.randint(0, h - wh), random.randint(0, w - ww)
    return tokens.unflatten(1, (h, w))[:, top : top + wh, left : left + ww].flatten(1, 2)


def _center_per_group(x, groups=None):
    """
    (R, P) -> (R, P) float, each row less the mean of its group's rows on every rank (groups (R,) integer ids, as
    sinkhorn_knopp's; None = one group)
    """
    x = x.float()
    if groups is None:
        groups = torch.zeros(x.shape[0], dtype=torch.long, device=x.device)
    local_max = groups.max().reshape(1) if groups.numel() else groups.new_zeros(1)
    n_groups = int(_all_reduce(local_max, op=dist.ReduceOp.MAX)) + 1
    one_hot = F.one_hot(groups, n_groups).to(x.dtype)  # (R, G)
    sums, counts = _all_reduce(one_hot.T @ x), _all_reduce(one_hot.sum(0))
    return x - (sums / counts.clamp_min(1)[:, None])[groups]


def _correlation_loss(student_output_list, teacher_out_softmaxed_centered_list):
    """
    DINOLoss.forward (and its argument names) with 1 - the mean product of per-row standardized vectors (their
    correlation) in place of the cross-entropy: summed over every (student, teacher) pair of the lists, averaged
    over rows
    """
    total_loss = 0
    for s in student_output_list:
        for t in teacher_out_softmaxed_centered_list:
            total_loss += (1 - (s.float() * t.float()).mean(-1)).mean()
    return total_loss


def _standardize(x):
    # over the last dim: the activations' variance over the prototypes is ~1e-4 at init, LayerNorm's default eps
    # would shrink it
    return F.layer_norm(x.float(), x.shape[-1:], eps=1e-8)


@torch.no_grad()
def _temperature_for_entropy(logits, target_entropy, n_iterations=40, low=1e-4, high=1e4):
    """
    (R, P) logits -> the temperature T at which softmax(logits / T)'s mean per-row entropy over every rank's rows is
    target_entropy nats (bisection in log T; the entropy rises with T), clipped to [low, high]
    """
    logits = logits.float()
    n_rows = _all_reduce(logits.new_tensor(float(logits.shape[0])))

    def mean_entropy(t):
        p = F.softmax(logits / t, dim=-1)
        return _all_reduce(torch.special.entr(p).sum()) / n_rows

    log_low, log_high = math.log(low), math.log(high)
    for _ in range(n_iterations):
        mid = (log_low + log_high) / 2
        if mean_entropy(math.exp(mid)) < target_entropy:
            log_low = mid
        else:
            log_high = mid
    return math.exp((log_low + log_high) / 2)


def _scale_grad(x, scale):
    # x, with the gradient that flows back through it multiplied by scale
    if scale == 1:
        return x
    if scale == 0:
        return x.detach()
    return x.detach() + scale * (x - x.detach())


# rows of the running usage estimate: source ids must be below this
_MAX_USAGE_SOURCES = 8


def head_usage_stats(counts):
    """
    train.head_usage: how many of the DINO head's outputs win and how much the winner gives away the source, from
    counts (sources, outputs): the global crops of each source whose teacher logits peak at each output. A dict of
    floats: crops; winners, the outputs that won any crop; winner_perplexity, exp of the winners' entropy (the
    number of equally used outputs with the same spread); top_winner_share, the busiest output's share of the crops;
    source_accuracy, the share of crops whose source is its winner's majority source, next to source_majority, the
    largest source's share (what a winner that tells nothing scores); source_nmi, I(winner; source) / H(source), next
    to source_nmi_chance, the Miller-Madow bias of that plug-in estimate, (winners - 1)(sources - 1) / (2 crops H),
    what independent winner and source score on average; and crops_<s> per source s
    """
    counts = counts.double()
    n = counts.sum()
    if n == 0:
        raise ValueError("head_usage_stats: no crops counted")
    p = counts / n
    p_source, p_winner = p.sum(1), p.sum(0)
    entropy_source = torch.special.entr(p_source).sum()
    entropy_winner = torch.special.entr(p_winner).sum()
    mutual = entropy_source + entropy_winner - torch.special.entr(p).sum()
    winners, sources = int((p_winner > 0).sum()), int((p_source > 0).sum())
    stats = {
        "crops": n.item(),
        "winners": float(winners),
        "winner_perplexity": entropy_winner.exp().item(),
        "top_winner_share": p_winner.max().item(),
        "source_accuracy": p.max(0).values.sum().item(),
        "source_majority": p_source.max().item(),
        "source_nmi": (mutual / entropy_source).item() if entropy_source > 0 else 0.0,
        "source_nmi_chance": (
            ((winners - 1) * (sources - 1) / (2 * n * entropy_source)).item() if entropy_source > 0 else 0.0
        ),
    }
    stats.update({f"crops_{s}": counts[s].sum().item() for s in range(counts.shape[0]) if counts[s].sum() > 0})
    return stats


def _usage_loss(activations, sources, estimate, *, temp, momentum, n_crops):
    """
    the bank usage term (proto.usage_*). activations (n_crops * B, P) crop-major, of this rank's images; sources (B,)
    source ids or None (one group); estimate (_MAX_USAGE_SOURCES, P) the running per-source usage, updated in place
    (all zeros = a source not seen yet). returns the loss to backpropagate on this rank, its value (the same on every
    rank) and the diagnostics
    """
    n_images, n_prototypes = activations.shape[0] // n_crops, activations.shape[1]
    usage = F.softmax(activations.float() / temp, dim=-1)
    diagnostics = {"diag_usage_image_entropy": torch.special.entr(usage.detach()).sum(-1).mean()}
    usage = usage.view(n_crops, n_images, n_prototypes).mean(0)  # an image's crops count once
    if sources is None:
        sources = torch.zeros(n_images, dtype=torch.long, device=usage.device)
    if n_images and int(sources.max()) >= _MAX_USAGE_SOURCES:
        raise ValueError(f"the usage term takes at most {_MAX_USAGE_SOURCES} sources")
    sums = usage.new_zeros(_MAX_USAGE_SOURCES, n_prototypes).index_add(0, sources, usage)
    counts = _all_reduce(torch.bincount(sources, minlength=_MAX_USAGE_SOURCES).float())
    # the global batch's sums, with gradient through this rank's images only
    sums = _all_reduce(sums.detach().clone()) + (sums - sums.detach())
    present = counts > 0
    batch = sums[present] / counts[present, None]
    with torch.no_grad():
        previous = estimate[present]
        previous = torch.where(previous.sum(-1, keepdim=True) > 0, previous, batch)  # a new source starts here
        mixed = momentum * previous + (1 - momentum) * batch
        estimate[present] = mixed
    # the gradient of -H(mixed) / (1 - momentum) with respect to batch is log(mixed) + 1, and the softmax drops the 1
    value = (batch * mixed.clamp_min(1e-12).log()).sum(-1).mean()
    diagnostics["diag_usage_batch_entropy"] = torch.special.entr(batch.detach()).sum(-1).mean()
    diagnostics["diag_usage_window_entropy"] = torch.special.entr(mixed).sum(-1).mean()
    # the sources the running estimate has seen so far (the same on every rank)
    diagnostics["diag_usage_sources"] = (estimate.sum(-1) > 0).sum().float()
    # FSDP averages the ranks' gradients, and each rank's carries only its own images' share of the global term's
    world = dist.get_world_size() if dist.is_initialized() else 1
    return world * value, value.detach(), diagnostics


def _sample_tokens(tokens, n):
    # (B, N, D) -> (B, n, D), n distinct random tokens of each image
    idx = torch.rand(tokens.shape[:2], device=tokens.device).argsort(dim=1)[:, :n]
    return tokens.gather(1, idx[..., None].expand(-1, -1, tokens.shape[-1]))


class SSLMetaArch(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.fp16_scaler = ShardedGradScaler() if cfg.compute_precision.grad_scaler else None

        student_model_dict = dict()
        teacher_model_dict = dict()

        student_backbone, teacher_backbone, embed_dim = build_model_from_cfg(cfg)
        student_model_dict["backbone"] = student_backbone
        teacher_model_dict["backbone"] = teacher_backbone
        logger.info(f"OPTIONS -- architecture : embed_dim: {embed_dim}")

        if cfg.student.pretrained_weights:
            # teacher is initialized from the student in prepare_for_distributed_training
            logger.info(f"OPTIONS -- pretrained weights: loading from {cfg.student.pretrained_weights}")
            load_backbone_weights(
                student_backbone, cfg.student.pretrained_weights, cfg.student.pretrained_weights_sha256
            )

        self.embed_dim = embed_dim
        self.do_proto = cfg.proto.enabled
        if cfg.proto.projector not in (False, True, "image"):
            raise ValueError(f"proto.projector must be false, true or image, got {cfg.proto.projector}")
        # which paths of the bank go through a projector
        self.proto_image_projector = self.do_proto and bool(cfg.proto.projector)
        self.proto_patch_projector = self.do_proto and cfg.proto.projector is True
        self.proto_projector = self.proto_image_projector or self.proto_patch_projector
        self.proto_cls_head = self.do_proto and cfg.proto.cls_head
        self.proto_patch_ibot_head = self.do_proto and cfg.proto.patch_ibot_head
        self.dino_out_dim = (
            cfg.proto.n_prototypes if self.do_proto and not self.proto_image_projector else cfg.dino.head_n_prototypes
        )

        self.do_dino = cfg.dino.loss_weight > 0
        self.do_koleo = cfg.dino.koleo_loss_weight > 0
        self.do_ibot = cfg.ibot.loss_weight > 0
        self.ibot_separate_head = cfg.ibot.separate_head

        # train.head_usage: this epoch's head winners per source (head_usage_record), counted on this rank
        self.head_usage = cfg.train.head_usage
        self.head_usage_counts = None
        if self.head_usage and (self.do_proto or not self.do_dino):
            raise ValueError("train.head_usage counts DINOv2's DINO head: needs proto.enabled false and the DINO loss")

        if self.do_proto:
            # the prototype bank replaces both MLP heads, its own KoLeo replaces the CLS one
            if not self.do_dino:
                raise ValueError("proto.enabled needs the DINO loss (dino.loss_weight > 0)")
            if self.ibot_separate_head:
                raise ValueError("proto.enabled shares the prototype bank with iBOT, set ibot.separate_head=false")
            if self.do_koleo and not self.proto_cls_head:
                raise ValueError("proto.enabled has its own KoLeo (proto.*), set dino.koleo_loss_weight=0")
            if self.proto_patch_ibot_head and not self.do_ibot:
                raise ValueError("proto.patch_ibot_head needs the iBOT loss (ibot.loss_weight > 0)")
            if cfg.proto.image_standardize and self.proto_image_projector:
                raise ValueError("proto.image_standardize replaces the image-level softmax inputs, not with a projector")
            if cfg.proto.image_loss not in ("cross_entropy", "correlation"):
                raise ValueError(f"proto.image_loss must be cross_entropy or correlation, got {cfg.proto.image_loss}")
            if cfg.proto.image_loss == "correlation" and not cfg.proto.image_standardize:
                raise ValueError("proto.image_loss=correlation compares standardized vectors: set proto.image_standardize")
            if cfg.proto.image_loss == "correlation" and cfg.proto.image_target_entropy is not None:
                raise ValueError("proto.image_target_entropy sets a softmax temperature, not with image_loss=correlation")
            if cfg.proto.image_loss_weight == 0 and not self.proto_cls_head:
                raise ValueError("proto.image_loss_weight=0 leaves no image-level DINO loss without proto.cls_head")
            if cfg.proto.bank_ibot_loss_weight and not self.do_ibot:
                raise ValueError("proto.bank_ibot_loss_weight needs the iBOT loss (ibot.loss_weight > 0)")
            if cfg.proto.patch_loss not in ("cross_entropy", "correlation"):
                raise ValueError(f"proto.patch_loss must be cross_entropy or correlation, got {cfg.proto.patch_loss}")
            if cfg.proto.patch_loss == "correlation" and self.proto_patch_projector:
                raise ValueError("proto.patch_loss=correlation compares the bank's activations, not with a projector")
            if cfg.proto.backbone_grad_scale < 0:
                raise ValueError(f"proto.backbone_grad_scale must be >= 0, got {cfg.proto.backbone_grad_scale}")
            if cfg.proto.backbone_grad_scale == 0 and not (self.proto_cls_head or self.proto_patch_ibot_head):
                raise ValueError("proto.backbone_grad_scale=0 needs proto.cls_head or proto.patch_ibot_head")
            if cfg.proto.cluster_loss_weight < 0:
                raise ValueError(f"proto.cluster_loss_weight must be >= 0, got {cfg.proto.cluster_loss_weight}")
            if cfg.proto.usage_loss_weight < 0:
                raise ValueError(f"proto.usage_loss_weight must be >= 0, got {cfg.proto.usage_loss_weight}")
            if cfg.proto.usage_loss_weight > 0 and cfg.proto.usage_temp is None:
                raise ValueError("proto.usage_loss_weight needs proto.usage_temp")
            if cfg.proto.usage_temp is not None and cfg.proto.usage_temp <= 0:
                raise ValueError(f"proto.usage_temp must be > 0, got {cfg.proto.usage_temp}")
            if not 0 <= cfg.proto.usage_momentum < 1:
                raise ValueError(f"proto.usage_momentum must be in [0, 1), got {cfg.proto.usage_momentum}")

        logger.info("OPTIONS -- DINO")
        if self.do_dino:
            logger.info(f"OPTIONS -- DINO -- loss_weight: {cfg.dino.loss_weight}")
            logger.info(f"OPTIONS -- DINO -- head_n_prototypes: {cfg.dino.head_n_prototypes}")
            logger.info(f"OPTIONS -- DINO -- head_bottleneck_dim: {cfg.dino.head_bottleneck_dim}")
            logger.info(f"OPTIONS -- DINO -- head_hidden_dim: {cfg.dino.head_hidden_dim}")
            self.dino_loss_weight = cfg.dino.loss_weight
            dino_head = partial(
                DINOHead,
                in_dim=embed_dim,
                out_dim=cfg.dino.head_n_prototypes,
                hidden_dim=cfg.dino.head_hidden_dim,
                bottleneck_dim=cfg.dino.head_bottleneck_dim,
                nlayers=cfg.dino.head_nlayers,
            )
            self.dino_loss = DINOLoss(self.dino_out_dim)
            if self.do_koleo:
                logger.info("OPTIONS -- DINO -- applying KOLEO regularization")
                self.koleo_loss = KoLeoLoss()

        else:
            logger.info("OPTIONS -- DINO -- not using DINO")

        if self.do_proto:
            # imported here so dinov2 doesn't require protossl_rad unless the prototype head is used
            from dinov2.layers.prototype_head import PrototypeHead

            logger.info(f"OPTIONS -- PROTO -- {dict(cfg.proto)}")
            self.proto_koleo_loss_weight = (
                cfg.dino.loss_weight if cfg.proto.koleo_loss_weight is None else cfg.proto.koleo_loss_weight
            )
            self.proto_coherence_loss_weight = cfg.proto.coherence_loss_weight
            self.proto_separation_loss_weight = cfg.proto.separation_loss_weight
            self.proto_token_koleo_loss_weight = cfg.proto.token_koleo_loss_weight
            if self.proto_token_koleo_loss_weight > 0:
                self.token_koleo_loss = KoLeoLoss()
            self.proto_image_loss_weight = (
                cfg.dino.loss_weight if cfg.proto.image_loss_weight is None else cfg.proto.image_loss_weight
            )
            self.proto_bank_ibot_loss_weight = (
                cfg.ibot.loss_weight if cfg.proto.bank_ibot_loss_weight is None else cfg.proto.bank_ibot_loss_weight
            )
            if cfg.proto.usage_temp is not None:
                # the usage term's running per-source estimate, checkpointed with the model (as DINOLoss's center)
                self.register_buffer("proto_usage", torch.zeros(_MAX_USAGE_SOURCES, cfg.proto.n_prototypes))
            self.proto_activation_koleo_loss_weight = cfg.proto.activation_koleo_loss_weight
            if self.proto_activation_koleo_loss_weight > 0:
                self.activation_koleo_loss = KoLeoLoss()
            projectors = None
            if self.proto_projector:
                projectors = {
                    kind: dict(
                        out_dim=head_cfg.head_n_prototypes,
                        hidden_dim=head_cfg.head_hidden_dim,
                        bottleneck_dim=head_cfg.head_bottleneck_dim,
                        nlayers=head_cfg.head_nlayers,
                    )
                    for kind, head_cfg, enabled in (
                        ("image", cfg.dino, self.proto_image_projector),
                        ("patch", cfg.ibot, self.proto_patch_projector),
                    )
                    if enabled
                }
            dino_head = partial(
                PrototypeHead,
                n_prototypes=cfg.proto.n_prototypes,
                n_subprototypes=cfg.proto.n_subprototypes,
                dim=embed_dim,
                radius=cfg.proto.radius,
                chunk_size=cfg.proto.chunk_size,
                projectors=projectors,
            )
            # DINOv2's own heads next to the bank, each with its own softmax centering
            if self.proto_cls_head:
                # the teacher gets the student's weights in prepare_for_distributed_training
                for model_dict in (student_model_dict, teacher_model_dict):
                    model_dict["cls_head"] = DINOHead(
                        in_dim=embed_dim,
                        out_dim=cfg.dino.head_n_prototypes,
                        hidden_dim=cfg.dino.head_hidden_dim,
                        bottleneck_dim=cfg.dino.head_bottleneck_dim,
                        nlayers=cfg.dino.head_nlayers,
                    )
                self.cls_dino_loss = DINOLoss(cfg.dino.head_n_prototypes)
                if self.do_koleo:
                    self.koleo_loss = KoLeoLoss()
            if self.proto_patch_ibot_head:
                for model_dict in (student_model_dict, teacher_model_dict):
                    model_dict["ibot_head"] = DINOHead(
                        in_dim=embed_dim,
                        out_dim=cfg.ibot.head_n_prototypes,
                        hidden_dim=cfg.ibot.head_hidden_dim,
                        bottleneck_dim=cfg.ibot.head_bottleneck_dim,
                        nlayers=cfg.ibot.head_nlayers,
                    )
                self.patch_ibot_loss = iBOTPatchLoss(cfg.ibot.head_n_prototypes)

        if self.do_dino or self.do_ibot:
            student_model_dict["dino_head"] = dino_head()
            teacher_model_dict["dino_head"] = dino_head()

        logger.info("OPTIONS -- IBOT")
        logger.info(f"OPTIONS -- IBOT -- loss_weight: {cfg.ibot.loss_weight}")
        logger.info(f"OPTIONS -- IBOT masking -- ibot_mask_ratio_tuple: {cfg.ibot.mask_ratio_min_max}")
        logger.info(f"OPTIONS -- IBOT masking -- ibot_mask_sample_probability: {cfg.ibot.mask_sample_probability}")
        if self.do_ibot:
            self.ibot_loss_weight = cfg.ibot.loss_weight
            assert max(cfg.ibot.mask_ratio_min_max) > 0, "please provide a positive mask ratio tuple for ibot"
            assert cfg.ibot.mask_sample_probability > 0, "please provide a positive mask probability for ibot"
            self.ibot_out_dim = cfg.ibot.head_n_prototypes if self.ibot_separate_head else self.dino_out_dim
            if self.do_proto:
                self.ibot_out_dim = cfg.ibot.head_n_prototypes if self.proto_patch_projector else cfg.proto.n_prototypes
            self.ibot_patch_loss = iBOTPatchLoss(self.ibot_out_dim)
            if self.ibot_separate_head:
                logger.info(f"OPTIONS -- IBOT -- loss_weight: {cfg.ibot.loss_weight}")
                logger.info(f"OPTIONS -- IBOT -- head_n_prototypes: {cfg.ibot.head_n_prototypes}")
                logger.info(f"OPTIONS -- IBOT -- head_bottleneck_dim: {cfg.ibot.head_bottleneck_dim}")
                logger.info(f"OPTIONS -- IBOT -- head_hidden_dim: {cfg.ibot.head_hidden_dim}")
                ibot_head = partial(
                    DINOHead,
                    in_dim=embed_dim,
                    out_dim=cfg.ibot.head_n_prototypes,
                    hidden_dim=cfg.ibot.head_hidden_dim,
                    bottleneck_dim=cfg.ibot.head_bottleneck_dim,
                    nlayers=cfg.ibot.head_nlayers,
                )
                student_model_dict["ibot_head"] = ibot_head()
                teacher_model_dict["ibot_head"] = ibot_head()
            else:
                logger.info("OPTIONS -- IBOT -- head shared with DINO")

        self.need_to_synchronize_fsdp_streams = True

        self.student = nn.ModuleDict(student_model_dict)
        self.teacher = nn.ModuleDict(teacher_model_dict)

        if cfg.student.pretrained_head_weights:
            # a trained DINOv2 run's shared DINO / iBOT head (e.g. RAD-DINO's), to continue that run's objective;
            # the teacher's copy comes from the student in prepare_for_distributed_training, as the backbone's
            if self.do_proto or self.ibot_separate_head or "dino_head" not in self.student:
                raise ValueError("student.pretrained_head_weights loads the shared DINO / iBOT head of plain DINOv2")
            logger.info(f"OPTIONS -- pretrained head weights: loading from {cfg.student.pretrained_head_weights}")
            load_head_weights(
                self.student.dino_head, cfg.student.pretrained_head_weights, cfg.student.pretrained_head_weights_sha256
            )

        # there is no backpropagation through the teacher, so no need for gradients
        for p in self.teacher.parameters():
            p.requires_grad = False
        logger.info(f"Student and Teacher are built: they are both {cfg.student.arch} network.")

    def forward(self, inputs):
        raise NotImplementedError

    def backprop_loss(self, loss):
        if self.fp16_scaler is not None:
            self.fp16_scaler.scale(loss).backward()
        else:
            loss.backward()

    def centering_at(self, iteration):
        """train.centering, or softmax centering before train.sinkhorn_knopp_start_iteration (ProtoSSL)"""
        if self.cfg.train.centering != "centering" and iteration < self.cfg.train.sinkhorn_knopp_start_iteration:
            return "centering"
        return self.cfg.train.centering

    @torch.no_grad()
    def teacher_targets(
        self,
        teacher_cls_tokens_after_head,
        masked_teacher_patch_tokens_after_head,
        *,
        n_global_crops,
        n_masked_patches,
        n_masked_patches_tensor,
        teacher_temp,
        image_teacher_temp=None,
        sources=None,
        masked_sources=None,
        centering=None,
    ):
        """
        centered and sharpened (or Sinkhorn-Knopp) teacher outputs: DINO targets (n_global_crops, B, out_dim) and iBOT
        targets for the masked patches (None if masked_teacher_patch_tokens_after_head is None). sources (rows of
        teacher_cls_tokens_after_head) and masked_sources (masked patches): source dataset ids, for
        train.centering=sinkhorn_knopp_per_source only. centering: overrides train.centering (see centering_at).
        image_teacher_temp: the DINO targets' temperature, None = teacher_temp (ProtoSSL)
        """
        centering = centering or self.cfg.train.centering
        ibot_teacher_temp = teacher_temp
        if image_teacher_temp is not None:
            teacher_temp = image_teacher_temp
        do_ibot = masked_teacher_patch_tokens_after_head is not None
        masked_teacher_ibot_softmaxed_centered = None
        if centering == "centering":
            teacher_dino_softmaxed_centered_list = self.dino_loss.softmax_center_teacher(
                teacher_cls_tokens_after_head, teacher_temp=teacher_temp
            ).view(n_global_crops, -1, *teacher_cls_tokens_after_head.shape[1:])
            self.dino_loss.update_center(teacher_cls_tokens_after_head)
            if do_ibot:
                masked_teacher_patch_tokens_after_head = masked_teacher_patch_tokens_after_head.unsqueeze(0)
                masked_teacher_ibot_softmaxed_centered = self.ibot_patch_loss.softmax_center_teacher(
                    masked_teacher_patch_tokens_after_head[:, :n_masked_patches], teacher_temp=ibot_teacher_temp
                )
                masked_teacher_ibot_softmaxed_centered = masked_teacher_ibot_softmaxed_centered.squeeze(0)
                self.ibot_patch_loss.update_center(masked_teacher_patch_tokens_after_head[:n_masked_patches])

        elif centering == "sinkhorn_knopp":
            teacher_dino_softmaxed_centered_list = self.dino_loss.sinkhorn_knopp_teacher(
                teacher_cls_tokens_after_head, teacher_temp=teacher_temp
            ).view(n_global_crops, -1, *teacher_cls_tokens_after_head.shape[1:])

            if do_ibot:
                masked_teacher_ibot_softmaxed_centered = self.ibot_patch_loss.sinkhorn_knopp_teacher(
                    masked_teacher_patch_tokens_after_head,
                    teacher_temp=ibot_teacher_temp,
                    n_masked_patches_tensor=n_masked_patches_tensor,
                )

        elif centering == "sinkhorn_knopp_per_source":
            # ProtoSSL: each source dataset's samples are balanced over the prototypes on their own, so no prototype
            # can be one source's. only the targets use the sources: the trained model takes none
            if sources is None or (do_ibot and masked_sources is None):
                raise ValueError("sinkhorn_knopp_per_source needs the source of every sample")
            teacher_dino_softmaxed_centered_list = sinkhorn_knopp(
                teacher_cls_tokens_after_head, teacher_temp, groups=sources
            ).view(n_global_crops, -1, *teacher_cls_tokens_after_head.shape[1:])
            if do_ibot:
                masked_teacher_ibot_softmaxed_centered = sinkhorn_knopp(
                    masked_teacher_patch_tokens_after_head, ibot_teacher_temp, groups=masked_sources
                )

        else:
            raise NotImplementedError

        return teacher_dino_softmaxed_centered_list, masked_teacher_ibot_softmaxed_centered

    @torch.no_grad()
    def count_head_usage(self, logits, sources):
        # train.head_usage: each global crop's winner, the argmax of its teacher logits (before centering, as the
        # trained head assigns), by its source. logits (rows, outputs), sources (rows,)
        if sources is None:
            raise ValueError("train.head_usage needs the source of every sample")
        if sources.max() >= _MAX_USAGE_SOURCES:
            raise ValueError(f"train.head_usage takes at most {_MAX_USAGE_SOURCES} sources")
        if self.head_usage_counts is None:
            self.head_usage_counts = torch.zeros(
                _MAX_USAGE_SOURCES, logits.shape[-1], dtype=torch.long, device=logits.device
            )
        self.head_usage_counts.index_put_(
            (sources, logits.argmax(-1)), torch.ones_like(sources), accumulate=True
        )

    def head_usage_record(self):
        # train.head_usage: head_usage_stats of the crops counted since the last record, over every rank (all ranks
        # call it), then a fresh count. None when nothing was counted on any rank
        counts = self.head_usage_counts
        if counts is None:
            counts = torch.zeros(_MAX_USAGE_SOURCES, self.dino_out_dim, dtype=torch.long,
                                 device=next(self.teacher.parameters()).device)
        _all_reduce(counts)
        self.head_usage_counts = None
        return head_usage_stats(counts) if counts.sum() > 0 else None

    def forward_backward(self, images, teacher_temp, head_teacher_temp=None, centering=None):
        if self.do_proto:
            return self.forward_backward_proto(images, teacher_temp, head_teacher_temp, centering=centering)

        n_global_crops = 2
        assert n_global_crops == 2
        n_local_crops = self.cfg.crops.local_crops_number

        global_crops = images["collated_global_crops"].cuda(non_blocking=True)
        local_crops = images["collated_local_crops"].cuda(non_blocking=True)

        masks = images["collated_masks"].cuda(non_blocking=True)
        mask_indices_list = images["mask_indices_list"].cuda(non_blocking=True)
        n_masked_patches_tensor = images["n_masked_patches"].cuda(non_blocking=True)
        n_masked_patches = mask_indices_list.shape[0]
        upperbound = images["upperbound"]
        masks_weight = images["masks_weight"].cuda(non_blocking=True)
        # train.centering=sinkhorn_knopp_per_source: the source dataset of each global crop row (crop-major, so the same
        # for both crops, also after the teacher's swap below) and of each masked patch (masks: one row per crop)
        global_sources = masked_sources = None
        if "sources" in images:
            global_sources = images["sources"].cuda(non_blocking=True).repeat(n_global_crops)
            masked_sources = global_sources[mask_indices_list // masks.shape[-1]]

        n_local_crops_loss_terms = max(n_local_crops * n_global_crops, 1)
        n_global_crops_loss_terms = (n_global_crops - 1) * n_global_crops

        do_dino = self.do_dino
        do_ibot = self.do_ibot

        # loss scales
        ibot_loss_scale = 1.0 / n_global_crops

        # teacher output
        @torch.no_grad()
        def get_teacher_output():
            x, n_global_crops_teacher = global_crops, n_global_crops
            teacher_backbone_output_dict = self.teacher.backbone(x, is_training=True)
            teacher_cls_tokens = teacher_backbone_output_dict["x_norm_clstoken"]
            teacher_cls_tokens = teacher_cls_tokens.chunk(n_global_crops_teacher)
            # watch out: these are chunked and cat'd in reverse so A is matched to B in the global crops dino loss
            teacher_cls_tokens = torch.cat((teacher_cls_tokens[1], teacher_cls_tokens[0]))
            ibot_teacher_patch_tokens = teacher_backbone_output_dict["x_norm_patchtokens"]
            _dim = ibot_teacher_patch_tokens.shape[-1]
            n_cls_tokens = teacher_cls_tokens.shape[0]

            if do_ibot and not self.ibot_separate_head:
                buffer_tensor_teacher = ibot_teacher_patch_tokens.new_zeros(upperbound + n_cls_tokens, _dim)
                buffer_tensor_teacher[:n_cls_tokens].copy_(teacher_cls_tokens)
                torch.index_select(
                    ibot_teacher_patch_tokens.flatten(0, 1),
                    dim=0,
                    index=mask_indices_list,
                    out=buffer_tensor_teacher[n_cls_tokens : n_cls_tokens + n_masked_patches],
                )
                tokens_after_head = self.teacher.dino_head(buffer_tensor_teacher)
                teacher_cls_tokens_after_head = tokens_after_head[:n_cls_tokens]
                masked_teacher_patch_tokens_after_head = tokens_after_head[
                    n_cls_tokens : n_cls_tokens + n_masked_patches
                ]
            elif do_ibot and self.ibot_separate_head:
                buffer_tensor_teacher = ibot_teacher_patch_tokens.new_zeros(upperbound, _dim)
                torch.index_select(
                    ibot_teacher_patch_tokens.flatten(0, 1),
                    dim=0,
                    index=mask_indices_list,
                    out=buffer_tensor_teacher[:n_masked_patches],
                )
                teacher_cls_tokens_after_head = self.teacher.dino_head(teacher_cls_tokens)
                masked_teacher_patch_tokens_after_head = self.teacher.ibot_head(buffer_tensor_teacher)[
                    :n_masked_patches
                ]
            else:
                teacher_cls_tokens_after_head = self.teacher.dino_head(teacher_cls_tokens)
                masked_teacher_patch_tokens_after_head = None

            if self.head_usage:
                self.count_head_usage(teacher_cls_tokens_after_head, global_sources)

            return self.teacher_targets(
                teacher_cls_tokens_after_head,
                masked_teacher_patch_tokens_after_head,
                n_global_crops=n_global_crops_teacher,
                n_masked_patches=n_masked_patches,
                n_masked_patches_tensor=n_masked_patches_tensor,
                teacher_temp=teacher_temp,
                sources=global_sources,
                masked_sources=masked_sources,
                centering=centering,
            )

        teacher_dino_softmaxed_centered_list, masked_teacher_ibot_softmaxed_centered = get_teacher_output()
        reshard_fsdp_model(self.teacher)

        loss_dict = {}

        loss_accumulator = 0  # for backprop
        student_global_backbone_output_dict, student_local_backbone_output_dict = self.student.backbone(
            [global_crops, local_crops], masks=[masks, None], is_training=True
        )

        inputs_for_student_head_list = []

        # 1a: local crops cls tokens
        student_local_cls_tokens = student_local_backbone_output_dict["x_norm_clstoken"]
        inputs_for_student_head_list.append(student_local_cls_tokens.unsqueeze(0))

        # 1b: global crops cls tokens
        student_global_cls_tokens = student_global_backbone_output_dict["x_norm_clstoken"]
        inputs_for_student_head_list.append(student_global_cls_tokens.unsqueeze(0))

        # 1c: global crops patch tokens
        if do_ibot:
            _dim = student_global_backbone_output_dict["x_norm_clstoken"].shape[-1]
            ibot_student_patch_tokens = student_global_backbone_output_dict["x_norm_patchtokens"]
            buffer_tensor_patch_tokens = ibot_student_patch_tokens.new_zeros(upperbound, _dim)
            buffer_tensor_patch_tokens[:n_masked_patches].copy_(
                torch.index_select(ibot_student_patch_tokens.flatten(0, 1), dim=0, index=mask_indices_list)
            )
            if not self.ibot_separate_head:
                inputs_for_student_head_list.append(buffer_tensor_patch_tokens.unsqueeze(0))
            else:
                student_global_masked_patch_tokens_after_head = self.student.ibot_head(buffer_tensor_patch_tokens)[
                    :n_masked_patches
                ]

        # 2: run
        _attn_bias, cat_inputs = fmha.BlockDiagonalMask.from_tensor_list(inputs_for_student_head_list)
        outputs_list = _attn_bias.split(self.student.dino_head(cat_inputs))

        # 3a: local crops cls tokens
        student_local_cls_tokens_after_head = outputs_list.pop(0).squeeze(0)

        # 3b: global crops cls tokens
        student_global_cls_tokens_after_head = outputs_list.pop(0).squeeze(0)

        # 3c: global crops patch tokens
        if do_ibot and not self.ibot_separate_head:
            student_global_masked_patch_tokens_after_head = outputs_list.pop(0).squeeze(0)[:n_masked_patches]

        if n_local_crops > 0:
            dino_local_crops_loss = self.dino_loss(
                student_output_list=student_local_cls_tokens_after_head.chunk(n_local_crops),
                teacher_out_softmaxed_centered_list=teacher_dino_softmaxed_centered_list,
            ) / (n_global_crops_loss_terms + n_local_crops_loss_terms)

            # store for display
            loss_dict["dino_local_crops_loss"] = dino_local_crops_loss

            # accumulate loss
            loss_accumulator += self.dino_loss_weight * dino_local_crops_loss

        # process global crops
        loss_scales = 2  # this is here since we process global crops together

        if do_dino:
            # compute loss
            dino_global_crops_loss = (
                self.dino_loss(
                    student_output_list=[student_global_cls_tokens_after_head],
                    teacher_out_softmaxed_centered_list=[
                        teacher_dino_softmaxed_centered_list.flatten(0, 1)
                    ],  # these were chunked and stacked in reverse so A is matched to B
                )
                * loss_scales
                / (n_global_crops_loss_terms + n_local_crops_loss_terms)
            )

            loss_dict["dino_global_crops_loss"] = dino_global_crops_loss

            # accumulate loss
            loss_accumulator += self.dino_loss_weight * dino_global_crops_loss

            student_cls_tokens = student_global_cls_tokens

            if self.do_koleo:
                koleo_loss = self.cfg.dino.koleo_loss_weight * sum(
                    self.koleo_loss(p) for p in student_cls_tokens.chunk(2)
                )  # we don't apply koleo loss between cls tokens of a same image
                loss_accumulator += koleo_loss
                loss_dict["koleo_loss"] = (
                    koleo_loss / loss_scales
                )  # this is to display the same losses as before but we can remove eventually

        if do_ibot:
            # compute loss
            ibot_patch_loss = (
                self.ibot_patch_loss.forward_masked(
                    student_global_masked_patch_tokens_after_head,
                    masked_teacher_ibot_softmaxed_centered,
                    student_masks_flat=masks,
                    n_masked_patches=n_masked_patches,
                    masks_weight=masks_weight,
                )
                * loss_scales
                * ibot_loss_scale
            )

            # store for display
            loss_dict["ibot_loss"] = ibot_patch_loss / 2

            # accumulate loss
            loss_accumulator += self.ibot_loss_weight * ibot_patch_loss

        self.backprop_loss(loss_accumulator)

        self.fsdp_synchronize_streams()

        return loss_dict

    def forward_backward_proto(self, images, teacher_temp, head_teacher_temp=None, centering=None):
        """
        forward_backward with the prototype head: image-level greedy activations of the CLS-subtracted patch tokens
        take the place of the DINO head outputs on CLS tokens, and activations anchored at each masked patch the place
        of the iBOT head outputs on masked patch tokens. loss terms, scales and centering are as in forward_backward.
        keys starting with "diag_" are diagnostics, not losses
        """
        from protossl_rad.prototypes import subtract_cls

        if head_teacher_temp is None:  # cls_head's and patch_ibot_head's
            head_teacher_temp = teacher_temp
        n_global_crops = 2
        n_local_crops = self.cfg.crops.local_crops_number
        do_ibot = self.do_ibot
        # the bank's iBOT loss (patch_ibot_head's is separate)
        bank_ibot = do_ibot and self.proto_bank_ibot_loss_weight > 0
        patch_correlation = self.cfg.proto.patch_loss == "correlation"
        device = next(self.student.parameters()).device

        global_crops = images["collated_global_crops"].to(device, non_blocking=True)
        local_crops = images["collated_local_crops"].to(device, non_blocking=True)
        masks = images["collated_masks"].to(device, non_blocking=True)
        mask_indices_list = images["mask_indices_list"].to(device, non_blocking=True)
        n_masked_patches_tensor = images["n_masked_patches"].to(device, non_blocking=True)
        n_masked_patches = mask_indices_list.shape[0]
        masks_weight = images["masks_weight"].to(device, non_blocking=True)

        n_local_crops_loss_terms = max(n_local_crops * n_global_crops, 1)
        n_global_crops_loss_terms = (n_global_crops - 1) * n_global_crops
        loss_scales = 2  # global crops are processed together
        ibot_loss_scale = 1.0 / n_global_crops

        patch_size = self.cfg.student.patch_size
        logit_scale = self.cfg.proto.logit_scale
        standardize = self.cfg.proto.image_standardize
        image_temp = head_teacher_temp if self.proto_image_projector or standardize else teacher_temp
        target_entropy = self.cfg.proto.image_target_entropy if standardize else None
        # with target_entropy, the student's image-level logits are multiplied by this, so its softmax temperature is
        # the DINO loss's student temperature x image_temp / its teacher temperature
        student_image_factor = 1.0
        correlation = standardize and self.cfg.proto.image_loss == "correlation"
        image_loss_fn = _correlation_loss if correlation else self.dino_loss
        # the bank's image-level loss and the student's image-level matching it needs (the activation KoLeo reads the
        # global crops' activations)
        image_loss = self.proto_image_loss_weight > 0
        activation_koleo = self.proto_activation_koleo_loss_weight > 0
        cluster_loss_weight = self.cfg.proto.cluster_loss_weight
        usage_temp, usage_loss_weight = self.cfg.proto.usage_temp, self.cfg.proto.usage_loss_weight

        def softmax_inputs(out, name, kind):
            # out[name] -> the softmax inputs: a projector's outputs, standardized activations, or scaled activations
            if (kind == "image" and self.proto_image_projector) or (kind == "patch" and self.proto_patch_projector):
                return out[name]
            if kind == "patch" and patch_correlation:  # the student's, compared as they are (the teacher's: see below)
                return _standardize(out[name])
            if kind == "image" and standardize:
                z = _standardize(out[name])
                if correlation:  # compared as they are, no softmax
                    return z
                # student_image_factor is read when called: 1 for the teacher, set before the student's logits
                return self.cfg.proto.image_logit_scale * student_image_factor * z
            return logit_scale * out[name]

        global_grid = (global_crops.shape[-2] // patch_size, global_crops.shape[-1] // patch_size)
        local_grid = (local_crops.shape[-2] // patch_size, local_crops.shape[-1] // patch_size)
        # masked patch i of global crop row r is the anchor on both sides; teacher and student each pick their own
        # anchor subprototype and greedy chain there
        n_patches = global_grid[0] * global_grid[1]
        ibot_rows, ibot_anchors = mask_indices_list // n_patches, mask_indices_list % n_patches
        # source dataset of each global crop row (crop-major, so the same for both crops) and of each masked patch
        global_sources = masked_sources = None
        if "sources" in images:
            global_sources = images["sources"].to(device, non_blocking=True).repeat(n_global_crops)
            masked_sources = global_sources[ibot_rows]

        loss_dict = {}

        # teacher
        with torch.no_grad():
            teacher_out = self.teacher.backbone(global_crops, is_training=True)
            teacher_tokens = subtract_cls(teacher_out["x_norm_clstoken"], teacher_out["x_norm_patchtokens"])
            image_queries = {"global": (teacher_tokens, global_grid)}
            if n_local_crops > 0:
                # max-pool bias diagnostic: the same teacher tokens, matched on a local-crop-sized window only
                image_queries["window"] = (_random_window(teacher_tokens, global_grid, local_grid), local_grid)
            patch_queries = {"ibot": (teacher_tokens, global_grid, ibot_rows, ibot_anchors, None)} if bank_ibot else None
            teacher_head_out = self.teacher.dino_head(image_queries, patch_queries)
            # the bank's activations, scaled as before centering (without a projector), so the window gap is in logit
            # units too
            activations = {
                k: logit_scale * teacher_head_out.get(f"{k}_activations", teacher_head_out[k]) for k in image_queries
            }
            if standardize:
                # centered per prototype first, so an activation profile every image shares is no target
                teacher_head_out["global"] = _center_per_group(teacher_head_out["global"], global_sources)
            # chunked and cat'd in reverse so A is matched to B in the global crops dino loss
            teacher_global = softmax_inputs(teacher_head_out, "global", "image").chunk(n_global_crops)
            teacher_global = torch.cat((teacher_global[1], teacher_global[0]))
            teacher_dino_softmaxed_centered_list, masked_teacher_ibot_softmaxed_centered = self.teacher_targets(
                teacher_global,
                softmax_inputs(teacher_head_out, "ibot", "patch") if bank_ibot and not patch_correlation else None,
                n_global_crops=n_global_crops,
                n_masked_patches=n_masked_patches,
                n_masked_patches_tensor=n_masked_patches_tensor,
                # the iBOT targets' temperature: a patch projector's are DINOv2-head outputs, as cls_head's
                teacher_temp=head_teacher_temp if self.proto_patch_projector else teacher_temp,
                image_teacher_temp=image_temp,
                sources=global_sources,
                masked_sources=masked_sources,
                centering=centering,
            )
            if bank_ibot and patch_correlation:
                # centered per prototype first (per source, as the image-level targets), then standardized
                masked_teacher_ibot_softmaxed_centered = _standardize(
                    _center_per_group(teacher_head_out["ibot"], masked_sources)
                )
            if correlation:
                # the teacher's standardized vectors are the targets
                teacher_dino_softmaxed_centered_list = teacher_global.float().view(
                    n_global_crops, -1, teacher_global.shape[-1]
                )
            elif standardize:
                temp = image_temp
                if target_entropy is not None:
                    temp = _temperature_for_entropy(teacher_global, target_entropy)
                    student_image_factor = image_temp / temp
                    # in standardized units (image_logit_scale divided out)
                    loss_dict["diag_image_teacher_temp"] = torch.tensor(
                        temp / self.cfg.proto.image_logit_scale, device=device
                    )
                teacher_dino_softmaxed_centered_list = F.softmax(teacher_global.float() / temp, dim=-1).view(
                    n_global_crops, -1, teacher_global.shape[-1]
                )
            if n_local_crops > 0:
                gap = activations["global"] - activations["window"]  # (2B, P)
                loss_dict["diag_window_gap_mean"] = gap.float().mean()
                loss_dict["diag_window_gap_std"] = gap.float().std(dim=-1).mean()  # softmax ignores a uniform shift
            # per student global crop row, the prototype its image-level target ranks first (the cluster term's label);
            # a projector's targets are not over the prototypes: then the other crop's most activated prototype
            if self.proto_image_projector:
                target_prototypes = torch.cat(activations["global"].chunk(n_global_crops)[::-1]).argmax(-1)
            else:
                target_prototypes = teacher_dino_softmaxed_centered_list.flatten(0, 1).argmax(-1)
            if not correlation:  # the targets are distributions
                target_mean = teacher_dino_softmaxed_centered_list.flatten(0, 1).float().mean(dim=0)
                loss_dict["diag_teacher_perplexity"] = torch.special.entr(target_mean).sum().exp()
                # per-image target entropy: ln(P) when every target is uniform even if the batch mean is too
                loss_dict["diag_teacher_entropy"] = (
                    torch.special.entr(teacher_dino_softmaxed_centered_list.float()).sum(-1).mean()
                )
            # length of the mean normalized teacher token of an image: -> 1 as the backbone maps all its tokens to one
            loss_dict["diag_token_alignment"] = F.normalize(teacher_tokens.float(), dim=-1).mean(1).norm(dim=-1).mean()
            # distinct most-activated prototypes over the batch's global crops: with a projector nothing balances them
            loss_dict["diag_bank_batch_winners"] = activations["global"].argmax(-1).unique().numel() * torch.ones(
                (), device=device
            )
            if self.proto_cls_head:
                teacher_cls = teacher_out["x_norm_clstoken"].chunk(n_global_crops)
                # in reverse so A is matched to B, as the bank's targets
                teacher_cls_logits = self.teacher.cls_head(torch.cat((teacher_cls[1], teacher_cls[0])))
                teacher_cls_targets = self.cls_dino_loss.softmax_center_teacher(
                    teacher_cls_logits, teacher_temp=head_teacher_temp
                ).view(n_global_crops, -1, teacher_cls_logits.shape[-1])
                self.cls_dino_loss.update_center(teacher_cls_logits)
            if self.proto_patch_ibot_head:
                teacher_patch_logits = self.teacher.ibot_head(
                    teacher_out["x_norm_patchtokens"].flatten(0, 1)[mask_indices_list]
                )
                teacher_patch_targets = self.patch_ibot_loss.softmax_center_teacher(
                    teacher_patch_logits.unsqueeze(0), teacher_temp=head_teacher_temp
                ).squeeze(0)
                self.patch_ibot_loss.update_center(teacher_patch_logits.unsqueeze(0))
        reshard_fsdp_model(self.teacher)

        # student
        loss_accumulator = 0  # for backprop
        student_global_out, student_local_out = self.student.backbone(
            [global_crops, local_crops], masks=[masks, None], is_training=True
        )
        # mask tokens of the masked global crops are matched too
        student_global_tokens = subtract_cls(
            student_global_out["x_norm_clstoken"], student_global_out["x_norm_patchtokens"]
        )
        # the tokens the bank matches: the gradient its losses send into the backbone is scaled (the token KoLeo reads
        # student_global_tokens)
        backbone_grad_scale = self.cfg.proto.backbone_grad_scale
        bank_global_tokens = _scale_grad(student_global_tokens, backbone_grad_scale)
        image_queries = {}
        if image_loss or activation_koleo or cluster_loss_weight > 0 or usage_temp is not None:
            image_queries["global"] = (bank_global_tokens, global_grid)
        if usage_loss_weight > 0:
            # the same activations as "global", but only the prototypes get the usage term's gradient
            image_queries["usage"] = (student_global_tokens.detach(), global_grid)
        if n_local_crops > 0 and image_loss:
            student_local_tokens = subtract_cls(
                student_local_out["x_norm_clstoken"], student_local_out["x_norm_patchtokens"]
            )
            image_queries["local"] = (_scale_grad(student_local_tokens, backbone_grad_scale), local_grid)
        # subprototype terms landing on visible patches are searched but don't get gradient
        patch_queries = None
        if bank_ibot:
            patch_queries = {"ibot": (bank_global_tokens, global_grid, ibot_rows, ibot_anchors, masks)}
        student_head_out = self.student.dino_head(
            image_queries,
            patch_queries,
            regularize=True,
            coherence_margin=self.cfg.proto.coherence_margin,
            subprototype_max_cos=self.cfg.proto.subprototype_max_cos,
            similarities="global" in image_queries,
            unprojected=("usage",),
        )
        if usage_temp is not None:
            # with weight 0 only the diagnostics, from the global crops' activations (the same values)
            if "usage" in image_queries:
                del image_queries["usage"]
                student_head_out.pop("usage_similarities")
                usage_activations = student_head_out.pop("usage")
            else:
                usage_activations = student_head_out.get("global_activations", student_head_out["global"]).detach()
            usage_loss, usage_value, usage_diagnostics = _usage_loss(
                usage_activations,
                global_sources[: global_crops.shape[0] // n_global_crops] if global_sources is not None else None,
                self.proto_usage,
                temp=usage_temp,
                momentum=self.cfg.proto.usage_momentum,
                n_crops=n_global_crops,
            )
            loss_dict.update(usage_diagnostics)
            if usage_loss_weight > 0:
                loss_dict["usage_loss"] = usage_loss_weight * usage_value
                loss_accumulator += usage_loss_weight * usage_loss
        if "global" in image_queries:
            # ProtoViT's cluster term with the teacher's assignment as the label: the best single subprototype
            # similarity of each crop's target prototype
            similarities = student_head_out.pop("global_similarities")  # (2B, P, K)
            rows = torch.arange(similarities.shape[0], device=device)
            cluster = similarities[rows, target_prototypes].max(-1).values.float().mean()
            loss_dict["diag_cluster_similarity"] = cluster.detach()
            if cluster_loss_weight > 0:
                cluster_loss = -cluster_loss_weight * cluster
                loss_dict["cluster_loss"] = cluster_loss
                loss_accumulator += cluster_loss
        if activation_koleo:
            # each image's code: its activations, centered over the prototypes (KoLeo L2-normalizes them)
            codes = student_head_out.get("global_activations", student_head_out["global"]).float()
            codes = codes - codes.mean(-1, keepdim=True)
            activation_koleo_loss = self.proto_activation_koleo_loss_weight * sum(
                self.activation_koleo_loss(crop) for crop in codes.chunk(n_global_crops)
            )
            loss_dict["activation_koleo_loss"] = activation_koleo_loss
            loss_accumulator += activation_koleo_loss
        # only the activations, not the bank losses and statistics
        for k in image_queries:
            student_head_out[k] = softmax_inputs(student_head_out, k, "image")
        for k in patch_queries or {}:
            student_head_out[k] = softmax_inputs(student_head_out, k, "patch")

        if n_local_crops > 0 and image_loss:
            dino_local_crops_loss = image_loss_fn(
                student_output_list=student_head_out["local"].chunk(n_local_crops),
                teacher_out_softmaxed_centered_list=teacher_dino_softmaxed_centered_list,
            ) / (n_global_crops_loss_terms + n_local_crops_loss_terms)
            loss_dict["dino_local_crops_loss"] = dino_local_crops_loss
            loss_accumulator += self.proto_image_loss_weight * dino_local_crops_loss

        if image_loss:
            dino_global_crops_loss = (
                image_loss_fn(
                    student_output_list=[student_head_out["global"]],
                    teacher_out_softmaxed_centered_list=[teacher_dino_softmaxed_centered_list.flatten(0, 1)],
                )
                * loss_scales
                / (n_global_crops_loss_terms + n_local_crops_loss_terms)
            )
            loss_dict["dino_global_crops_loss"] = dino_global_crops_loss
            loss_accumulator += self.proto_image_loss_weight * dino_global_crops_loss
            if correlation:
                # student-teacher correlation of the global crops' vectors (each crop against the other's teacher)
                loss_dict["diag_image_correlation"] = (
                    (student_head_out["global"].detach() * teacher_dino_softmaxed_centered_list.flatten(0, 1))
                    .mean(-1)
                    .mean()
                )

        koleo_loss = self.proto_koleo_loss_weight * student_head_out["koleo"]
        coherence_loss = self.proto_coherence_loss_weight * student_head_out["coherence"]
        loss_dict["koleo_loss"] = koleo_loss
        loss_dict["coherence_loss"] = coherence_loss
        loss_accumulator += koleo_loss + coherence_loss
        if "separation" in student_head_out:
            separation_loss = self.proto_separation_loss_weight * student_head_out["separation"]
            loss_dict["separation_loss"] = separation_loss
            loss_accumulator += separation_loss
        if self.proto_token_koleo_loss_weight > 0:
            sampled = _sample_tokens(student_global_tokens, self.cfg.proto.token_koleo_tokens_per_image).float()
            token_koleo_loss = self.proto_token_koleo_loss_weight * sum(
                self.token_koleo_loss(crop.flatten(0, 1)) for crop in sampled.chunk(n_global_crops)
            )
            loss_dict["token_koleo_loss"] = token_koleo_loss
            loss_accumulator += token_koleo_loss
        loss_dict.update({f"diag_{k}": v for k, v in student_head_out.items() if k.startswith("bank_")})

        if bank_ibot:
            if patch_correlation:
                # per masked patch 1 - the correlation, weighted and summed as iBOTPatchLoss.forward_masked's
                product = (student_head_out["ibot"] * masked_teacher_ibot_softmaxed_centered).mean(-1)
                ibot_patch_loss = ((1 - product) * masks_weight).sum() / masks.shape[0]
                loss_dict["diag_ibot_correlation"] = product.detach().mean()
            else:
                ibot_patch_loss = self.ibot_patch_loss.forward_masked(
                    student_head_out["ibot"],
                    masked_teacher_ibot_softmaxed_centered,
                    student_masks_flat=masks,
                    n_masked_patches=n_masked_patches,
                    masks_weight=masks_weight,
                )
            ibot_patch_loss = ibot_patch_loss * loss_scales * ibot_loss_scale
            loss_dict["ibot_loss"] = ibot_patch_loss / 2
            loss_accumulator += self.proto_bank_ibot_loss_weight * ibot_patch_loss

        # DINOv2's heads next to the bank: the same loss terms and scales as forward_backward's
        if self.proto_cls_head:
            cls_inputs = [student_global_out["x_norm_clstoken"]]
            if n_local_crops > 0:
                cls_inputs.append(student_local_out["x_norm_clstoken"])
            n_global_rows = cls_inputs[0].shape[0]
            cls_logits = self.student.cls_head(torch.cat(cls_inputs))
            if n_local_crops > 0:
                cls_local_loss = self.cls_dino_loss(
                    student_output_list=cls_logits[n_global_rows:].chunk(n_local_crops),
                    teacher_out_softmaxed_centered_list=teacher_cls_targets,
                ) / (n_global_crops_loss_terms + n_local_crops_loss_terms)
                loss_dict["cls_dino_local_crops_loss"] = cls_local_loss
                loss_accumulator += self.dino_loss_weight * cls_local_loss
            cls_global_loss = (
                self.cls_dino_loss(
                    student_output_list=[cls_logits[:n_global_rows]],
                    teacher_out_softmaxed_centered_list=[teacher_cls_targets.flatten(0, 1)],
                )
                * loss_scales
                / (n_global_crops_loss_terms + n_local_crops_loss_terms)
            )
            loss_dict["cls_dino_global_crops_loss"] = cls_global_loss
            loss_accumulator += self.dino_loss_weight * cls_global_loss
            if self.do_koleo:
                # not between the CLS tokens of one image, as DINOv2
                cls_koleo_loss = self.cfg.dino.koleo_loss_weight * sum(
                    self.koleo_loss(p) for p in student_global_out["x_norm_clstoken"].chunk(n_global_crops)
                )
                loss_dict["cls_koleo_loss"] = cls_koleo_loss / loss_scales
                loss_accumulator += cls_koleo_loss
        if self.proto_patch_ibot_head:
            student_patch_logits = self.student.ibot_head(
                student_global_out["x_norm_patchtokens"].flatten(0, 1)[mask_indices_list]
            )
            patch_ibot_loss = (
                self.patch_ibot_loss.forward_masked(
                    student_patch_logits,
                    teacher_patch_targets,
                    student_masks_flat=masks,
                    n_masked_patches=n_masked_patches,
                    masks_weight=masks_weight,
                )
                * loss_scales
                * ibot_loss_scale
            )
            loss_dict["patch_ibot_loss"] = patch_ibot_loss / 2
            loss_accumulator += self.ibot_loss_weight * patch_ibot_loss

        self.backprop_loss(loss_accumulator)

        self.fsdp_synchronize_streams()

        return loss_dict

    def fsdp_synchronize_streams(self):
        if self.need_to_synchronize_fsdp_streams:
            torch.cuda.synchronize()
            # every FSDP root and its nested instances use the teacher backbone's streams. torch >= 2.1 has no
            # _streams dict: these are the attributes FSDP's lazy init shares from a root to its nested instances
            streams = {name: getattr(self.teacher.backbone, name) for name in _FSDP_STREAM_ATTRS}
            roots = [*self.student.values(), *(m for k, m in self.teacher.items() if k != "backbone")]
            for root in roots:
                for state in _get_fsdp_states(root):
                    for name, stream in streams.items():
                        setattr(state, name, stream)
            self.need_to_synchronize_fsdp_streams = False

    def update_teacher(self, m):
        student_param_list = []
        teacher_param_list = []
        with torch.no_grad():
            for k in self.student.keys():
                for ms, mt in zip(get_fsdp_modules(self.student[k]), get_fsdp_modules(self.teacher[k])):
                    student_param_list += ms.params
                    teacher_param_list += mt.params
            torch._foreach_mul_(teacher_param_list, m)
            torch._foreach_add_(teacher_param_list, student_param_list, alpha=1 - m)

    def train(self):
        super().train()
        self.teacher.eval()

    def get_maybe_fused_params_for_submodel(self, m, is_backbone=False):
        params_groups = get_params_groups_with_decay(
            model=m,
            lr_decay_rate=self.cfg.optim.layerwise_decay,
            patch_embed_lr_mult=self.cfg.optim.patch_embed_lr_mult,
        )
        # the student backbone's groups take their own lr schedule (optim.freeze_backbone_epochs)
        for g in params_groups:
            g["is_backbone"] = is_backbone
        fused_params_groups = fuse_params_groups(
            params_groups, keys=("lr_multiplier", "wd_multiplier", "is_last_layer", "is_backbone")
        )
        logger.info("fusing param groups")

        for g in fused_params_groups:
            g["foreach"] = True
        return fused_params_groups

    def get_params_groups(self):
        all_params_groups = []
        for k, m in self.student.items():
            all_params_groups += self.get_maybe_fused_params_for_submodel(m, is_backbone=k == "backbone")
        return all_params_groups

    def prepare_for_distributed_training(self):
        logger.info("DISTRIBUTED FSDP -- preparing model for distributed training")
        if has_batchnorms(self.student):
            raise NotImplementedError
        # below will synchronize all student subnetworks across gpus:
        for k, v in self.student.items():
            self.teacher[k].load_state_dict(self.student[k].state_dict())
            student_model_cfg = self.cfg.compute_precision.student[k]
            self.student[k] = get_fsdp_wrapper(student_model_cfg, modules_to_wrap={BlockChunk})(self.student[k])
            teacher_model_cfg = self.cfg.compute_precision.teacher[k]
            self.teacher[k] = get_fsdp_wrapper(teacher_model_cfg, modules_to_wrap={BlockChunk})(self.teacher[k])
