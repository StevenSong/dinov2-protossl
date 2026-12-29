# CPU tests of the ProtoSSL training step (SSLMetaArch with proto.enabled). run from the repo root:
#   python -m pytest tests
# backbones are replaced by small stubs (the real ViT needs xformers for multi-crop forwards), no FSDP
import math
import random

import pytest
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch import nn

import dinov2.loss.ibot_patch_loss
import dinov2.train.ssl_meta_arch
from dinov2.configs import dinov2_default_config
from dinov2.data import MaskingGenerator, collate_data_and_cast
from dinov2.loss import KoLeoLoss
from dinov2.layers.prototype_head import PrototypeHead
from dinov2.train.ssl_meta_arch import SSLMetaArch, _random_window
from protossl_rad.prototypes import PrototypeBank, subtract_cls

PATCH = 14
GLOBAL, LOCAL, N_LOCAL, BATCH = 70, 42, 2, 4  # 5x5 global grid, 3x3 local grid
TEACHER_TEMP, STUDENT_TEMP = 0.05, 0.1


class StubBackbone(nn.Module):
    # patch embedding + mask tokens + a CLS token, returning the backbone output keys the training step reads
    def __init__(self, dim):
        super().__init__()
        self.embed = nn.Linear(3 * PATCH * PATCH, dim)
        self.mask_token = nn.Parameter(torch.randn(dim))
        self.cls = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)

    def _one(self, x, masks):
        tokens = self.embed(F.unfold(x.float(), PATCH, stride=PATCH).transpose(1, 2))
        if masks is not None:
            tokens = torch.where(masks[..., None], self.mask_token, tokens)
        tokens = torch.tanh(tokens)
        return {"x_norm_clstoken": self.norm(self.cls(tokens.mean(1))), "x_norm_patchtokens": self.norm(tokens)}

    def forward(self, x, masks=None, is_training=False):
        if isinstance(x, list):
            return [self._one(xi, mi) for xi, mi in zip(x, masks)]
        return self._one(x, masks)


def make_cfg(**overrides):
    cfg = {
        "proto": {"enabled": True, "n_prototypes": 8, "n_subprototypes": 4, "radius": 1, "chunk_size": 3},
        "dino": {"koleo_loss_weight": 0},
        "student": {"arch": "vit_small", "patch_size": PATCH},
        "crops": {"global_crops_size": GLOBAL, "local_crops_size": LOCAL, "local_crops_number": N_LOCAL},
        "compute_precision": {"grad_scaler": False},
    }
    return OmegaConf.merge(OmegaConf.create(dinov2_default_config), OmegaConf.create(cfg), OmegaConf.create(overrides))


@pytest.fixture(autouse=True)
def torch_ibot_lossfunc(monkeypatch):
    # the xformers cross entropy is GPU-only, use the reference formula
    def lossfunc(t, s, temp):
        return torch.sum(t.float() * F.log_softmax(s.float() / temp, dim=-1), dim=-1)

    monkeypatch.setattr(dinov2.loss.ibot_patch_loss, "lossfunc", lossfunc)


def make_model(cfg):
    torch.manual_seed(0)
    model = SSLMetaArch(cfg)
    model.student.backbone = StubBackbone(model.embed_dim)
    model.teacher.backbone = StubBackbone(model.embed_dim)
    # a teacher that differs from the student, so student / teacher mixups change the loss
    model.teacher.dino_head.load_state_dict(model.student.dino_head.state_dict())
    with torch.no_grad():
        prototypes = model.teacher.dino_head.last_layer.prototypes
        prototypes.add_(0.3 * torch.randn_like(prototypes))
    for p in model.teacher.parameters():
        p.requires_grad = False
    model.need_to_synchronize_fsdp_streams = False  # no FSDP / CUDA
    return model


def make_batch(seed=0, sources=None):
    torch.manual_seed(seed)
    random.seed(seed)
    samples = [
        (
            {
                "global_crops": [torch.randn(3, GLOBAL, GLOBAL) for _ in range(2)],
                "local_crops": [torch.randn(3, LOCAL, LOCAL) for _ in range(N_LOCAL)],
            },
            () if sources is None else sources[i],
        )
        for i in range(BATCH)
    ]
    grid = GLOBAL // PATCH
    return collate_data_and_cast(
        samples,
        mask_ratio_tuple=(0.1, 0.5),
        mask_probability=0.5,
        dtype=torch.half,
        n_tokens=grid * grid,
        mask_generator=MaskingGenerator((grid, grid), max_num_patches=0.5 * grid * grid),
        with_sources=sources is not None,
    )


def cross_entropy(targets, logits):
    # (Q, P), (Q, P) -> (Q,) -sum_p t_p log softmax(s / T)_p
    return -(targets * F.log_softmax(logits / STUDENT_TEMP, dim=-1)).sum(-1)


def manual_loss(model, data, image_temp=TEACHER_TEMP, patch_temp=TEACHER_TEMP):
    """
    the training objective written out with the bank called directly, first step (centers are still 0, the usage
    estimate empty). image_temp, patch_temp: the teacher temperatures of the bank's image-level and iBOT targets
    """
    student, teacher, cfg = model.student, model.teacher, model.cfg
    s_bank, t_bank = student.dino_head.last_layer, teacher.dino_head.last_layer
    g_grid, l_grid = (GLOBAL // PATCH,) * 2, (LOCAL // PATCH,) * 2
    n_patches = g_grid[0] * g_grid[1]
    masks, idx = data["collated_masks"], data["mask_indices_list"]
    rows, anchors = idx // n_patches, idx % n_patches
    n_terms = 2 + 2 * N_LOCAL
    scale = cfg.proto.logit_scale
    projected = {"image": bool(cfg.proto.projector), "patch": cfg.proto.projector is True}
    standardize = cfg.proto.image_standardize
    correlation = standardize and cfg.proto.image_loss == "correlation"
    image_weight = cfg.dino.loss_weight if cfg.proto.image_loss_weight is None else cfg.proto.image_loss_weight
    bank_ibot_weight = cfg.ibot.loss_weight if cfg.proto.bank_ibot_loss_weight is None else cfg.proto.bank_ibot_loss_weight
    patch_correlation = cfg.proto.patch_loss == "correlation"

    def standardized(x):
        return (x - x.mean(-1, keepdim=True)) / x.var(-1, unbiased=False, keepdim=True).add(1e-8).sqrt()

    def bank_input(tokens):
        # the bank's gradient into the backbone scaled by a hook (the model scales it another way). not at 1: the
        # extra autograd node changes the float32 summation order, which the token KoLeo on identical mask tokens
        # amplifies past the gradient tolerance
        if cfg.proto.backbone_grad_scale == 1:
            return tokens
        tokens = tokens.clone()
        tokens.register_hook(lambda g: g * cfg.proto.backbone_grad_scale)
        return tokens

    def bank_logits(head, activations, kind):
        # the softmax inputs: a projector's outputs, standardized activations, else the scaled activations
        if projected[kind]:
            return head.projectors[kind](activations)
        if kind == "image" and standardize:
            z = standardized(activations)
            return z if correlation else cfg.proto.image_logit_scale * z
        if kind == "patch" and patch_correlation:
            return standardized(activations)
        return scale * activations

    with torch.no_grad():
        t_out = teacher.backbone(data["collated_global_crops"])
        t_tokens = subtract_cls(t_out["x_norm_clstoken"], t_out["x_norm_patchtokens"])
        t_raw = t_bank(t_tokens, g_grid).activations
        if standardize:  # centered per prototype over the batch (no sources: one group)
            t_raw = t_raw - t_raw.mean(0)
        t_act = bank_logits(teacher.dino_head, t_raw, "image")
        # the student's image-level logits are multiplied by this
        student_factor = 1.0
        if standardize and cfg.proto.image_target_entropy is not None:
            temp = dinov2.train.ssl_meta_arch._temperature_for_entropy(t_act, cfg.proto.image_target_entropy)
            student_factor, image_temp = image_temp / temp, temp
        # crop A's teacher is the target of crop B's student and vice versa
        t_targets = torch.cat(t_act.chunk(2)[::-1])
        if not correlation:
            t_targets = F.softmax(t_targets / image_temp, dim=-1)
        t_ibot = t_bank.anchored(t_tokens, g_grid, rows=rows, anchors=anchors).activations
        if patch_correlation:  # centered per prototype over the masked patches (no sources: one group)
            t_ibot = standardized(t_ibot - t_ibot.mean(0))
        else:
            t_ibot = F.softmax(bank_logits(teacher.dino_head, t_ibot, "patch") / patch_temp, -1)

    s_global, s_local = student.backbone(
        [data["collated_global_crops"], data["collated_local_crops"]], masks=[masks, None]
    )
    s_tokens = subtract_cls(s_global["x_norm_clstoken"], s_global["x_norm_patchtokens"])
    l_tokens = subtract_cls(s_local["x_norm_clstoken"], s_local["x_norm_patchtokens"])
    b_tokens, bl_tokens = bank_input(s_tokens), bank_input(l_tokens)
    s_match = s_bank(b_tokens, g_grid)
    s_raw = s_match.activations
    s_ibot = s_bank.anchored(b_tokens, g_grid, rows=rows, anchors=anchors, grad_mask=masks).activations
    s_ibot = bank_logits(student.dino_head, s_ibot, "patch")

    koleo = cfg.dino.loss_weight * s_bank.koleo_loss()
    coherence = cfg.proto.coherence_loss_weight * s_bank.coherence_loss(cfg.proto.coherence_margin)
    total = koleo + coherence
    losses = {}
    if bank_ibot_weight > 0:
        if patch_correlation:
            ibot_rows = 1 - (t_ibot * s_ibot).mean(-1)
        else:
            ibot_rows = cross_entropy(t_ibot, s_ibot)
        ibot = (ibot_rows * data["masks_weight"]).sum() / masks.shape[0]
        losses["ibot_loss"] = ibot / 2
        total = total + bank_ibot_weight * ibot
    if image_weight > 0:
        s_act = student_factor * bank_logits(student.dino_head, s_raw, "image")
        l_act = student_factor * bank_logits(student.dino_head, s_bank(bl_tokens, l_grid).activations, "image")
        # per-row loss: the cross-entropy, or 1 - the correlation of standardized vectors
        row_loss = (lambda t, s: 1 - (t * s).mean(-1)) if correlation else cross_entropy
        local = sum(row_loss(t, s).mean() for s in l_act.chunk(N_LOCAL) for t in t_targets.chunk(2)) / n_terms
        global_ = row_loss(t_targets, s_act).mean() * 2 / n_terms
        losses |= {"dino_local_crops_loss": local, "dino_global_crops_loss": global_}
        total = total + image_weight * (local + global_)
    if cfg.proto.activation_koleo_loss_weight > 0:
        codes = s_raw - s_raw.mean(-1, keepdim=True)
        activation_koleo = cfg.proto.activation_koleo_loss_weight * sum(KoLeoLoss()(c) for c in codes.chunk(2))
        losses["activation_koleo_loss"] = activation_koleo
        total = total + activation_koleo
    if cfg.proto.subprototype_max_cos is not None:
        separation = cfg.proto.separation_loss_weight * s_bank.separation_loss(cfg.proto.subprototype_max_cos)
        losses["separation_loss"] = separation
        total = total + separation
    if cfg.proto.token_koleo_loss_weight > 0:
        # the first tokens of each image, see first_tokens
        sampled = s_tokens[:, : cfg.proto.token_koleo_tokens_per_image].float()
        token_koleo = cfg.proto.token_koleo_loss_weight * sum(
            KoLeoLoss()(crop.flatten(0, 1)) for crop in sampled.chunk(2)
        )
        losses["token_koleo_loss"] = token_koleo
        total = total + token_koleo
    if cfg.proto.cls_head:
        with torch.no_grad():
            t_cls = teacher.cls_head(torch.cat(t_out["x_norm_clstoken"].chunk(2)[::-1]))
            t_cls = F.softmax(t_cls / TEACHER_TEMP, dim=-1)
        s_cls, l_cls = student.cls_head(s_global["x_norm_clstoken"]), student.cls_head(s_local["x_norm_clstoken"])
        cls_local = sum(cross_entropy(t, s).mean() for s in l_cls.chunk(N_LOCAL) for t in t_cls.chunk(2)) / n_terms
        cls_global = cross_entropy(t_cls, s_cls).mean() * 2 / n_terms
        losses |= {"cls_dino_local_crops_loss": cls_local, "cls_dino_global_crops_loss": cls_global}
        total = total + cls_local + cls_global
        if cfg.dino.koleo_loss_weight > 0:
            cls_koleo = cfg.dino.koleo_loss_weight * sum(KoLeoLoss()(c) for c in s_global["x_norm_clstoken"].chunk(2))
            losses["cls_koleo_loss"] = cls_koleo / 2
            total = total + cls_koleo
    if cfg.proto.patch_ibot_head:
        with torch.no_grad():
            t_patch = teacher.ibot_head(t_out["x_norm_patchtokens"].flatten(0, 1)[idx])
            t_patch = F.softmax(t_patch / TEACHER_TEMP, dim=-1)
        s_patch = student.ibot_head(s_global["x_norm_patchtokens"].flatten(0, 1)[idx])
        patch = (cross_entropy(t_patch, s_patch) * data["masks_weight"]).sum() / masks.shape[0]
        losses["patch_ibot_loss"] = patch / 2
        total = total + patch
    # cluster term: the best subprototype similarity of each crop's target prototype (the target's argmax; with an
    # image projector, the other crop's most activated prototype). logged when the model matches the global crops
    if image_weight > 0 or cfg.proto.activation_koleo_loss_weight > 0 or cfg.proto.cluster_loss_weight > 0:
        target = (torch.cat(t_raw.chunk(2)[::-1]) if projected["image"] else t_targets).argmax(-1)
        cluster = s_match.similarities[torch.arange(len(target)), target].max(-1).values.mean()
        losses["diag_cluster_similarity"] = cluster.detach()
        if cfg.proto.cluster_loss_weight > 0:
            losses["cluster_loss"] = -cfg.proto.cluster_loss_weight * cluster
            total = total + losses["cluster_loss"]
    # usage term: the crop-averaged softmaxed activations, averaged over the batch (no sources: one group); on the first
    # step the window is the batch, so its gradient is the batch entropy's. the tokens are detached for it
    usage_temp, usage_weight = cfg.proto.usage_temp, cfg.proto.usage_loss_weight
    if usage_temp is not None:
        acts = s_bank(s_tokens.detach(), g_grid).activations if usage_weight > 0 else s_raw.detach()
        u = F.softmax(acts / usage_temp, dim=-1)
        losses["diag_usage_image_entropy"] = torch.special.entr(u).sum(-1).mean().detach()
        batch = u.view(2, BATCH, -1).mean(0).mean(0)
        entropy = torch.special.entr(batch.detach()).sum()
        losses |= {"diag_usage_batch_entropy": entropy, "diag_usage_window_entropy": entropy}
        if usage_weight > 0:
            usage = usage_weight * (batch * batch.detach().log()).sum()
            losses["usage_loss"] = usage.detach()
            total = total + usage
    losses |= {
        "koleo_loss": koleo,
        "coherence_loss": coherence,
    }
    return total, losses


@pytest.fixture
def first_tokens(monkeypatch):
    # deterministic token sampling for the token KoLeo, so the manual loss can repeat it
    monkeypatch.setattr(dinov2.train.ssl_meta_arch, "_sample_tokens", lambda tokens, n: tokens[:, :n])


@pytest.mark.parametrize(
    "proto",
    [
        {},
        {"logit_scale": 3.7},
        {"token_koleo_loss_weight": 0.5, "token_koleo_tokens_per_image": 3},
        # random subprototypes are near orthogonal, a negative cap puts most pairs on the hinge
        {"subprototype_max_cos": -0.05, "separation_loss_weight": 0.5},
        {"image_loss_weight": 0.5},
        {"image_standardize": True, "image_logit_scale": 2.0},
        {"image_standardize": True, "image_logit_scale": 2.0, "image_target_entropy": 1.2},
        # image_logit_scale is unused
        {"image_standardize": True, "image_logit_scale": 2.0, "image_loss": "correlation"},
        {"image_standardize": True, "image_loss": "correlation", "image_loss_weight": 0.5},
        {"activation_koleo_loss_weight": 0.5},
        {"bank_ibot_loss_weight": 0.5},
        {"patch_loss": "correlation"},
        {"patch_loss": "correlation", "bank_ibot_loss_weight": 0.5, "logit_scale": 3.7},
        {"patch_loss": "correlation", "image_standardize": True, "image_loss": "correlation"},
        {"backbone_grad_scale": 0.3},
        # the token KoLeo's gradient is not the bank's: not scaled
        {"backbone_grad_scale": 0.3, "token_koleo_loss_weight": 0.5, "token_koleo_tokens_per_image": 3},
        {"cluster_loss_weight": 0.8},
        {"cluster_loss_weight": 0.8, "logit_scale": 3.7, "backbone_grad_scale": 0.3},
        # the label is the argmax of the standardized targets
        {"cluster_loss_weight": 0.8, "image_standardize": True, "image_loss": "correlation"},
        # the student's global crops are matched for the cluster term alone
        {"cluster_loss_weight": 0.8, "image_loss_weight": 0, "cls_head": True},
        # the usage diagnostics alone, then the usage term (prototype gradient only)
        {"usage_temp": 0.05},
        {"usage_temp": 0.05, "usage_loss_weight": 0.5},
        {"usage_temp": 0.02, "usage_loss_weight": 2.0, "logit_scale": 3.7, "backbone_grad_scale": 0.3},
    ],
)
def test_forward_backward_matches_manual(proto, first_tokens):
    check_matches_manual(make_cfg(proto=proto))


@pytest.mark.parametrize(
    "proto",
    [
        {"image_standardize": True, "image_logit_scale": 2.0},
        {"image_standardize": True, "image_logit_scale": 2.0, "image_target_entropy": 1.2},
        {"projector": "image"},
        {"projector": True},
    ],
)
def test_image_targets_take_head_teacher_temp(proto, first_tokens):
    # the bank's image-level targets through a projector or standardized use the head teacher temperature, its iBOT
    # targets too through a patch projector, else the bank's
    cfg = make_cfg(proto=proto, dino=HEADS["dino"], ibot=HEADS["ibot"])
    check_matches_manual(cfg, head_teacher_temp=0.2)


# small DINOv2 heads / projectors
HEADS = {
    "dino": {"head_n_prototypes": 16, "head_hidden_dim": 32, "head_bottleneck_dim": 8},
    "ibot": {"head_n_prototypes": 12, "head_hidden_dim": 32, "head_bottleneck_dim": 8},
}


@pytest.mark.parametrize(
    "proto, koleo",
    [
        ({"projector": True}, 0),
        # the projector makes logit_scale unused
        ({"projector": True, "logit_scale": 3.7}, 0),
        ({"projector": True, "cls_head": True}, 0.1),
        ({"cls_head": True}, 0),
        ({"projector": True, "cls_head": True, "patch_ibot_head": True}, 0.1),
        ({"patch_ibot_head": True, "token_koleo_loss_weight": 0.5}, 0),
        ({"projector": "image", "cls_head": True, "patch_ibot_head": True, "activation_koleo_loss_weight": 0.5}, 0.1),
        # the cluster term's label: the other crop's most activated prototype
        ({"projector": "image", "cls_head": True, "patch_ibot_head": True, "cluster_loss_weight": 0.8}, 0.1),
        # the usage term reads the activations, not the projector's outputs
        ({"projector": True, "usage_temp": 0.05, "usage_loss_weight": 0.5}, 0),
        ({"image_loss_weight": 0, "cls_head": True, "patch_ibot_head": True}, 0.1),
        ({"bank_ibot_loss_weight": 0, "patch_ibot_head": True}, 0),
        ({"backbone_grad_scale": 0, "cls_head": True, "patch_ibot_head": True, "token_koleo_loss_weight": 0.5}, 0.1),
        ({"backbone_grad_scale": 0.1, "cls_head": True, "patch_ibot_head": True, "patch_loss": "correlation"}, 0.1),
    ],
)
def test_heads_match_manual(proto, koleo, first_tokens):
    cfg = make_cfg(proto=proto, dino={**HEADS["dino"], "koleo_loss_weight": koleo}, ibot=HEADS["ibot"])
    model, loss_dict = check_matches_manual(cfg, return_loss_dict=True)
    kinds = {True: ("image", "patch"), "image": ("image",), False: ()}[cfg.proto.projector]
    if cfg.proto.projector:
        assert model.dino_out_dim == 16 and model.ibot_out_dim == (12 if "patch" in kinds else 8)
        assert set(model.student.dino_head.projectors) == set(kinds)
        for kind in kinds:
            projector = model.student.dino_head.projectors[kind]
            assert isinstance(projector[0], nn.LayerNorm) and projector[1].last_layer.weight_v.grad.abs().sum() > 0
    if cfg.proto.image_loss_weight == 0:
        assert not {"dino_local_crops_loss", "dino_global_crops_loss"} & set(loss_dict)
    if cfg.proto.bank_ibot_loss_weight == 0:
        assert "ibot_loss" not in loss_dict
    for key in ("cls_head", "ibot_head"):
        if key in model.student:
            assert model.student[key].last_layer.weight_v.grad.abs().sum() > 0


def check_matches_manual(cfg, head_teacher_temp=None, return_loss_dict=False):
    model = make_model(cfg)
    # built again rather than deepcopied (weight_norm heads can't be)
    reference = make_model(cfg)
    for (name, p), q in zip(model.state_dict().items(), reference.state_dict().values()):
        assert torch.equal(p, q), name
    data = make_batch()

    loss_dict = model.forward_backward(data, teacher_temp=TEACHER_TEMP, head_teacher_temp=head_teacher_temp)
    image_temp = patch_temp = TEACHER_TEMP
    if head_teacher_temp is not None and (cfg.proto.projector or cfg.proto.image_standardize):
        image_temp = head_teacher_temp
    if head_teacher_temp is not None and cfg.proto.projector is True:
        patch_temp = head_teacher_temp
    total, expected = manual_loss(reference, data, image_temp=image_temp, patch_temp=patch_temp)
    total.backward()
    assert set(expected) <= set(loss_dict)

    for k, v in expected.items():
        torch.testing.assert_close(loss_dict[k], v, msg=k)
    named_ref = dict(reference.student.named_parameters())
    n_with_grad = 0
    for name, p in model.student.named_parameters():
        ref = named_ref[name].grad
        if ref is None:
            assert p.grad is None or not p.grad.any(), name
            continue
        # float32 summation order (the model batches rows the manual loss doesn't), relative to the largest entry
        torch.testing.assert_close(
            p.grad,
            ref,
            atol=max(1e-5, 1e-6 * float(ref.abs().max())),
            rtol=1e-5,
            msg=lambda m: f"{name}: {m}",
        )
        n_with_grad += 1
    assert model.student.dino_head.last_layer.prototypes.grad.abs().sum() > 0
    assert n_with_grad >= 6  # bank + every stub backbone parameter
    assert all(p.grad is None for p in model.teacher.parameters())
    return (model, loss_dict) if return_loss_dict else model


def test_diagnostics_logged():
    model = make_model(make_cfg())
    loss_dict = model.forward_backward(make_batch(), teacher_temp=TEACHER_TEMP)
    diag = {k for k in loss_dict if k.startswith("diag_")}
    assert diag == {
        "diag_window_gap_mean",
        "diag_window_gap_std",
        "diag_teacher_perplexity",
        "diag_teacher_entropy",
        "diag_token_alignment",
        "diag_bank_batch_winners",
        "diag_bank_norm",
        "diag_bank_worst_within_dist",
        "diag_bank_within_cos",
        "diag_bank_closest_within_cos",
        "diag_bank_nearest_other_cos",
        "diag_cluster_similarity",
    }
    assert "separation_loss" not in loss_dict and "cluster_loss" not in loss_dict  # off by default
    assert all(torch.isfinite(loss_dict[k]) and not loss_dict[k].requires_grad for k in diag)
    assert 1 <= loss_dict["diag_teacher_perplexity"] <= model.cfg.proto.n_prototypes
    assert 0 <= loss_dict["diag_teacher_entropy"] <= math.log(model.cfg.proto.n_prototypes) + 1e-4
    assert 0 <= loss_dict["diag_token_alignment"] <= 1 + 1e-4
    assert 1 <= loss_dict["diag_bank_batch_winners"] <= min(2 * BATCH, model.cfg.proto.n_prototypes)
    assert -1 - 1e-5 <= loss_dict["diag_cluster_similarity"] <= 1 + 1e-5
    # bank initialized normalized, KoLeo/coherence see the same bank
    torch.testing.assert_close(loss_dict["diag_bank_norm"], torch.tensor(1.0))


def test_second_step_uses_center():
    # the DINO / iBOT centers are updated by the prototype activations (and read on the next step)
    model = make_model(make_cfg())
    model.forward_backward(make_batch(0), teacher_temp=TEACHER_TEMP)
    model.dino_loss.apply_center_update()
    model.ibot_patch_loss.apply_center_update()
    assert model.dino_loss.center.shape == (1, 8) and model.dino_loss.center.abs().sum() > 0
    assert model.ibot_patch_loss.center.shape == (1, 1, 8) and model.ibot_patch_loss.center.abs().sum() > 0
    loss_dict = model.forward_backward(make_batch(1), teacher_temp=TEACHER_TEMP)
    assert all(torch.isfinite(v) for v in loss_dict.values())


def test_sinkhorn_knopp_centering(monkeypatch):
    # sinkhorn_knopp all_reduces the masked patch count, which needs a process group; single process it's a no-op
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *args, **kwargs: None)
    model = make_model(make_cfg(train={"centering": "sinkhorn_knopp"}))
    loss_dict = model.forward_backward(make_batch(), teacher_temp=TEACHER_TEMP)
    assert all(torch.isfinite(v) for v in loss_dict.values())


def test_collate_sources():
    data = make_batch(sources=[2, 0, 0, 1])
    assert torch.equal(data["sources"], torch.tensor([2, 0, 0, 1]))
    assert "sources" not in make_batch()


def test_per_source_sinkhorn_knopp(monkeypatch):
    # each source's teacher targets are what Sinkhorn-Knopp gives on that source's samples alone
    model = make_model(make_cfg(train={"centering": "sinkhorn_knopp_per_source"}))
    sources = [2, 0, 0, 2]
    data = make_batch(sources=sources)
    seen = {}

    def teacher_targets(*args, **kwargs):
        seen["args"], seen["kwargs"] = args, kwargs
        seen["out"] = original(*args, **kwargs)
        return seen["out"]

    original = model.teacher_targets
    monkeypatch.setattr(model, "teacher_targets", teacher_targets)
    loss_dict = model.forward_backward(data, teacher_temp=TEACHER_TEMP)
    assert all(torch.isfinite(v) for v in loss_dict.values())

    dino_logits, ibot_logits = seen["args"]
    dino_targets, ibot_targets = seen["out"]
    global_sources = torch.tensor(sources).repeat(2)  # both global crops, crop-major
    n_patches = (GLOBAL // PATCH) ** 2
    masked_sources = global_sources[data["mask_indices_list"] // n_patches]
    assert torch.equal(seen["kwargs"]["sources"], global_sources)
    assert torch.equal(seen["kwargs"]["masked_sources"], masked_sources)
    assert len(masked_sources.unique()) == 2  # both sources have masked patches, so the iBOT check below is real
    for logits, targets, groups in [
        (dino_logits, dino_targets.flatten(0, 1), global_sources),
        (ibot_logits, ibot_targets, masked_sources),
    ]:
        for g in groups.unique():
            alone = model.dino_loss.sinkhorn_knopp_teacher(logits[groups == g], TEACHER_TEMP)
            torch.testing.assert_close(targets[groups == g], alone)
        # and not what one Sinkhorn-Knopp over all the samples gives
        assert not torch.allclose(targets, model.dino_loss.sinkhorn_knopp_teacher(logits, TEACHER_TEMP))


def test_per_source_sinkhorn_knopp_without_the_bank(monkeypatch):
    # DINOv2's own heads (proto.enabled false, e.g. the DINOv2 MCRNB control) get the same per-source targets. that
    # path moves the batch with .cuda(): a no-op here
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *args, **kwargs: self)
    heads = {"head_n_prototypes": 16, "head_hidden_dim": 32, "head_bottleneck_dim": 8}
    cfg = make_cfg(proto={"enabled": False}, dino={**heads, "koleo_loss_weight": 0.1}, ibot=heads,
                   train={"centering": "sinkhorn_knopp_per_source"})
    torch.manual_seed(0)
    model = SSLMetaArch(cfg)
    model.student.backbone = StubBackbone(model.embed_dim)
    model.teacher.backbone = StubBackbone(model.embed_dim)
    for p in model.teacher.parameters():
        p.requires_grad = False
    model.need_to_synchronize_fsdp_streams = False
    sources = [2, 0, 0, 2]
    data = make_batch(sources=sources)
    seen = {}

    def teacher_targets(*args, **kwargs):
        seen["args"], seen["kwargs"] = args, kwargs
        seen["out"] = original(*args, **kwargs)
        return seen["out"]

    original = model.teacher_targets
    monkeypatch.setattr(model, "teacher_targets", teacher_targets)
    loss_dict = model.forward_backward(data, teacher_temp=TEACHER_TEMP)
    assert set(loss_dict) == {"dino_local_crops_loss", "dino_global_crops_loss", "koleo_loss", "ibot_loss"}
    assert all(torch.isfinite(v) for v in loss_dict.values())

    global_sources = torch.tensor(sources).repeat(2)
    masked_sources = global_sources[data["mask_indices_list"] // (GLOBAL // PATCH) ** 2]
    assert torch.equal(seen["kwargs"]["sources"], global_sources)
    assert torch.equal(seen["kwargs"]["masked_sources"], masked_sources)
    assert len(masked_sources.unique()) == 2
    dino_logits, ibot_logits = seen["args"]
    dino_targets, ibot_targets = seen["out"]
    for logits, targets, groups in [
        (dino_logits, dino_targets.flatten(0, 1), global_sources),
        (ibot_logits, ibot_targets, masked_sources),
    ]:
        assert logits.shape[0] == groups.shape[0]
        for g in groups.unique():
            alone = model.dino_loss.sinkhorn_knopp_teacher(logits[groups == g], TEACHER_TEMP)
            torch.testing.assert_close(targets[groups == g], alone)
    # and without sources, per-source centering refuses as with the bank
    with pytest.raises(ValueError, match="source"):
        model.forward_backward(make_batch(), teacher_temp=TEACHER_TEMP)


def test_per_source_needs_sources():
    model = make_model(make_cfg(train={"centering": "sinkhorn_knopp_per_source"}))
    with pytest.raises(ValueError, match="source"):
        model.forward_backward(make_batch(), teacher_temp=TEACHER_TEMP)


@pytest.mark.parametrize(
    "centering,start,expected",
    [
        ("sinkhorn_knopp", 0, ["sinkhorn_knopp"] * 3),
        ("sinkhorn_knopp", 5, ["centering", "centering", "sinkhorn_knopp"]),
        ("sinkhorn_knopp_per_source", 5, ["centering", "centering", "sinkhorn_knopp_per_source"]),
        ("centering", 5, ["centering"] * 3),
    ],
)
def test_centering_at(centering, start, expected):
    model = SSLMetaArch(make_cfg(train={"centering": centering, "sinkhorn_knopp_start_iteration": start}))
    assert [model.centering_at(it) for it in (0, 4, 5)] == expected


def test_centering_override(monkeypatch):
    # before train.sinkhorn_knopp_start_iteration a Sinkhorn-Knopp config trains with softmax centering: no sources
    # needed, targets are the centered softmax, and the centers keep updating
    model = make_model(make_cfg(train={"centering": "sinkhorn_knopp_per_source"}))
    seen = {}

    def teacher_targets(*args, **kwargs):
        seen["args"], seen["out"] = args, original(*args, **kwargs)
        return seen["out"]

    original = model.teacher_targets
    monkeypatch.setattr(model, "teacher_targets", teacher_targets)
    loss_dict = model.forward_backward(make_batch(), teacher_temp=TEACHER_TEMP, centering="centering")
    assert all(torch.isfinite(v) for v in loss_dict.values())
    (dino_logits, ibot_logits), (dino_targets, ibot_targets) = seen["args"], seen["out"]
    # first step: centers are still 0
    torch.testing.assert_close(dino_targets.flatten(0, 1), F.softmax(dino_logits / TEACHER_TEMP, dim=-1))
    torch.testing.assert_close(ibot_targets, F.softmax(ibot_logits / TEACHER_TEMP, dim=-1))
    model.dino_loss.apply_center_update()
    model.ibot_patch_loss.apply_center_update()
    assert model.dino_loss.center.abs().sum() > 0 and model.ibot_patch_loss.center.abs().sum() > 0
    # without the override the config's centering applies, which needs the sources
    with pytest.raises(ValueError, match="source"):
        model.forward_backward(make_batch(), teacher_temp=TEACHER_TEMP)


def test_bank_is_last_layer_with_weight_decay():
    model = make_model(make_cfg())
    head = model.student.dino_head
    assert isinstance(head, PrototypeHead) and isinstance(head.last_layer, PrototypeBank)
    groups = [g for g in model.get_params_groups() if any(p is head.last_layer.prototypes for p in g["params"])]
    assert len(groups) == 1
    # frozen for optim.freeze_last_layer_epochs, decayed, no layerwise lr decay
    assert groups[0]["is_last_layer"] and groups[0]["wd_multiplier"] == 1.0 and groups[0]["lr_multiplier"] == 1.0
    assert model.dino_out_dim == model.ibot_out_dim == 8


@pytest.mark.parametrize(
    "overrides",
    [
        {"ibot": {"separate_head": True}},
        {"dino": {"koleo_loss_weight": 0.1}},
        {"dino": {"loss_weight": 0}},
        {"proto": {"patch_ibot_head": True}, "ibot": {"loss_weight": 0}},
        {"proto": {"projector": "patch"}},
        {"proto": {"projector": "image", "image_standardize": True}},
        {"proto": {"image_loss_weight": 0}},  # no image-level DINO loss left without cls_head
        {"proto": {"image_loss": "correlation"}},  # needs image_standardize
        {"proto": {"image_loss": "mse", "image_standardize": True}},
        {"proto": {"image_loss": "correlation", "image_standardize": True, "image_target_entropy": 1.0}},
        {"proto": {"bank_ibot_loss_weight": 1.0}, "ibot": {"loss_weight": 0}},
        {"proto": {"patch_loss": "mse"}},
        {"proto": {"patch_loss": "correlation", "projector": True}},
        {"proto": {"backbone_grad_scale": -0.5}},
        {"proto": {"backbone_grad_scale": 0}},  # the backbone would train through the token KoLeo only
        {"proto": {"cluster_loss_weight": -0.8}},
        {"proto": {"usage_loss_weight": 0.5}},  # needs usage_temp
        {"proto": {"usage_loss_weight": -0.5, "usage_temp": 0.05}},
        {"proto": {"usage_temp": 0}},
        {"proto": {"usage_temp": 0.05, "usage_momentum": 1.0}},
    ],
)
def test_invalid_configs(overrides):
    with pytest.raises(ValueError):
        SSLMetaArch(make_cfg(**overrides))


def test_koleo_weight_override():
    model = make_model(make_cfg(proto={"koleo_loss_weight": 0.25}))
    loss_dict = model.forward_backward(make_batch(), teacher_temp=TEACHER_TEMP)
    bank = model.student.dino_head.last_layer
    torch.testing.assert_close(loss_dict["koleo_loss"], 0.25 * bank.koleo_loss())


def test_sample_tokens():
    tokens = torch.randn(3, 10, 4)
    sampled = dinov2.train.ssl_meta_arch._sample_tokens(tokens, 6)
    assert sampled.shape == (3, 6, 4)
    for image, picks in zip(tokens, sampled):
        rows = [(image == t).all(-1).nonzero().item() for t in picks]
        assert len(set(rows)) == 6  # distinct tokens of the same image


def test_random_window():
    tokens = torch.arange(2 * 5 * 6).view(2, 30, 1)
    for _ in range(20):
        window = _random_window(tokens, (5, 6), (3, 2)).view(2, 3, 2)
        top, left = divmod(int(window[0, 0, 0]), 6)
        expected = tokens.view(2, 5, 6)[:, top : top + 3, left : left + 2]
        assert torch.equal(window, expected)
    # windows larger than the grid are clipped to it
    assert _random_window(tokens, (5, 6), (7, 7)).shape == (2, 30, 1)


def test_default_config_disabled():
    assert OmegaConf.create(dinov2_default_config).proto.enabled is False


def test_center_per_group():
    x = torch.randn(7, 5)
    groups = torch.tensor([0, 2, 2, 0, 0, 2, 2])  # group 1 empty
    centered = dinov2.train.ssl_meta_arch._center_per_group(x, groups)
    for g in (0, 2):
        torch.testing.assert_close(centered[groups == g], x[groups == g] - x[groups == g].mean(0))
    torch.testing.assert_close(dinov2.train.ssl_meta_arch._center_per_group(x), x - x.mean(0))


def test_standardized_targets_center_per_source(monkeypatch):
    # with per-source centering the standardized path centers each source's teacher activations on their own, and
    # its targets are a plain softmax (no Sinkhorn-Knopp)
    cfg = make_cfg(proto={"image_standardize": True, "image_logit_scale": 2.0},
                   train={"centering": "sinkhorn_knopp_per_source"})
    model = make_model(cfg)
    sources = [1, 0, 0, 1]
    seen = {}

    def center(x, groups=None):
        seen["groups"] = groups
        return original(x, groups)

    original = dinov2.train.ssl_meta_arch._center_per_group
    monkeypatch.setattr(dinov2.train.ssl_meta_arch, "_center_per_group", center)
    loss_dict = model.forward_backward(make_batch(sources=sources), teacher_temp=TEACHER_TEMP, head_teacher_temp=0.2)
    assert all(torch.isfinite(v) for v in loss_dict.values())
    assert torch.equal(seen["groups"], torch.tensor(sources).repeat(2))


def test_backbone_lr_schedule():
    from dinov2.train.train import apply_optim_scheduler, backbone_lr_schedule_from
    from dinov2.utils.utils import CosineScheduler

    lr = CosineScheduler(base_value=1.0, final_value=1.0, total_iters=20, warmup_iters=2, start_warmup_value=0.0)
    assert backbone_lr_schedule_from(lr, frozen_iters=0, warmup_iters=4) is lr
    frozen = backbone_lr_schedule_from(lr, frozen_iters=5, warmup_iters=4)
    assert [frozen[i] for i in range(12)] == [0] * 5 + [0.25, 0.5, 0.75] + [1.0] * 4
    assert lr[5] == 1.0  # the lr schedule itself is untouched

    model = make_model(make_cfg(proto={"cls_head": True}, dino={**HEADS["dino"], "koleo_loss_weight": 0}))
    groups = list(model.get_params_groups())
    backbone = {id(p) for p in model.student.backbone.parameters()}
    for g in groups:
        assert g["is_backbone"] == all(id(p) in backbone for p in g["params"])
    assert any(g["is_backbone"] for g in groups) and not all(g["is_backbone"] for g in groups)
    optimizer = torch.optim.AdamW([{**g, "params": list(g["params"])} for g in groups])
    apply_optim_scheduler(optimizer, lr=1.0, wd=0.1, last_layer_lr=0.5, backbone_lr=0.0)
    for g in optimizer.param_groups:
        expected = 0.5 if g["is_last_layer"] else 0.0 if g["is_backbone"] else 1.0
        assert g["lr"] == expected * g["lr_multiplier"]


def test_schedules_of_fractional_epochs():
    from omegaconf import OmegaConf

    from dinov2.configs import dinov2_default_config
    from dinov2.train.train import build_schedulers

    def schedules(epochs, warmup, temp_warmup, freeze):
        overrides = {
            "train": {"OFFICIAL_EPOCH_LENGTH": 973},
            "optim": {
                "epochs": epochs, "warmup_epochs": warmup, "freeze_last_layer_epochs": freeze, "lr": 1.0, "min_lr": 0.0
            },
            "teacher": {"warmup_teacher_temp_epochs": temp_warmup, "momentum_teacher": 0.992},
            "proto": {"head_warmup_teacher_temp": 0.04, "head_teacher_temp": 0.07},
        }
        return build_schedulers(OmegaConf.merge(OmegaConf.create(dinov2_default_config), overrides))

    # 5% lr warmup, 30% head temperature warmup, 1% last-layer freeze: 486.5, 2,919 and 97.3 iterations of 9,730
    lr, wd, momentum, _, head_temp, last_layer_lr, backbone_lr = schedules(10, 0.5, 3, 0.1)
    assert len(lr.schedule) == len(wd.schedule) == len(momentum.schedule) == 9730
    assert lr[485] == lr[486] == 1.0 and lr[484] < 1.0 and backbone_lr is lr
    assert last_layer_lr[96] == 0 and last_layer_lr[97] == lr[97] > 0
    assert head_temp[0] == 0.04 and head_temp[2917] < 0.07 and head_temp[2918] == head_temp[9729] == 0.07
    # whole epochs as before
    lr, *_, last_layer_lr, _ = schedules(100, 5, 30, 1)
    assert lr[4864] == 1.0 and lr[4863] < 1.0 and last_layer_lr[972] == 0 and last_layer_lr[973] == lr[973]


def test_temperature_for_entropy():
    logits = 3 * torch.randn(10, 50)
    for target in (0.5, 2.0, 3.5):
        t = dinov2.train.ssl_meta_arch._temperature_for_entropy(logits, target)
        entropy = torch.special.entr(F.softmax(logits / t, dim=-1)).sum(-1).mean()
        torch.testing.assert_close(entropy, torch.tensor(target), atol=1e-4, rtol=0)
        # the temperature scales with the logits, so their scale cancels
        t2 = dinov2.train.ssl_meta_arch._temperature_for_entropy(5 * logits, target)
        assert t2 == pytest.approx(5 * t, rel=1e-4)


def test_target_entropy_logged():
    cfg = make_cfg(proto={"image_standardize": True, "image_logit_scale": 2.0, "image_target_entropy": 1.2})
    loss_dict = make_model(cfg).forward_backward(make_batch(), teacher_temp=TEACHER_TEMP)
    torch.testing.assert_close(loss_dict["diag_teacher_entropy"], torch.tensor(1.2), atol=1e-3, rtol=0)
    assert loss_dict["diag_image_teacher_temp"] > 0


def test_correlation_diagnostics():
    cfg = make_cfg(proto={"image_standardize": True, "image_loss": "correlation"})
    loss_dict = make_model(cfg).forward_backward(make_batch(), teacher_temp=TEACHER_TEMP)
    # no softmax targets: no entropy / perplexity, the student-teacher correlation instead
    assert "diag_teacher_entropy" not in loss_dict and "diag_teacher_perplexity" not in loss_dict
    assert -1 - 1e-5 <= loss_dict["diag_image_correlation"] <= 1 + 1e-5
    assert all(torch.isfinite(v) for v in loss_dict.values())


def test_correlation_loss():
    # 1 - correlation: 0 for proportional vectors, 2 for opposite ones, = squared distance / (2 n) when standardized
    z = dinov2.train.ssl_meta_arch._standardize(torch.randn(6, 10))
    loss = dinov2.train.ssl_meta_arch._correlation_loss
    torch.testing.assert_close(loss([z], [z]), torch.tensor(0.0), atol=1e-5, rtol=0)
    torch.testing.assert_close(loss([z], [-z]), torch.tensor(2.0), atol=1e-5, rtol=0)
    w = dinov2.train.ssl_meta_arch._standardize(torch.randn(6, 10))
    torch.testing.assert_close(loss([z], [w]), ((z - w) ** 2).sum(-1).mean() / 20, atol=1e-5, rtol=0)


def test_pretrained_head_weights(tmp_path):
    import hashlib

    from safetensors.torch import save_file

    plain = {"proto": {"enabled": False}, "dino": {"head_n_prototypes": 32, "koleo_loss_weight": 0}}
    torch.manual_seed(1)
    src = SSLMetaArch(make_cfg(**plain)).student.dino_head
    path = tmp_path / "dino_head.safetensors"
    save_file({k: v.contiguous() for k, v in src.state_dict().items()}, path)
    sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    head = {"student": {"pretrained_head_weights": str(path), "pretrained_head_weights_sha256": sha256}}
    torch.manual_seed(2)
    model = SSLMetaArch(make_cfg(**plain, **head))
    for k, v in src.state_dict().items():
        assert torch.equal(model.student.dino_head.state_dict()[k], v)
    # the bank or a separate iBOT head has no shared DINO / iBOT head to load into
    with pytest.raises(ValueError, match="pretrained_head_weights"):
        SSLMetaArch(make_cfg(**head))
    with pytest.raises(ValueError, match="pretrained_head_weights"):
        SSLMetaArch(make_cfg(**plain, ibot={"separate_head": True}, **head))


def test_backbone_grad_scale_scales_bank_gradient_only():
    # the backbone's gradient (bank losses only) scales with backbone_grad_scale, the prototypes' doesn't move
    grads = {}
    for scale in (1.0, 0.25):
        model = make_model(make_cfg(proto={"backbone_grad_scale": scale, "coherence_loss_weight": 0}))
        model.forward_backward(make_batch(), teacher_temp=TEACHER_TEMP)
        grads[scale] = {n: p.grad.clone() for n, p in model.student.named_parameters() if p.grad is not None}
    assert set(grads[1.0]) == set(grads[0.25])
    for name, g in grads[1.0].items():
        expected = g if name.startswith("dino_head.") else 0.25 * g
        torch.testing.assert_close(grads[0.25][name], expected, atol=1e-7, rtol=1e-5, msg=name)
    assert any(name.startswith("backbone.") and g.abs().sum() > 0 for name, g in grads[1.0].items())


def test_patch_correlation_centers_per_source(monkeypatch):
    # the bank's iBOT correlation targets are centered per source over the masked patches, then standardized
    cfg = make_cfg(proto={"patch_loss": "correlation"}, train={"centering": "sinkhorn_knopp_per_source"})
    model = make_model(cfg)
    sources = [1, 0, 0, 1]
    data = make_batch(sources=sources)
    seen = []

    def center(x, groups=None):
        seen.append(groups)
        return original(x, groups)

    original = dinov2.train.ssl_meta_arch._center_per_group
    monkeypatch.setattr(dinov2.train.ssl_meta_arch, "_center_per_group", center)
    loss_dict = model.forward_backward(data, teacher_temp=TEACHER_TEMP)
    assert all(torch.isfinite(v) for v in loss_dict.values())
    n_patches = (GLOBAL // PATCH) ** 2
    masked_sources = torch.tensor(sources).repeat(2)[data["mask_indices_list"] // n_patches]
    assert len(seen) == 1 and torch.equal(seen[0], masked_sources)
    assert -1 - 1e-5 <= loss_dict["diag_ibot_correlation"] <= 1 + 1e-5


def test_cluster_loss_raises_target_similarity():
    # a few SGD steps on the bank, where the cluster term is its only loss (the CLS head's loss reaches the backbone
    # and the CLS head only), raise the target prototypes' best subprototype similarity
    proto = {"cluster_loss_weight": 1.0, "image_loss_weight": 0, "cls_head": True}
    cfg = make_cfg(proto={**proto, "coherence_loss_weight": 0, "koleo_loss_weight": 0}, ibot={"loss_weight": 0})
    model = make_model(cfg)
    opt = torch.optim.SGD(model.student.dino_head.parameters(), lr=0.5)
    data = make_batch()
    first = None
    for _ in range(5):
        opt.zero_grad()
        loss_dict = model.forward_backward(data, teacher_temp=TEACHER_TEMP)
        first = loss_dict["diag_cluster_similarity"] if first is None else first
        torch.testing.assert_close(loss_dict["cluster_loss"], -loss_dict["diag_cluster_similarity"])
        opt.step()
    assert loss_dict["diag_cluster_similarity"] > first + 0.05


def test_usage_loss_gradient_and_window():
    # the gradient is -H(the window) / (1 - momentum)'s, per source; the window starts at a new source's first batch
    torch.manual_seed(0)
    momentum, temp, n_prototypes = 0.9, 0.1, 6
    sources = torch.tensor([0, 2, 2, 0, 2])
    estimate = torch.zeros(dinov2.train.ssl_meta_arch._MAX_USAGE_SOURCES, n_prototypes)
    previous = torch.softmax(torch.randn(n_prototypes), -1)
    estimate[2] = previous  # source 2 seen before, source 0 new
    acts = torch.randn(2 * len(sources), n_prototypes, requires_grad=True)
    loss, value, diag = dinov2.train.ssl_meta_arch._usage_loss(
        acts, sources, estimate, temp=temp, momentum=momentum, n_crops=2
    )
    loss.backward()

    ref_acts = acts.detach().clone().requires_grad_()
    u = F.softmax(ref_acts / temp, -1).view(2, len(sources), -1).mean(0)
    batches = {g: u[sources == g].mean(0) for g in (0, 2)}
    windows = {0: batches[0], 2: momentum * previous + (1 - momentum) * batches[2]}
    entropy = lambda p: torch.special.entr(p).sum()  # noqa: E731
    # source 0 is new: its window is its batch, the plain batch entropy (MSN's ME-MAX)
    target = -(entropy(windows[0]) + entropy(windows[2]) / (1 - momentum)) / 2
    target.backward()
    torch.testing.assert_close(acts.grad, ref_acts.grad)
    torch.testing.assert_close(estimate[0], windows[0].detach())
    torch.testing.assert_close(estimate[2], windows[2].detach())
    assert not estimate[1].any() and not estimate[3:].any()
    torch.testing.assert_close(value, loss.detach())  # one process
    mean_entropy = lambda ps: sum(entropy(p.detach()) for p in ps) / 2  # noqa: E731
    torch.testing.assert_close(diag["diag_usage_batch_entropy"], mean_entropy(batches.values()))
    torch.testing.assert_close(diag["diag_usage_window_entropy"], mean_entropy(windows.values()))


def test_usage_term_moves_prototypes_only():
    # the usage term changes the prototypes' gradient and no backbone gradient; its estimate is a checkpointed buffer
    grads = {}
    for weight in (0.0, 1.0):
        model = make_model(make_cfg(proto={"usage_temp": 0.05, "usage_loss_weight": weight}))
        model.forward_backward(make_batch(), teacher_temp=TEACHER_TEMP)
        grads[weight] = {n: p.grad.clone() for n, p in model.student.named_parameters() if p.grad is not None}
        assert "proto_usage" in model.state_dict() and model.proto_usage[0].sum() > 0
    for name, g in grads[0.0].items():
        if name.startswith("backbone."):
            torch.testing.assert_close(grads[1.0][name], g, msg=name)
    bank = "dino_head.last_layer.prototypes"
    assert not torch.allclose(grads[1.0][bank], grads[0.0][bank])


def test_usage_term_per_source():
    # sources from per-source centering group the usage; the diagnostics stay finite on a second step
    cfg = make_cfg(
        proto={"usage_temp": 0.05, "usage_loss_weight": 1.0}, train={"centering": "sinkhorn_knopp_per_source"}
    )
    model = make_model(cfg)
    data = make_batch(sources=[1, 0, 0, 1])
    for _ in range(2):
        loss_dict = model.forward_backward(data, teacher_temp=TEACHER_TEMP)
    assert all(torch.isfinite(v) for v in loss_dict.values())
    assert model.proto_usage[:2].sum(-1).allclose(torch.ones(2)) and not model.proto_usage[2:].any()
    assert loss_dict["diag_usage_window_entropy"] <= math.log(model.cfg.proto.n_prototypes) + 1e-5


@pytest.mark.parametrize("stop, expected", [(None, 120), (29, 30), (119 - 30, 90)])
def test_end_iteration(stop, expected):
    from dinov2.train.train import end_iteration

    cfg = make_cfg(train={"stop_iteration": stop}, evaluation={"eval_period_iterations": 30})
    assert end_iteration(cfg, 120) == expected


@pytest.mark.parametrize("stop, period", [(30, 30), (60, 30), (120, 30), (-1, 30), (29, 0)])
def test_end_iteration_needs_a_checkpoint_before_the_end(stop, period):
    from dinov2.train.train import end_iteration

    cfg = make_cfg(train={"stop_iteration": stop}, evaluation={"eval_period_iterations": period})
    with pytest.raises(ValueError, match="stop_iteration"):
        end_iteration(cfg, 120)


def test_head_usage_stats():
    from dinov2.train.ssl_meta_arch import head_usage_stats

    # 2 sources x 4 outputs: output 0 only source 0's, output 1 only source 1's, output 2 shared, output 3 never wins
    counts = torch.tensor([[6, 0, 2, 0], [0, 3, 1, 0]])
    stats = head_usage_stats(counts)
    assert stats["crops"] == 12 and stats["winners"] == 3
    p_winner = torch.tensor([6, 3, 3], dtype=torch.double) / 12
    assert math.isclose(stats["winner_perplexity"], math.exp(-(p_winner * p_winner.log()).sum().item()))
    assert math.isclose(stats["top_winner_share"], 0.5)
    assert math.isclose(stats["source_accuracy"], (6 + 3 + 2) / 12)
    assert math.isclose(stats["source_majority"], 8 / 12)
    p = counts[:, :3].double() / 12
    expected = (p * (p / p.sum(1, keepdim=True) / p.sum(0, keepdim=True)).log()).nan_to_num().sum()
    h_source = -(p.sum(1) * p.sum(1).log()).sum()
    assert math.isclose(stats["source_nmi"], (expected / h_source).item(), rel_tol=1e-9)
    assert math.isclose(stats["source_nmi_chance"], (2 * 1 / (2 * 12 * h_source)).item())
    assert stats["crops_0"] == 8 and stats["crops_1"] == 4 and "crops_2" not in stats
    # winners that tell the source: accuracy 1, NMI 1; one source alone: NMI 0
    assert math.isclose(head_usage_stats(torch.tensor([[5, 0], [0, 5]]))["source_nmi"], 1.0)
    assert head_usage_stats(torch.tensor([[5, 2]]))["source_nmi"] == 0.0
    with pytest.raises(ValueError, match="no crops"):
        head_usage_stats(torch.zeros(2, 3))


@pytest.mark.parametrize("centering", ["centering", "sinkhorn_knopp_per_source"])
def test_head_usage_counts_teacher_winners_per_source(monkeypatch, centering):
    # train.head_usage on DINOv2's heads (the DINOv2 MCRNB screen): each global crop's teacher argmax, by source
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *args, **kwargs: self)
    heads = {"head_n_prototypes": 16, "head_hidden_dim": 32, "head_bottleneck_dim": 8}
    cfg = make_cfg(proto={"enabled": False}, dino={**heads, "koleo_loss_weight": 0.1}, ibot=heads,
                   train={"centering": centering, "head_usage": True})
    torch.manual_seed(0)
    model = SSLMetaArch(cfg)
    model.student.backbone = StubBackbone(model.embed_dim)
    model.teacher.backbone = StubBackbone(model.embed_dim)
    for p in model.teacher.parameters():
        p.requires_grad = False
    model.need_to_synchronize_fsdp_streams = False
    seen = []
    original = model.teacher_targets

    def teacher_targets(*args, **kwargs):
        seen.append((args[0].clone(), kwargs["sources"]))
        return original(*args, **kwargs)

    monkeypatch.setattr(model, "teacher_targets", teacher_targets)
    expected = torch.zeros(8, 16, dtype=torch.long)
    for seed, sources in [(0, [2, 0, 0, 2]), (1, [1, 1, 0, 3])]:
        loss_dict = model.forward_backward(make_batch(seed, sources=sources), teacher_temp=TEACHER_TEMP)
        assert all(torch.isfinite(v) for v in loss_dict.values())
        logits, rows = seen[-1]
        assert logits.shape == (2 * BATCH, 16) and torch.equal(rows, torch.tensor(sources).repeat(2))
        for row, s in zip(logits.argmax(-1), rows):
            expected[s, row] += 1
    assert torch.equal(model.head_usage_counts, expected)
    from dinov2.train.ssl_meta_arch import head_usage_stats

    assert model.head_usage_record() == head_usage_stats(expected)
    assert model.head_usage_counts is None and model.head_usage_record() is None  # a fresh count
    with pytest.raises(ValueError, match="source"):
        model.forward_backward(make_batch(), teacher_temp=TEACHER_TEMP)


def test_head_usage_needs_dinov2_heads():
    with pytest.raises(ValueError, match="head_usage"):
        SSLMetaArch(make_cfg(train={"head_usage": True}))


def test_write_head_usage(tmp_path):
    import json

    from dinov2.train.train import write_head_usage

    class Model:
        def head_usage_record(self):
            return {"winners": 3.0}

    cfg = OmegaConf.create({"train": {"OFFICIAL_EPOCH_LENGTH": 10, "output_dir": str(tmp_path)}})
    write_head_usage(cfg, Model(), 19, 0)  # epoch 2, all of it counted
    write_head_usage(cfg, Model(), 29, 24)  # epoch 3, resumed within it at 24
    lines = [json.loads(line) for line in (tmp_path / "head_usage.json").read_text().splitlines()]
    assert lines == [
        {"iteration": 19, "epoch": 2, "iterations": 10, "winners": 3.0},
        {"iteration": 29, "epoch": 3, "iterations": 6, "winners": 3.0},
    ]
