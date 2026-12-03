# CPU tests of the ProtoSSL training step (SSLMetaArch with proto.enabled). run from the repo root:
#   python -m pytest tests
# backbones are replaced by small stubs (the real ViT needs xformers for multi-crop forwards), no FSDP
import copy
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


def manual_loss(model, data):
    """
    the training objective written out with the bank called directly, first step (centers are still 0)
    """
    student, teacher, cfg = model.student, model.teacher, model.cfg
    s_bank, t_bank = student.dino_head.last_layer, teacher.dino_head.last_layer
    g_grid, l_grid = (GLOBAL // PATCH,) * 2, (LOCAL // PATCH,) * 2
    n_patches = g_grid[0] * g_grid[1]
    masks, idx = data["collated_masks"], data["mask_indices_list"]
    rows, anchors = idx // n_patches, idx % n_patches
    n_terms = 2 + 2 * N_LOCAL
    scale = cfg.proto.logit_scale

    with torch.no_grad():
        t_out = teacher.backbone(data["collated_global_crops"])
        t_tokens = subtract_cls(t_out["x_norm_clstoken"], t_out["x_norm_patchtokens"])
        t_act = scale * t_bank(t_tokens, g_grid).activations
        # crop A's teacher is the target of crop B's student and vice versa
        t_targets = F.softmax(torch.cat(t_act.chunk(2)[::-1]) / TEACHER_TEMP, dim=-1)
        t_ibot = scale * t_bank.anchored(t_tokens, g_grid, rows=rows, anchors=anchors).activations
        t_ibot = F.softmax(t_ibot / TEACHER_TEMP, -1)

    s_global, s_local = student.backbone(
        [data["collated_global_crops"], data["collated_local_crops"]], masks=[masks, None]
    )
    s_tokens = subtract_cls(s_global["x_norm_clstoken"], s_global["x_norm_patchtokens"])
    l_tokens = subtract_cls(s_local["x_norm_clstoken"], s_local["x_norm_patchtokens"])
    s_act = scale * s_bank(s_tokens, g_grid).activations
    l_act = scale * s_bank(l_tokens, l_grid).activations
    s_ibot = scale * s_bank.anchored(s_tokens, g_grid, rows=rows, anchors=anchors, grad_mask=masks).activations

    local = sum(cross_entropy(t, s).mean() for s in l_act.chunk(N_LOCAL) for t in t_targets.chunk(2)) / n_terms
    global_ = cross_entropy(t_targets, s_act).mean() * 2 / n_terms
    ibot = (cross_entropy(t_ibot, s_ibot) * data["masks_weight"]).sum() / masks.shape[0]
    koleo = cfg.dino.loss_weight * s_bank.koleo_loss()
    coherence = cfg.proto.coherence_loss_weight * s_bank.coherence_loss(cfg.proto.coherence_margin)
    total = local + global_ + ibot + koleo + coherence
    losses = {}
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
    losses |= {
        "dino_local_crops_loss": local,
        "dino_global_crops_loss": global_,
        "ibot_loss": ibot / 2,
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
    ],
)
def test_forward_backward_matches_manual(proto, first_tokens):
    model = make_model(make_cfg(proto=proto))
    reference = copy.deepcopy(model)
    data = make_batch()

    loss_dict = model.forward_backward(data, teacher_temp=TEACHER_TEMP)
    total, expected = manual_loss(reference, data)
    total.backward()

    for k, v in expected.items():
        torch.testing.assert_close(loss_dict[k], v, msg=k)
    named_ref = dict(reference.student.named_parameters())
    n_with_grad = 0
    for name, p in model.student.named_parameters():
        ref = named_ref[name].grad
        if ref is None:
            assert p.grad is None or not p.grad.any(), name
            continue
        torch.testing.assert_close(p.grad, ref, msg=name)
        n_with_grad += 1
    assert model.student.dino_head.last_layer.prototypes.grad.abs().sum() > 0
    assert n_with_grad >= 6  # bank + every stub backbone parameter
    assert all(p.grad is None for p in model.teacher.parameters())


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
        "diag_bank_norm",
        "diag_bank_worst_within_dist",
        "diag_bank_within_cos",
        "diag_bank_closest_within_cos",
        "diag_bank_nearest_other_cos",
    }
    assert "separation_loss" not in loss_dict  # off by default
    assert all(torch.isfinite(loss_dict[k]) and not loss_dict[k].requires_grad for k in diag)
    assert 1 <= loss_dict["diag_teacher_perplexity"] <= model.cfg.proto.n_prototypes
    assert 0 <= loss_dict["diag_teacher_entropy"] <= math.log(model.cfg.proto.n_prototypes) + 1e-4
    assert 0 <= loss_dict["diag_token_alignment"] <= 1 + 1e-4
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


def test_cxr_pretrain_target_is_source(monkeypatch):
    import protossl_rad.datasets.cxr
    from torch.utils.data import ConcatDataset

    from dinov2.data.datasets.cxr import CXRPretrain

    class Fake(torch.utils.data.Dataset):
        def __init__(self, n):
            self.n = n

        def __len__(self):
            return self.n

        def __getitem__(self, i):
            return {"image": i}

    def make_pretrain_dataset(dataset_paths, split, image_manifest):
        assert image_manifest is None
        return ConcatDataset([Fake(n) for n in (3, 1, 2)][: len(dataset_paths)])

    monkeypatch.setattr(protossl_rad.datasets.cxr, "make_pretrain_dataset", make_pretrain_dataset)
    dataset = CXRPretrain(a="/a", b="/b", c="/c")
    assert [dataset[i][1] for i in range(6)] == [0, 0, 0, 1, 2, 2]
    assert [dataset[i][0] for i in range(6)] == [0, 1, 2, 0, 0, 1]
    assert CXRPretrain(a="/a", target_transform=lambda _: ())[0][1] == ()


def test_cxr_pretrain_label_set(monkeypatch, tmp_path):
    # the label set's images.csv reaches make_pretrain_dataset only with its checksum, through protossl_rad's own
    # open_label_set (format and provenance checksum)
    import hashlib
    import json

    import protossl_rad.datasets.cxr
    from protossl_rad.datasets.cxr._label_set import LABEL_SET_FORMAT
    from torch.utils.data import ConcatDataset

    from dinov2.data.datasets.cxr import CXRPretrain
    from dinov2.data.loaders import _parse_dataset_str

    images = tmp_path / "images.csv"
    images.write_text("dataset,image_id,study_id,split\na,1,1,train\n")
    sha = hashlib.sha256(images.read_bytes()).hexdigest()
    provenance = {"format": LABEL_SET_FORMAT, "files": {"images.csv": sha}, "datasets": {}}
    (tmp_path / "provenance.json").write_text(json.dumps(provenance))
    calls = []

    def make_pretrain_dataset(dataset_paths, split, image_manifest):
        calls.append((dataset_paths, split, image_manifest))
        return ConcatDataset([torch.utils.data.TensorDataset(torch.zeros(1))])

    monkeypatch.setattr(protossl_rad.datasets.cxr, "make_pretrain_dataset", make_pretrain_dataset)
    dataset_str = f"CXRPretrain:split=train:a=/a:label_set={tmp_path}:label_set_images_sha256={sha}"
    class_, kwargs = _parse_dataset_str(dataset_str)
    class_(**kwargs)
    assert calls == [({"a": "/a"}, "train", str(images))]
    with pytest.raises(ValueError, match="sha256"):
        CXRPretrain(a="/a", label_set=str(tmp_path), label_set_images_sha256="0" * 64)
    with pytest.raises(ValueError, match="together"):
        CXRPretrain(a="/a", label_set=str(tmp_path))
    with pytest.raises(ValueError, match="together"):
        CXRPretrain(a="/a", label_set_images_sha256=sha)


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
    [{"ibot": {"separate_head": True}}, {"dino": {"koleo_loss_weight": 0.1}}, {"dino": {"loss_weight": 0}}],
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
