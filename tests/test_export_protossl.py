# CPU tests of the ProtoSSL export (dinov2.train.export_protossl) and protossl_rad's standalone ViT against dinov2's.
# run from the repo root:
#   python -m pytest tests
# the teacher is a plain module here, not FSDP-wrapped as in train.do_test
import json

import pytest
import torch
from omegaconf import OmegaConf

from dinov2.configs import dinov2_default_config
from dinov2.data.cxr.augmentations import RAD_DINO_MEAN, RAD_DINO_STD
from dinov2.models.vision_transformer import vit_small
from dinov2.train.check_export import load_teacher, max_differences
from dinov2.train.export_protossl import BANK_KEY, export_protossl, get_args_parser, main
from dinov2.train.ssl_meta_arch import SSLMetaArch
from dinov2.utils.utils import _flat_block_key
from protossl_rad.models import load_pretrained, VisionTransformer
from protossl_rad.prototypes import subtract_cls
from protossl_rad.tools.verify_runs import stage_record

PATCH, GLOBAL = 14, 70  # 5x5 grid
SIZES = [(GLOBAL, GLOBAL), (42, 42), (56, 84)]  # native, interpolated, non-square


def perturb(module, seed=0):
    # the default init has zeros and constants (biases, pos_embed, mask_token, LayerScale) that would hide mixups
    torch.manual_seed(seed)
    with torch.no_grad():
        for p in module.parameters():
            p.add_(0.1 * torch.randn_like(p))
    return module


def assert_same_features(ref, out):
    for key in ("x_norm_clstoken", "x_norm_patchtokens", "x_prenorm"):
        assert torch.equal(ref[key], out[key]), key


def make_cfg(**overrides):
    cfg = {
        "proto": {"enabled": True, "n_prototypes": 8, "n_subprototypes": 4, "radius": 1, "chunk_size": 3},
        "dino": {"koleo_loss_weight": 0},
        "student": {"arch": "vit_small", "patch_size": PATCH, "block_chunks": 4},
        "crops": {"global_crops_size": GLOBAL},
        "train": {"cxr_augmentation": True},
        "compute_precision": {"grad_scaler": False},
    }
    return OmegaConf.merge(OmegaConf.create(dinov2_default_config), OmegaConf.create(cfg), OmegaConf.create(overrides))


def make_teacher(cfg):
    torch.manual_seed(0)
    teacher = SSLMetaArch(cfg).teacher
    return perturb(teacher).eval()


@pytest.mark.parametrize("block_chunks", [0, 4])
@pytest.mark.parametrize("layerscale", [1e-5, None])
@torch.no_grad()
def test_vit_matches_dinov2(block_chunks, layerscale):
    ref = vit_small(patch_size=PATCH, img_size=GLOBAL, init_values=layerscale, block_chunks=block_chunks)
    ref = perturb(ref).eval()
    vit = VisionTransformer(img_size=GLOBAL, patch_size=PATCH, embed_dim=384, depth=12, num_heads=6, layerscale=layerscale)
    vit.load_state_dict({_flat_block_key(k): v for k, v in ref.state_dict().items()}, strict=True)
    vit.eval()
    for size in SIZES:
        x = torch.randn(2, 3, *size)
        assert_same_features(ref.forward_features(x), vit.forward_features(x))


def test_vit_rejects_partial_patches():
    vit = VisionTransformer(img_size=GLOBAL, patch_size=PATCH, embed_dim=384, depth=1, num_heads=6)
    with pytest.raises(ValueError, match="multiple of the patch size"):
        vit.forward_features(torch.randn(1, 3, GLOBAL, GLOBAL + 1))


@torch.no_grad()
def test_export_roundtrip(tmp_path):
    cfg = make_cfg()
    teacher = make_teacher(cfg)
    # as train.do_test and train.setup save them
    checkpoint, config_file, output = tmp_path / "teacher_checkpoint.pth", tmp_path / "config.yaml", tmp_path / "out.pth"
    torch.save({"teacher": teacher.state_dict()}, checkpoint)
    OmegaConf.save(cfg, config_file)
    # as train.record_data writes it
    record = {
        "data_manifest": "/m",
        "data_manifest_sha256": "a" * 64,
        "image_set_sha256": "b" * 64,
        "datasets": {"mimic-cxr": "/x"},
        "label_set": None,
    }
    data_record = tmp_path / "data_manifest.json"
    data_record.write_text(json.dumps(record))
    args = ["--config-file", str(config_file), "--checkpoint", str(checkpoint), "--output", str(output)]
    main(get_args_parser().parse_args(args + ["--data-record", str(data_record)]))

    vit, bank, info = load_pretrained(str(output), chunk_size=3)
    vit.eval()
    exported = torch.load(output, map_location="cpu", weights_only=True)
    # native flat keys, though the run used block_chunks=4
    flat = vit_small(patch_size=PATCH, img_size=GLOBAL, init_values=1e-5, block_chunks=0).state_dict()
    assert set(exported["backbone"]) == set(flat)
    for size in SIZES:
        x = torch.randn(2, 3, *size)
        ref, out = teacher.backbone.forward_features(x), vit.forward_features(x)
        assert_same_features(ref, out)
        grid = (size[0] // PATCH, size[1] // PATCH)
        tokens = subtract_cls(out["x_norm_clstoken"], out["x_norm_patchtokens"])
        ref_act = teacher.dino_head({"x": (tokens, grid)})["x"]
        assert torch.equal(ref_act, bank(tokens, grid).activations)
    assert torch.equal(bank.prototypes, teacher.dino_head.last_layer.prototypes)

    assert info["prototype_bank"] == {"n_prototypes": 8, "n_subprototypes": 4, "radius": 1}
    assert info["preprocessing"] == {"image_size": GLOBAL, "mean": list(RAD_DINO_MEAN), "std": list(RAD_DINO_STD)}
    assert info["meta"]["checkpoint"] == str(checkpoint)
    assert {k: info["meta"][k] for k in record} == record
    # what protossl_rad.tools.verify_runs reads of it
    stage = stage_record(str(output))
    assert stage["pipeline_stage"] == "learn-prototypes" and stage["inputs"] == [("weights", None, None)]
    assert stage["data"] == {k: record[k] for k in ("data_manifest", "data_manifest_sha256", "label_set", "datasets")}
    assert OmegaConf.create(info["meta"]["train_config"]) == cfg

    with pytest.raises(FileExistsError):
        main(get_args_parser().parse_args(args))

    # check_export's comparison, which runs on GPU with xformers on the dinov2 side; identical kernels here
    reloaded = load_teacher(cfg, str(checkpoint)).eval()
    diffs = max_differences(reloaded, vit, bank, SIZES, batch_size=2, seed=0)
    assert len(diffs) == 3 * len(SIZES) and set(diffs.values()) == {0.0}


def test_export_drops_enabled_training_heads():
    heads = {"dino": {"head_n_prototypes": 16, "head_hidden_dim": 32, "head_bottleneck_dim": 8},
             "ibot": {"head_n_prototypes": 12, "head_hidden_dim": 32, "head_bottleneck_dim": 8}}
    cfg = make_cfg(proto={"projector": True, "cls_head": True, "patch_ibot_head": True}, **heads)
    state_dict = make_teacher(cfg).state_dict()
    prefixes = ("dino_head.projectors.", "cls_head.", "ibot_head.")
    assert all(any(k.startswith(p) for k in state_dict) for p in prefixes)
    plain = {k: v for k, v in state_dict.items() if not k.startswith(prefixes)}
    exported, expected = export_protossl(cfg, state_dict), export_protossl(make_cfg(**heads), plain)
    for key in ("backbone", "prototypes", "vit", "prototype_bank", "preprocessing"):
        assert str(exported[key]) == str(expected[key]), key
    # a head the run didn't enable is still a mismatched checkpoint
    with pytest.raises(ValueError, match="besides the backbone"):
        export_protossl(make_cfg(proto={"projector": True}, **heads), state_dict)


def test_export_rejects_non_proto_runs():
    with pytest.raises(ValueError, match="proto.enabled"):
        export_protossl(make_cfg(proto={"enabled": False}), {})
    with pytest.raises(NotImplementedError):
        export_protossl(make_cfg(student={"num_register_tokens": 4}), {})


def test_export_rejects_mismatched_checkpoints():
    cfg = make_cfg()
    state_dict = make_teacher(cfg).state_dict()
    with pytest.raises(ValueError, match="besides the backbone"):
        export_protossl(cfg, {**state_dict, "ibot_head.last_layer.weight": torch.zeros(1)})
    with pytest.raises(ValueError, match="besides the backbone"):
        export_protossl(cfg, {k: v for k, v in state_dict.items() if k != BANK_KEY})
    # the checkpoint has LayerScale, the config doesn't
    with pytest.raises(RuntimeError, match="Unexpected key"):
        export_protossl(make_cfg(student={"layerscale": None}), state_dict)


def test_export_pclr_run():
    # vitb14_cxr_pclr.yaml's options: the SimCLR projector and logit scale are training only, and the pair views
    # normalize as cxr_augmentation (which the run leaves off)
    simclr = {
        "proto": {"objective": "simclr", "simclr_projector": True, "simclr_learnable_temperature": True},
        "ibot": {"loss_weight": 0, "mask_sample_probability": 0},
        "crops": {"local_crops_number": 0},
    }
    cfg = make_cfg(train={"cxr_augmentation": False, "patient_pairs": True}, **simclr)
    state_dict = make_teacher(cfg).state_dict()
    prefixes = ("dino_head.simclr_projector.", "dino_head.simclr_log_logit_scale")
    assert all(any(k.startswith(p) for k in state_dict) for p in prefixes)
    exported = export_protossl(cfg, state_dict)
    assert exported["preprocessing"]["mean"] == list(RAD_DINO_MEAN)
    assert exported["preprocessing"]["std"] == list(RAD_DINO_STD)
    plain = export_protossl(make_cfg(), {k: v for k, v in state_dict.items() if not k.startswith(prefixes)})
    for key in ("backbone", "prototypes", "vit", "prototype_bank", "preprocessing"):
        assert str(exported[key]) == str(plain[key]), key
