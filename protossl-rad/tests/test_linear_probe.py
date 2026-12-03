import argparse
import math

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from torch.utils.data import Dataset, Subset

from protossl_rad.datasets.cxr import make_dataset
from protossl_rad.datasets.cxr._chexpertplus_dataset import LABELS, encode_chexbert
from protossl_rad.defines import UNKNOWN_LABEL
from protossl_rad.models import VisionTransformer, make_export
from protossl_rad.prototypes import PrototypeBank, subtract_cls
from protossl_rad.tools import linear_probe
from protossl_rad.tools.linear_probe import (
    _fingerprint,
    _patient_index,
    auroc,
    bootstrap_auroc,
    cached_features,
    is_export,
    load_model,
    patient_resample,
    probe,
    split_patients,
)


def brute_force_auroc(scores, labels):
    # P(score_pos > score_neg) + 0.5 P(tie) over all known pairs
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))


def test_auroc_matches_brute_force_with_ties_and_unknowns():
    torch.manual_seed(0)
    scores = torch.randint(0, 6, (200, 3)).float()  # many ties
    labels = torch.randint(-1, 2, (200, 3))
    got = auroc(scores, labels)
    for c in range(3):
        assert float(got[c]) == pytest.approx(brute_force_auroc(scores[:, c].tolist(), labels[:, c].tolist()))


def test_auroc_nan_without_both_classes():
    # label 0: positives only once the unknown is dropped, label 1: negatives only
    a = auroc(torch.rand(5, 2), torch.tensor([[1, 0]] * 4 + [[UNKNOWN_LABEL, 0]]))
    assert math.isnan(a[0]) and math.isnan(a[1])


def test_split_patients_disjoint_and_complete():
    source_ids = torch.arange(1000).repeat_interleave(3)[torch.randperm(3000)]
    parts = split_patients(source_ids, seed=0)
    patients = {p: set(source_ids[idx].tolist()) for p, idx in parts.items()}
    assert not (patients["train"] & patients["val"]) and not (patients["train"] & patients["test"])
    assert not (patients["val"] & patients["test"])
    assert sorted(torch.cat(list(parts.values())).tolist()) == list(range(3000))
    assert [len(patients[p]) for p in ("train", "val", "test")] == [700, 100, 200]
    assert torch.equal(split_patients(source_ids, seed=0)["test"], parts["test"])
    assert len(split_patients(source_ids, seed=0, fraction=0.1)["train"]) == 70 * 3


def test_patient_resample_returns_the_picked_patients_images():
    torch.manual_seed(0)
    source_ids = torch.tensor([3, 0, 1, 3, 2, 3, 1, 0, 2, 2])[torch.randperm(10)]  # patients of 2, 2, 3, 3 images
    order, starts, counts = _patient_index(source_ids)
    pick = torch.tensor([3, 3, 0, 2])
    idx = patient_resample(order, starts, counts, pick)
    assert sorted(source_ids[idx].tolist()) == [0, 0, 2, 2, 2, 3, 3, 3, 3, 3, 3]
    assert idx.unique().numel() == 8  # patient 3 twice: the same 3 images repeated


def test_bootstrap_resamples_whole_patients():
    # 2 images per patient, patient p's images both score p: every resample keeps pairs together, so the patient
    # index must give back each picked patient's two images
    source_ids = torch.arange(50).repeat_interleave(2)
    order, starts, counts = _patient_index(source_ids[torch.randperm(100)])
    assert counts.tolist() == [2] * 50 and starts.tolist() == list(range(0, 100, 2))
    labels = (torch.arange(100) % 2).unsqueeze(1)
    perfect = labels.float()
    boot = bootstrap_auroc({"a": perfect, "b": -perfect}, labels, source_ids, ["Edema"], n_boot=20, seed=0)
    assert torch.allclose(boot["a"][:, 0], torch.ones(20, dtype=torch.float64))
    assert torch.allclose(boot["b"][:, 0], torch.zeros(20, dtype=torch.float64))


def test_probe_finds_the_informative_features():
    torch.manual_seed(0)
    names = ["Atelectasis", "Cardiomegaly", "Edema"]
    parts = {"train": 2000, "val": 500, "test": 1000, "other": 400}
    labels, signal, noise = {}, {}, {}
    for p, n in parts.items():
        y = torch.randint(0, 2, (n, 3))
        y[torch.rand(n, 3) < 0.1] = UNKNOWN_LABEL
        labels[p] = y
        x = torch.randn(n, 16)
        x[:, :3] += 2 * (y == 1).float()  # label c is visible in feature c
        signal[p], noise[p] = x, torch.randn(n, 16)
    labels["other"][:, 2] = 1 - labels["other"][:, 2]  # a part where label 2 means the opposite
    source_ids = {p: torch.arange(parts[p]) // 2 for p in ("test", "other")}
    results = probe({"noise": noise, "signal": signal}, labels, source_ids, names, n_boot=50)
    # fit on train, tuned on val, every other part scored
    assert list(results["signal"]["parts"]) == ["test", "other"]
    test, other = results["signal"]["parts"]["test"], results["signal"]["parts"]["other"]
    assert results["noise"]["parts"]["test"]["macro_auroc"] < 0.6
    assert test["macro_auroc"] > 0.85
    assert test["competition_auroc"] == pytest.approx(test["macro_auroc"])
    lo, hi = test["macro_auroc_ci"]
    assert lo < test["macro_auroc"] < hi
    assert test["diff_vs_noise"]["macro_auroc_ci"][0] > 0.2
    noise_test = results["noise"]["parts"]["test"]["macro_auroc"]
    assert test["diff_vs_noise"]["macro_auroc"] == pytest.approx(test["macro_auroc"] - noise_test)
    assert "diff_vs_noise" not in results["noise"]["parts"]["test"]
    assert other["auroc"]["Edema"] < 0.25 and other["auroc"]["Atelectasis"] > 0.75


def test_encode_chexbert():
    raw = pd.DataFrame({label: [1.0, 0.0, -1.0, None] for label in LABELS})
    encoded = encode_chexbert(raw)
    assert list(encoded.columns) == LABELS
    assert encoded[LABELS[0]].tolist() == [1, 0, UNKNOWN_LABEL, 0]


def test_load_model_plain_state_dict(tmp_path):
    torch.manual_seed(0)
    vit_kwargs = dict(img_size=28, patch_size=14, embed_dim=16, depth=1, num_heads=2, in_chans=3)
    vit = VisionTransformer(**vit_kwargs)
    export = make_export(
        backbone=vit.state_dict(),
        prototypes=torch.randn(4, 2, 16),
        vit=vit_kwargs,
        radius=1,
        preprocessing={"image_size": 28, "mean": [0.5] * 3, "std": [0.25] * 3},
    )
    reference = {k: v for k, v in export.items() if k not in ("backbone", "prototypes")}
    other = VisionTransformer(**vit_kwargs)
    torch.save(other.state_dict(), tmp_path / "plain.pth")
    loaded, bank, info = load_model(str(tmp_path / "plain.pth"), reference)
    assert info is reference and bank is None
    assert all(torch.equal(a, b) for a, b in zip(loaded.state_dict().values(), other.state_dict().values()))
    with pytest.raises(ValueError, match="no export"):
        load_model(str(tmp_path / "plain.pth"), None)
    assert not is_export(str(tmp_path / "plain.pth"))


VIT = dict(img_size=28, patch_size=14, embed_dim=16, depth=1, num_heads=2, in_chans=3)
PREPROCESSING = {"image_size": 28, "mean": [0.5] * 3, "std": [0.25] * 3}


class Images(Dataset):
    # stand-in for a CXR dataset: random grayscale images, a settable transform, per-image sample ids
    def __init__(self, n: int, first_id: int = 0):
        rng = np.random.default_rng(first_id)
        self.images = [Image.fromarray(rng.integers(0, 256, (40, 36), dtype=np.uint8)) for _ in range(n)]
        self.sample_ids = torch.arange(first_id, first_id + n)
        self.transform = None

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return {"image": self.transform(self.images[i].convert("RGB"))}


def write_models(tmp_path):
    torch.manual_seed(0)
    vit = VisionTransformer(**VIT)
    with torch.no_grad():
        for t in vit.parameters():
            t.add_(0.1 * torch.randn_like(t))
    bank = PrototypeBank(n_prototypes=6, n_subprototypes=4, dim=16, radius=1)
    export = make_export(
        backbone=vit.state_dict(), prototypes=bank.prototypes, vit=VIT, radius=1, preprocessing=PREPROCESSING
    )
    torch.save(export, tmp_path / "export.pth")
    torch.save(VisionTransformer(**VIT).state_dict(), tmp_path / "plain.pth")
    reference = {k: v for k, v in export.items() if k not in ("backbone", "prototypes")}
    return vit.eval(), bank, reference


@torch.no_grad()
def expected_prototypes(vit, bank, dataset):
    x = torch.stack([dataset[i]["image"] for i in range(len(dataset))])
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        out = vit.forward_features(x)
    tokens = subtract_cls(out["x_norm_clstoken"].float(), out["x_norm_patchtokens"].float())
    return bank(tokens, (2, 2)).activations


def test_cached_features_per_part(tmp_path, monkeypatch):
    vit, bank, reference = write_models(tmp_path)
    export, plain = str(tmp_path / "export.pth"), str(tmp_path / "plain.pth")
    assert is_export(export)
    args = argparse.Namespace(device="cpu", batch_size=3, num_workers=0, chunk_size=None)
    base = Images(10)
    datasets = {"train": Subset(base, [0, 2, 4, 6, 8]), "val": Subset(base, [1, 3]), "test": Images(4, first_id=100)}
    both = {"backbone", "prototypes"}

    extracted = []
    real_extract = linear_probe.extract

    def counting_extract(backbone, bank_, loader, device):
        extracted.append(len(loader.dataset))
        return real_extract(backbone, bank_, loader, device)

    monkeypatch.setattr(linear_probe, "extract", counting_extract)
    got = cached_features("m", export, None, datasets, both, str(tmp_path / "cache"), args)
    assert extracted == [5, 2, 4]
    assert got["train"]["backbone"].shape == (5, 32) and got["train"]["prototypes"].shape == (5, 6)
    torch.testing.assert_close(got["test"]["prototypes"], expected_prototypes(vit, bank, datasets["test"]))

    # all cached: nothing extracted, the same features back, also for a subset of the kinds
    again = cached_features("m", export, None, datasets, both, str(tmp_path / "cache"), args)
    assert extracted == [5, 2, 4]
    assert all(torch.equal(again[p][k], got[p][k]) for p in datasets for k in both)
    assert cached_features("m", export, None, datasets, {"backbone"}, str(tmp_path / "cache"), args)["val"].keys() == {
        "backbone"
    }
    # a new part, and a part whose images changed: only those are extracted, the rest stays cached
    datasets |= {"extra": Images(3, first_id=200), "val": Subset(base, [1, 3, 5])}
    cached_features("m", export, None, datasets, both, str(tmp_path / "cache"), args)
    assert extracted == [5, 2, 4, 3, 3]
    # a plain backbone has no prototypes
    plain_got = cached_features("p", plain, reference, datasets, both, str(tmp_path / "cache"), args)
    assert plain_got["train"].keys() == {"backbone"}


def test_cached_features_reads_backbone_only_caches(tmp_path, monkeypatch):
    # the cache layout before per-part entries: one sample_ids and one (N, 2D) tensor per part
    write_models(tmp_path)
    path = str(tmp_path / "export.pth")
    datasets = {"train": Images(3), "test": Images(2, first_id=10)}
    features = {p: torch.randn(len(d), 32).half() for p, d in datasets.items()}
    sample_ids = {p: d.sample_ids for p, d in datasets.items()}
    (tmp_path / "cache").mkdir()
    torch.save({"model": _fingerprint(path), "sample_ids": sample_ids, "features": features}, tmp_path / "cache/m.pt")
    monkeypatch.setattr(linear_probe, "extract", lambda *a: pytest.fail("extracted a cached part"))
    args = argparse.Namespace(device="cpu", batch_size=3, num_workers=0, chunk_size=None)
    got = cached_features("m", path, None, datasets, {"backbone"}, str(tmp_path / "cache"), args)
    assert all(torch.equal(got[p]["backbone"], features[p]) for p in datasets)
    # asking for the prototypes too: an export's backbone-only parts are extracted again
    fake = {"backbone": torch.zeros(3, 32), "prototypes": torch.ones(3, 6)}
    monkeypatch.setattr(linear_probe, "extract", lambda *a: fake)
    got = cached_features("m", path, None, datasets, {"backbone", "prototypes"}, str(tmp_path / "cache"), args)
    assert torch.equal(got["train"]["prototypes"], torch.ones(3, 6))


def test_chexpert_dataset(tmp_path):
    # the CheXlocalize copy: val paths name the CheXpert archive, test paths are relative; views from the file name
    rows = {
        "val": [
            ("CheXpert-v1.0/valid/patient64541/study1/view1_frontal.jpg", [1.0] + [0.0] * 13),
            ("CheXpert-v1.0/valid/patient64541/study1/view2_lateral.jpg", [0.0] * 14),
            ("CheXpert-v1.0/valid/patient64542/study1/view1_frontal.jpg", [0.0] * 13 + [1.0]),
        ],
        "test": [
            ("test/patient64741/study1/view1_frontal.jpg", [0.0, 1.0] + [0.0] * 12),
            ("test/patient64741/study2/view1_frontal.jpg", [0.0] * 14),
        ],
    }
    for split, items in rows.items():
        extra = {"Sex": "Male", "Age": 70, "Frontal/Lateral": "Frontal", "AP/PA": "AP"} if split == "val" else {}
        df = pd.DataFrame([{"Path": p, **extra, **dict(zip(LABELS, y))} for p, y in items])
        df.to_csv(tmp_path / f"{split}_labels.csv", index=False)
        for p, _ in items:
            rel = p.replace("CheXpert-v1.0/valid/", "val/")
            (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.full((600, 700), 128, dtype=np.uint8)).save(tmp_path / rel)
    common = dict(dataset_path=str(tmp_path), use_cache=False)
    val = make_dataset("chexpert", split="val", views=("frontal",), **common)
    assert list(val._df["image_id"]) == ["patient64541_study1_view1_frontal", "patient64542_study1_view1_frontal"]
    assert val.label_names == LABELS
    assert val.labels[0, 0] == 1 and val.labels[1, 13] == 1 and int(val.labels.sum()) == 2
    assert val[0]["image"].size == (604, 518)  # downsampled to the cache short edge, as when read from the cache
    test = make_dataset("chexpert", split="test", **common)
    assert len(test) == 2 and test.source_ids[0] == test.source_ids[1] and test.labels[0, 1] == 1
    assert len(make_dataset("chexpert", split="val", **common)) == 3
    assert len(make_dataset("chexpert", split="train", **common)) == 0
