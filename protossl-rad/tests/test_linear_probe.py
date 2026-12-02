import math

import pandas as pd
import pytest
import torch

from protossl_rad.datasets.cxr._chexpertplus_dataset import LABELS, encode_chexbert
from protossl_rad.defines import UNKNOWN_LABEL
from protossl_rad.models import VisionTransformer, make_export
from protossl_rad.tools.linear_probe import (
    _patient_index,
    auroc,
    bootstrap_auroc,
    load_backbone,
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
    parts = {"train": 2000, "val": 500, "test": 1000}
    labels, signal, noise = {}, {}, {}
    for p, n in parts.items():
        y = torch.randint(0, 2, (n, 3))
        y[torch.rand(n, 3) < 0.1] = UNKNOWN_LABEL
        labels[p] = y
        x = torch.randn(n, 16)
        x[:, :3] += 2 * (y == 1).float()  # label c is visible in feature c
        signal[p], noise[p] = x, torch.randn(n, 16)
    source_ids = torch.arange(parts["test"]) // 2
    results = probe({"noise": noise, "signal": signal}, labels, source_ids, names, n_boot=50)
    assert results["noise"]["test_macro_auroc"] < 0.6
    assert results["signal"]["test_macro_auroc"] > 0.85
    assert results["signal"]["test_competition_auroc"] == pytest.approx(results["signal"]["test_macro_auroc"])
    lo, hi = results["signal"]["test_macro_auroc_ci"]
    assert lo < results["signal"]["test_macro_auroc"] < hi
    assert results["signal"]["diff_vs_noise"]["macro_auroc_ci"][0] > 0.2
    assert "diff_vs_noise" not in results["noise"]


def test_encode_chexbert():
    raw = pd.DataFrame({label: [1.0, 0.0, -1.0, None] for label in LABELS})
    encoded = encode_chexbert(raw)
    assert list(encoded.columns) == LABELS
    assert encoded[LABELS[0]].tolist() == [1, 0, UNKNOWN_LABEL, 0]


def test_load_backbone_plain_state_dict(tmp_path):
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
    loaded, info = load_backbone(str(tmp_path / "plain.pth"), reference)
    assert info is reference
    assert all(torch.equal(a, b) for a, b in zip(loaded.state_dict().values(), other.state_dict().values()))
    with pytest.raises(ValueError, match="no export"):
        load_backbone(str(tmp_path / "plain.pth"), None)
