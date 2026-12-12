# CPU tests of CXRPretrain (dinov2.data.datasets.cxr) on a toy protossl_rad data manifest (real PNGs, a tmp image
# cache) and of the run's data record (train.record_data)
import hashlib
import json

import numpy as np
import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf
from PIL import Image

from dinov2.data.datasets.cxr import CXRPretrain
from dinov2.data.loaders import _parse_dataset_str
from dinov2.train.train import DATA_RECORD_FILE, record_data
from protossl_rad.datasets import _image_cache, file_sha256
from protossl_rad.datasets.cxr import _data_manifest, make_manifest_dataset, open_data_manifest
from protossl_rad.datasets.cxr._data_manifest import DATA_MANIFEST_FORMAT, data_table_bytes, image_set_sha256

# (dataset, image_id, split); per dataset in image_id order, as data.csv
IMAGES = [
    ("mimic-cxr", "m1", "train"),
    ("mimic-cxr", "m2", "val"),
    ("mimic-cxr", "m3", "train"),
    ("rexgradient", "r1", "train"),
]


# (dataset, image_id, split, patient_id): patient pA has images in both datasets (two patients: ids are per dataset),
# pB one training image (m4) and one validation image
PAIRED_IMAGES = [
    ("mimic-cxr", "m1", "train", "pA"),
    ("mimic-cxr", "m2", "train", "pA"),
    ("mimic-cxr", "m3", "train", "pA"),
    ("mimic-cxr", "m4", "train", "pB"),
    ("mimic-cxr", "m5", "val", "pB"),
    ("rexgradient", "r1", "train", "pA"),
    ("rexgradient", "r2", "train", "pA"),
]


def write_manifest(root, role="pretrain", images=IMAGES):
    # a data manifest directory as protossl_rad's builder publishes it, without label sets. images: IMAGES' tuples,
    # optionally with a patient id (else each image is its own patient)
    root.mkdir()
    rows = [
        {
            "dataset": dataset,
            "image_id": image_id,
            "patient_id": patient[0] if patient else f"p{image_id}",
            "study_id": f"s{image_id}",
            "split": split,
            "view_raw": "PA",
            "view": "frontal",
            "rel_path": f"img/{image_id}.png",
            "width": 30,
            "height": 20,
            "train_subset": None,
        }
        for dataset, image_id, split, *patient in images
    ]
    table = pd.DataFrame(rows)
    (root / "data.csv").write_bytes(data_table_bytes(table))
    provenance = {
        "format": DATA_MANIFEST_FORMAT,
        "role": role,
        "datasets": {name: {} for name in sorted(set(table["dataset"]))},
        "image_set_sha256": image_set_sha256(table),
        "label_sets": {},
        "files": {"data.csv": file_sha256(root / "data.csv")},
    }
    data = json.dumps(provenance).encode()
    (root / "provenance.json").write_bytes(data)
    return rows, hashlib.sha256(data).hexdigest()


def make_manifest(tmp_path, monkeypatch, images=IMAGES):
    monkeypatch.setattr(_image_cache, "CACHE_DIR", str(tmp_path / "cache"))
    rows, sha256 = write_manifest(tmp_path / "manifest", images=images)
    paths = {"rexgradient": str(tmp_path / "rex"), "mimic-cxr": str(tmp_path / "mimic")}
    for i, r in enumerate(rows):
        path = tmp_path / paths[r["dataset"]] / r["rel_path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        # each image its own gray value (GRAY[image_id]), so a test can tell which one it got
        Image.fromarray(np.full((r["height"], r["width"]), GRAY[r["image_id"]], dtype=np.uint8)).save(path)
    # the image cache is built ahead of training (protossl_rad cache_cxr_images); CXRPretrain only reads it
    m = open_data_manifest(str(tmp_path / "manifest"))
    for split in ("train", "val"):
        make_manifest_dataset(m, dataset_paths=paths, split=split, build_cache=True)
    return str(tmp_path / "manifest"), sha256, paths


@pytest.fixture
def manifest(tmp_path, monkeypatch):
    return make_manifest(tmp_path, monkeypatch)


GRAY = {image_id: 10 * (i + 1) for i, (_, image_id, *_) in enumerate(PAIRED_IMAGES)}  # covers IMAGES too


def test_images_of_the_split_target_is_source(manifest):
    root, sha256, paths = manifest
    # rexgradient first: the target follows the order given, not the manifest's
    tokens = ":".join(f"{name}={path}" for name, path in paths.items())
    class_, kwargs = _parse_dataset_str(f"CXRPretrain:split=train:data_manifest={root}:{tokens}")
    dataset = class_(**kwargs)
    assert [dataset[i][1] for i in range(len(dataset))] == [0, 1, 1]  # r1, then m1 and m3 (m2 is val)
    image = dataset[0][0]
    assert isinstance(image, Image.Image) and image.mode == "RGB"
    assert dataset.data_record == {
        "data_manifest": root,
        "data_manifest_sha256": sha256,
        "image_set_sha256": open_data_manifest(root).image_set_sha256,
        "datasets": paths,
        "label_set": None,
    }
    assert len(CXRPretrain(split="val", data_manifest=root, **paths)) == 1
    assert CXRPretrain(data_manifest=root, target_transform=lambda _: (), **paths)[0][1] == ()


def test_rejects(manifest, tmp_path, monkeypatch):
    root, _, paths = manifest
    with pytest.raises(ValueError, match="dataset paths"):
        CXRPretrain(data_manifest=root, **{"mimic-cxr": paths["mimic-cxr"]})
    with pytest.raises(TypeError):
        CXRPretrain(**paths)  # no manifest, no images
    # a downstream manifest of toy downstream datasets with the pretraining datasets' names
    monkeypatch.setattr(_data_manifest, "DOWNSTREAM_DATASETS", ["mimic-cxr", "rexgradient"])
    write_manifest(tmp_path / "downstream", role="downstream")
    with pytest.raises(ValueError, match="needs a pretrain one"):
        CXRPretrain(data_manifest=str(tmp_path / "downstream"), **paths)


def test_record_data(tmp_path):
    cfg = OmegaConf.create({"train": {"output_dir": str(tmp_path)}})

    class Data:
        data_record = {"data_manifest": "/m", "data_manifest_sha256": "a" * 64}

    record_data(cfg, object())  # datasets without a record write none
    assert not (tmp_path / DATA_RECORD_FILE).exists()
    record_data(cfg, Data())
    assert json.loads((tmp_path / DATA_RECORD_FILE).read_text()) == Data.data_record
    record_data(cfg, Data())  # a resumed run on the same data
    Data.data_record = {**Data.data_record, "data_manifest_sha256": "b" * 64}
    with pytest.raises(ValueError, match="records"):
        record_data(cfg, Data())


def gray(image):
    # the image's (constant) gray value -> its image_id
    value = int(np.asarray(image)[0, 0, 0])
    return next(k for k, v in GRAY.items() if v == value)


def test_patient_pairs(tmp_path, monkeypatch):
    root, _, paths = make_manifest(tmp_path, monkeypatch, images=PAIRED_IMAGES)
    tokens = ":".join(f"{name}={path}" for name, path in paths.items())
    class_, kwargs = _parse_dataset_str(f"CXRPretrain:split=train:pairs=patient:data_manifest={root}:{tokens}")
    dataset = class_(**kwargs)
    # one sample per patient: mimic's pA and rexgradient's pA (another patient). m4 is pB's only training image (m5 is
    # val): left out
    assert len(dataset) == 2
    record = dataset.data_record
    assert (record["pairs"], record["n_images"], record["n_patients"]) == ("patient", 5, 2)
    patient_of = {"r1": "rex", "r2": "rex", "m1": "mimic", "m2": "mimic", "m3": "mimic"}
    seen, targets = set(), {}
    torch.manual_seed(0)  # the pairs are drawn with torch's RNG
    for _ in range(60):
        for i in range(len(dataset)):
            (a, b), target = dataset[i]
            a, b = gray(a), gray(b)
            assert a != b and patient_of[a] == patient_of[b], (a, b)
            targets.setdefault(patient_of[a], set()).add(target)
            seen.add((a, b))
    # every other image of the patient is drawn, each patient has one target and the two differ
    assert seen == {(a, b) for a in patient_of for b in patient_of if a != b and patient_of[a] == patient_of[b]}
    assert all(len(t) == 1 for t in targets.values()) and len(set.union(*targets.values())) == 2
    with pytest.raises(ValueError, match="pairs"):
        CXRPretrain(data_manifest=root, pairs="study", **paths)


def test_pair_views():
    from dinov2.data import CXRPairViews

    views = CXRPairViews(global_crops_size=28)
    out = views((Image.new("RGB", (40, 30), 50), Image.new("RGB", (30, 60), 200)))
    assert [v.shape for v in out["global_crops"]] == [(3, 28, 28)] * 2 and out["local_crops"] == []
    # no augmentation: the same image gives the same view
    image = Image.fromarray(np.random.default_rng(0).integers(0, 255, (40, 30, 3), dtype=np.uint8))
    a, b = views((image, image))["global_crops"]
    assert (a == b).all()


def test_pair_views_augmented():
    from dinov2.data import CXRPairViews

    # train.cxr_augmentation: each image augmented independently, as a CXR global crop
    views = CXRPairViews(global_crops_size=28, global_crops_scale=(0.5, 1.0))
    out = views((Image.new("RGB", (40, 30), 50), Image.new("RGB", (30, 60), 200)))
    assert [v.shape for v in out["global_crops"]] == [(3, 28, 28)] * 2 and out["local_crops"] == []
    image = Image.fromarray(np.random.default_rng(0).integers(0, 255, (40, 30, 3), dtype=np.uint8))
    torch.manual_seed(0)
    a, b = views((image, image))["global_crops"]
    assert not (a == b).all()
    # the RAD-DINO normalization, as without augmentation (the export's)
    from dinov2.data.cxr.augmentations import RAD_DINO_MEAN, RAD_DINO_STD

    flat = views((Image.new("RGB", (40, 30), 0), Image.new("RGB", (40, 30), 0)))["global_crops"][0]
    assert torch.allclose(flat, torch.full_like(flat, -RAD_DINO_MEAN[0] / RAD_DINO_STD[0]), atol=1e-5)
