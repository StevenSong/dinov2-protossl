# CPU tests of CXRPretrain (dinov2.data.datasets.cxr) on a toy protossl_rad data manifest (real PNGs, a tmp image
# cache) and of the run's data record (train.record_data)
import hashlib
import json

import numpy as np
import pandas as pd
import pytest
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


def write_manifest(root, role="pretrain"):
    # a data manifest directory as protossl_rad's builder publishes it, without label sets
    root.mkdir()
    rows = [
        {
            "dataset": dataset,
            "image_id": image_id,
            "patient_id": f"p{image_id}",
            "study_id": f"s{image_id}",
            "split": split,
            "view_raw": "PA",
            "view": "frontal",
            "rel_path": f"img/{image_id}.png",
            "width": 30,
            "height": 20,
            "train_subset": None,
        }
        for dataset, image_id, split in IMAGES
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


@pytest.fixture
def manifest(tmp_path, monkeypatch):
    monkeypatch.setattr(_image_cache, "CACHE_DIR", str(tmp_path / "cache"))
    rows, sha256 = write_manifest(tmp_path / "manifest")
    paths = {"rexgradient": str(tmp_path / "rex"), "mimic-cxr": str(tmp_path / "mimic")}
    for r in rows:
        path = tmp_path / paths[r["dataset"]] / r["rel_path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.full((r["height"], r["width"]), 7, dtype=np.uint8)).save(path)
    # the image cache is built ahead of training (protossl_rad cache_cxr_images); CXRPretrain only reads it
    m = open_data_manifest(str(tmp_path / "manifest"))
    for split in ("train", "val"):
        make_manifest_dataset(m, dataset_paths=paths, split=split, build_cache=True)
    return str(tmp_path / "manifest"), sha256, paths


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
