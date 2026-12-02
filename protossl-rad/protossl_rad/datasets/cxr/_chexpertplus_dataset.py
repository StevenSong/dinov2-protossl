import zipfile
from collections.abc import Callable, Sequence
from pathlib import Path

import pandas as pd
import torch

from ...defines import SPLIT_T, UNKNOWN_LABEL, VIEW_T
from .._utils import load_cached_metadata, read_image_sizes, validate_label_subset
from ._base_cxr_dataset import BaseCXRDataset

# the authors release train and valid; valid (the original CheXpert validation patients) is the CheXpert+ test set,
# and there is no val split
SPLIT_MAPPING = {"train": "train", "valid": "test"}
# listed in the author table but absent from the PNG release
MISSING_IMAGES = {"train/patient32368/study1/view1_frontal.jpg"}
# CheXbert labels of the impression section (the CheXpert labeling convention), one row per image, in the authors'
# column order. not report_fixed.json: its labels don't follow the reports they're keyed to (a finding's label is as
# often set whether or not the report mentions it), while the impression and findings files do
LABEL_ARCHIVE = "chexbert_labels.zip"
LABEL_FILE = "impression_fixed.json"
LABELS = [
    "Enlarged Cardiomediastinum",
    "Cardiomegaly",
    "Lung Opacity",
    "Lung Lesion",
    "Edema",
    "Consolidation",
    "Pneumonia",
    "Atelectasis",
    "Pneumothorax",
    "Pleural Effusion",
    "Pleural Other",
    "Fracture",
    "Support Devices",
    "No Finding",
]


def _image_ids(path_to_image: pd.Series) -> pd.DataFrame:
    # train/patient00001/study1/view1_frontal.jpg -> parts patient00001, study1, view1_frontal and the image id
    # patient00001_study1_view1_frontal
    parts = path_to_image.str.removesuffix(".jpg").str.split("/", expand=True)
    parts["image_id"] = parts[1] + "_" + parts[2] + "_" + parts[3]
    return parts


def get_chexpertplus_metadata(dataset_path: str) -> pd.DataFrame:
    # one row per image from the author-released table, cached since the image sizes are read from the PNG headers
    _path = Path(dataset_path)
    source_files = [str(_path / "df_chexpert_plus_240401.csv")]

    def build_fn() -> pd.DataFrame:
        df = pd.read_csv(
            source_files[0],
            usecols=["path_to_image", "deid_patient_id", "frontal_lateral", "ap_pa", "split"],
            dtype=str,
        )
        df = df[~df["path_to_image"].isin(MISSING_IMAGES)].reset_index(drop=True)
        split = df["split"].map(SPLIT_MAPPING)
        assert split.notna().all(), set(df["split"])
        # train/patient00001/study1/view1_frontal.jpg -> image id patient00001_study1_view1_frontal and
        # PNG/train/patient00001/study1/view1_frontal.png
        stem = df["path_to_image"].str.removesuffix(".jpg")
        parts = _image_ids(df["path_to_image"])
        assert (parts[1] == df["deid_patient_id"]).all()
        df = pd.DataFrame(
            {
                "image_id": parts["image_id"],
                "patient_id": df["deid_patient_id"],
                "study_id": parts[1] + "_" + parts[2],
                "split": split,
                # ap_pa is AP / PA / LL / RL and empty for laterals
                "view_raw": df["ap_pa"].fillna(df["frontal_lateral"]),
                "rel_path": "PNG/" + stem + ".png",
            }
        )
        df["width"], df["height"] = read_image_sizes(
            [str(_path / p) for p in df["rel_path"]],
            desc="Reading chexpertplus image sizes",
        )
        return df

    return load_cached_metadata(name="chexpertplus", build_fn=build_fn, source_files=source_files)


def encode_chexbert(raw: pd.DataFrame) -> pd.DataFrame:
    # CheXbert 1 / 0 / -1 (uncertain) / missing (not mentioned) -> 1, 0, UNKNOWN_LABEL, 0: not mentioned counts as
    # negative as in CheXpert, uncertain mentions are left out of losses and metrics
    out = pd.DataFrame(index=raw.index)
    for label in LABELS:
        col = raw[label]
        assert col.isna().all() or set(col.dropna()) <= {1.0, 0.0, -1.0}, (label, set(col.dropna()))
        out[label] = col.map({1.0: 1, 0.0: 0, -1.0: UNKNOWN_LABEL}).fillna(0).astype(int)
    return out


def get_chexpertplus_labels(dataset_path: str) -> pd.DataFrame:
    # image_id + one int column per label, from the author-released CheXbert labels. not cached: parsing takes
    # seconds and the cache root can be read-only (a copied cache)
    with zipfile.ZipFile(Path(dataset_path) / LABEL_ARCHIVE) as z, z.open(LABEL_FILE) as f:
        raw = pd.read_json(f, lines=True, dtype={"path_to_image": str})
    assert raw["path_to_image"].is_unique
    labels = encode_chexbert(raw)
    labels.insert(0, "image_id", _image_ids(raw["path_to_image"])["image_id"])
    return labels


class ChexpertPlusDataset(BaseCXRDataset):
    name = "chexpertplus"

    def __init__(
        self,
        *,  # enforce kwargs
        dataset_path: str,
        split: SPLIT_T,
        views: Sequence[VIEW_T] | None = None,
        min_short_edge: int | None = None,
        transform: Callable | None = None,
        as_rgb: bool = True,
        use_cache: bool = True,
        build_cache: bool = False,
        with_labels: bool = False,
        label_subset: Sequence[str] | None = None,
    ):
        """
        :param with_labels: attach the CheXbert impression labels (`LABELS`, see `encode_chexbert`), pretraining doesn't
            need them
        :param label_subset: optional subset of `LABELS` to keep, in this order
        """
        df = get_chexpertplus_metadata(dataset_path)
        self._setup(
            full_df=df,
            dataset_path=dataset_path,
            split=split,
            views=views,
            min_short_edge=min_short_edge,
            transform=transform,
            as_rgb=as_rgb,
            use_cache=use_cache,
            build_cache=build_cache,
        )
        self.label_names = None
        self.labels = None
        if with_labels:
            self.label_names = list(label_subset) if label_subset is not None else list(LABELS)
            validate_label_subset(self.label_names, LABELS)
            labels = get_chexpertplus_labels(dataset_path).set_index("image_id")
            # every released image is labeled, a miss here means the two author files disagree
            labels = labels.loc[self._df["image_id"], self.label_names]
            self.labels = torch.tensor(labels.to_numpy(), dtype=torch.long)
