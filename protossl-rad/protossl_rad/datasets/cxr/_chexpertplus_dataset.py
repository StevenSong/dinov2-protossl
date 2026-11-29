from collections.abc import Callable, Sequence
from pathlib import Path

import pandas as pd

from ...defines import SPLIT_T, VIEW_T
from .._utils import load_cached_metadata, read_image_sizes
from ._base_cxr_dataset import BaseCXRDataset

# the authors release train and valid; valid (the original CheXpert validation patients) is the CheXpert+ test set,
# and there is no val split
SPLIT_MAPPING = {"train": "train", "valid": "test"}
# listed in the author table but absent from the PNG release
MISSING_IMAGES = {"train/patient32368/study1/view1_frontal.jpg"}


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
        parts = stem.str.split("/", expand=True)
        assert (parts[1] == df["deid_patient_id"]).all()
        df = pd.DataFrame(
            {
                "image_id": parts[1] + "_" + parts[2] + "_" + parts[3],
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
    ):
        df = get_chexpertplus_metadata(dataset_path)
        # TODO: labels (chexbert_labels.zip, report-level)
        self.labels = None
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
