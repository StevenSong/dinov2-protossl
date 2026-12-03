from collections.abc import Callable, Sequence
from pathlib import Path

import pandas as pd
import torch

from ...defines import SPLIT_T, VIEW_T
from .._utils import validate_label_subset
from ._base_cxr_dataset import BaseCXRDataset
from ._chexpertplus_dataset import LABELS

# the original CheXpert validation (200 studies, majority of 3 radiologists) and test (500 studies, majority of 5) sets,
# labeled by radiologists reading the images rather than the reports. CheXpert ships them inside the full training
# archive; this reads the copy released with CheXlocalize, laid out as
#   <root>/val/patient64541/study1/view1_frontal.jpg, <root>/val_labels.csv (Path: CheXpert-v1.0/valid/...)
#   <root>/test/patient64741/study1/view1_frontal.jpg, <root>/test_labels.csv (Path: test/...)
# the validation patients are the CheXpert+ test set (CheXpert+ "valid"); the test patients aren't in CheXpert+
LABEL_FILES = {"val": "val_labels.csv", "test": "test_labels.csv"}
VAL_PATH_PREFIX = "CheXpert-v1.0/valid/"


def get_chexpert_metadata(dataset_path: str) -> pd.DataFrame:
    """
    one row per image of both splits: the `BaseCXRDataset` columns and one int column per label (the 14 CheXpert
    labels, binary). not cached: two small csv files
    """
    root = Path(dataset_path)
    frames = []
    for split, file in LABEL_FILES.items():
        df = pd.read_csv(root / file, dtype={"Path": str})
        # the val table names the images by their path in the CheXpert archive, the test table relative to the root
        rel_path = df["Path"].str.replace(VAL_PATH_PREFIX, "val/", regex=False) if split == "val" else df["Path"]
        parts = rel_path.str.removesuffix(".jpg").str.split("/", expand=True)
        assert (parts[0] == split).all(), (split, set(parts[0]))
        labels = df[LABELS]
        assert labels.notna().all().all() and set(labels.stack()) <= {0.0, 1.0}, (split, set(labels.stack()))
        frames.append(
            pd.DataFrame(
                {
                    "image_id": parts[1] + "_" + parts[2] + "_" + parts[3],
                    "patient_id": parts[1],
                    "study_id": parts[1] + "_" + parts[2],
                    "split": split,
                    # view1_frontal / view2_lateral: only the val table has a view column, the file name has it for both
                    "view_raw": parts[3].str.split("_").str[-1],
                    "rel_path": rel_path,
                    **{label: labels[label].astype(int) for label in LABELS},
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


class ChexpertDataset(BaseCXRDataset):
    name = "chexpert"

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
        label_subset: Sequence[str] | None = None,
    ):
        """
        radiologist image labels (`LABELS`, the CheXpert+ label names and order), always attached. the train split
        is empty; min_short_edge isn't supported (no image sizes in the metadata, the images are all full resolution)
        :param label_subset: optional subset of `LABELS` to keep, in this order
        """
        df = get_chexpert_metadata(dataset_path)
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
        self.label_names = list(label_subset) if label_subset is not None else list(LABELS)
        validate_label_subset(self.label_names, LABELS)
        self.labels = torch.tensor(self._df[self.label_names].to_numpy(), dtype=torch.long)
