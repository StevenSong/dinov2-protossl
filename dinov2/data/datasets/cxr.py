# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

import bisect
import hashlib
from typing import Callable, Optional

from torch.utils.data import Dataset


class CXRPretrain(Dataset):
    """
    Union of the chest X-ray pretraining datasets from the protossl_rad package. Each source dataset is
    given as a <dataset name>=<full path to dataset root> token, and exactly those datasets are used, e.g.
        CXRPretrain:split=train:mimic-cxr=/path/to/mimic-cxr:chexpertplus=/path/to/chexpertplus
    where names are from protossl_rad.datasets.cxr.PRETRAIN_DATASETS. Uses the pretraining defaults of
    make_pretrain_dataset (frontal views only, source short edge >= 518px). The cache is under PROTOSSL_RAD_CACHE_DIR.
    The target is the index of the image's source dataset in the order given.

    image_manifest=<full path>:image_manifest_sha256=<sha256> keeps exactly the images of a protossl_rad image
    manifest, e.g. a label set's images.csv (protossl-rad docs/label-sets.md), so this run sees the same images as a
    SupProto run on that label set. The file's checksum is checked.
    """

    def __init__(
        self,
        *,
        split: str = "train",
        image_manifest: Optional[str] = None,
        image_manifest_sha256: Optional[str] = None,
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
        **dataset_paths: str,
    ) -> None:
        # imported here so dinov2 doesn't require protossl_rad unless CXR data is used
        from protossl_rad.datasets.cxr import make_pretrain_dataset

        if (image_manifest is None) != (image_manifest_sha256 is None):
            raise ValueError("give image_manifest and image_manifest_sha256 together")
        if image_manifest is not None:
            with open(image_manifest, "rb") as f:
                actual = hashlib.sha256(f.read()).hexdigest()
            if actual != image_manifest_sha256:
                raise ValueError(f"{image_manifest} has sha256 {actual}, expected {image_manifest_sha256}")
        self.dataset = make_pretrain_dataset(dataset_paths=dataset_paths, split=split, image_manifest=image_manifest)
        self.transform = transform
        self.target_transform = target_transform

    def __getitem__(self, index: int):
        image = self.dataset[index]["image"]
        target = bisect.bisect_right(self.dataset.cumulative_sizes, index)
        if self.transform is not None:
            image = self.transform(image)
        if self.target_transform is not None:
            target = self.target_transform(target)
        return image, target

    def __len__(self) -> int:
        return len(self.dataset)
