# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

import bisect
from typing import Callable, Optional

from torch.utils.data import Dataset


class CXRPretrain(Dataset):
    """
    The images of one split of a protossl_rad pretrain data manifest (protossl-rad docs/data-manifests.md), the same
    images SupProto MCR trains on, without labels:
        CXRPretrain:split=train:data_manifest=<full path to the manifest dir>:mimic-cxr=/path/to/mimic-cxr:...
    with one <dataset name>=<full path to dataset root> token for each dataset the manifest lists. The cache is under
    PROTOSSL_RAD_CACHE_DIR. The target is the index of the image's source dataset in the order given.

    data_record is what a run records of its data (protossl_rad trainer's key names): the manifest, the sha256 of its
    provenance.json, its image set sha256, the dataset roots and no label set.
    """

    def __init__(
        self,
        *,
        data_manifest: str,
        split: str = "train",
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
        **dataset_paths: str,
    ) -> None:
        # imported here so dinov2 doesn't require protossl_rad unless CXR data is used
        from protossl_rad.datasets.cxr import make_manifest_dataset, open_data_manifest

        manifest = open_data_manifest(data_manifest)
        # downstream manifests hold evaluation datasets, which pretraining must never see
        if manifest.role != "pretrain":
            raise ValueError(f"{data_manifest} is a {manifest.role} data manifest, pretraining needs a pretrain one")
        # no label_set: pretraining reads no label files
        self.dataset = make_manifest_dataset(manifest, dataset_paths=dataset_paths, split=split)
        self.data_record = {
            "data_manifest": manifest.root,
            "data_manifest_sha256": manifest.sha256,
            "image_set_sha256": manifest.image_set_sha256,
            "datasets": dict(dataset_paths),
            "label_set": None,
        }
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
