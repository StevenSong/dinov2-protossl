# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

import bisect
from typing import Callable, Optional

import torch
from torch.utils.data import Dataset


class CXRPretrain(Dataset):
    """
    The images of one split of a protossl_rad pretrain data manifest (protossl-rad docs/data-manifests.md), the same
    images SupProto MCR trains on, without labels:
        CXRPretrain:split=train:data_manifest=<full path to the manifest dir>:mimic-cxr=/path/to/mimic-cxr:...
    with one <dataset name>=<full path to dataset root> token for each dataset the manifest lists. The cache is under
    PROTOSSL_RAD_CACHE_DIR. The target is the index of the image's source dataset in the order given.

    pairs=patient (PCLR, ProtoSSL ECG's positives): only the images of patients with at least two images, each sample
    the pair (that image, a random other image of its patient), the transform applied to the pair, and the target the
    patient's id (unique across the source datasets).

    data_record is what a run records of its data (protossl_rad trainer's key names): the manifest, the sha256 of its
    provenance.json, its image set sha256, the dataset roots and no label set.
    """

    def __init__(
        self,
        *,
        data_manifest: str,
        split: str = "train",
        pairs: Optional[str] = None,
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
        if pairs not in (None, "patient"):
            raise ValueError(f"pairs must be patient or left out, got {pairs}")
        self.pairs = pairs
        if pairs == "patient":
            self._index_patient_pairs()
            # what the run trained on: the manifest's images less those of single-image patients
            self.data_record |= {"pairs": pairs, "n_images": len(self.images), "n_patients": len(self.group_sizes)}

    def _index_patient_pairs(self) -> None:
        # each dataset's patient ids, offset past the previous datasets' so they are unique
        patients, offset = [], 0
        for part in self.dataset.datasets:
            patients.append(part.source_ids + offset)
            offset += int(part.source_ids.max()) + 1
        patients = torch.cat(patients)
        counts = torch.bincount(patients)
        # the paired images (indices into self.dataset), grouped by patient, and for each its group's start and size
        # and its position in the group
        kept = (counts[patients] >= 2).nonzero().flatten()
        self.images = kept[torch.argsort(patients[kept], stable=True)]
        self.patients = patients[self.images]
        _, self.group_sizes = torch.unique_consecutive(self.patients, return_counts=True)
        group_starts = torch.cumsum(self.group_sizes, 0) - self.group_sizes
        self.starts = torch.repeat_interleave(group_starts, self.group_sizes)
        self.sizes = torch.repeat_interleave(self.group_sizes, self.group_sizes)
        self.positions = torch.arange(len(self.images)) - self.starts

    def partner(self, index: int) -> int:
        """position (in the paired images) of a random other image of image index's patient"""
        size = int(self.sizes[index])
        shift = int(torch.randint(1, size, ()))
        return int(self.starts[index]) + (int(self.positions[index]) + shift) % size

    def __getitem__(self, index: int):
        if self.pairs == "patient":
            pair = (index, self.partner(index))
            image = tuple(self.dataset[int(self.images[i])]["image"] for i in pair)
            target = int(self.patients[index])
            if self.transform is not None:
                image = self.transform(image)
            if self.target_transform is not None:
                target = self.target_transform(target)
            return image, target
        image = self.dataset[index]["image"]
        target = bisect.bisect_right(self.dataset.cumulative_sizes, index)
        if self.transform is not None:
            image = self.transform(image)
        if self.target_transform is not None:
            target = self.target_transform(target)
        return image, target

    def __len__(self) -> int:
        return len(self.images) if self.pairs == "patient" else len(self.dataset)
