# Adapted from RAD-DINO's augmentations.py (microsoft/rad-dino on Hugging Face):
# Copyright (c) Microsoft Corporation. All rights reserved.
#
# Portions:
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

import logging
from functools import lru_cache

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from torchvision.transforms import functional as TF

from ..transforms import (
    GaussianBlur,
    MaybeToTensor,
    make_normalize_transform,
)


logger = logging.getLogger("dinov2")

# from microsoft/rad-dino preprocessor_config.json (grayscale replicated to 3 channels),
# kept in sync with protossl_rad.defines
RAD_DINO_MEAN = (0.5307, 0.5307, 0.5307)
RAD_DINO_STD = (0.2583, 0.2583, 0.2583)


class RandomToneCurve(object):
    """
    a random monotone intensity curve from black to white on a grayscale image (PIL, L or RGB with equal channels):
    the log slope is N(0, sd^2) at KNOTS even intensities, linear in between. scanners differ in the shape of this curve,
    which brightness / contrast jitter can't change
    """

    KNOTS = 6

    def __init__(self, sd):
        self.sd = sd

    def __call__(self, img):
        log_slope = self.sd * torch.randn(self.KNOTS)
        x = torch.linspace(0, self.KNOTS - 1, 255)
        i = x.long().clamp(max=self.KNOTS - 2)
        curve = torch.lerp(log_slope[i], log_slope[i + 1], x - i).exp().cumsum(0)
        lut = [0] + (curve / curve[-1] * 255).round().int().tolist()
        return img.point(lut * len(img.getbands()))


@lru_cache(maxsize=8)
def _octaves(height, width):
    # log2 of the spatial frequency (cycles per side) of each rfft2 coefficient, 0 below 1 cycle
    fy, fx = torch.fft.fftfreq(height) * height, torch.fft.rfftfreq(width) * width
    return (fy[:, None] ** 2 + fx[None] ** 2).sqrt().clamp(min=1).log2()


class RandomSpectrumGain(object):
    """
    random gains on the spatial frequencies of a grayscale image (PIL, L or RGB with equal channels), the mean intensity
    kept: the log2 amplitude gain is N(0, sd^2) at every octave, linear in between. scanners differ in how much coarse
    and fine texture they keep, blur only ever removes the finest
    """

    def __init__(self, sd):
        self.sd = sd

    def __call__(self, img):
        x = TF.pil_to_tensor(img.getchannel(0))[0].float()
        height, width = x.shape
        # mirrored at the borders by >= 1/8 of the side: the FFT joins opposite borders, which leaves bands along them
        full = [-(-(n + n // 4) // 32) * 32 for n in (height, width)]  # multiples of 32: fast FFT sizes
        top, left = (full[0] - height) // 2, (full[1] - width) // 2
        pad = (left, full[1] - width - left, top, full[0] - height - top)
        octaves = _octaves(*full)
        log_gain = self.sd * torch.randn(int(octaves.max()) + 2)
        i = octaves.long()
        gain = torch.lerp(log_gain[i], log_gain[i + 1], octaves - i).exp2()
        mean = x.mean()
        x = F.pad((x - mean)[None], pad, mode="reflect")[0]
        x = torch.fft.irfft2(torch.fft.rfft2(x) * gain, s=x.shape)[top : top + height, left : left + width]
        x = x - x.mean() + mean
        out = Image.fromarray(x.round().clamp(0, 255).byte().numpy())
        return out if img.mode == "L" else Image.merge(img.mode, [out] * len(img.getbands()))


class CXRAugmentationDINO(object):
    """RAD-DINO's version of DataAugmentationDINO: no solarization, global crop 1 blurred with p=0.5
    instead of always, and CXR normalization statistics. optional additions, 0 = off (RAD-DINO's):
    tone_curve_sd (RandomToneCurve) and spectrum_sd (RandomSpectrumGain), each drawn for every crop with p=0.8, as the
    color jitter"""

    def __init__(
        self,
        global_crops_scale,
        local_crops_scale,
        local_crops_number,
        global_crops_size=224,
        local_crops_size=96,
        tone_curve_sd=0.0,
        spectrum_sd=0.0,
    ):
        self.global_crops_scale = global_crops_scale
        self.local_crops_scale = local_crops_scale
        self.local_crops_number = local_crops_number
        self.global_crops_size = global_crops_size
        self.local_crops_size = local_crops_size

        logger.info("###################################")
        logger.info("Using CXR (RAD-DINO) data augmentation parameters:")
        logger.info(f"global_crops_scale: {global_crops_scale}")
        logger.info(f"local_crops_scale: {local_crops_scale}")
        logger.info(f"local_crops_number: {local_crops_number}")
        logger.info(f"global_crops_size: {global_crops_size}")
        logger.info(f"local_crops_size: {local_crops_size}")
        logger.info(f"tone_curve_sd: {tone_curve_sd}")
        logger.info(f"spectrum_sd: {spectrum_sd}")
        logger.info("###################################")

        # random resized crop and flip
        self.geometric_augmentation_global = transforms.Compose(
            [
                transforms.RandomResizedCrop(
                    global_crops_size, scale=global_crops_scale, interpolation=transforms.InterpolationMode.BICUBIC
                ),
                transforms.RandomHorizontalFlip(p=0.5),
            ]
        )

        self.geometric_augmentation_local = transforms.Compose(
            [
                transforms.RandomResizedCrop(
                    local_crops_size, scale=local_crops_scale, interpolation=transforms.InterpolationMode.BICUBIC
                ),
                transforms.RandomHorizontalFlip(p=0.5),
            ]
        )

        # the scanner's look
        style = []
        if tone_curve_sd > 0:
            style.append(transforms.RandomApply([RandomToneCurve(tone_curve_sd)], p=0.8))
        if spectrum_sd > 0:
            style.append(transforms.RandomApply([RandomSpectrumGain(spectrum_sd)], p=0.8))

        # color distorsions / blurring
        # (saturation, hue, and grayscale are no-ops on grayscale images, kept to match RAD-DINO)
        color_jittering = transforms.Compose(
            [
                transforms.RandomApply(
                    [transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.2, hue=0.1)],
                    p=0.8,
                ),
                transforms.RandomGrayscale(p=0.2),
            ]
        )

        global_transfo1_extra = GaussianBlur(p=0.5)

        global_transfo2_extra = transforms.Compose(
            [
                GaussianBlur(p=0.1),
            ]
        )

        local_transfo_extra = GaussianBlur(p=0.5)

        # normalization
        self.normalize = transforms.Compose(
            [
                MaybeToTensor(),
                make_normalize_transform(mean=RAD_DINO_MEAN, std=RAD_DINO_STD),
            ]
        )

        self.global_transfo1 = transforms.Compose([*style, color_jittering, global_transfo1_extra, self.normalize])
        self.global_transfo2 = transforms.Compose([*style, color_jittering, global_transfo2_extra, self.normalize])
        self.local_transfo = transforms.Compose([*style, color_jittering, local_transfo_extra, self.normalize])

    def __call__(self, image):
        output = {}

        # global crops:
        im1_base = self.geometric_augmentation_global(image)
        global_crop_1 = self.global_transfo1(im1_base)

        im2_base = self.geometric_augmentation_global(image)
        global_crop_2 = self.global_transfo2(im2_base)

        output["global_crops"] = [global_crop_1, global_crop_2]

        # global crops for teacher:
        output["global_crops_teacher"] = [global_crop_1, global_crop_2]

        # local crops:
        local_crops = [
            self.local_transfo(self.geometric_augmentation_local(image)) for _ in range(self.local_crops_number)
        ]
        output["local_crops"] = local_crops
        output["offsets"] = ()

        return output
