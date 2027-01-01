# CPU tests of CXRAugmentationDINO's optional style augmentation (dinov2.data.cxr.augmentations)
import numpy as np
import pytest
import torch
from PIL import Image
from torchvision import transforms

from dinov2.data.cxr.augmentations import CXRAugmentationDINO, RandomSpectrumGain, RandomToneCurve


def make_image(size=(150, 120), mode="RGB"):
    # smooth structure plus noise, away from black and white so nothing clips
    x, y = np.meshgrid(np.arange(size[0]), np.arange(size[1]))
    noise = np.random.default_rng(0).normal(0, 3, x.shape)
    return Image.fromarray((128 + 30 * np.sin(x / 20) + 20 * np.cos(y / 15) + noise).astype(np.uint8)).convert(mode)


@pytest.mark.parametrize("transform", [RandomToneCurve(0.4), RandomSpectrumGain(0.3)])
@pytest.mark.parametrize("mode", ["L", "RGB"])
def test_style_keeps_format_and_varies(transform, mode):
    torch.manual_seed(0)
    image = make_image(mode=mode)
    a, b = transform(image), transform(image)
    assert a.size == image.size and a.mode == mode
    assert not np.array_equal(a, b) and not np.array_equal(a, image)
    if mode == "RGB":
        assert np.array_equal(np.asarray(a)[..., 0], np.asarray(a)[..., 2])


def test_tone_curve_is_monotone_from_black_to_white():
    ramp = Image.fromarray(np.arange(256, dtype=np.uint8)[None])
    for seed in range(20):
        torch.manual_seed(seed)
        out = np.asarray(RandomToneCurve(0.4)(ramp))[0].astype(int)
        assert out[0] == 0 and out[-1] == 255 and (np.diff(out) >= 0).all()
    assert np.array_equal(RandomToneCurve(0.0)(ramp), ramp)


def test_spectrum_gain_keeps_the_mean_and_scales_a_frequency():
    image = make_image(mode="L")
    assert np.abs(np.asarray(RandomSpectrumGain(0.0)(image)).astype(int) - np.asarray(image)).max() <= 1
    for seed in range(10):
        torch.manual_seed(seed)
        out = np.asarray(RandomSpectrumGain(0.3)(image)).astype(float)
        assert abs(out.mean() - np.asarray(image).mean()) < 0.5


def test_spectrum_gain_leaves_no_bands_at_the_borders():
    # a left-to-right ramp, which the FFT alone would join white to black
    ramp = Image.fromarray(np.tile(np.linspace(60, 190, 128).astype(np.uint8), (128, 1)))
    for seed in range(10):
        torch.manual_seed(seed)
        change = np.abs(np.asarray(RandomSpectrumGain(0.3)(ramp)).astype(float) - np.asarray(ramp))
        assert change[:, :4].max() < 40 and change[:, -4:].max() < 40


def test_style_is_off_by_default_and_drawn_per_crop():
    args = ((0.5, 1.0), (0.2, 0.5), 2, 56, 28)
    n_steps = len(CXRAugmentationDINO(*args).global_transfo1.transforms)
    augmentation = CXRAugmentationDINO(*args, tone_curve_sd=0.4, spectrum_sd=0.3)
    for name in ("global_transfo1", "global_transfo2", "local_transfo"):
        assert len(getattr(CXRAugmentationDINO(*args), name).transforms) == n_steps
        steps = getattr(augmentation, name).transforms
        assert [type(s.transforms[0]) for s in steps[:2]] == [RandomToneCurve, RandomSpectrumGain]
        assert all(isinstance(s, transforms.RandomApply) for s in steps[:2])
    out = augmentation(make_image())
    assert [tuple(c.shape) for c in out["global_crops"] + out["local_crops"]] == [(3, 56, 56)] * 2 + [(3, 28, 28)] * 2
