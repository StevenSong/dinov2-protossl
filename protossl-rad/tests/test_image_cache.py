import os
import shutil

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from protossl_rad.datasets import _image_cache, _utils
from protossl_rad.datasets import build_image_cache, check_image_cache, load_cached_metadata, metadata_build_disabled
from protossl_rad.datasets.cxr import read_cxr_image

NAME = "toy"
REL_PATHS = [f"p{i}/img{i}.jpg" for i in range(6)]


@pytest.fixture
def toy(tmp_path, monkeypatch):
    # a source dataset of a few images (some above the cache short edge, so they're resized) and its built cache
    src = tmp_path / "src"
    rng = np.random.default_rng(0)
    for i, rel in enumerate(REL_PATHS):
        os.makedirs(src / os.path.dirname(rel), exist_ok=True)
        size = (600 + 10 * i, 700) if i % 2 else (300, 200)
        Image.fromarray(rng.integers(0, 256, size[::-1], dtype=np.uint8)).save(src / rel, quality=95)
    monkeypatch.setattr(_image_cache, "CACHE_DIR", str(tmp_path / "cache"))
    root = _image_cache.get_cache_root(NAME)
    build_image_cache(
        src_paths=[str(src / p) for p in REL_PATHS],
        cache_paths=[os.path.join(root, os.path.splitext(p)[0] + ".png") for p in REL_PATHS],
        reader=read_cxr_image,
        num_workers=1,
    )
    with open(os.path.join(root, "_complete_0123"), "w") as f:  # markers aren't extras
        f.write("6\n")
    return str(src), root


def check(src, n_sample=len(REL_PATHS)):
    return check_image_cache(
        name=NAME, dataset_path=src, rel_paths=REL_PATHS, reader=read_cxr_image, n_sample=n_sample, num_workers=1
    )


def test_complete_cache_is_ok(toy):
    src, _ = toy
    report = check(src)
    assert report.ok
    assert report.n_expected == report.n_sampled == len(REL_PATHS)
    assert not (report.missing or report.tmp_files or report.extra or report.mismatched)


def test_missing_and_partial_files_fail(toy):
    src, root = toy
    os.remove(os.path.join(root, "p1/img1.png"))
    open(os.path.join(root, "p2/img2.png.123.tmp.png"), "w").close()
    report = check(src)
    assert not report.ok
    assert report.missing == ["p1/img1.png"]
    assert report.tmp_files == ["p2/img2.png.123.tmp.png"]
    assert report.n_sampled == len(REL_PATHS) - 1


def test_stale_pixels_fail(toy):
    # e.g. preprocessing changed without bumping CACHE_VERSION
    src, root = toy
    path = os.path.join(root, "p3/img3.png")
    with Image.open(path) as im:
        a = np.asarray(im).copy()
    a[0, 0] ^= 1
    Image.fromarray(a).save(path)
    report = check(src)
    assert not report.ok
    assert len(report.mismatched) == 1 and "p3/img3.png" in report.mismatched[0]


def test_extra_files_are_reported_but_ok(toy):
    src, root = toy
    os.makedirs(os.path.join(root, "old"))
    open(os.path.join(root, "old/dropped.png"), "w").close()
    report = check(src)
    assert report.ok
    assert report.extra == ["old/dropped.png"]


def test_digest_equal_for_copies_and_changes_with_content(toy, tmp_path, monkeypatch):
    src, root = toy
    digest = check(src, n_sample=0).digest
    shutil.copytree(tmp_path / "cache", tmp_path / "copy")
    monkeypatch.setattr(_image_cache, "CACHE_DIR", str(tmp_path / "copy"))
    assert check(src, n_sample=0).digest == digest
    with open(os.path.join(_image_cache.get_cache_root(NAME), "p0/img0.png"), "ab") as f:
        f.write(b"\0")
    assert check(src, n_sample=0).digest != digest


def test_metadata_build_disabled_raises_on_miss(tmp_path, monkeypatch):
    monkeypatch.setattr(_utils, "CACHE_DIR", str(tmp_path / "cache"))
    source = tmp_path / "meta.csv"
    source.write_text("a\n1\n")

    def build_fn():
        return pd.DataFrame({"a": ["1"]})

    with metadata_build_disabled(), pytest.raises(FileNotFoundError, match="different path, size or mtime"):
        load_cached_metadata(name=NAME, build_fn=build_fn, source_files=[str(source)])
    built = load_cached_metadata(name=NAME, build_fn=build_fn, source_files=[str(source)])
    with metadata_build_disabled():  # a hit reads the cache
        assert load_cached_metadata(name=NAME, build_fn=build_fn, source_files=[str(source)]).equals(built)
    os.utime(source, (0, 0))  # the source changed
    with metadata_build_disabled(), pytest.raises(FileNotFoundError):
        load_cached_metadata(name=NAME, build_fn=build_fn, source_files=[str(source)])
