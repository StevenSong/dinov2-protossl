import hashlib

import pytest
import torch
from torch import nn

from dinov2.utils.utils import load_backbone_weights


def test_loads_only_with_matching_sha256(tmp_path):
    src = nn.Linear(3, 2)
    path = tmp_path / "weights.pth"
    torch.save(src.state_dict(), path)
    sha256 = hashlib.sha256(path.read_bytes()).hexdigest()

    dst = nn.Linear(3, 2)
    with pytest.raises(ValueError, match="sha256"):
        load_backbone_weights(dst, str(path), "0" * 64)
    assert not torch.equal(dst.weight, src.weight)

    load_backbone_weights(dst, str(path), sha256)
    assert torch.equal(dst.weight, src.weight) and torch.equal(dst.bias, src.bias)
