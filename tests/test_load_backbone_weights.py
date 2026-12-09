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


def test_head_loads_only_with_matching_sha256(tmp_path):
    from safetensors.torch import save_file

    from dinov2.layers import DINOHead
    from dinov2.utils.utils import load_head_weights

    torch.manual_seed(0)
    src = DINOHead(in_dim=8, out_dim=5, hidden_dim=16, bottleneck_dim=4)
    for suffix in (".safetensors", ".pth"):
        path = tmp_path / f"head{suffix}"
        state_dict = {k: v.contiguous() for k, v in src.state_dict().items()}
        save_file(state_dict, path) if suffix == ".safetensors" else torch.save(state_dict, path)
        sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        dst = DINOHead(in_dim=8, out_dim=5, hidden_dim=16, bottleneck_dim=4)
        with pytest.raises(ValueError, match="sha256"):
            load_head_weights(dst, str(path), "0" * 64)
        load_head_weights(dst, str(path), sha256)
        assert all(torch.equal(a, b) for a, b in zip(dst.state_dict().values(), src.state_dict().values()))
        # a head of another shape fails loudly
        with pytest.raises(RuntimeError):
            load_head_weights(DINOHead(in_dim=8, out_dim=6, hidden_dim=16, bottleneck_dim=4), str(path), sha256)
