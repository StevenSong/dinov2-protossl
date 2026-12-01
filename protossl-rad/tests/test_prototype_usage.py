import math

import pytest
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from protossl_rad.models import VisionTransformer
from protossl_rad.prototypes import PrototypeBank, subtract_cls
from protossl_rad.tools.prototype_usage import collect, summarize


def make_bank(p=8, k=4, d=16):
    torch.manual_seed(0)
    return PrototypeBank(n_prototypes=p, n_subprototypes=k, dim=d, radius=1)


def synthetic(winner, dataset, k=4, width=5):
    n = len(winner)
    return {
        "winner": torch.tensor(winner),
        "top": torch.tensor(winner)[:, None].repeat(1, 5),
        "dataset": torch.tensor(dataset),
        "similarities": torch.full((n, k), 0.5),
        "patches": torch.tensor([[0, 1, width, width + 1]] * n),  # the same 2x2 square every time
        "token_cos": torch.full((n, 6), 0.9),
        "own": torch.ones(n, k, dtype=torch.bool),
        "neighbor_cos": torch.full((n,), 0.8),
        "grid_width": torch.tensor(width),
    }


def test_perfect_shortcut():
    # prototype = dataset: I(winner; dataset) = H(dataset), every winner pure
    dataset = [0, 1, 2] * 20
    report = summarize(synthetic(dataset, dataset), ["a", "b", "c"], make_bank())
    s = report["shortcut"]
    assert s["mutual_information"] == pytest.approx(math.log(3))
    assert s["dataset_entropy"] == pytest.approx(math.log(3))
    assert s["majority_dataset_purity"] == pytest.approx(1.0)
    assert s["mutual_information_shuffled"] < 0.2
    u = report["utilization"]
    assert u["distinct_winners"] == 3 and u["effective_winners"] == pytest.approx(3.0)
    assert u["max_winner_share"] == pytest.approx(1 / 3)
    assert report["per_dataset"]["b"] == {"n_images": 20, "distinct_winners": 1, "top10_share": 1.0}
    # the same square for 20 wins each: fully consistent offsets
    assert report["subprototypes"]["offset_consistency"] == pytest.approx(1.0)
    assert report["subprototypes"]["offset_consistency_prototypes"] == 3


def test_no_shortcut():
    # every dataset spread evenly over the same 4 winners
    winner = [w for w in range(4) for _ in range(3)] * 5
    dataset = [0, 1, 2] * 20
    s = summarize(synthetic(winner, dataset), ["a", "b", "c"], make_bank())["shortcut"]
    assert s["mutual_information"] == pytest.approx(0.0, abs=1e-9)
    assert s["majority_dataset_purity"] == pytest.approx(1 / 3)


def test_offset_consistency_counts_the_modal_offset():
    data = synthetic([0] * 10, [0] * 10)
    data["patches"][:5] = torch.tensor([6, 1, 5, 0])  # mirrored square in half the images
    assert summarize(data, ["a"], make_bank())["subprototypes"]["offset_consistency"] == pytest.approx(0.5)


def test_collect_matches_brute_force():
    torch.manual_seed(0)
    vit = VisionTransformer(img_size=70, patch_size=14, embed_dim=16, depth=1, num_heads=2, in_chans=3).eval()
    bank = make_bank()
    images = torch.randn(6, 3, 70, 70)
    loader = DataLoader(TensorDataset(images, torch.tensor([0, 0, 1, 1, 2, 2])), batch_size=4)
    got = collect(vit, bank, loader, "cpu")
    assert got["winner"].shape == (6,) and got["top"].shape == (6, 5) and got["own"].shape == (6, 4)
    assert torch.equal(got["dataset"], torch.tensor([0, 0, 1, 1, 2, 2]))

    out = vit.forward_features(images)
    tokens = F.normalize(subtract_cls(out["x_norm_clstoken"], out["x_norm_patchtokens"]), dim=-1).detach()
    protos = bank.normalized_prototypes().detach()
    match = bank(tokens, (5, 5))
    for q in range(6):
        w = int(match.activations[q].argmax())
        assert int(got["winner"][q]) == w
        matched = tokens[q, match.patches[q, w]]  # (K, D)
        pairs = [float(matched[i] @ matched[j]) for i in range(4) for j in range(i + 1, 4)]
        torch.testing.assert_close(got["token_cos"][q], torch.tensor(pairs))
        sims = protos[w] @ matched.T
        assert got["own"][q].tolist() == [int(sims[k].argmax()) == k for k in range(4)]
        grid = tokens[q].view(5, 5, -1)
        adjacent = [float(grid[r, c] @ grid[r + 1, c]) for r in range(4) for c in range(5)]
        adjacent += [float(grid[r, c] @ grid[r, c + 1]) for r in range(5) for c in range(4)]
        assert float(got["neighbor_cos"][q]) == pytest.approx(sum(adjacent) / len(adjacent), abs=1e-5)
    torch.testing.assert_close(got["similarities"], match.similarities[torch.arange(6), got["winner"]].detach())
