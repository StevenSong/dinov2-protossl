"""How a ProtoSSL export uses its prototype bank on chest X-rays: utilization, the source-dataset shortcut and the
subprototypes. Every image is center-cropped to the export's training size and matched against the whole bank; its
winner is the prototype with the highest activation.

Utilization: distinct winners, effective number (exp entropy of the winner distribution), prototypes in any top-5,
distinct winners in growing random subsets (saturation), per dataset distinct winners and the top-10 share.
Shortcut: mutual information I(winner; dataset) against its maximum H(dataset), and the image-weighted share of each
winner's majority dataset (purity), both also with the dataset labels shuffled.
Subprototypes, on each image's winner: cosine between the prototype's own subprototypes; each subprototype's
similarity to its matched patch; cosine between the K matched (CLS-subtracted) tokens and between all adjacent tokens
(how much local variety the backbone gives the subprototypes); own-match rate, the fraction of subprototypes whose
matched token is their most similar of the K (1/K when they are interchangeable); offset consistency, for prototypes
winning >= 10 images, the share of the most common offset of subprototype k's patch from subprototype 0's.

    python -m protossl_rad.tools.prototype_usage --export <export.pth> \\
        --dataset mimic-cxr=<root> --dataset chexpertplus=<root> --dataset rexgradient=<root> [--output report.json]
"""

import argparse
import json
import math
from collections import Counter

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import transforms

from protossl_rad.datasets.cxr import DATASETS, PRETRAIN_MIN_SHORT_EDGE, PRETRAIN_VIEWS, make_dataset
from protossl_rad.models import load_pretrained
from protossl_rad.prototypes import subtract_cls

TOP = 5
MIN_WINS_FOR_OFFSETS = 10
N_SHUFFLES = 10


def _entropy(counts: torch.Tensor) -> float:
    p = counts.double() / counts.sum()
    return float(-(p[p > 0] * p[p > 0].log()).sum())


def _pairwise_cos(x: torch.Tensor) -> torch.Tensor:
    # (..., K, D) -> (..., K * (K - 1) / 2) cosines of all pairs
    x = F.normalize(x.float(), dim=-1)
    i, j = torch.triu_indices(x.shape[-2], x.shape[-2], offset=1, device=x.device)
    return (x[..., i, :] * x[..., j, :]).sum(-1)


@torch.no_grad()
def collect(backbone, bank, loader, device) -> dict[str, torch.Tensor]:
    """
    per image: winner (N,), top-5 (N, 5), dataset (N,), the winner's matched similarities and patches (N, K), the
    cosines between its matched tokens (N, K(K-1)/2), its own-match flags (N, K) and the mean adjacent-token cosine (N,)
    """
    patch = backbone.patch_size
    rows = {k: [] for k in ("winner", "top", "dataset", "similarities", "patches", "token_cos", "own", "neighbor_cos")}
    for images, datasets in loader:
        images = images.to(device)
        grid = (images.shape[-2] // patch, images.shape[-1] // patch)
        out = backbone.forward_features(images)
        tokens = subtract_cls(out["x_norm_clstoken"], out["x_norm_patchtokens"]).float()
        match = bank(tokens, grid)
        top = match.activations.topk(TOP, dim=-1).indices
        winner = top[:, 0]
        b = torch.arange(len(winner), device=device)
        patches = match.patches[b, winner]  # (B, K)
        matched = F.normalize(tokens[b[:, None], patches], dim=-1)  # (B, K, D)
        protos = bank.normalized_prototypes().float()[winner]  # (B, K, D)
        sims = protos @ matched.transpose(1, 2)  # (B, K subprototypes, K matched tokens)
        normed = F.normalize(tokens, dim=-1).view(len(winner), *grid, -1)
        neighbor = torch.cat(
            [
                (normed[:, 1:] * normed[:, :-1]).sum(-1).flatten(1),
                (normed[:, :, 1:] * normed[:, :, :-1]).sum(-1).flatten(1),
            ],
            dim=1,
        )
        for k, v in {
            "winner": winner,
            "top": top,
            "dataset": datasets,
            "similarities": match.similarities[b, winner],
            "patches": patches,
            "token_cos": _pairwise_cos(matched),
            "own": sims.argmax(dim=-1) == torch.arange(sims.shape[1], device=device),
            "neighbor_cos": neighbor.mean(1),
        }.items():
            rows[k].append(v.cpu())
    collected = {k: torch.cat(v) for k, v in rows.items()}
    collected["grid_width"] = torch.tensor(grid[1])
    return collected


def _shortcut(winner: torch.Tensor, dataset: torch.Tensor) -> tuple[float, float]:
    # I(winner; dataset) in nats and the image-weighted majority-dataset share of each winner
    n_datasets = int(dataset.max()) + 1
    joint = torch.zeros(int(winner.max()) + 1, n_datasets, dtype=torch.long)
    joint.index_put_((winner, dataset), torch.ones_like(winner), accumulate=True)
    mutual_info = _entropy(joint.sum(1)) + _entropy(joint.sum(0)) - _entropy(joint.flatten())
    return mutual_info, float(joint.max(dim=1).values.sum() / len(winner))


def summarize(collected: dict, dataset_names: list[str], bank, seed: int = 0) -> dict:
    winner, dataset, n = collected["winner"], collected["dataset"], len(collected["winner"])
    gen = torch.Generator().manual_seed(seed)
    counts = torch.bincount(winner, minlength=bank.n_prototypes)
    order = torch.randperm(n, generator=gen)
    sizes = sorted({s for s in (500, 1000, 2000, 5000, n) if s <= n})
    report = {
        "n_images": n,
        "n_prototypes": bank.n_prototypes,
        "utilization": {
            "distinct_winners": int((counts > 0).sum()),
            "effective_winners": math.exp(_entropy(counts)),
            "in_any_top5": int(collected["top"].unique().numel()),
            "max_winner_share": float(counts.max() / n),
            "distinct_winners_in_first": {s: int(winner[order[:s]].unique().numel()) for s in sizes},
        },
        "per_dataset": {},
    }
    for d, name in enumerate(dataset_names):
        w = winner[dataset == d]
        if not len(w):
            continue
        c = torch.bincount(w, minlength=bank.n_prototypes)
        report["per_dataset"][name] = {
            "n_images": len(w),
            "distinct_winners": int((c > 0).sum()),
            "top10_share": float(c.topk(min(10, len(c))).values.sum() / len(w)),
        }
    mutual_info, purity = _shortcut(winner, dataset)
    shuffled = [_shortcut(winner, dataset[torch.randperm(n, generator=gen)]) for _ in range(N_SHUFFLES)]
    report["shortcut"] = {
        "mutual_information": mutual_info,
        "dataset_entropy": _entropy(torch.bincount(dataset)),
        "mutual_information_shuffled": sum(s[0] for s in shuffled) / N_SHUFFLES,
        "majority_dataset_purity": purity,
        "majority_dataset_purity_shuffled": sum(s[1] for s in shuffled) / N_SHUFFLES,
    }

    # offsets of subprototype k's patch from subprototype 0's, per prototype with enough wins
    width = int(collected["grid_width"])
    patches = collected["patches"]
    offsets = torch.stack([patches // width, patches % width], dim=-1)
    offsets = offsets[:, 1:] - offsets[:, :1]  # (N, K - 1, 2)
    consistency, weight = 0.0, 0
    for p in torch.nonzero(counts >= MIN_WINS_FOR_OFFSETS).flatten().tolist():
        o = offsets[winner == p]
        for k in range(o.shape[1]):
            top_count = Counter(map(tuple, o[:, k].tolist())).most_common(1)[0][1]
            consistency += top_count
            weight += len(o)
    stats = bank.statistics()
    report["subprototypes"] = {
        "bank_within_cos": float(stats["within_cos"]),
        "bank_closest_within_cos": float(stats["closest_within_cos"]),
        "winner_within_cos": float(_pairwise_cos(bank.normalized_prototypes().detach().cpu()[winner]).mean()),
        "matched_similarity": float(collected["similarities"].mean()),
        "matched_similarity_worst_subprototype": float(collected["similarities"].min(dim=-1).values.mean()),
        "matched_token_cos": float(collected["token_cos"].mean()),
        "adjacent_token_cos": float(collected["neighbor_cos"].mean()),
        "own_match_rate": float(collected["own"].float().mean()),
        "own_match_chance": 1 / bank.n_subprototypes,
        "offset_consistency": consistency / weight if weight else None,
        "offset_consistency_prototypes": int((counts >= MIN_WINS_FOR_OFFSETS).sum()),
    }
    return report


class _Labeled(torch.utils.data.Dataset):
    def __init__(self, dataset, index: int):
        self.dataset, self.index = dataset, index

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, i):
        return self.dataset[i]["image"], self.index


def _print(report: dict) -> None:
    u, s, sub = report["utilization"], report["shortcut"], report["subprototypes"]
    print(f"{report['n_images']} images, {report['n_prototypes']} prototypes")
    print(
        f"utilization: {u['distinct_winners']} distinct winners (effective {u['effective_winners']:.1f}), "
        f"{u['in_any_top5']} in any top-5, max share {u['max_winner_share']:.3f}"
    )
    print(f"  distinct winners in the first n images: {u['distinct_winners_in_first']}")
    for name, d in report["per_dataset"].items():
        print(f"  {name}: {d['n_images']} images, {d['distinct_winners']} winners, top-10 share {d['top10_share']:.2f}")
    print(
        f"shortcut: I(winner; dataset) {s['mutual_information']:.3f} of {s['dataset_entropy']:.3f} nats "
        f"(shuffled {s['mutual_information_shuffled']:.3f}), purity {s['majority_dataset_purity']:.2f} "
        f"(shuffled {s['majority_dataset_purity_shuffled']:.2f})"
    )
    print(
        f"subprototypes: within cos bank {sub['bank_within_cos']:.3f} (closest pair "
        f"{sub['bank_closest_within_cos']:.3f}), winners {sub['winner_within_cos']:.3f}; matched similarity "
        f"{sub['matched_similarity']:.3f} (worst subprototype {sub['matched_similarity_worst_subprototype']:.3f})"
    )
    print(
        f"  token cos matched {sub['matched_token_cos']:.3f}, adjacent {sub['adjacent_token_cos']:.3f}; own-match "
        f"rate {sub['own_match_rate']:.3f} (chance {sub['own_match_chance']:.3f}); offset consistency "
        f"{sub['offset_consistency']} over {sub['offset_consistency_prototypes']} prototypes"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--export", required=True, help="ProtoSSL export (dinov2/train/export_protossl.py)")
    parser.add_argument(
        "--dataset",
        action="append",
        required=True,
        metavar="NAME=PATH",
        help=f"dataset name ({', '.join(DATASETS)}) = full path to its root, repeated",
    )
    parser.add_argument("--split", default="train")
    parser.add_argument("--per-dataset", type=int, default=1500, help="images sampled from each dataset")
    parser.add_argument("--all-views", action="store_true", help="not only frontal views")
    parser.add_argument("--min-short-edge", type=int, default=PRETRAIN_MIN_SHORT_EDGE, help="0 keeps all sizes")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--chunk-size", type=int, default=256, help="prototypes matched at once")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", help="write the report as JSON here")
    args = parser.parse_args()

    backbone, bank, info = load_pretrained(args.export, chunk_size=args.chunk_size)
    backbone.to(args.device).eval()
    bank.to(args.device)
    pre = info["preprocessing"]
    transform = transforms.Compose(
        [
            transforms.Resize(pre["image_size"]),
            transforms.CenterCrop(pre["image_size"]),
            transforms.ToTensor(),
            transforms.Normalize(pre["mean"], pre["std"]),
        ]
    )
    names, parts = [], []
    gen = torch.Generator().manual_seed(args.seed)
    for spec in args.dataset:
        name, sep, path = spec.partition("=")
        if not sep or not path:
            parser.error(f"--dataset {spec}: expected NAME=PATH")
        dataset = make_dataset(
            name,
            dataset_path=path,
            split=args.split,
            views=None if args.all_views else PRETRAIN_VIEWS,
            min_short_edge=args.min_short_edge or None,
            transform=transform,
        )
        pick = torch.randperm(len(dataset), generator=gen)[: args.per_dataset].tolist()
        parts.append(Subset(_Labeled(dataset, len(names)), pick))
        names.append(name)
    loader = DataLoader(torch.utils.data.ConcatDataset(parts), batch_size=args.batch_size, num_workers=args.num_workers)
    report = summarize(collect(backbone, bank, loader, args.device), names, bank, seed=args.seed)
    report["export"] = args.export
    report["datasets"] = dict(spec.partition("=")[::2] for spec in args.dataset)
    report["meta"] = {"split": args.split, "per_dataset": args.per_dataset, "seed": args.seed}
    _print(report)
    if args.output:
        with open(args.output, "w") as f:
            json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
