"""Linear probe of frozen ProtoSSL backbones on the CheXpert+ CheXbert labels: how much the pretrained features
encode the findings, independent of the prototype bank.

Frontal CheXpert+ train images are split by patient into probe train / val / test; the author test set (202 images)
is too small to compare models and is only reported alongside. Each model's features are the final-norm CLS token and
the mean patch token of one center crop at the export's training size, cached per model under --features-dir. For each
feature set ("cls", "cls+mean") one logistic regression over all labels is fit on standardized features (L-BFGS, the
L2 weight picked from a grid by validation macro AUROC). Reported: test AUROC per label, macro over all labels and
over the 5 CheXpert competition labels, patient-bootstrap 95% intervals, and the paired bootstrap difference of each
model's macro AUROC to the first model's. Uncertain labels are left out (see ChexpertPlusDataset).

    python -m protossl_rad.tools.linear_probe --dataset-path <chexpertplus root> --features-dir <dir> \\
        --model control=<export.pth> --model init=<dinov2_vitb14_pretrain.pth> ... [--output report.json]

A --model that is a plain DINOv2 backbone state dict (not an export) gets the first export's ViT config and
preprocessing. --extract-only caches features without probing, e.g. to extract on several GPUs in parallel.
"""

import argparse
import json
import os

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import transforms

from protossl_rad.datasets.cxr import PRETRAIN_VIEWS, make_dataset
from protossl_rad.defines import UNKNOWN_LABEL
from protossl_rad.models import VisionTransformer, load_pretrained

FRACTIONS = {"train": 0.7, "val": 0.1, "test": 0.2}
COMPETITION_LABELS = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion"]
L2_GRID = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
FEATURE_SETS = ["cls", "cls+mean"]


def split_patients(source_ids: torch.Tensor, seed: int, fraction: float = 1.0) -> dict[str, torch.Tensor]:
    """
    image indices of the probe train / val / test parts, disjoint by patient. fraction < 1 keeps a random subset of
    the patients first (quick runs)
    """
    patients = source_ids.unique()
    gen = torch.Generator().manual_seed(seed)
    patients = patients[torch.randperm(len(patients), generator=gen)]
    patients = patients[: max(len(FRACTIONS), round(len(patients) * fraction))]
    parts, start = {}, 0
    for i, (name, share) in enumerate(FRACTIONS.items()):
        end = len(patients) if i == len(FRACTIONS) - 1 else start + round(len(patients) * share)
        parts[name] = torch.isin(source_ids, patients[start:end]).nonzero().squeeze(1)
        start = end
    return parts


def auroc(scores: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """
    (N, C) scores and (N, C) labels in {0, 1, UNKNOWN_LABEL} -> (C,) AUROC over the known labels (Mann-Whitney with
    tied scores sharing their average rank), nan for a label without both classes
    """
    out = torch.full((scores.shape[1],), float("nan"), dtype=torch.float64, device=scores.device)
    for c in range(scores.shape[1]):
        known = labels[:, c] != UNKNOWN_LABEL
        s, y = scores[known, c].double(), labels[known, c] == 1
        n_pos, n_neg = int(y.sum()), int((~y).sum())
        if n_pos == 0 or n_neg == 0:
            continue
        values, inverse, counts = torch.unique(s, return_inverse=True, return_counts=True)
        ends = counts.cumsum(0).double()
        ranks = (ends - (counts.double() - 1) / 2)[inverse]  # 1-based average ranks
        out[c] = (ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    return out


def _masked_bce(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    # mean over labels of the mean BCE over each label's known entries, so rare labels aren't drowned out
    known = (labels != UNKNOWN_LABEL).float()
    bce = F.binary_cross_entropy_with_logits(logits, labels.clamp(min=0).float(), weight=known, reduction="none")
    return (bce.sum(0) / known.sum(0).clamp(min=1)).mean()


def fit_probe(x: torch.Tensor, labels: torch.Tensor, l2: float, max_iter: int = 500) -> tuple[torch.Tensor, ...]:
    """
    (N, D) standardized features, (N, C) labels -> weight (D, C), bias (C,) of the L2-regularized logistic
    regression (convex, so full-batch L-BFGS from zero converges to the same optimum every time)
    """
    w = torch.zeros(x.shape[1], labels.shape[1], device=x.device, requires_grad=True)
    b = torch.zeros(labels.shape[1], device=x.device, requires_grad=True)
    opt = torch.optim.LBFGS(
        [w, b], lr=1, max_iter=max_iter, history_size=20, tolerance_grad=1e-6, line_search_fn="strong_wolfe"
    )

    def closure():
        opt.zero_grad()
        loss = _masked_bce(x @ w + b, labels) + l2 / 2 * w.pow(2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach(), b.detach()


def _patient_index(source_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # CSR layout of images by patient: (image order sorted by patient, start, count) per patient
    order = source_ids.argsort(stable=True)
    _, counts = torch.unique_consecutive(source_ids[order], return_counts=True)
    starts = counts.cumsum(0) - counts
    return order, starts, counts


def patient_resample(order, starts, counts, pick: torch.Tensor) -> torch.Tensor:
    # image indices of the picked patients (with repeats), from the `_patient_index` layout
    n = counts[pick]
    offsets = torch.arange(int(n.sum()), device=pick.device) - (n.cumsum(0) - n).repeat_interleave(n)
    return order[starts[pick].repeat_interleave(n) + offsets]


def bootstrap_auroc(
    scores: dict[str, torch.Tensor],
    labels: torch.Tensor,
    source_ids: torch.Tensor,
    label_names: list[str],
    n_boot: int,
    seed: int,
    device: str = "cpu",
) -> dict[str, torch.Tensor]:
    """
    patient-level bootstrap over the same resamples for every model: name -> (n_boot, 2) macro AUROC over all labels
    and over the competition labels
    """
    scores = {name: s.to(device) for name, s in scores.items()}
    labels = labels.to(device)
    order, starts, counts = (t.to(device) for t in _patient_index(source_ids))
    competition = [label_names.index(c) for c in COMPETITION_LABELS if c in label_names]
    gen = torch.Generator().manual_seed(seed)
    out = {name: torch.empty(n_boot, 2, dtype=torch.float64) for name in scores}
    for i in range(n_boot):
        pick = torch.randint(len(starts), (len(starts),), generator=gen).to(device)
        idx = patient_resample(order, starts, counts, pick)
        for name, s in scores.items():
            a = auroc(s[idx], labels[idx]).cpu()
            out[name][i, 0] = a.nanmean()
            out[name][i, 1] = a[competition].nanmean() if competition else float("nan")
    return out


def _interval(x: torch.Tensor) -> list[float]:
    q = torch.quantile(x[~x.isnan()], torch.tensor([0.025, 0.975], dtype=x.dtype))
    return [float(q[0]), float(q[1])]


def probe(
    features: dict[str, dict[str, torch.Tensor]],
    labels: dict[str, torch.Tensor],
    test_source_ids: torch.Tensor,
    label_names: list[str],
    n_boot: int = 1000,
    seed: int = 0,
    device: str = "cpu",
) -> dict:
    """
    features: model -> part ("train", "val", "test", optionally "author_test") -> (N, D); labels: part -> (N, C).
    the report for one feature set, models in the given order (the first is the paired-difference reference)
    """
    competition = [label_names.index(c) for c in COMPETITION_LABELS if c in label_names]
    results, test_scores = {}, {}
    for name, parts in features.items():
        x_train = parts["train"].float().to(device)
        mean, std = x_train.mean(0), x_train.std(0).clamp(min=1e-6)
        z = {p: ((x.float().to(device) - mean) / std) for p, x in parts.items()}
        y = {p: v.to(device) for p, v in labels.items()}
        val_by_l2, fits = {}, {}
        for l2 in L2_GRID:
            fits[l2] = fit_probe(z["train"], y["train"], l2)
            w, b = fits[l2]
            val_by_l2[l2] = float(auroc((z["val"] @ w + b).cpu(), labels["val"]).nanmean())
        best = max(val_by_l2, key=val_by_l2.get)
        w, b = fits[best]
        test_scores[name] = (z["test"] @ w + b).cpu()
        per_label = auroc(test_scores[name], labels["test"])
        results[name] = {
            "l2": best,
            "val_macro_auroc_by_l2": {str(k): v for k, v in val_by_l2.items()},
            "test_auroc": {label: float(a) for label, a in zip(label_names, per_label)},
            "test_macro_auroc": float(per_label.nanmean()),
            "test_competition_auroc": float(per_label[competition].nanmean()) if competition else None,
        }
        if "author_test" in z:
            a = auroc((z["author_test"] @ w + b).cpu(), labels["author_test"])
            results[name]["author_test_macro_auroc"] = float(a.nanmean())
            results[name]["author_test_competition_auroc"] = float(a[competition].nanmean()) if competition else None
    boot = bootstrap_auroc(test_scores, labels["test"], test_source_ids, label_names, n_boot, seed, device)
    reference = next(iter(features))
    for name in features:
        results[name]["test_macro_auroc_ci"] = _interval(boot[name][:, 0])
        results[name]["test_competition_auroc_ci"] = _interval(boot[name][:, 1])
        if name != reference:
            diff = boot[name] - boot[reference]
            results[name][f"diff_vs_{reference}"] = {
                "macro_auroc": results[name]["test_macro_auroc"] - results[reference]["test_macro_auroc"],
                "macro_auroc_ci": _interval(diff[:, 0]),
                "competition_auroc_ci": _interval(diff[:, 1]),
            }
    return results


def load_backbone(path: str, reference: dict | None) -> tuple[VisionTransformer, dict]:
    # an export, or a plain DINOv2 backbone state dict given the ViT config + preprocessing of a reference export
    try:
        backbone, _, info = load_pretrained(path)
        return backbone, info
    except ValueError:
        if reference is None:
            raise ValueError(f"{path} is not an export and no export was given to take its ViT config from") from None
    backbone = VisionTransformer(**reference["vit"])
    backbone.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    return backbone, reference


@torch.no_grad()
def extract(backbone: VisionTransformer, loader: DataLoader, device: str) -> torch.Tensor:
    # (N, 2D) float16: final-norm CLS token | mean final-norm patch token
    rows = []
    for batch in loader:
        with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16):
            out = backbone.forward_features(batch["image"].to(device, non_blocking=True))
        cls, patches = out["x_norm_clstoken"].float(), out["x_norm_patchtokens"].float()
        rows.append(torch.cat([cls, patches.mean(1)], dim=1).half().cpu())
    return torch.cat(rows)


def _ids(dataset, attr: str) -> torch.Tensor:
    # per-image sample_ids / source_ids of a dataset or a Subset of one
    if isinstance(dataset, Subset):
        return getattr(dataset.dataset, attr)[dataset.indices]
    return getattr(dataset, attr)


def _fingerprint(path: str) -> str:
    return f"{os.path.realpath(path)}:{os.path.getsize(path)}:{os.path.getmtime(path)}"


def cached_features(
    name: str,
    path: str,
    reference: dict | None,
    datasets: dict,
    features_dir: str,
    args: argparse.Namespace,
) -> dict[str, torch.Tensor]:
    """
    part -> (N, 2D) features of one model, read from features_dir when the model file and images are unchanged
    """
    cache = os.path.join(features_dir, f"{name}.pt")
    key = {
        "model": _fingerprint(path),
        "sample_ids": {p: _ids(d, "sample_ids") for p, d in datasets.items()},
    }
    if os.path.exists(cache):
        saved = torch.load(cache, map_location="cpu", weights_only=True)
        if saved["model"] == key["model"] and saved["sample_ids"].keys() == key["sample_ids"].keys() and all(
            torch.equal(saved["sample_ids"][p], key["sample_ids"][p]) for p in key["sample_ids"]
        ):
            print(f"{name}: features from {cache}")
            return saved["features"]
    backbone, info = load_backbone(path, reference)
    backbone.to(args.device).eval()
    pre = info["preprocessing"]
    transform = transforms.Compose(
        [
            transforms.Resize(pre["image_size"]),
            transforms.CenterCrop(pre["image_size"]),
            transforms.ToTensor(),
            transforms.Normalize(pre["mean"], pre["std"]),
        ]
    )
    features = {}
    for part, dataset in datasets.items():
        base = dataset.dataset if isinstance(dataset, Subset) else dataset
        base.transform = transform
        loader = DataLoader(
            dataset, batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=True, persistent_workers=False
        )
        print(f"{name}: extracting {part} ({len(dataset)} images)")
        features[part] = extract(backbone, loader, args.device)
    os.makedirs(features_dir, exist_ok=True)
    tmp = f"{cache}.{os.getpid()}.tmp"
    torch.save({**key, "features": features}, tmp)
    os.replace(tmp, cache)
    return features


def _feature_set(x: torch.Tensor, kind: str) -> torch.Tensor:
    return x[:, : x.shape[1] // 2] if kind == "cls" else x


def _print(report: dict) -> None:
    s = report["split"]
    print(
        "probe split (images / patients): "
        + ", ".join(f"{p} {v['images']} / {v['patients']}" for p, v in s.items())
    )
    for kind, results in report["results"].items():
        print(f"\n{kind}: test macro AUROC [95% CI] | competition-5 | l2 | diff vs first [95% CI] | author test")
        for name, r in results.items():
            diff = next((v for k, v in r.items() if k.startswith("diff_vs_")), None)
            d = "-"
            if diff:
                lo, hi = diff["macro_auroc_ci"]
                d = f"{diff['macro_auroc']:+.4f} [{lo:+.4f}, {hi:+.4f}]"
            ci, cci = r["test_macro_auroc_ci"], r["test_competition_auroc_ci"]
            print(
                f"  {name:24} {r['test_macro_auroc']:.4f} [{ci[0]:.4f}, {ci[1]:.4f}] | "
                f"{r['test_competition_auroc']:.4f} [{cci[0]:.4f}, {cci[1]:.4f}] | {r['l2']:g} | {d} | "
                f"{r.get('author_test_macro_auroc', float('nan')):.4f}"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-path", required=True, help="full path to the CheXpert+ root")
    parser.add_argument(
        "--model", action="append", required=True, metavar="NAME=PATH", help="export or DINOv2 state dict, repeated"
    )
    parser.add_argument("--features-dir", required=True, help="per-model feature cache")
    parser.add_argument("--extract-only", action="store_true")
    parser.add_argument("--patient-fraction", type=float, default=1.0, help="share of train patients used")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", help="write the report as JSON here")
    args = parser.parse_args()

    models = {}
    for spec in args.model:
        name, sep, path = spec.partition("=")
        if not sep or not path or name in models:
            parser.error(f"--model {spec}: expected a new NAME=PATH")
        models[name] = path
    reference = None
    for path in models.values():
        try:
            reference = load_pretrained(path)[2]
            break
        except ValueError:
            continue

    common = dict(dataset_path=args.dataset_path, views=PRETRAIN_VIEWS, with_labels=True)
    train = make_dataset("chexpertplus", split="train", **common)
    author_test = make_dataset("chexpertplus", split="test", **common)
    parts = split_patients(train.source_ids, args.seed, args.patient_fraction)
    datasets = {p: Subset(train, idx.tolist()) for p, idx in parts.items()}
    datasets["author_test"] = author_test
    labels = {p: train.labels[idx] for p, idx in parts.items()}
    labels["author_test"] = author_test.labels

    features = {
        name: cached_features(name, path, reference, datasets, args.features_dir, args) for name, path in models.items()
    }
    if args.extract_only:
        return
    report = {
        "split": {
            p: {"images": len(d), "patients": int(_ids(d, "source_ids").unique().numel())} for p, d in datasets.items()
        },
        "labels": train.label_names,
        "prevalence": {
            p: {
                label: float((y[:, c] == 1).sum() / (y[:, c] != UNKNOWN_LABEL).sum())
                for c, label in enumerate(train.label_names)
            }
            for p, y in labels.items()
        },
        "models": models,
        "results": {
            kind: probe(
                {name: {p: _feature_set(x, kind) for p, x in f.items()} for name, f in features.items()},
                labels,
                train.source_ids[parts["test"]],
                train.label_names,
                n_boot=args.bootstrap,
                seed=args.seed,
                device=args.device,
            )
            for kind in FEATURE_SETS
        },
        "meta": {
            "seed": args.seed,
            "patient_fraction": args.patient_fraction,
            "fractions": FRACTIONS,
            "l2_grid": L2_GRID,
        },
    }
    _print(report)
    if args.output:
        with open(args.output, "w") as f:
            json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
