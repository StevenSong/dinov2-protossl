"""Linear probe of frozen ProtoSSL models on CheXpert findings: how much the pretrained backbone features, and the
prototype activations on top of them, encode the findings.

The probes are fit on CheXpert+ CheXbert labels (from the report impressions; uncertain labels are left out, see
ChexpertPlusDataset): frontal CheXpert+ train images are split by patient into probe train / val / test, the L2
weight is picked by val macro AUROC. Report labels also follow reporting habits and clinical context, so with
--chexpert-path the probes are also scored on the radiologist image labels of the original CheXpert validation
(majority of 3) and test (majority of 5) sets, frontal images only. Scored parts:
    test           CheXpert+ held-out patients, report labels
    author_test    CheXpert+ test (= the CheXpert validation patients, 202 images), report labels
    chexpert_val   the same patients' CheXpert validation images, radiologist image labels
    chexpert_test  CheXpert test (500 patients not in CheXpert+), radiologist image labels
The image-labeled sets are small (some labels have < 10 positives), so per-label numbers there are noisy.

Features of one center crop at the export's training size, cached per model and part under --features-dir:
    cls         final-norm CLS token
    cls+mean    CLS | mean final-norm patch token
    prototypes  the bank's image-level activations (greedy-matched, mean over subprototypes) on the CLS-subtracted
                patch tokens, as in training. exports only: a plain backbone has no bank
For each feature set one logistic regression over all labels is fit on standardized features (L-BFGS). Reported per
scored part: AUROC per label, macro over all labels and over the 5 CheXpert competition labels, patient-bootstrap
95% intervals, and the paired bootstrap difference to the first model with that feature set.

    python -m protossl_rad.tools.linear_probe --dataset-path <chexpertplus root> --features-dir <dir> \\
        [--chexpert-path <CheXpert val/test root, e.g. the CheXlocalize copy>] \\
        --model control=<export.pth> --model init=<dinov2_vitb14_pretrain.pth> ... [--output report.json]

A --model that is a plain DINOv2 backbone state dict (not an export) gets the first export's ViT config and
preprocessing. --extract-only caches features without probing, e.g. to extract on several GPUs in parallel.
--feature-sets limits what is extracted and probed (e.g. cls cls+mean reuses backbone-only caches).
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
from protossl_rad.models import EXPORT_FORMAT, VisionTransformer, load_pretrained
from protossl_rad.prototypes import PrototypeBank, subtract_cls

FRACTIONS = {"train": 0.7, "val": 0.1, "test": 0.2}
COMPETITION_LABELS = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion"]
L2_GRID = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
# feature set -> the extracted features it is read from
FEATURE_SETS = {"cls": "backbone", "cls+mean": "backbone", "prototypes": "prototypes"}
# parts the probe is fit (train) and tuned (val) on, every other part is scored
FIT_PARTS = ("train", "val")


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
    source_ids: dict[str, torch.Tensor],
    label_names: list[str],
    n_boot: int = 1000,
    seed: int = 0,
    device: str = "cpu",
) -> dict:
    """
    features: model -> part -> (N, D), with "train" and "val" plus the parts to score; labels: part -> (N, C);
    source_ids: scored part -> (N,) patients. the report for one feature set, models in the given order (the first is
    the paired-difference reference)
    """
    competition = [label_names.index(c) for c in COMPETITION_LABELS if c in label_names]
    scored = [p for p in next(iter(features.values())) if p not in FIT_PARTS]
    results, scores = {}, {p: {} for p in scored}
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
        results[name] = {"l2": best, "val_macro_auroc_by_l2": {str(k): v for k, v in val_by_l2.items()}, "parts": {}}
        for p in scored:
            scores[p][name] = (z[p] @ w + b).cpu()
            per_label = auroc(scores[p][name], labels[p])
            results[name]["parts"][p] = {
                "auroc": {label: float(a) for label, a in zip(label_names, per_label)},
                "macro_auroc": float(per_label.nanmean()),
                "competition_auroc": float(per_label[competition].nanmean()) if competition else None,
            }
    reference = next(iter(features))
    for p in scored:
        boot = bootstrap_auroc(scores[p], labels[p], source_ids[p], label_names, n_boot, seed, device)
        for name in features:
            r = results[name]["parts"][p]
            r["macro_auroc_ci"] = _interval(boot[name][:, 0])
            r["competition_auroc_ci"] = _interval(boot[name][:, 1])
            if name != reference:
                diff = boot[name] - boot[reference]
                r[f"diff_vs_{reference}"] = {
                    "macro_auroc": r["macro_auroc"] - results[reference]["parts"][p]["macro_auroc"],
                    "macro_auroc_ci": _interval(diff[:, 0]),
                    "competition_auroc_ci": _interval(diff[:, 1]),
                }
    return results


def load_model(
    path: str, reference: dict | None, chunk_size: int | None = None
) -> tuple[VisionTransformer, PrototypeBank | None, dict]:
    # an export (backbone + bank), or a plain DINOv2 backbone state dict (no bank) given the ViT config +
    # preprocessing of a reference export
    try:
        return load_pretrained(path, chunk_size=chunk_size)
    except ValueError:
        if reference is None:
            raise ValueError(f"{path} is not an export and no export was given to take its ViT config from") from None
    backbone = VisionTransformer(**reference["vit"])
    backbone.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    return backbone, None, reference


def is_export(path: str) -> bool:
    # without reading the weights (mmap), for the zip files torch.save writes
    try:
        obj = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except RuntimeError:
        obj = torch.load(path, map_location="cpu", weights_only=True)
    return isinstance(obj, dict) and obj.get("format") == EXPORT_FORMAT


@torch.no_grad()
def extract(
    backbone: VisionTransformer, bank: PrototypeBank | None, loader: DataLoader, device: str
) -> dict[str, torch.Tensor]:
    """
    "backbone": (N, 2D) float16 final-norm CLS token | mean final-norm patch token; with a bank also "prototypes":
    (N, P) float32 image-level activations on the CLS-subtracted patch tokens (matched in float32, as in
    prototype_usage, from the bfloat16 backbone's tokens)
    """
    rows = {"backbone": []} | ({"prototypes": []} if bank is not None else {})
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16):
            out = backbone.forward_features(images)
        cls, patches = out["x_norm_clstoken"].float(), out["x_norm_patchtokens"].float()
        rows["backbone"].append(torch.cat([cls, patches.mean(1)], dim=1).half().cpu())
        if bank is not None:
            grid = (images.shape[-2] // backbone.patch_size, images.shape[-1] // backbone.patch_size)
            rows["prototypes"].append(bank(subtract_cls(cls, patches), grid).activations.float().cpu())
    return {kind: torch.cat(v) for kind, v in rows.items()}


def _ids(dataset, attr: str) -> torch.Tensor:
    # per-image sample_ids / source_ids of a dataset or a Subset of one
    if isinstance(dataset, Subset):
        return getattr(dataset.dataset, attr)[dataset.indices]
    return getattr(dataset, attr)


def _fingerprint(path: str) -> str:
    return f"{os.path.realpath(path)}:{os.path.getsize(path)}:{os.path.getmtime(path)}"


def _read_cache(cache: str, fingerprint: str) -> dict[str, dict]:
    # part -> {"sample_ids", "features": kind -> tensor} of a cache file of this model file, else empty
    if not os.path.exists(cache):
        return {}
    saved = torch.load(cache, map_location="cpu", weights_only=True)
    if saved["model"] != fingerprint:
        return {}
    if "parts" not in saved:  # written before per-part entries: backbone features only
        return {
            p: {"sample_ids": saved["sample_ids"][p], "features": {"backbone": x}} for p, x in saved["features"].items()
        }
    return saved["parts"]


def cached_features(
    name: str,
    path: str,
    reference: dict | None,
    datasets: dict,
    kinds: set[str],
    features_dir: str,
    args: argparse.Namespace,
) -> dict[str, dict[str, torch.Tensor]]:
    """
    part -> kind -> features of one model, for the given kinds this model has ("prototypes" only for an export).
    a part is read from features_dir when the model file and the part's images are unchanged and it has those kinds,
    the others are extracted and added to the cache
    """
    cache = os.path.join(features_dir, f"{name}.pt")
    fingerprint = _fingerprint(path)
    if not is_export(path):
        kinds = kinds - {"prototypes"}
    entries = _read_cache(cache, fingerprint)
    sample_ids = {p: _ids(d, "sample_ids") for p, d in datasets.items()}
    missing = [
        p
        for p in datasets
        if p not in entries
        or not torch.equal(entries[p]["sample_ids"], sample_ids[p])
        or not kinds <= entries[p]["features"].keys()
    ]
    cached = [p for p in datasets if p not in missing]
    if cached:
        print(f"{name}: {', '.join(cached)} features from {cache}")
    if missing:
        backbone, bank, info = load_model(path, reference, args.chunk_size)
        backbone.to(args.device).eval()
        if bank is not None and "prototypes" in kinds:
            bank.to(args.device)
        else:
            bank = None
        pre = info["preprocessing"]
        transform = transforms.Compose(
            [
                transforms.Resize(pre["image_size"]),
                transforms.CenterCrop(pre["image_size"]),
                transforms.ToTensor(),
                transforms.Normalize(pre["mean"], pre["std"]),
            ]
        )
        for part in missing:
            dataset = datasets[part]
            base = dataset.dataset if isinstance(dataset, Subset) else dataset
            base.transform = transform
            loader = DataLoader(
                dataset,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                pin_memory=True,
                persistent_workers=False,
            )
            print(f"{name}: extracting {part} ({len(dataset)} images, {', '.join(sorted(kinds))})")
            entries[part] = {"sample_ids": sample_ids[part], "features": extract(backbone, bank, loader, args.device)}
        os.makedirs(features_dir, exist_ok=True)
        tmp = f"{cache}.{os.getpid()}.tmp"
        torch.save({"model": fingerprint, "parts": entries}, tmp)
        os.replace(tmp, cache)
    return {p: {k: entries[p]["features"][k] for k in kinds} for p in datasets}


def _feature_set(features: dict[str, torch.Tensor], kind: str) -> torch.Tensor | None:
    # one part's features of a feature set, None when the model doesn't have it (prototypes of a plain backbone)
    x = features.get(FEATURE_SETS[kind])
    if x is None or kind != "cls":
        return x
    return x[:, : x.shape[1] // 2]


PART_DESCRIPTIONS = {
    "test": "CheXpert+ held-out patients, report labels",
    "author_test": "CheXpert+ test = CheXpert validation patients, report labels",
    "chexpert_val": "CheXpert validation, radiologist image labels",
    "chexpert_test": "CheXpert test, radiologist image labels",
}


def _ci(x: list[float], signed: bool = False) -> str:
    f = "+.4f" if signed else ".4f"
    return f"[{x[0]:{f}}, {x[1]:{f}}]"


def _print(report: dict) -> None:
    s = report["split"]
    print("parts (images / patients): " + ", ".join(f"{p} {v['images']} / {v['patients']}" for p, v in s.items()))
    for kind, results in report["results"].items():
        print(f"\n{kind}: macro AUROC [95% CI] | competition-5 [95% CI] | diff vs first [95% CI]")
        print("  l2: " + ", ".join(f"{name} {r['l2']:g}" for name, r in results.items()))
        for part in next(iter(results.values()))["parts"]:
            print(f"  {part} ({PART_DESCRIPTIONS.get(part, part)})")
            for name, r in results.items():
                r = r["parts"][part]
                diff = next((v for k, v in r.items() if k.startswith("diff_vs_")), None)
                d = f"{diff['macro_auroc']:+.4f} {_ci(diff['macro_auroc_ci'], signed=True)}" if diff else "-"
                print(
                    f"    {name:24} {r['macro_auroc']:.4f} {_ci(r['macro_auroc_ci'])} | "
                    f"{r['competition_auroc']:.4f} {_ci(r['competition_auroc_ci'])} | {d}"
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-path", required=True, help="full path to the CheXpert+ root")
    parser.add_argument(
        "--chexpert-path",
        help="full path to the radiologist-labeled CheXpert val/test root (val/, test/, {val,test}_labels.csv)",
    )
    parser.add_argument(
        "--model", action="append", required=True, metavar="NAME=PATH", help="export or DINOv2 state dict, repeated"
    )
    parser.add_argument("--features-dir", required=True, help="per-model feature cache")
    parser.add_argument(
        "--feature-sets", nargs="+", choices=list(FEATURE_SETS), default=list(FEATURE_SETS), help="default: all"
    )
    parser.add_argument("--extract-only", action="store_true")
    parser.add_argument("--patient-fraction", type=float, default=1.0, help="share of train patients used")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--chunk-size", type=int, default=256, help="prototypes matched at once")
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
    source_ids = {"test": train.source_ids[parts["test"]], "author_test": author_test.source_ids}
    if args.chexpert_path:
        for split in ("val", "test"):
            # read from source: no image cache is needed for ~700 images, and reading applies the same
            # preprocessing (8-bit grayscale, short edge downsampled to the cache size) as the cache
            d = make_dataset(
                "chexpert", dataset_path=args.chexpert_path, split=split, views=PRETRAIN_VIEWS, use_cache=False
            )
            assert d.label_names == train.label_names, (d.label_names, train.label_names)
            datasets[f"chexpert_{split}"], labels[f"chexpert_{split}"] = d, d.labels
            source_ids[f"chexpert_{split}"] = d.source_ids

    kinds = {FEATURE_SETS[k] for k in args.feature_sets}
    features = {
        name: cached_features(name, path, reference, datasets, kinds, args.features_dir, args)
        for name, path in models.items()
    }
    if args.extract_only:
        return
    results = {}
    for kind in args.feature_sets:
        # models without this feature set (prototypes of a plain backbone) are left out of it
        sets = {name: {p: _feature_set(x, kind) for p, x in f.items()} for name, f in features.items()}
        sets = {name: parts_ for name, parts_ in sets.items() if parts_["train"] is not None}
        if sets:
            results[kind] = probe(
                sets,
                labels,
                source_ids,
                train.label_names,
                n_boot=args.bootstrap,
                seed=args.seed,
                device=args.device,
            )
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
        "positives": {
            p: {label: int((y[:, c] == 1).sum()) for c, label in enumerate(train.label_names)}
            for p, y in labels.items()
        },
        "models": models,
        "results": results,
        "meta": {
            "seed": args.seed,
            "patient_fraction": args.patient_fraction,
            "fractions": FRACTIONS,
            "l2_grid": L2_GRID,
            "feature_sets": args.feature_sets,
            "chexpert_path": args.chexpert_path,
        },
    }
    _print(report)
    if args.output:
        with open(args.output, "w") as f:
            json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
