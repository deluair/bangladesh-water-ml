"""Fine-tune the robust Sen1Floods11 U-Nets on Bangladesh chips using a 2-fold grouped split.

Each chip is scored once by a model that never saw its Sentinel-2 tile (SPLIT=tile) or acquisition
date (SPLIT=date). Supports INIT=s1f11 (robust Sen1Floods11 checkpoints) or INIT=imagenet.
"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd
import rasterio
import torch
import torch.nn.functional as F
from scipy.ndimage import uniform_filter
from skimage.filters import threshold_otsu

MU = np.array([-11.188685, -17.898247], dtype="float32")
SD = np.array([6.83887, 6.5755134], dtype="float32")
SEEDS = (20260927, 1, 2)


def select_device() -> str:
    """Pick CUDA, Apple MPS, or CPU automatically."""
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_kept_frame(qc_csv: str = "qc_decisions.csv", dedupe_csv: str | None = None) -> pd.DataFrame:
    """Load QC-kept chips and drop ESA reprocessed duplicates when dedupe_dropped.csv exists."""
    q = pd.read_csv(qc_csv)
    q = q[q.decision == "keep"].reset_index(drop=True)
    dd_path = dedupe_csv or os.path.join(os.path.dirname(qc_csv) or ".", "dedupe_dropped.csv")
    if os.path.exists(dd_path):
        dropped = set(pd.read_csv(dd_path).id)
        q = q[~q.id.isin(dropped)].reset_index(drop=True)
    return q


def extract_group_key(ids: pd.Series, split: str = "tile") -> pd.Series:
    """Extract Sentinel-2 MGRS tile code or YYYYMMDD acquisition date from chip IDs."""
    s = ids.astype(str)
    if split == "date":
        extracted = s.str.extract(r"^BD_(\d{8})_")[0]
    elif split == "tile":
        extracted = s.str.extract(r"_(T\d\d[A-Z]{3})_")[0]
    else:
        raise ValueError(f"Unsupported SPLIT={split!r}; expected 'tile' or 'date'")
    if extracted.isna().any():
        bad = s[extracted.isna()].tolist()[:5]
        raise ValueError(f"Failed to extract {split!r} group key from chip IDs: {bad}")
    return extracted


def assign_greedy_folds(groups: pd.Series, n_folds: int = 2) -> pd.Series:
    """Deterministically assign each group to the least-loaded fold in descending size order."""
    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}")
    if groups.isna().any():
        raise ValueError("groups contains NaN values")
    raw_counts = groups.value_counts()
    if len(raw_counts) < n_folds:
        raise ValueError(f"Need at least {n_folds} distinct groups, got {len(raw_counts)}")
    ordered = sorted(raw_counts.items(), key=lambda kv: (-int(kv[1]), str(kv[0])))
    fold_map: dict[str, int] = {}
    loads = [0] * n_folds
    for key, n in ordered:
        k = int(np.argmin(loads))
        fold_map[key] = k
        loads[k] += int(n)
    return groups.map(fold_map)


def read_tif(path: str) -> np.ndarray:
    with rasterio.open(path) as ds:
        return ds.read()


def preprocess_s1(arr: np.ndarray) -> np.ndarray:
    """Clip finite Sentinel-1 VV/VH dB values to [-50, 5] and map non-finite values to -50.0."""
    a = np.asarray(arr, dtype="float32")
    return np.where(np.isfinite(a), np.clip(a, -50.0, 5.0), -50.0).astype("float32")


def normalize_s1(x: np.ndarray) -> np.ndarray:
    return (x - MU[:, None, None]) / SD[:, None, None]


def augment_chip(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Apply radiometric shift/contrast, optional 3x3 linear-power smoothing, and dihedral flips."""
    med = np.median(x, axis=(1, 2), keepdims=True)
    x = (x - med) * np.random.uniform(0.75, 1.25, (2, 1, 1)) + med + np.random.uniform(-5, 5, (2, 1, 1))
    if np.random.rand() < 0.3:
        x = 10 * np.log10(np.maximum(uniform_filter(10 ** (x / 10), (1, 3, 3)), 1e-6))
    k = np.random.randint(4)
    x, y = np.rot90(x, k, (1, 2)), np.rot90(y, k)
    if np.random.rand() < 0.5:
        x, y = x[:, :, ::-1], y[:, ::-1]
    return x.astype("float32").copy(), y.copy()


def loss_fn(lg: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Masked binary cross-entropy plus soft Dice loss, ignoring pixels with label < 0."""
    m = (y >= 0).float()
    t = (y == 1).float()
    lg = lg[:, 0]
    bce = (F.binary_cross_entropy_with_logits(lg, t, reduction="none") * m).sum() / m.sum().clamp(min=1)
    p = torch.sigmoid(lg) * m
    dice = 1 - (2 * (p * t).sum() + 1) / (p.sum() + (t * m).sum() + 1)
    return bce + dice


def load_state_dict_safe(weights_path: str):
    try:
        return torch.load(weights_path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(weights_path, map_location="cpu")


def compute_otsu_pooled_iou(xs: np.ndarray, ys: np.ndarray) -> float:
    """Compute pooled Otsu baseline IoU over finite VV pixels (> -50 dB, label >= 0)."""
    if len(xs) != len(ys):
        raise ValueError(f"Mismatched sample counts: {len(xs)} vs {len(ys)}")
    oi = ou = 0
    for i in range(len(xs)):
        x, y = xs[i][0], ys[i]
        v = (y >= 0) & np.isfinite(x) & (x > -50.0)
        t = y == 1
        vals = x[v]
        if vals.size == 0:
            continue
        th = float(threshold_otsu(vals)) if np.unique(vals).size >= 2 else -18.0
        po = (x < th) & v
        oi += int((po & t & v).sum())
        ou += int(((po | t) & v).sum())
    return oi / ou if ou else float("nan")


def validate_init(init: str) -> str:
    """Validate encoder initialisation selector ('s1f11' or 'imagenet')."""
    if init not in ("s1f11", "imagenet"):
        raise ValueError(f"Unsupported INIT={init!r}; expected 's1f11' or 'imagenet'")
    return init


def main() -> None:
    import segmentation_models_pytorch as smp

    dev = select_device()
    split = os.environ.get("SPLIT", "tile")
    init = validate_init(os.environ.get("INIT", "s1f11"))
    weights_dir = os.environ.get("WEIGHTS", "../models")
    data_dir = os.environ.get("DATA_DIR", ".")

    q = load_kept_frame(os.path.join(data_dir, "qc_decisions.csv"))
    if q.empty:
        raise ValueError(f"No QC-kept chips found in {data_dir}")
    q["group"] = extract_group_key(q.id, split)
    q["fold"] = assign_greedy_folds(q["group"], n_folds=2)
    n_groups = int(q["group"].nunique())
    print(
        "split",
        split,
        "init",
        init,
        "device",
        dev,
        "| groups",
        n_groups,
        "| chips per fold",
        q.fold.value_counts().sort_index().tolist(),
    )

    chips_dir = os.path.join(data_dir, "chips")
    xs = np.stack([preprocess_s1(read_tif(os.path.join(chips_dir, f"{i}_S1.tif"))) for i in q.id])
    ys = np.stack([read_tif(os.path.join(chips_dir, f"{i}_Label.tif"))[0].astype("int64") for i in q.id])

    def predict(model, idx):
        model.eval()
        out = []
        with torch.no_grad():
            for i in idx:
                out.append((model(torch.from_numpy(normalize_s1(xs[i])[None]).to(dev))[0, 0] > 0).cpu().numpy())
        return out

    rows = []
    for seed in SEEDS:
        for f in (0, 1):
            torch.manual_seed(seed)
            np.random.seed(seed)
            tr, te = np.where(q.fold != f)[0], np.where(q.fold == f)[0]
            if init == "imagenet":
                m = smp.Unet("resnet34", encoder_weights="imagenet", in_channels=2, classes=1).to(dev)
            else:
                m = smp.Unet("resnet34", encoder_weights=None, in_channels=2, classes=1)
                m.load_state_dict(load_state_dict_safe(os.path.join(weights_dir, f"unet_s1_water_robust_s{seed}.pt")))
                m.to(dev)
            opt = torch.optim.AdamW(m.parameters(), 1e-4, weight_decay=1e-4)
            t0 = time.time()
            for _ep in range(25):
                m.train()
                perm = np.random.permutation(tr)
                for b in range(0, len(perm), 4):
                    xb, yb = zip(*[augment_chip(xs[i], ys[i]) for i in perm[b : b + 4]])
                    loss = loss_fn(
                        m(torch.from_numpy(normalize_s1(np.stack(xb))).to(dev)),
                        torch.from_numpy(np.stack(yb)).to(dev),
                    )
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            for i, p in zip(te, predict(m, te)):
                y = ys[i]
                v = y >= 0
                t = y == 1
                rows.append(
                    {
                        "seed": seed,
                        "fold": f,
                        "id": q.id[i],
                        "I": int((p & t & v).sum()),
                        "U": int(((p | t) & v).sum()),
                    }
                )
            print(f"seed {seed} fold {f}: trained on {len(tr)} chips, tested on {len(te)}, {time.time() - t0:.0f}s")

    r = pd.DataFrame(rows)
    r.to_csv(f"bd_finetune_results_{split}_{init}.csv", index=False)
    otsu_iou = compute_otsu_pooled_iou(xs, ys)
    totals = r.groupby("seed")[["I", "U"]].sum()
    per = totals["I"].div(totals["U"].where(totals["U"] > 0))
    print(f"pooled IoU per seed (all {len(q)} chips, each scored out-of-{split}):", per.round(3).to_dict())
    print(f"fine-tuned U-Net mean {per.mean():.3f} sd {per.std():.3f} | Otsu {otsu_iou:.3f}")


if __name__ == "__main__":
    main()
