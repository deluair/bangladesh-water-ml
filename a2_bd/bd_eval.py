"""Zero-shot evaluation of a Sentinel-1 U-Net checkpoint vs Otsu baseline on Bangladesh check-set chips."""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import rasterio
import torch
from skimage.filters import threshold_otsu

# Train-split statistics from the Sen1Floods11 hand-labelled Colab run (notebook 02)
MU = np.array([-11.188685, -17.898247], dtype="float32")
SD = np.array([6.83887, 6.5755134], dtype="float32")
EVAL_COLUMNS = ["id", "water_frac", "unet_iou", "otsu_iou", "unet_I", "unet_U", "otsu_I", "otsu_U"]


def load_eval_ids(qc_csv: str) -> list[str]:
    """Load QC-kept chip IDs, excluding any IDs listed in a sibling dedupe_dropped.csv."""
    q = pd.read_csv(qc_csv)
    ids = q[q.decision == "keep"].id.tolist()
    dd = os.path.join(os.path.dirname(qc_csv) or ".", "dedupe_dropped.csv")
    if os.path.exists(dd):
        dropped = set(pd.read_csv(dd).id)
        ids = [i for i in ids if i not in dropped]
    return ids


def resolve_chips_dir(qc_csv: str) -> str:
    """Resolve the chips/ directory adjacent to qc_csv (falling back to local ./chips)."""
    sibling = os.path.join(os.path.dirname(qc_csv) or ".", "chips")
    return sibling if os.path.isdir(sibling) else "chips"


def preprocess_s1(arr: np.ndarray) -> np.ndarray:
    """Clip finite Sentinel-1 VV/VH dB values to [-50, 5] and map non-finite values to -50.0."""
    a = np.asarray(arr, dtype="float32")
    return np.where(np.isfinite(a), np.clip(a, -50.0, 5.0), -50.0).astype("float32")


def normalize_s1(x: np.ndarray) -> np.ndarray:
    """Standardise (2, H, W) S1 chip using Sen1Floods11 hand-train mean and sd."""
    return (x - MU[:, None, None]) / SD[:, None, None]


def otsu_water_mask(vv: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-chip Otsu water mask over valid VV pixels (> -50 dB)."""
    vo = valid & np.isfinite(vv) & (vv > -50.0)
    vals = vv[vo]
    if vals.size == 0:
        return np.zeros_like(vo, dtype=bool), vo
    th = float(threshold_otsu(vals)) if np.unique(vals).size >= 2 else -18.0
    return (vv < th) & vo, vo


def iou_counts(pred: np.ndarray, target: np.ndarray, valid: np.ndarray) -> tuple[int, int]:
    """Return (intersection, union) pixel counts over valid pixels."""
    if pred.shape != target.shape or pred.shape != valid.shape:
        raise ValueError(f"Mismatched mask shapes: {pred.shape}, {target.shape}, {valid.shape}")
    inter = int((pred & target & valid).sum())
    union = int(((pred | target) & valid).sum())
    return inter, union


def load_state_dict_safe(weights_path: str):
    """Load PyTorch checkpoint safely with weights_only=True when supported."""
    try:
        return torch.load(weights_path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(weights_path, map_location="cpu")


def read_tif(path: str) -> np.ndarray:
    with rasterio.open(path) as d:
        return d.read()


def main() -> None:
    if len(sys.argv) < 4:
        raise SystemExit("Usage: python bd_eval.py <qc_decisions.csv> <weights.pt> <out.csv>")

    import segmentation_models_pytorch as smp

    qc_csv, weights_path, out_csv = sys.argv[1], sys.argv[2], sys.argv[3]
    ids = load_eval_ids(qc_csv)
    chips_dir = resolve_chips_dir(qc_csv)

    m = smp.Unet("resnet34", encoder_weights=None, in_channels=2, classes=1)
    m.load_state_dict(load_state_dict_safe(weights_path))
    m.eval()

    rows = []
    tot_i = tot_u = otsu_i = otsu_u = 0
    for i in ids:
        x = preprocess_s1(read_tif(os.path.join(chips_dir, f"{i}_S1.tif")))
        y = read_tif(os.path.join(chips_dir, f"{i}_Label.tif"))[0]
        with torch.no_grad():
            p = (m(torch.from_numpy(normalize_s1(x)[None]))[0, 0] > 0).numpy()
        v = y >= 0
        t = y == 1
        po, vo = otsu_water_mask(x[0], v)
        a, b = iou_counts(p, t, v)
        c, d = iou_counts(po, t, vo)
        tot_i += a
        tot_u += b
        otsu_i += c
        otsu_u += d
        rows.append(
            {
                "id": i,
                "water_frac": round(float(t[v].mean()), 3) if v.any() else np.nan,
                "unet_iou": round(a / b, 3) if b else np.nan,
                "otsu_iou": round(c / d, 3) if d else np.nan,
                "unet_I": a,
                "unet_U": b,
                "otsu_I": c,
                "otsu_U": d,
            }
        )

    r = pd.DataFrame(rows, columns=EVAL_COLUMNS)
    r.to_csv(out_csv, index=False)
    pooled_u = tot_i / tot_u if tot_u else float("nan")
    pooled_o = otsu_i / otsu_u if otsu_u else float("nan")
    print(
        f"chips {len(r)}  pooled IoU unet {pooled_u:.3f} otsu {pooled_o:.3f}  "
        f"chip-mean unet {r.unet_iou.mean():.3f} otsu {r.otsu_iou.mean():.3f}"
    )
    print(r.sort_values("unet_iou").to_string(index=False))


if __name__ == "__main__":
    main()
