"""Step 3: QC PNGs (4-panel per chip) + contact sheets, from cached npz + index.csv."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

PANEL = 256
OUT_QC = "qc"
ROWS_PER_SHEET = 8
LABEL_W = 140


def _validate_size(size: int) -> int:
    if size <= 0:
        raise ValueError(f"Panel size must be positive, got {size}")
    return size


def _validate_chip_id(chip_id: str) -> str:
    if not chip_id or "/" in chip_id or "\\" in chip_id or ".." in chip_id:
        raise ValueError(f"Unsafe chip_id for filesystem path: {chip_id!r}")
    return chip_id


def stretch(arr: np.ndarray, lo: float = 2, hi: float = 98) -> np.ndarray:
    if not (0 <= lo <= hi <= 100):
        raise ValueError(f"Percentile bounds must satisfy 0 <= lo <= hi <= 100, got ({lo}, {hi})")
    a = np.asarray(arr, dtype="float32")
    finite = np.isfinite(a)
    valid = a[finite]
    if valid.size == 0:
        return np.zeros(a.shape, dtype="uint8")
    p_lo, p_hi = np.percentile(valid, [lo, hi])
    if p_hi <= p_lo:
        p_hi = p_lo + 1.0
    out = np.where(finite, np.clip((a - p_lo) / (p_hi - p_lo), 0.0, 1.0), 0.0)
    return (out * 255).astype("uint8")


def to_img(r: np.ndarray, g: np.ndarray, b: np.ndarray, size: int = PANEL) -> Image.Image:
    _validate_size(size)
    rgb = np.stack([stretch(r), stretch(g), stretch(b)], axis=-1)
    return Image.fromarray(rgb).resize((size, size), Image.BILINEAR)


def vv_gray(vv_db: np.ndarray, size: int = PANEL) -> Image.Image:
    _validate_size(size)
    v = np.asarray(vv_db, dtype="float32")
    finite = np.isfinite(v)
    a = np.where(finite, np.clip((v - (-25.0)) / (0.0 - (-25.0)), 0.0, 1.0), 0.0)
    g = (a * 255).astype("uint8")
    return Image.fromarray(np.stack([g, g, g], axis=-1)).resize((size, size), Image.BILINEAR)


def label_img(label: np.ndarray, size: int = PANEL) -> Image.Image:
    _validate_size(size)
    h, w = label.shape
    rgb = np.zeros((h, w, 3), dtype="uint8")
    rgb[label == 0] = (255, 255, 255)
    rgb[label == 1] = (30, 80, 220)
    rgb[label == -1] = (220, 30, 30)
    return Image.fromarray(rgb).resize((size, size), Image.NEAREST)


def build_strip(chip_id: str, out_qc: str = OUT_QC, size: int = PANEL) -> Image.Image:
    _validate_chip_id(chip_id)
    _validate_size(size)
    npz_path = os.path.join(out_qc, f".cache_{chip_id}.npz")
    with np.load(npz_path) as d:
        b02, b03, b04, b08, b11 = d["b02"], d["b03"], d["b04"], d["b08"], d["b11"]
        vv_db, label = d["vv_db"], d["label"]
    tc = to_img(b04, b03, b02, size=size)
    fc = to_img(b11, b08, b04, size=size)
    vv = vv_gray(vv_db, size=size)
    lb = label_img(label, size=size)
    strip = Image.new("RGB", (size * 4, size), (0, 0, 0))
    for i, im in enumerate([tc, fc, vv, lb]):
        strip.paste(im, (i * size, 0))
    return strip


def load_font(size: int = 12):
    try:
        return ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", size)
    except OSError:
        return ImageFont.load_default()


def main(index_csv: str = "index.csv", out_qc: str = OUT_QC) -> None:
    os.makedirs(out_qc, exist_ok=True)
    df = pd.read_csv(index_csv)
    print(f"Building QC for {len(df)} chips")

    font = load_font(12)
    ok, fail = 0, 0
    strips: dict[str, Image.Image] = {}
    for _, row in df.iterrows():
        cid = row["id"]
        try:
            strip = build_strip(cid, out_qc=out_qc)
            strip.save(os.path.join(out_qc, f"{cid}.png"))
            strips[cid] = strip
            ok += 1
        except (OSError, KeyError, ValueError) as e:
            print("QC fail for", cid, e)
            fail += 1

    print(f"Per-chip QC PNGs: ok={ok} fail={fail}")

    ids = list(df["id"])
    row_h = PANEL
    sheet_w = LABEL_W + PANEL * 4

    n_sheets = 0
    for s in range(0, len(ids), ROWS_PER_SHEET):
        batch = ids[s : s + ROWS_PER_SHEET]
        sheet = Image.new("RGB", (sheet_w, row_h * len(batch)), (255, 255, 255))
        draw = ImageDraw.Draw(sheet)
        for i, cid in enumerate(batch):
            if cid not in strips:
                continue
            sheet.paste(strips[cid], (LABEL_W, i * row_h))
            draw.text((6, i * row_h + row_h // 2 - 6), cid, fill=(0, 0, 0), font=font)
        sheet_idx = s // ROWS_PER_SHEET
        sheet.save(os.path.join(out_qc, f"sheet_{sheet_idx:02d}.png"))
        n_sheets += 1

    print(f"Contact sheets written: {n_sheets}")
    print("DONE_STEP3")


if __name__ == "__main__":
    main()
