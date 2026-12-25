"""Rebuild index.csv from whatever chips/*.tif exist, robust to an early-terminated step2 run.

Pulls s1_item/s2_datetime/s1_datetime/gap_hours from pairs.json by matching the embedded s2 item id
in the chip filename, and recomputes water_frac, nodata_frac, vv/vh mean dB, and lon/lat center
directly from the written GeoTIFFs.
"""
from __future__ import annotations

import glob
import json
import os
import re

import numpy as np
import pandas as pd
import rasterio

INDEX_COLUMNS = [
    "id",
    "s2_item",
    "s1_item",
    "s2_datetime",
    "s1_datetime",
    "gap_hours",
    "lon_center",
    "lat_center",
    "water_frac",
    "nodata_frac",
    "vv_mean_db",
    "vh_mean_db",
    "band",
]


def parse_chip_id(base: str) -> tuple[str, str, str] | None:
    """Parse chip basename `BD_<YYYYMMDD>_<s2_item_id>_<n>` into (ymd, s2_id, n)."""
    m = re.match(r"BD_(\d{8})_(.+)_(\d+)$", base)
    if not m:
        return None
    return m.group(1), m.group(2), m.group(3)


def reindex_chips(
    chips_dir: str = "chips",
    pairs_path: str = "pairs.json",
    out_csv: str = "index.csv",
) -> pd.DataFrame:
    with open(pairs_path) as f:
        pairs = json.load(f)
    pairs_by_s2 = {p["s2_id"]: p for p in pairs}

    s1_files = sorted(glob.glob(os.path.join(chips_dir, "*_S1.tif")))
    print(f"Found {len(s1_files)} S1 chip files")

    records = []
    for s1_path in s1_files:
        base = os.path.basename(s1_path)[: -len("_S1.tif")]
        lbl_path = os.path.join(chips_dir, f"{base}_Label.tif")
        if not os.path.exists(lbl_path):
            print("missing label for", base)
            continue
        parsed = parse_chip_id(base)
        if parsed is None:
            print("id parse fail", base)
            continue
        _ymd, s2_id, _n = parsed
        p = pairs_by_s2.get(s2_id)
        if p is None:
            print("no pair match for", s2_id)
            continue

        with rasterio.open(s1_path) as ds:
            vv = ds.read(1)
            vh = ds.read(2)
            b = ds.bounds
            cx = (b.left + b.right) / 2
            cy = (b.top + b.bottom) / 2
        with rasterio.open(lbl_path) as ds:
            label = ds.read(1)

        valid_n = int((label != -1).sum())
        water_frac = float((label == 1).sum() / valid_n) if valid_n > 0 else float("nan")
        nodata_frac = float((label == -1).sum() / label.size) if label.size > 0 else float("nan")
        vv_finite = vv[np.isfinite(vv)]
        vh_finite = vh[np.isfinite(vh)]
        vv_mean_db = float(vv_finite.mean()) if vv_finite.size > 0 else float("nan")
        vh_mean_db = float(vh_finite.mean()) if vh_finite.size > 0 else float("nan")
        if 0.005 <= water_frac < 0.03:
            band = "low"
        elif 0.03 <= water_frac <= 0.85:
            band = "high"
        else:
            band = "out_of_range"

        records.append(
            {
                "id": base,
                "s2_item": p["s2_id"],
                "s1_item": p["s1_id"],
                "s2_datetime": p["s2_datetime"],
                "s1_datetime": p["s1_datetime"],
                "gap_hours": p["gap_hours"],
                "lon_center": cx,
                "lat_center": cy,
                "water_frac": water_frac,
                "nodata_frac": nodata_frac,
                "vv_mean_db": vv_mean_db,
                "vh_mean_db": vh_mean_db,
                "band": band,
            }
        )

    df = pd.DataFrame(records, columns=INDEX_COLUMNS).sort_values("id").reset_index(drop=True)
    df.to_csv(out_csv, index=False)
    return df


def main() -> None:
    df = reindex_chips()
    print(f"Wrote index.csv with {len(df)} rows")
    if not df.empty:
        print(df["band"].value_counts())
        print("gap_hours stats:", df["gap_hours"].describe())
        print("vv_mean_db mean:", df["vv_mean_db"].mean(), "vh_mean_db mean:", df["vh_mean_db"].mean())
    print("DONE_REINDEX")


if __name__ == "__main__":
    main()
