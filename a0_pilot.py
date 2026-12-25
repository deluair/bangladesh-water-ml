"""A0 pilot: Sentinel-2 (10 m) water check at border river crossings, dry vs monsoon season.

For each crossing: search Microsoft Planetary Computer (sentinel-2-l2a, no login) for the
least-cloudy scene in a dry window (Jan-Mar) and a monsoon window (Aug-Oct, cloud filter looser),
read a 300 m chip of B03 (green) and B08 (NIR) at 10 m, compute NDWI = (G - NIR)/(G + NIR),
and report the water share within 60 m of the crossing (NDWI > 0) next to Landsat's JRC occurrence.
"""
from __future__ import annotations

import sys
import threading

import numpy as np
import pandas as pd
import planetary_computer as pc
import pystac_client
import rasterio
from rasterio.warp import transform
from rasterio.windows import from_bounds

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
YEAR = 2024
WINDOWS = {"dry": (f"{YEAR}-01-01/{YEAR}-03-31", 10), "monsoon": (f"{YEAR}-08-01/{YEAR}-10-31", 40)}
HALF = 150  # metres: chip half-width
R_WATER = 60  # metres: radius for water share

_CATALOG: pystac_client.Client | None = None
_CATALOG_LOCK = threading.Lock()


def get_catalog() -> pystac_client.Client:
    """Lazily open the Planetary Computer STAC catalog (thread-safe)."""
    global _CATALOG
    if _CATALOG is None:
        with _CATALOG_LOCK:
            if _CATALOG is None:
                _CATALOG = pystac_client.Client.open(STAC_URL, modifier=pc.sign_inplace)
    return _CATALOG


def compute_ndwi_water_share(
    green: np.ndarray,
    nir: np.ndarray,
    res: float,
    radius_m: float = R_WATER,
) -> float:
    """Compute share of valid pixels within radius_m of chip center with NDWI > 0.

    Pixel coordinates are measured from the exact geometric center ``((h - 1) / 2, (w - 1) / 2)``
    so circular masks are symmetric. Non-finite pixels and pixels where either B03 or B08 is
    non-positive (Sentinel-2 nodata fill) are excluded from the denominator so missing NIR pixels
    can never yield false positive ``NDWI = +1``.
    """
    if not np.isfinite(res) or res <= 0:
        raise ValueError(f"Pixel resolution must be finite and positive, got {res}")
    if not np.isfinite(radius_m) or radius_m < 0:
        raise ValueError(f"Radius must be finite and non-negative, got {radius_m}")
    g = np.asarray(green, dtype="float32")
    n = np.asarray(nir, dtype="float32")
    if g.shape != n.shape or g.ndim != 2:
        raise ValueError(f"Expected matching 2D green/nir arrays, got {g.shape} vs {n.shape}")
    h, w = g.shape
    if h == 0 or w == 0:
        return 0.0
    yy, xx = np.mgrid[0:h, 0:w]
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    in_radius = ((yy - cy) ** 2 + (xx - cx) ** 2) * (res**2) <= radius_m**2
    valid = in_radius & np.isfinite(g) & np.isfinite(n) & (g > 0) & (n > 0)
    if not valid.any():
        return 0.0
    ndwi = (g[valid] - n[valid]) / np.maximum(g[valid] + n[valid], 1.0)
    return round(float((ndwi > 0).mean()), 3)


def chip(item, band: str, lon: float, lat: float) -> tuple[np.ndarray, float]:
    href = item.assets[band].href
    with rasterio.open(href) as src:
        x, y = transform("EPSG:4326", src.crs, [lon], [lat])
        win = from_bounds(x[0] - HALF, y[0] - HALF, x[0] + HALF, y[0] + HALF, src.transform)
        return src.read(1, window=win, boundless=True, fill_value=0).astype("float32"), src.res[0]


def _valid_cloud_cover(item) -> float | None:
    raw = item.properties.get("eo:cloud_cover")
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return val if np.isfinite(val) else None


def water_share(
    lon: float,
    lat: float,
    window: str,
    cloud: int,
    catalog: pystac_client.Client | None = None,
) -> dict:
    cat = catalog or get_catalog()
    candidates = []
    for i in cat.search(
        collections=["sentinel-2-l2a"],
        intersects={"type": "Point", "coordinates": [lon, lat]},
        datetime=window,
        query={"eo:cloud_cover": {"lt": cloud}},
    ).items():
        cc = _valid_cloud_cover(i)
        if cc is not None:
            candidates.append((cc, i))
    if not candidates:
        return {"scene": None, "cloud": None, "water_share": None}
    best_cc, it = min(candidates, key=lambda pair: pair[0])
    g, res = chip(it, "B03", lon, lat)
    n, _ = chip(it, "B08", lon, lat)
    return {
        "scene": it.id,
        "cloud": round(best_cc, 1),
        "water_share": compute_ndwi_water_share(g, n, res),
    }


def main(n: int = 20, csv_path: str | None = None) -> None:
    path = csv_path or (sys.argv[1] if len(sys.argv) > 1 else "data/crossings.csv")
    c = pd.read_csv(path)
    # stratified pilot: persistent, occasional, and not-seen-by-Landsat crossings
    rng = np.random.default_rng(20260927)
    parts = [
        c[c.gsw_max_occ >= 50],
        c[(c.gsw_max_occ >= 10) & (c.gsw_max_occ < 50)],
        c[c.gsw_max_occ < 10],
    ]
    sample = pd.concat(
        [
            p.iloc[rng.choice(len(p), min(len(p), n // 3 + (i == 2) * (n % 3)), replace=False)]
            for i, p in enumerate(parts)
        ]
    )
    rows = []
    for _, r in sample.iterrows():
        row = {
            "RIVER_ID": r.RIVER_ID,
            "lat": r.lat,
            "lon": r.lon,
            "gsw_max_occ": r.gsw_max_occ,
            "upland_km2": r.UPLAND_SKM,
        }
        for k, (win, cloud) in WINDOWS.items():
            res = water_share(r.lon, r.lat, win, cloud)
            row[f"{k}_water"] = res["water_share"]
            row[f"{k}_cloud"] = res["cloud"]
        rows.append(row)
        print(row, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv("a0_pilot_results.csv", index=False)
    print(
        out.groupby(
            pd.cut(out.gsw_max_occ, [-1, 10, 50, 101], right=False, labels=["<10", "10-49", ">=50"]),
            observed=True,
        )[["dry_water", "monsoon_water"]]
        .mean()
        .round(3)
    )


if __name__ == "__main__":
    main()
