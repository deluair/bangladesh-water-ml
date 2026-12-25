"""A1: does a connected water body actually cross the Bangladesh-India border near each modelled crossing?

Per crossing and season (dry Jan-Mar, monsoon Aug-Oct; YEAR): least-cloudy Sentinel-2 L2A scene from
Microsoft Planetary Computer (CQL2 cloud filter), 1 km chip of B03/B08 at 10 m, NDWI > 0 water mask,
morphological clean-up, connected components. The India-facing border (BBS adminlines adm_level 0,
nearer India than Myanmar) is rasterised into the chip. A crossing is CONFIRMED in a season when a
water component touches the border within SEARCH_M of the modelled point and has water pixels on both
sides of the line. Reports the border-crossing width (water pixels on the border line x 10 m).
"""
from __future__ import annotations

import sys
import threading
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor

import geopandas as gpd
import numpy as np
import pandas as pd
import planetary_computer as pc
import pystac_client
import rasterio
from rasterio.features import rasterize
from rasterio.windows import from_bounds
from scipy import ndimage
from shapely.geometry import Point, box
from shapely.ops import unary_union

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
YEAR = 2024
SEASONS = {"dry": (f"{YEAR}-01-01/{YEAR}-03-31", 10), "monsoon": (f"{YEAR}-08-01/{YEAR}-10-31", 40)}
HALF = 500  # metres
SEARCH_M = 500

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


def load_border(raw: str) -> tuple[gpd.GeoSeries, gpd.GeoSeries]:
    lines = gpd.read_file(f"{raw}/bbs/bgd_adminlines.shp").to_crs(32646)
    intl = lines[lines.adm_level == 0].copy()
    ind = unary_union(gpd.read_file(f"{raw}/ind_adm0.geojson").to_crs(32646).geometry)
    mmr = unary_union(gpd.read_file(f"{raw}/mmr_adm0.geojson").to_crs(32646).geometry)
    keep = intl.geometry.distance(ind) <= intl.geometry.distance(mmr)
    bd = unary_union(gpd.read_file(f"{raw}/bbs/bgd_admin0.shp").to_crs(32646).geometry)
    return (
        gpd.GeoSeries([unary_union(intl[keep].geometry)], crs=32646),
        gpd.GeoSeries([bd], crs=32646),
    )


def _valid_cloud_cover(item) -> float | None:
    raw = item.properties.get("eo:cloud_cover")
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return val if np.isfinite(val) else None


def scene(
    lon: float,
    lat: float,
    window: str,
    cloud: int,
    catalog: pystac_client.Client | None = None,
):
    cat = catalog or get_catalog()
    candidates = []
    for i in cat.search(
        collections=["sentinel-2-l2a"],
        intersects={"type": "Point", "coordinates": [lon, lat]},
        datetime=window,
        filter_lang="cql2-json",
        filter={"op": "<", "args": [{"property": "eo:cloud_cover"}, cloud]},
    ).items():
        cc = _valid_cloud_cover(i)
        if cc is not None:
            candidates.append((cc, i))
    return min(candidates, key=lambda pair: pair[0])[1] if candidates else None


def classify_crossing_chip(
    green: np.ndarray,
    nir: np.ndarray,
    transform,
    border_geom,
    bd_geom,
    point_geom,
    half_m: float = HALF,
    search_m: float = SEARCH_M,
) -> tuple[str, int]:
    """Evaluate a 10 m B03/B08 chip for a connected water body crossing the border.

    Returns ``(status, width_m)``. Pixels with missing or non-finite values in either B03 or B08
    are treated as nodata so missing NIR pixels can never yield false positive ``NDWI = +1``.
    Confirmed crossings always report width >= 1 pixel (avoiding integer-division truncation to 0 m).
    """
    g = np.asarray(green, dtype="float32")
    n = np.asarray(nir, dtype="float32")
    if g.shape != n.shape or g.ndim != 2:
        raise ValueError(f"Expected matching 2D green/nir arrays, got {g.shape} vs {n.shape}")
    if g.size == 0:
        return "nodata", 0

    px_m = float(abs(transform.a))
    px_y = float(abs(transform.e))
    if not np.isfinite(px_m) or px_m <= 0 or not np.isfinite(px_y) or px_y <= 0:
        raise ValueError(f"Invalid pixel size in transform: ({px_m}, {px_y})")
    if not np.isfinite(half_m) or half_m <= 0:
        raise ValueError(f"half_m must be finite and positive, got {half_m}")
    if not np.isfinite(search_m) or search_m <= 0:
        raise ValueError(f"search_m must be finite and positive, got {search_m}")

    nodata = (g <= 0) | (n <= 0) | ~np.isfinite(g) | ~np.isfinite(n)
    if float(nodata.mean()) > 0.2:
        return "nodata", 0

    g_safe = np.where(nodata, 0.0, g)
    n_safe = np.where(nodata, 0.0, n)
    water = (~nodata) & (((g_safe - n_safe) / np.maximum(g_safe + n_safe, 1.0)) > 0)
    water = ndimage.binary_opening(water, iterations=1)
    lab, _ = ndimage.label(water)

    chipgeom = box(point_geom.x - half_m, point_geom.y - half_m, point_geom.x + half_m, point_geom.y + half_m)
    b = border_geom.intersection(chipgeom)
    if b.is_empty:
        return "border_outside_chip", 0

    near = b.intersection(point_geom.buffer(search_m))
    if near.is_empty:
        return "border_outside_search", 0

    bline = rasterize([(near.buffer(px_m), 1)], out_shape=g.shape, transform=transform, fill=0).astype(bool)
    if bd_geom is None or bd_geom.is_empty:
        return "no_water_crossing", 0
    inside = rasterize([(bd_geom, 1)], out_shape=g.shape, transform=transform, fill=0).astype(bool)

    best_w, confirmed = 0, False
    for k in np.unique(lab[bline & water]):
        if k == 0:
            continue
        comp = lab == k
        both = (comp & inside & ~bline).any() and (comp & ~inside & ~bline).any()
        if both:
            confirmed = True
            # Buffered border line is ~2 px thick; clamp to >= 1 px so a confirmed 1-px touch never rounds to 0 m.
            width_px = max(1, int((comp & bline).sum() / 2))
            best_w = max(best_w, int(round(width_px * px_m)))

    return ("confirmed" if confirmed else "no_water_crossing"), best_w


def one(
    r,
    border: gpd.GeoSeries,
    bd: gpd.GeoSeries,
    catalog: pystac_client.Client | None = None,
    seasons: Iterable[str] | None = None,
) -> dict:
    out: dict = {"idx": r.Index}
    pt = gpd.GeoSeries([Point(r.lon, r.lat)], crs=4326)
    target_seasons = list(seasons) if seasons is not None else list(SEASONS)
    for season in target_seasons:
        win, cloud = SEASONS[season]
        out[f"{season}_width_m"] = np.nan
        out[f"{season}_scene"] = np.nan
        out[f"{season}_cloud"] = np.nan
        try:
            it = scene(r.lon, r.lat, win, cloud, catalog=catalog)
            if it is None:
                out[f"{season}_status"] = "no_scene"
                continue
            with rasterio.open(it.assets["B03"].href) as g_src, rasterio.open(it.assets["B08"].href) as n_src:
                p = pt.to_crs(g_src.crs).iloc[0]
                win_ = from_bounds(p.x - HALF, p.y - HALF, p.x + HALF, p.y + HALF, g_src.transform)
                g = g_src.read(1, window=win_, boundless=True, fill_value=0).astype("float32")
                n = n_src.read(1, window=win_, boundless=True, fill_value=0).astype("float32")
                tr = g_src.window_transform(win_)
                crs = g_src.crs
            status, best_w = classify_crossing_chip(
                g, n, tr, border.to_crs(crs).iloc[0], bd.to_crs(crs).iloc[0], p
            )
            out[f"{season}_status"] = status
            if status in ("confirmed", "no_water_crossing"):
                out[f"{season}_width_m"] = best_w
                out[f"{season}_scene"] = it.id
                cc = _valid_cloud_cover(it)
                out[f"{season}_cloud"] = round(cc, 1) if cc is not None else np.nan
        except Exception as exc:  # noqa: BLE001 — keep batch running; record failure class
            out[f"{season}_status"] = f"error:{type(exc).__name__}"
    return out


def main() -> None:
    csv, raw = sys.argv[1], sys.argv[2]
    limit = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    c = pd.read_csv(csv)
    if limit:
        c = c.sample(limit, random_state=20260927)
    border, bd = load_border(raw)
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(lambda r: one(r, border, bd), c.itertuples()))
    r = pd.DataFrame(res).set_index("idx")
    out = c.join(r)
    out.to_csv("a1_results.csv", index=True)
    for s in SEASONS:
        print(s, out[f"{s}_status"].value_counts().to_dict())
    grp = pd.cut(out.gsw_max_occ, [-1, 10, 50, 101], right=False, labels=["<10", "10-49", ">=50"])
    print(
        out.assign(dry=out.dry_status.eq("confirmed"), monsoon=out.monsoon_status.eq("confirmed"))
        .groupby(grp, observed=True)[["dry", "monsoon"]]
        .mean()
        .round(3)
    )


if __name__ == "__main__":
    main()
