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


def get_catalog() -> pystac_client.Client:
    """Lazily open the Planetary Computer STAC catalog."""
    global _CATALOG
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


def scene(
    lon: float,
    lat: float,
    window: str,
    cloud: int,
    catalog: pystac_client.Client | None = None,
):
    cat = catalog or get_catalog()
    items = list(
        cat.search(
            collections=["sentinel-2-l2a"],
            intersects={"type": "Point", "coordinates": [lon, lat]},
            datetime=window,
            filter_lang="cql2-json",
            filter={"op": "<", "args": [{"property": "eo:cloud_cover"}, cloud]},
        ).items()
    )
    return min(items, key=lambda i: i.properties["eo:cloud_cover"]) if items else None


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

    Returns (status, width_m).
    """
    g = np.asarray(green, dtype="float32")
    n = np.asarray(nir, dtype="float32")
    if (g == 0).mean() > 0.2:
        return "nodata", 0

    water = ((g - n) / np.maximum(g + n, 1.0)) > 0
    water = ndimage.binary_opening(water, iterations=1)
    lab, _ = ndimage.label(water)

    chipgeom = box(point_geom.x - half_m, point_geom.y - half_m, point_geom.x + half_m, point_geom.y + half_m)
    b = border_geom.intersection(chipgeom)
    if b.is_empty:
        return "border_outside_chip", 0

    near = b.intersection(point_geom.buffer(search_m))
    if near.is_empty:
        return "border_outside_search", 0

    bline = rasterize([(near.buffer(10), 1)], out_shape=g.shape, transform=transform, fill=0).astype(bool)
    inside = rasterize([(bd_geom, 1)], out_shape=g.shape, transform=transform, fill=0).astype(bool)

    best_w, confirmed = 0, False
    for k in np.unique(lab[bline & water]):
        if k == 0:
            continue
        comp = lab == k
        both = (comp & inside & ~bline).any() and (comp & ~inside & ~bline).any()
        width = int((comp & bline).sum() / 2)  # buffered line is ~2 px thick
        if both:
            confirmed = True
            best_w = max(best_w, width * 10)

    return ("confirmed" if confirmed else "no_water_crossing"), best_w


def one(r, border: gpd.GeoSeries, bd: gpd.GeoSeries, catalog: pystac_client.Client | None = None) -> dict:
    out = {"idx": r.Index}
    pt = gpd.GeoSeries([Point(r.lon, r.lat)], crs=4326)
    for season, (win, cloud) in SEASONS.items():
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
                out[f"{season}_cloud"] = round(it.properties["eo:cloud_cover"], 1)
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
    grp = pd.cut(out.gsw_max_occ, [-1, 9.99, 49.99, 100], labels=["<10", "10-49", ">=50"])
    print(
        out.assign(dry=out.dry_status.eq("confirmed"), monsoon=out.monsoon_status.eq("confirmed"))
        .groupby(grp, observed=True)[["dry", "monsoon"]]
        .mean()
        .round(3)
    )


if __name__ == "__main__":
    main()
