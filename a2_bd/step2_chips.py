"""Step 2: tile paired S2/S1-RTC overlaps into Sen1Floods11-format chips."""
from __future__ import annotations

import json
import math
import os
import sys
import time
import traceback

import geopandas as gpd
import numpy as np
import pandas as pd
import planetary_computer as pc
import pystac_client
import rasterio
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.transform import array_bounds, from_origin
from rasterio.vrt import WarpedVRT
from shapely.geometry import box, shape

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
PIXEL = 8.983152841195215e-05
SIZE = 512
CHIP_SPAN = PIXEL * SIZE
DST_CRS = CRS.from_epsg(4326)

OUT_CHIPS = "chips"
OUT_QC = "qc"

S2_ASSETS = ["B02", "B03", "B04", "B08", "B11", "SCL"]
S1_ASSETS = ["vv", "vh"]
NODATA_SCL = {0, 1, 3, 8, 9, 10}

MAX_PER_TILE = 4
MAX_TOTAL_HIGH = 320
MAX_TOTAL_LOW = 40


def get_item(catalog: pystac_client.Client, collection: str, item_id: str):
    s = catalog.search(collections=[collection], ids=[item_id])
    items = list(s.items())
    if not items:
        return None
    return pc.sign(items[0])


def grid_extent(minx: float, miny: float, maxx: float, maxy: float, pixel: float, pad_px: int = 8):
    """Snap bounds to the global pixel grid and pad, returning (transform, width, height)."""
    if not all(math.isfinite(v) for v in (minx, miny, maxx, maxy, pixel)):
        raise ValueError("Bounds and pixel size must be finite")
    if pixel <= 0:
        raise ValueError(f"Pixel size must be positive, got {pixel}")
    if minx > maxx or miny > maxy:
        raise ValueError(f"Inverted bounds: ({minx}, {miny}, {maxx}, {maxy})")
    if pad_px < 0:
        raise ValueError(f"pad_px must be non-negative, got {pad_px}")
    x0 = math.floor(minx / pixel) * pixel - pad_px * pixel
    y1 = math.ceil(maxy / pixel) * pixel + pad_px * pixel
    x1 = math.ceil(maxx / pixel) * pixel + pad_px * pixel
    y0 = math.floor(miny / pixel) * pixel - pad_px * pixel
    width = max(1, round((x1 - x0) / pixel))
    height = max(1, round((y1 - y0) / pixel))
    transform = from_origin(x0, y1, pixel, pixel)
    return transform, width, height


def sample_window(vrt_dict: dict, transform, size: int) -> dict[str, np.ndarray]:
    """Read a size x size window from each opened (grid-aligned) WarpedVRT at given transform."""
    out: dict[str, np.ndarray] = {}
    for name, (_ds, vrt, resampling, vrt_transform) in vrt_dict.items():
        try:
            win = rasterio.windows.from_bounds(*array_bounds(size, size, transform), transform=vrt_transform)
            data = vrt.read(
                1,
                out_shape=(size, size),
                window=win,
                resampling=resampling,
                boundless=True,
                fill_value=0,
                out_dtype="float32",
            )
            arr = data.astype("float32")
        except (OSError, ValueError, RuntimeError, rasterio.errors.RasterioError):
            arr = np.zeros((size, size), dtype="float32")
        out[name] = arr
    return out


def build_chip_arrays(
    b02: np.ndarray,
    b03: np.ndarray,
    b04: np.ndarray,
    b08: np.ndarray,
    b11: np.ndarray,
    scl: np.ndarray,
    vv: np.ndarray,
    vh: np.ndarray,
) -> dict:
    """Compute S1 dB bands, MNDWI/SCL water labels (-1/0/1), quality flags, and band tier."""
    # Cast to float32 up front so native uint16 Sentinel-2 bands never underflow on (b03 - b11).
    b02, b03, b04, b08, b11, scl, vv, vh = (
        np.asarray(arr, dtype="float32") for arr in (b02, b03, b04, b08, b11, scl, vv, vh)
    )
    bands = (b02, b03, b04, b08, b11, scl, vv, vh)
    ref_shape = b02.shape
    if len(ref_shape) != 2 or any(arr.shape != ref_shape for arr in bands):
        raise ValueError(f"All chip arrays must share one 2D shape; got {[a.shape for a in bands]}")
    if ref_shape[0] == 0 or ref_shape[1] == 0:
        raise ValueError(f"Chip arrays must be non-empty, got shape {ref_shape}")

    s2_nodata = (
        (b02 <= 0)
        | ~np.isfinite(b02)
        | (b03 <= 0)
        | ~np.isfinite(b03)
        | (b04 <= 0)
        | ~np.isfinite(b04)
        | (b08 <= 0)
        | ~np.isfinite(b08)
        | (b11 <= 0)
        | ~np.isfinite(b11)
    )
    scl_int = np.rint(np.where(np.isfinite(scl), scl, 0)).astype(int)
    scl_bad = np.isin(scl_int, list(NODATA_SCL))

    with np.errstate(invalid="ignore", divide="ignore"):
        vv_pos = np.where(np.isfinite(vv) & (vv > 0), vv, np.nan)
        vh_pos = np.where(np.isfinite(vh) & (vh > 0), vh, np.nan)
        vv_db = (10 * np.log10(vv_pos)).astype("float32")
        vh_db = (10 * np.log10(vh_pos)).astype("float32")

    s1_nan = ~np.isfinite(vv_db) | ~np.isfinite(vh_db)
    s1_valid_frac = 1.0 - (s1_nan.sum() / s1_nan.size)
    if s1_valid_frac < 0.99:
        return {"skip_reason": "s1_invalid", "s1_valid_frac": float(s1_valid_frac)}

    nodata_mask = s2_nodata | scl_bad | s1_nan
    nodata_frac = float(nodata_mask.sum() / nodata_mask.size)
    if nodata_frac >= 0.02:
        return {"skip_reason": "nodata_frac", "nodata_frac": nodata_frac}

    with np.errstate(invalid="ignore", divide="ignore"):
        mndwi = (b03 - b11) / (b03 + b11)
    water = (mndwi > 0) | (scl_int == 6)
    label = np.zeros(b03.shape, dtype="int16")
    label[water] = 1
    label[nodata_mask] = -1

    valid_n = int((label != -1).sum())
    water_frac = float((label == 1).sum() / valid_n) if valid_n > 0 else 0.0

    is_high = 0.03 <= water_frac <= 0.85
    is_low = 0.005 <= water_frac < 0.03
    if not (is_high or is_low):
        return {"skip_reason": "water_frac_out_of_range", "water_frac": water_frac}

    return {
        "skip_reason": None,
        "vv_db": vv_db,
        "vh_db": vh_db,
        "label": label,
        "water_frac": water_frac,
        "nodata_frac": nodata_frac,
        "vv_mean_db": float(np.nanmean(vv_db)),
        "vh_mean_db": float(np.nanmean(vh_db)),
        "band": "low" if is_low else "high",
    }


def main() -> None:
    os.makedirs(OUT_CHIPS, exist_ok=True)
    os.makedirs(OUT_QC, exist_ok=True)

    catalog = pystac_client.Client.open(STAC_URL, modifier=pc.sign_inplace)

    with open("pairs.json") as f:
        pairs = json.load(f)
    print(f"Loaded {len(pairs)} pairs")

    pair_limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    if pair_limit:
        pairs = pairs[:pair_limit]
        print(f"PILOT: limited to {len(pairs)} pairs")

    bd = gpd.read_file("raw/bgd_admin/bgd_admin0.shp")
    bd = bd.set_crs(4326) if bd.crs is None else bd.to_crs(4326)
    bd_union = bd.union_all()
    print("BD mask loaded, bounds:", bd_union.bounds)

    records = []
    window_scan_count = 0
    skip_reasons: dict[str, int] = {}
    kept_high = 0
    kept_low = 0
    n_pairs_used = 0
    t_start = time.time()

    for pair_idx, p in enumerate(pairs):
        if kept_high >= MAX_TOTAL_HIGH and kept_low >= MAX_TOTAL_LOW:
            print("Both caps reached, stopping tile scan.")
            break
        n_pairs_used = pair_idx + 1
        vrts: dict = {}
        try:
            s2_item = get_item(catalog, "sentinel-2-l2a", p["s2_id"])
            s1_item = get_item(catalog, "sentinel-1-rtc", p["s1_id"])
            if s2_item is None or s1_item is None:
                skip_reasons["item_fetch_fail"] = skip_reasons.get("item_fetch_fail", 0) + 1
                continue

            s2_geom = shape(s2_item.geometry)
            s1_geom = shape(s1_item.geometry)
            overlap = s2_geom.intersection(s1_geom).intersection(bd_union)
            if overlap.is_empty:
                skip_reasons["no_overlap_bd"] = skip_reasons.get("no_overlap_bd", 0) + 1
                continue
            minx, miny, maxx, maxy = overlap.bounds

            n_cols = min(max(1, int((maxx - minx) / CHIP_SPAN)), 6)
            n_rows = min(max(1, int((maxy - miny) / CHIP_SPAN)), 6)

            s2_hrefs = {a: s2_item.assets[a].href for a in S2_ASSETS if a in s2_item.assets}
            s1_hrefs = {a: s1_item.assets[a].href for a in S1_ASSETS if a in s1_item.assets}
            if len(s2_hrefs) < 6 or len(s1_hrefs) < 2:
                skip_reasons["missing_assets"] = skip_reasons.get("missing_assets", 0) + 1
                continue

            g_transform, g_width, g_height = grid_extent(minx, miny, maxx, maxy, PIXEL)

            for a, href in s2_hrefs.items():
                resampling = Resampling.nearest if a == "SCL" else Resampling.bilinear
                ds = rasterio.open(href)
                vrt = WarpedVRT(
                    ds,
                    crs=DST_CRS,
                    resampling=resampling,
                    transform=g_transform,
                    width=g_width,
                    height=g_height,
                )
                vrts[f"s2_{a}"] = (ds, vrt, resampling, g_transform)
            for a, href in s1_hrefs.items():
                ds = rasterio.open(href)
                # nearest, not bilinear: bilinear averages away speckle and Sen1Floods11 (GEE export) keeps it
                vrt = WarpedVRT(
                    ds,
                    crs=DST_CRS,
                    resampling=Resampling.nearest,
                    transform=g_transform,
                    width=g_width,
                    height=g_height,
                )
                vrts[f"s1_{a}"] = (ds, vrt, Resampling.nearest, g_transform)

            s2_dt_str = p["s2_datetime"][:10].replace("-", "")
            tile_kept = 0
            candidates = [(minx + c * CHIP_SPAN, maxy - r * CHIP_SPAN) for r in range(n_rows) for c in range(n_cols)]

            for ox, oy in candidates:
                if tile_kept >= MAX_PER_TILE:
                    break
                if kept_high >= MAX_TOTAL_HIGH and kept_low >= MAX_TOTAL_LOW:
                    break
                window_scan_count += 1
                transform = from_origin(ox, oy, PIXEL, PIXEL)
                cx = ox + CHIP_SPAN / 2
                cy = oy - CHIP_SPAN / 2

                chip_box = box(ox, oy - CHIP_SPAN, ox + CHIP_SPAN, oy)
                inside_frac = chip_box.intersection(bd_union).area / chip_box.area if chip_box.area > 0 else 0
                if inside_frac < 0.90:
                    skip_reasons["outside_bd"] = skip_reasons.get("outside_bd", 0) + 1
                    continue

                arrs = sample_window(vrts, transform, SIZE)
                b02, b03, b04, b08, b11 = (
                    arrs["s2_B02"],
                    arrs["s2_B03"],
                    arrs["s2_B04"],
                    arrs["s2_B08"],
                    arrs["s2_B11"],
                )
                scl = arrs["s2_SCL"]
                vv = arrs["s1_vv"]
                vh = arrs["s1_vh"]

                res = build_chip_arrays(b02, b03, b04, b08, b11, scl, vv, vh)
                if res["skip_reason"] is not None:
                    reason = res["skip_reason"]
                    skip_reasons[reason] = skip_reasons.get(reason, 0) + 1
                    if reason == "s1_invalid" and os.environ.get("DEBUG_S1"):
                        print(
                            f"  DEBUG s1_valid_frac={res['s1_valid_frac']:.3f} "
                            f"vv_nonzero={(vv > 0).sum()} vh_nonzero={(vh > 0).sum()} "
                            f"vv_max={np.nanmax(vv) if vv.size else None}"
                        )
                    continue

                is_high = res["band"] == "high"
                if is_high and kept_high >= MAX_TOTAL_HIGH:
                    skip_reasons["cap_high"] = skip_reasons.get("cap_high", 0) + 1
                    continue
                if not is_high and kept_low >= MAX_TOTAL_LOW:
                    skip_reasons["cap_low"] = skip_reasons.get("cap_low", 0) + 1
                    continue

                chip_id = f"BD_{s2_dt_str}_{p['s2_id']}_{tile_kept}"
                s1_prof = {
                    "driver": "GTiff",
                    "dtype": "float32",
                    "count": 2,
                    "height": SIZE,
                    "width": SIZE,
                    "crs": DST_CRS,
                    "transform": transform,
                    "nodata": np.nan,
                }
                with rasterio.open(f"{OUT_CHIPS}/{chip_id}_S1.tif", "w", **s1_prof) as dst:
                    dst.write(res["vv_db"], 1)
                    dst.write(res["vh_db"], 2)
                    dst.set_band_description(1, "VV")
                    dst.set_band_description(2, "VH")

                lbl_prof = {
                    "driver": "GTiff",
                    "dtype": "int16",
                    "count": 1,
                    "height": SIZE,
                    "width": SIZE,
                    "crs": DST_CRS,
                    "transform": transform,
                    "nodata": -1,
                }
                with rasterio.open(f"{OUT_CHIPS}/{chip_id}_Label.tif", "w", **lbl_prof) as dst:
                    dst.write(res["label"], 1)

                np.savez_compressed(
                    f"{OUT_QC}/.cache_{chip_id}.npz",
                    b02=b02,
                    b03=b03,
                    b04=b04,
                    b08=b08,
                    b11=b11,
                    vv_db=res["vv_db"],
                    vh_db=res["vh_db"],
                    label=res["label"],
                )

                records.append(
                    {
                        "id": chip_id,
                        "s2_item": p["s2_id"],
                        "s1_item": p["s1_id"],
                        "s2_datetime": p["s2_datetime"],
                        "s1_datetime": p["s1_datetime"],
                        "gap_hours": p["gap_hours"],
                        "lon_center": cx,
                        "lat_center": cy,
                        "water_frac": res["water_frac"],
                        "nodata_frac": res["nodata_frac"],
                        "vv_mean_db": res["vv_mean_db"],
                        "vh_mean_db": res["vh_mean_db"],
                        "band": res["band"],
                    }
                )
                tile_kept += 1
                if is_high:
                    kept_high += 1
                else:
                    kept_low += 1

            if pair_idx % 5 == 0 or pair_limit:
                elapsed = time.time() - t_start
                print(
                    f"[{pair_idx + 1}/{len(pairs)}] scanned={window_scan_count} "
                    f"kept_high={kept_high} kept_low={kept_low} elapsed={elapsed:.0f}s",
                    flush=True,
                )

        except Exception as e:  # noqa: BLE001 — log and continue long batch scan
            skip_reasons["exception"] = skip_reasons.get("exception", 0) + 1
            print("ERROR on pair", p.get("s2_id"), repr(e))
            traceback.print_exc()
        finally:
            for ds, vrt, _, _t in vrts.values():
                vrt.close()
                ds.close()

    print("FINAL kept_high", kept_high, "kept_low", kept_low, "scanned", window_scan_count)
    print("skip_reasons", skip_reasons)

    df = pd.DataFrame(records)
    df.to_csv("index.csv", index=False)
    with open("scan_stats.json", "w") as f:
        json.dump(
            {
                "window_scan_count": window_scan_count,
                "kept_high": kept_high,
                "kept_low": kept_low,
                "skip_reasons": skip_reasons,
                "elapsed_sec": time.time() - t_start,
                "n_pairs_used": n_pairs_used,
            },
            f,
            indent=2,
        )
    print("DONE_STEP2")


if __name__ == "__main__":
    main()
