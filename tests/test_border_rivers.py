"""Unit tests for Stage A0/A1 border-river verification scripts."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from rasterio.transform import from_origin
from shapely.geometry import LineString, Point, Polygon

import a0_pilot
import a1_border_water
import a1_retry
import a1_summary

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_offline_imports_do_not_open_stac_catalog() -> None:
    """Importing A0/A1 modules must not trigger network calls to Planetary Computer."""
    assert a0_pilot._CATALOG is None
    assert a1_border_water._CATALOG is None


def test_a0_compute_ndwi_water_share() -> None:
    # 30x30 chip at 10 m resolution (300 m x 300 m)
    green_water = np.full((30, 30), 2000.0, dtype="float32")
    nir_water = np.full((30, 30), 500.0, dtype="float32")
    assert a0_pilot.compute_ndwi_water_share(green_water, nir_water, res=10.0) == 1.0

    green_land = np.full((30, 30), 500.0, dtype="float32")
    nir_land = np.full((30, 30), 2500.0, dtype="float32")
    assert a0_pilot.compute_ndwi_water_share(green_land, nir_land, res=10.0) == 0.0

    # Zero-sum arrays must not produce NaN or division errors
    zeros = np.zeros((30, 30), dtype="float32")
    assert a0_pilot.compute_ndwi_water_share(zeros, zeros, res=10.0) == 0.0

    # Water only in outer corners (> 60 m from center) must give 0.0 within R_WATER
    g = np.full((30, 30), 500.0, dtype="float32")
    n = np.full((30, 30), 2000.0, dtype="float32")
    g[:3, :3] = 2000.0
    n[:3, :3] = 300.0
    assert a0_pilot.compute_ndwi_water_share(g, n, res=10.0, radius_m=60.0) == 0.0


def _synthetic_chip_grid():
    # 100x100 chip at 10 m resolution centered at (500, 500) -> x in [0, 1000], y in [0, 1000]
    transform = from_origin(0.0, 1000.0, 10.0, 10.0)
    center = Point(500.0, 500.0)
    border = LineString([(500.0, 0.0), (500.0, 1000.0)])
    # Bangladesh occupies the right half (x >= 500)
    bd = Polygon([(500.0, 0.0), (1000.0, 0.0), (1000.0, 1000.0), (500.0, 1000.0)])
    return transform, center, border, bd


def test_a1_classify_crossing_confirmed_river() -> None:
    transform, center, border, bd = _synthetic_chip_grid()
    g = np.full((100, 100), 600.0, dtype="float32")
    n = np.full((100, 100), 2200.0, dtype="float32")
    # Place an east-west river channel 6 pixels (60 m) wide crossing the border at rows 47..52
    g[47:53, 20:80] = 2400.0
    n[47:53, 20:80] = 400.0

    status, width_m = a1_border_water.classify_crossing_chip(g, n, transform, border, bd, center)
    assert status == "confirmed"
    assert 40 <= width_m <= 80


def test_a1_classify_crossing_one_side_only_not_confirmed() -> None:
    transform, center, border, bd = _synthetic_chip_grid()
    g = np.full((100, 100), 600.0, dtype="float32")
    n = np.full((100, 100), 2200.0, dtype="float32")
    # Water strictly inside Bangladesh (columns 52..85), never crosses to x < 500
    g[40:60, 52:85] = 2400.0
    n[40:60, 52:85] = 400.0

    status, width_m = a1_border_water.classify_crossing_chip(g, n, transform, border, bd, center)
    assert status == "no_water_crossing"
    assert width_m == 0


def test_a1_classify_crossing_nodata_and_border_bounds() -> None:
    transform, center, border, bd = _synthetic_chip_grid()
    g = np.zeros((100, 100), dtype="float32")
    n = np.zeros((100, 100), dtype="float32")
    assert a1_border_water.classify_crossing_chip(g, n, transform, border, bd, center) == ("nodata", 0)

    # Border completely outside chip
    g_valid = np.full((100, 100), 1000.0, dtype="float32")
    n_valid = np.full((100, 100), 2000.0, dtype="float32")
    far_border = LineString([(2000.0, 0.0), (2000.0, 1000.0)])
    assert a1_border_water.classify_crossing_chip(g_valid, n_valid, transform, far_border, bd, center) == (
        "border_outside_chip",
        0,
    )

    # Border cuts only chip corner (> 500 m from center): must not crash inside rasterize()
    corner_border = LineString([(0.0, 950.0), (50.0, 1000.0)])
    assert a1_border_water.classify_crossing_chip(g_valid, n_valid, transform, corner_border, bd, center) == (
        "border_outside_search",
        0,
    )


def test_a1_retry_selection_and_noop(tmp_path: Path) -> None:
    df = pd.DataFrame(
        {
            "dry_status": ["confirmed", "error:TimeoutError", "nodata", np.nan],
            "monsoon_status": ["no_water_crossing", "confirmed", "confirmed", "error:HTTPError"],
        },
        index=[10, 20, 30, 40],
    )
    assert list(a1_retry.select_retry_indices(df, include_nodata=False)) == [20, 40]
    assert list(a1_retry.select_retry_indices(df, include_nodata=True)) == [20, 30, 40]

    # When 0 rows fail, retry_results must succeed cleanly without loading shapefiles or KeyError
    clean = df.loc[[10]].copy()
    clean_csv = tmp_path / "a1_clean.csv"
    clean.to_csv(clean_csv, index=True)
    out = a1_retry.retry_results("nonexistent_raw_dir", results_path=str(clean_csv))
    assert len(out) == 1


def test_a1_summary_matches_committed_results() -> None:
    s = a1_summary.summarize_a1(str(REPO_ROOT / "a1_results.csv"))
    assert s["crossings_total"] == 1675
    assert s["errors_dry"] == 0
    assert s["errors_monsoon"] == 0
    assert s["nodata_dry"] == 6
    assert s["nodata_monsoon"] == 5
    assert s["crossings_dry_confirmed"] == 257
    assert s["crossings_monsoon_confirmed"] == 371
    assert s["crossings_either_confirmed"] == 405
    assert s["rivers_total"] == 624
    assert s["rivers_dry_confirmed"] == 105
    assert s["rivers_monsoon_confirmed"] == 147
    assert s["rivers_either_confirmed"] == 157
    assert s["median_width_dry_m"] == pytest.approx(160.0)
    assert s["median_width_monsoon_m"] == pytest.approx(220.0)
    assert int(s["division_table"].loc["Rangpur", "dry_c"]) == 82
    assert int(s["division_table"].loc["Rangpur", "monsoon_c"]) == 118
    assert int(s["division_table"].loc["Sylhet", "dry_c"]) == 77
    assert int(s["division_table"].loc["Sylhet", "monsoon_c"]) == 96
    assert int(s["gsw_table"].loc[">=50", ("anyc", "sum")]) == 80
    assert int(s["gsw_table"].loc[">=50", ("anyc", "count")]) == 87
    assert int(s["gsw_table"].loc["<10", ("anyc", "sum")]) == 21
    assert int(s["gsw_table"].loc["<10", ("anyc", "count")]) == 434
