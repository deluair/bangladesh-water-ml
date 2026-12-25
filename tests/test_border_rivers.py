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


def test_a0_symmetry_nodata_and_validation() -> None:
    # Flipping a symmetric half-water chip must yield the exact same water share (centered grid)
    g = np.full((30, 30), 500.0, dtype="float32")
    n = np.full((30, 30), 2000.0, dtype="float32")
    g[:, :15] = 2000.0
    n[:, :15] = 400.0
    share_left = a0_pilot.compute_ndwi_water_share(g, n, res=10.0, radius_m=60.0)
    share_right = a0_pilot.compute_ndwi_water_share(g[:, ::-1], n[:, ::-1], res=10.0, radius_m=60.0)
    share_top = a0_pilot.compute_ndwi_water_share(g.T, n.T, res=10.0, radius_m=60.0)
    assert share_left == pytest.approx(0.5)
    assert share_left == share_right == share_top

    # Boundless fill (0, 0), missing-NIR (g > 0, n = 0), and NaN pixels must be excluded, never yielding fake NDWI=+1
    g_pad = np.full((30, 30), 2000.0, dtype="float32")
    n_pad = np.full((30, 30), 400.0, dtype="float32")
    g_pad[:, :15] = 0.0
    n_pad[:, :15] = 0.0
    g_pad[15, 15] = np.nan
    assert a0_pilot.compute_ndwi_water_share(g_pad, n_pad, res=10.0, radius_m=60.0) == 1.0

    g_miss_nir = np.full((30, 30), 1200.0, dtype="float32")
    n_miss_nir = np.full((30, 30), 2400.0, dtype="float32")
    n_miss_nir[12:18, 12:18] = 0.0  # missing NIR inside center circle
    assert a0_pilot.compute_ndwi_water_share(g_miss_nir, n_miss_nir, res=10.0, radius_m=60.0) == 0.0

    # Empty 2D chip returns 0.0; invalid inputs raise ValueError
    assert a0_pilot.compute_ndwi_water_share(np.empty((0, 0)), np.empty((0, 0)), res=10.0) == 0.0
    with pytest.raises(ValueError, match="positive"):
        a0_pilot.compute_ndwi_water_share(g, n, res=0.0)
    with pytest.raises(ValueError, match="non-negative"):
        a0_pilot.compute_ndwi_water_share(g, n, res=10.0, radius_m=-1.0)
    with pytest.raises(ValueError, match="2D"):
        a0_pilot.compute_ndwi_water_share(g, n[:10, :10], res=10.0)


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

    # Empty array returns nodata; shape mismatch raises ValueError
    assert a1_border_water.classify_crossing_chip(
        np.empty((0, 0), dtype="float32"), np.empty((0, 0), dtype="float32"), transform, border, bd, center
    ) == ("nodata", 0)
    with pytest.raises(ValueError, match="2D"):
        a1_border_water.classify_crossing_chip(g_valid, n_valid[:10, :10], transform, border, bd, center)


def test_a1_missing_nir_never_yields_false_water() -> None:
    transform, center, border, bd = _synthetic_chip_grid()
    # >20% missing NIR (0 or NaN) while B03 > 0 must return nodata, never fake NDWI=+1 water
    g = np.full((100, 100), 1200.0, dtype="float32")
    n = np.full((100, 100), 2400.0, dtype="float32")
    n[:25, :] = 0.0
    assert a1_border_water.classify_crossing_chip(g, n, transform, border, bd, center) == ("nodata", 0)

    # <20% missing NIR straddling the border must be masked out and not trigger confirmed crossing
    n2 = np.full((100, 100), 2400.0, dtype="float32")
    n2[45:55, 20:80] = 0.0  # 6% of chip
    n2[47:50, 48:52] = np.nan
    assert a1_border_water.classify_crossing_chip(g, n2, transform, border, bd, center) == ("no_water_crossing", 0)


def test_a1_confirmed_narrow_crossing_never_zero_width_and_scales_resolution() -> None:
    transform, center, border, bd = _synthetic_chip_grid()
    g = np.full((100, 100), 600.0, dtype="float32")
    n = np.full((100, 100), 2200.0, dtype="float32")
    # Narrow 3-px channel survives 3x3 cross binary_opening and crosses border
    g[49:52, 30:70] = 2400.0
    n[49:52, 30:70] = 400.0
    status, width_m = a1_border_water.classify_crossing_chip(g, n, transform, border, bd, center)
    assert status == "confirmed"
    assert width_m >= 10

    # At 20 m resolution (50x50 chip covering 1000 m), width scales with transform resolution
    tr20 = from_origin(0.0, 1000.0, 20.0, 20.0)
    g20 = np.full((50, 50), 600.0, dtype="float32")
    n20 = np.full((50, 50), 2200.0, dtype="float32")
    g20[23:27, 10:40] = 2400.0
    n20[23:27, 10:40] = 400.0
    status20, width20 = a1_border_water.classify_crossing_chip(g20, n20, tr20, border, bd, center)
    assert status20 == "confirmed"
    assert width20 >= 20 and width20 % 20 == 0


def test_a1_retry_partial_season_preserves_valid_and_clears_stale_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    crossings = pd.DataFrame(
        {"HYRIV_ID": [1, 2], "RIVER_ID": [10, 20], "lon": [90.0, 90.1], "lat": [25.0, 25.1]},
        index=[0, 1],
    )
    results = crossings.assign(
        dry_status=["confirmed", "confirmed"],
        dry_width_m=[120.0, 80.0],
        dry_scene=["S2_DRY_0", "S2_DRY_1"],
        dry_cloud=[1.2, 2.3],
        monsoon_status=["confirmed", "error:TimeoutError"],
        monsoon_width_m=[200.0, 50.0],
        monsoon_scene=["S2_MON_0", "STALE_SCENE"],
        monsoon_cloud=[5.0, 9.9],
    )
    c_csv = tmp_path / "crossings.csv"
    r_csv = tmp_path / "results.csv"
    crossings.to_csv(c_csv, index=False)
    results.to_csv(r_csv, index=True)

    seen_seasons: list[list[str]] = []

    def fake_one(r, border, bd, catalog=None, seasons=None):
        seen_seasons.append(list(seasons))
        return {
            "idx": r.Index,
            "monsoon_status": "nodata",
            "monsoon_width_m": np.nan,
            "monsoon_scene": np.nan,
            "monsoon_cloud": np.nan,
        }

    monkeypatch.setattr(a1_border_water, "load_border", lambda _raw: (None, None))
    monkeypatch.setattr(a1_border_water, "one", fake_one)

    out = a1_retry.retry_results("unused_raw", results_path=str(r_csv), crossings_path=str(c_csv))
    assert seen_seasons == [["monsoon"]]
    # Already-valid dry season on row 1 must be preserved untouched
    assert out.loc[1, "dry_status"] == "confirmed"
    assert out.loc[1, "dry_width_m"] == 80.0
    assert out.loc[1, "dry_scene"] == "S2_DRY_1"
    # Retried monsoon season updated to nodata and stale metadata cleared
    assert out.loc[1, "monsoon_status"] == "nodata"
    assert pd.isna(out.loc[1, "monsoon_width_m"])
    assert pd.isna(out.loc[1, "monsoon_scene"])
    assert pd.isna(out.loc[1, "monsoon_cloud"])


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
    assert s["crossings_both_confirmed"] == 223
    assert s["crossings_dry_only"] == 34
    assert s["crossings_monsoon_only"] == 148
    assert s["crossings_either_confirmed"] == 405
    assert s["crossings_dry_only"] + s["crossings_monsoon_only"] + s["crossings_both_confirmed"] == 405
    assert s["rivers_total"] == 624
    assert s["rivers_dry_confirmed"] == 105
    assert s["rivers_monsoon_confirmed"] == 147
    assert s["rivers_either_confirmed"] == 157
    assert s["median_width_dry_m"] == pytest.approx(160.0)
    assert s["median_width_monsoon_m"] == pytest.approx(220.0)
    assert s["confirmed_zero_width_dry"] == 0
    assert s["confirmed_zero_width_monsoon"] == 1
    assert int(s["direction_table"].loc["into_BD", "either_c"]) == 218
    assert int(s["direction_table"].loc["out_of_BD", "either_c"]) == 187
    assert int(s["strahler_table"].loc[6, "either_c"]) == 38
    assert int(s["strahler_table"].loc[8, "either_c"]) == 10
    assert int(s["division_table"].loc["Rangpur", "dry_c"]) == 82
    assert int(s["division_table"].loc["Rangpur", "monsoon_c"]) == 118
    assert int(s["division_table"].loc["Sylhet", "dry_c"]) == 77
    assert int(s["division_table"].loc["Sylhet", "monsoon_c"]) == 96
    assert int(s["gsw_table"].loc[">=50", ("anyc", "sum")]) == 80
    assert int(s["gsw_table"].loc[">=50", ("anyc", "count")]) == 87
    assert int(s["gsw_table"].loc["<10", ("anyc", "sum")]) == 21
    assert int(s["gsw_table"].loc["<10", ("anyc", "count")]) == 434


def test_a0_nan_inf_parameter_rejection_and_missing_cloud_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    """NaN/Inf geometry arguments must fail fast, and STAC items missing eo:cloud_cover must be skipped."""
    from types import SimpleNamespace

    g = np.full((10, 10), 2000.0, dtype="float32")
    n = np.full((10, 10), 500.0, dtype="float32")
    for bad_res in (float("nan"), float("inf"), -float("inf"), -10.0):
        with pytest.raises(ValueError, match="finite and positive"):
            a0_pilot.compute_ndwi_water_share(g, n, res=bad_res)
    for bad_radius in (float("nan"), float("inf"), -float("inf"), -0.1):
        with pytest.raises(ValueError, match="finite and non-negative"):
            a0_pilot.compute_ndwi_water_share(g, n, res=10.0, radius_m=bad_radius)

    items = [
        SimpleNamespace(id="S2_NO_CLOUD", properties={"eo:cloud_cover": None}),
        SimpleNamespace(id="S2_VALID", properties={"eo:cloud_cover": 4.2}),
    ]
    fake_cat = SimpleNamespace(search=lambda **_kw: SimpleNamespace(items=lambda: iter(items)))
    monkeypatch.setattr(a0_pilot, "chip", lambda _it, band, _lon, _lat: (g if band == "B03" else n, 10.0))
    res = a0_pilot.water_share(90.0, 25.0, "2024-01-01/2024-03-31", 10, catalog=fake_cat)
    assert res == {"scene": "S2_VALID", "cloud": 4.2, "water_share": 1.0}


def test_a1_classify_invalid_geometry_params_and_missing_cloud_scene() -> None:
    """Invalid transform/window parameters must raise ValueError, and scene() must skip None cloud cover."""
    from types import SimpleNamespace

    transform, center, border, bd = _synthetic_chip_grid()
    g = np.full((20, 20), 600.0, dtype="float32")
    n = np.full((20, 20), 2200.0, dtype="float32")

    for bad_half in (0.0, -50.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="half_m"):
            a1_border_water.classify_crossing_chip(g, n, transform, border, bd, center, half_m=bad_half)
    for bad_search in (0.0, -10.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="search_m"):
            a1_border_water.classify_crossing_chip(g, n, transform, border, bd, center, search_m=bad_search)
    bad_tr = from_origin(0.0, 1000.0, 10.0, 0.0)
    with pytest.raises(ValueError, match="Invalid pixel size"):
        a1_border_water.classify_crossing_chip(g, n, bad_tr, border, bd, center)

    items = [
        SimpleNamespace(id="S2_NONE_CC", properties={}),
        SimpleNamespace(id="S2_BEST", properties={"eo:cloud_cover": 3.5}),
        SimpleNamespace(id="S2_CLOUDY", properties={"eo:cloud_cover": 9.1}),
    ]
    fake_cat = SimpleNamespace(search=lambda **_kw: SimpleNamespace(items=lambda: iter(items)))
    picked = a1_border_water.scene(90.0, 25.0, "2024-01-01/2024-03-31", 10, catalog=fake_cat)
    assert picked is not None and picked.id == "S2_BEST"


def test_a1_retry_patches_all_nan_scene_column_on_pandas3(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Retrying when a scene column was read as float64 (all-NaN) must not crash with pandas 3 TypeError."""
    crossings = pd.DataFrame(
        {"HYRIV_ID": [1], "RIVER_ID": [10], "lon": [90.0], "lat": [25.0]},
        index=[0],
    )
    results = crossings.assign(
        dry_status=["confirmed"],
        dry_width_m=[100],
        dry_scene=["S2_DRY_0"],
        dry_cloud=[1.5],
        monsoon_status=["error:TimeoutError"],
        monsoon_width_m=[np.nan],
        monsoon_scene=[np.nan],
        monsoon_cloud=[np.nan],
    )
    c_csv = tmp_path / "crossings.csv"
    r_csv = tmp_path / "results.csv"
    crossings.to_csv(c_csv, index=False)
    results.to_csv(r_csv, index=True)

    def fake_one(r, border, bd, catalog=None, seasons=None):
        return {
            "idx": r.Index,
            "monsoon_status": "confirmed",
            "monsoon_width_m": 140.0,
            "monsoon_scene": "S2A_MSIL2A_20240901T042701",
            "monsoon_cloud": 8.2,
        }

    monkeypatch.setattr(a1_border_water, "load_border", lambda _raw: (None, None))
    monkeypatch.setattr(a1_border_water, "one", fake_one)

    out = a1_retry.retry_results("unused_raw", results_path=str(r_csv), crossings_path=str(c_csv))
    assert out.loc[0, "monsoon_status"] == "confirmed"
    assert out.loc[0, "monsoon_scene"] == "S2A_MSIL2A_20240901T042701"
    assert out.loc[0, "monsoon_width_m"] == pytest.approx(140.0)
    assert out.loc[0, "monsoon_cloud"] == pytest.approx(8.2)


def test_a1_empty_bd_geom_nonnumeric_cloud_atomic_retry_and_safe_summary_median(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Empty bd_geom, string cloud_cover, missing retry indices, and all-NaN summary widths must fail/handle cleanly."""
    from types import SimpleNamespace

    from shapely.geometry import Polygon

    transform, center, border, _bd = _synthetic_chip_grid()
    g = np.full((100, 100), 600.0, dtype="float32")
    n = np.full((100, 100), 2200.0, dtype="float32")
    g[47:53, 20:80] = 2400.0
    n[47:53, 20:80] = 400.0

    # Empty Bangladesh polygon must not raise ValueError inside rasterio.features.rasterize
    assert a1_border_water.classify_crossing_chip(g, n, transform, border, Polygon(), center) == (
        "no_water_crossing",
        0,
    )

    # Non-numeric/boolean cloud_cover values must be skipped; string numeric values parsed safely
    items = [
        SimpleNamespace(id="S2_BAD_STR", properties={"eo:cloud_cover": "N/A"}),
        SimpleNamespace(id="S2_BOOL", properties={"eo:cloud_cover": True}),
        SimpleNamespace(id="S2_STR_NUM", properties={"eo:cloud_cover": "4.26"}),
    ]
    fake_cat = SimpleNamespace(search=lambda **_kw: SimpleNamespace(items=lambda: iter(items)))
    picked = a1_border_water.scene(90.0, 25.0, "2024-01-01/2024-03-31", 10, catalog=fake_cat)
    assert picked is not None and picked.id == "S2_STR_NUM"
    monkeypatch.setattr(a0_pilot, "chip", lambda _it, band, _lon, _lat: (g[:10, :10] if band == "B03" else n[:10, :10], 10.0))
    ws = a0_pilot.water_share(90.0, 25.0, "2024-01-01/2024-03-31", 10, catalog=fake_cat)
    assert ws["scene"] == "S2_STR_NUM" and ws["cloud"] == pytest.approx(4.3)

    # Missing retry indices in crossings.csv must fail fast with KeyError before loading shapefiles
    bad_results = pd.DataFrame(
        {
            "dry_status": ["error:TimeoutError"],
            "monsoon_status": ["confirmed"],
        },
        index=[9999],
    )
    r_csv = tmp_path / "bad_results.csv"
    c_csv = tmp_path / "small_crossings.csv"
    bad_results.to_csv(r_csv, index=True)
    pd.DataFrame({"HYRIV_ID": [1], "RIVER_ID": [10], "lon": [90.0], "lat": [25.0]}).to_csv(c_csv, index=False)
    with pytest.raises(KeyError, match="Retry indices missing"):
        a1_retry.retry_results("unused_raw", results_path=str(r_csv), crossings_path=str(c_csv))

    # _safe_median and summarize_a1 must handle all-NaN / object-typed width columns cleanly
    assert np.isnan(a1_summary._safe_median(pd.Series(["bad", np.nan], dtype="object")))
    synth = pd.DataFrame(
        {
            "HYRIV_ID": [1],
            "RIVER_ID": [10],
            "direction": ["into_BD"],
            "ORD_STRA": [4],
            "division": ["Rangpur"],
            "gsw_max_occ": [55.0],
            "UPLAND_SKM": [100.0],
            "dry_status": ["confirmed"],
            "dry_width_m": ["0"],
            "monsoon_status": ["confirmed"],
            "monsoon_width_m": [np.nan],
        }
    )
    s_csv = tmp_path / "synth_a1.csv"
    synth.to_csv(s_csv, index=False)
    s_out = a1_summary.summarize_a1(str(s_csv))
    assert s_out["confirmed_zero_width_dry"] == 1
    assert s_out["median_width_dry_m"] == pytest.approx(0.0)
    assert np.isnan(s_out["median_width_monsoon_m"])
