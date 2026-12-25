"""End-to-end integrity checks for all committed datasets, metrics, and notebooks."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import nbformat
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_crossings_dataset_schema_and_hydrorivers_threshold() -> None:
    df = pd.read_csv(REPO_ROOT / "data/crossings.csv")
    assert len(df) == 1675
    assert df["RIVER_ID"].nunique() == 624
    assert df["direction"].value_counts().to_dict() == {"into_BD": 961, "out_of_BD": 714}
    # Official HydroRIVERS v1.0 inclusion rule: catchment >= 10 km^2 OR mean discharge >= 0.1 m^3/s
    assert ((df["UPLAND_SKM"] >= 10.0) | (df["DIS_AV_CMS"] >= 0.1)).all()
    assert df["lon"].between(88.0, 93.0).all()
    assert df["lat"].between(20.5, 26.8).all()


def test_sen1floods11_results_tables() -> None:
    robust = pd.read_csv(REPO_ROOT / "models/a2_results_robust_s1f11.csv")
    base = pd.read_csv(REPO_ROOT / "models/a2_results_s1f11.csv")
    assert len(robust) == 6
    assert len(base) == 2

    s1_test = robust[robust["set"] == "Sen1Floods11 test"].sort_values("seed")
    bolivia = robust[robust["set"] == "Bolivia hold-out"].sort_values("seed")
    assert s1_test["unet_iou"].tolist() == [0.665, 0.666, 0.661]
    assert bolivia["unet_iou"].tolist() == [0.698, 0.697, 0.648]
    assert s1_test["otsu_iou"].unique().tolist() == [0.21]
    assert bolivia["otsu_iou"].unique().tolist() == [0.351]


def test_checkset_v1_metadata_and_finetune_metrics() -> None:
    idx1 = pd.read_csv(REPO_ROOT / "a2_bd/index.csv")
    qc1 = pd.read_csv(REPO_ROOT / "a2_bd/qc_decisions.csv")
    assert len(idx1) == 78 and len(qc1) == 78
    assert set(idx1.id) == set(qc1.id)
    assert qc1.decision.value_counts().to_dict() == {"keep": 61, "reject": 17}
    assert qc1[qc1.decision == "reject"].reason.value_counts().to_dict() == {
        "unmasked cumulus": 13,
        "haze/unmasked cumulus": 4,
    }
    kept = idx1[idx1.id.isin(qc1[qc1.decision == "keep"].id)]
    assert kept.band.value_counts().to_dict() == {"high": 50, "low": 11}
    assert kept.id.str.extract(r"_(T\d\d[A-Z]{3})_")[0].nunique() == 19
    assert kept.id.str[3:11].nunique() == 8

    expected_mps = {
        "tile_s1f11": (0.815, 0.004),
        "date_s1f11": (0.823, 0.009),
        "tile_imagenet": (0.814, 0.011),
        "date_imagenet": (0.809, 0.008),
    }
    for name, (exp_mean, exp_sd) in expected_mps.items():
        df = pd.read_csv(REPO_ROOT / f"a2_bd/bd_finetune_results_{name}.csv")
        assert len(df) == 183  # 3 seeds x 61 chips
        totals = df.groupby("seed")[["I", "U"]].sum()
        per = totals["I"] / totals["U"]
        assert round(float(per.mean()), 3) == pytest.approx(exp_mean)
        assert round(float(per.std()), 3) == pytest.approx(exp_sd)


def test_checkset_v2_metadata_zero_shot_and_finetune_consistency() -> None:
    idx1 = pd.read_csv(REPO_ROOT / "a2_bd/index.csv")
    idx2 = pd.read_csv(REPO_ROOT / "a2_bd_v2/index.csv")
    qc2 = pd.read_csv(REPO_ROOT / "a2_bd_v2/qc_decisions.csv")
    dd2 = pd.read_csv(REPO_ROOT / "a2_bd_v2/dedupe_dropped.csv")

    assert len(idx2) == 358 and len(qc2) == 358 and len(dd2) == 28
    assert set(idx2.id) == set(qc2.id)
    assert set(idx1.id).isdisjoint(set(idx2.id))
    assert qc2.decision.value_counts().to_dict() == {"keep": 323, "reject": 35}

    kept_pre = idx2[idx2.id.isin(qc2[qc2.decision == "keep"].id)]
    kept = kept_pre[~kept_pre.id.isin(set(dd2.id))]
    assert len(kept) == 295
    assert kept.band.value_counts().to_dict() == {"high": 264, "low": 31}
    assert kept.id.str.extract(r"_(T\d\d[A-Z]{3})_")[0].nunique() == 27
    assert kept.id.str[3:11].nunique() == 36
    assert kept.s2_datetime.str[:4].value_counts().sort_index().to_dict() == {
        "2019": 98,
        "2020": 21,
        "2021": 26,
        "2022": 105,
        "2023": 45,
    }

    # Zero-shot v2: exact match for both 295 deduped and 323 raw committed rows
    dropped = set(dd2.id)
    expected_zs = {
        "bd_eval_robust_s20260927.csv": (0.273, 0.266),
        "bd_eval_robust_s1.csv": (0.166, 0.161),
        "bd_eval_robust_s2.csv": (0.108, 0.106),
        "bd_eval_l4_model.csv": (0.055, 0.056),
    }
    for fname, (exp_295, exp_323) in expected_zs.items():
        df = pd.read_csv(REPO_ROOT / "a2_bd_v2" / fname)
        f = df[~df.id.isin(dropped)]
        assert len(df) == 323 and len(f) == 295
        assert round(float(f.unet_I.sum() / f.unet_U.sum()), 3) == pytest.approx(exp_295)
        assert round(float(df.unet_I.sum() / df.unet_U.sum()), 3) == pytest.approx(exp_323)
        assert round(float(f.otsu_I.sum() / f.otsu_U.sum()), 3) == pytest.approx(0.468)
        assert round(float(df.otsu_I.sum() / df.otsu_U.sum()), 3) == pytest.approx(0.472)

    # Fine-tune v2: verify 0 cross-fold twin leakage and exact committed metrics (295 deduped & 323 raw)
    expected_ft = {
        "tile_s1f11": ((0.800, 0.008), (0.802, 0.008)),
        "date_s1f11": ((0.804, 0.003), (0.805, 0.003)),
        "tile_imagenet": ((0.797, 0.004), (0.799, 0.004)),
        "date_imagenet": ((0.806, 0.002), (0.807, 0.002)),
    }
    for name, ((m295, s295), (m323, s323)) in expected_ft.items():
        df = pd.read_csv(REPO_ROOT / f"a2_bd_v2/bd_finetune_results_{name}.csv")
        assert len(df) == 969  # 3 seeds x 323 chips
        # Verify every reprocessed twin landed in the same fold (0 cross-fold leakage)
        fold_map = df[df.seed == 1].set_index("id")["fold"]
        assert all(fold_map[r.id] == fold_map[r.kept_twin_id] for _, r in dd2.iterrows())

        f = df[~df.id.isin(dropped)]
        per_295 = f.groupby("seed")[["I", "U"]].sum()
        iou_295 = per_295["I"] / per_295["U"]
        per_323 = df.groupby("seed")[["I", "U"]].sum()
        iou_323 = per_323["I"] / per_323["U"]
        assert round(float(iou_295.mean()), 3) == pytest.approx(m295)
        assert round(float(iou_295.std()), 3) == pytest.approx(s295)
        assert round(float(iou_323.mean()), 3) == pytest.approx(m323)
        assert round(float(iou_323.std()), 3) == pytest.approx(s323)


def test_notebooks_are_valid_and_builders_work() -> None:
    nb_files = sorted((REPO_ROOT / "notebooks").glob("*.ipynb"))
    assert len(nb_files) == 5
    for p in nb_files:
        nb = nbformat.read(p, as_version=4)
        assert len(nb.cells) >= 6
        # Every cell must have an explicit nbformat 4.5 id field (no MissingIDFieldWarning)
        assert all(bool(c.get("id")) for c in nb.cells), f"Missing cell id in {p.name}"
        # Must also round-trip cleanly as strict JSON
        json.loads(p.read_text(encoding="utf-8"))

    sys.path.insert(0, str(REPO_ROOT / "notebooks/a2"))
    import build_nb  # noqa: E402
    import build_nb03  # noqa: E402

    nb02 = build_nb.build_notebook()
    nb03_v1 = build_nb03.build_notebook("v1")
    nb03_v2 = build_nb03.build_notebook("v2")
    assert len(nb02.cells) == 8
    assert len(nb03_v1.cells) == 8
    assert len(nb03_v2.cells) == 8
    assert "dedupe_dropped.csv" in "".join(nb03_v2.cells[3].source)
    assert "dedupe_dropped.csv" not in "".join(nb03_v1.cells[3].source)

    # Committed unexecuted notebooks must match their builder scripts cell-for-cell
    for path_str, generated in [
        ("notebooks/02_flood_radar_unet.ipynb", nb02),
        ("notebooks/03b_bangladesh_checkset_v2_finetune.ipynb", nb03_v2),
    ]:
        disk = json.loads((REPO_ROOT / path_str).read_text(encoding="utf-8"))
        gen = json.loads(json.dumps(generated))
        disk_src = ["".join(c["source"]) if isinstance(c["source"], list) else c["source"] for c in disk["cells"]]
        gen_src = ["".join(c["source"]) if isinstance(c["source"], list) else c["source"] for c in gen["cells"]]
        assert disk_src == gen_src, f"{path_str} drifted from its builder script"


def test_a2_summary_reproduces_metrics_regimes_and_cluster_inference() -> None:
    import a2_summary

    s = a2_summary.summarize_a2(REPO_ROOT)

    # Check-set metadata and exact gap_hours bounds
    assert s["v1_meta"]["final_chips"] == 61
    assert s["v2_meta"]["final_chips"] == 295
    assert s["v2_meta"]["gap_hours_all"][0] == pytest.approx(4.480242, abs=1e-4)
    assert s["v2_meta"]["gap_hours_final"][0] == pytest.approx(4.493362, abs=1e-4)
    assert s["v2_meta"]["gap_hours_final"][1] == pytest.approx(19.539251, abs=1e-4)

    # Backscatter calibration shift on land-dominated (low-water) chips vs Sen1Floods11 MU
    assert s["v1_meta"]["vv_shift_land_db"] == pytest.approx(3.81, abs=0.02)
    assert s["v1_meta"]["vh_shift_land_db"] == pytest.approx(4.20, abs=0.02)
    assert s["v2_meta"]["vv_shift_land_db"] == pytest.approx(3.48, abs=0.02)
    assert s["v2_meta"]["vh_shift_land_db"] == pytest.approx(3.86, abs=0.02)

    # Water-regime stratification: Otsu collapses on low-water chips; fine-tuning lifts both bands
    assert s["v2_otsu_by_band_295"]["high"] == pytest.approx(0.522, abs=0.001)
    assert s["v2_otsu_by_band_295"]["low"] == pytest.approx(0.023, abs=0.001)
    assert s["v2_finetune"]["tile_s1f11"]["by_band_295"]["high"] == pytest.approx(0.804, abs=0.001)
    assert s["v2_finetune"]["tile_s1f11"]["by_band_295"]["low"] == pytest.approx(0.298, abs=0.001)
    assert s["v1_finetune"]["tile_s1f11"]["by_band"]["low"] == pytest.approx(0.315, abs=0.001)
    assert s["v1_finetune"]["tile_imagenet"]["by_band"]["low"] == pytest.approx(0.173, abs=0.001)

    # Cluster-level paired inference across 27 MGRS tiles and 36 acquisition dates
    ct_tile = s["v2_cluster_tests"]["tile"]
    ct_date = s["v2_cluster_tests"]["date"]
    assert ct_tile["n_clusters"] == 27 and ct_tile["s1f11_beats_otsu"] == 27
    assert ct_tile["mean_diff_vs_otsu"] == pytest.approx(0.283, abs=0.002)
    assert ct_tile["p_vs_otsu"] < 1e-9
    assert ct_tile["p_s1f11_vs_imagenet"] > 0.5
    assert ct_date["n_clusters"] == 36 and ct_date["s1f11_beats_otsu"] == 34
    assert ct_date["mean_diff_vs_otsu"] == pytest.approx(0.255, abs=0.002)
    assert ct_date["p_vs_otsu"] < 1e-9
    assert ct_date["p_s1f11_vs_imagenet"] > 0.1


def test_scan_stats_and_table_mathematical_invariants() -> None:
    # A1 results table must share exact 11 crossing metadata columns with data/crossings.csv
    cr = pd.read_csv(REPO_ROOT / "data/crossings.csv")
    a1 = pd.read_csv(REPO_ROOT / "a1_results.csv", index_col=0)
    assert len(cr) == len(a1) == 1675
    for col in cr.columns:
        pd.testing.assert_series_equal(cr[col], a1[col], check_names=True)

    # Scan stats must reconcile with committed index.csv chip counts
    for folder, expect_zero_diff in [("a2_bd", True), ("a2_bd_v2", False)]:
        st = json.loads((REPO_ROOT / folder / "scan_stats.json").read_text(encoding="utf-8"))
        idx = pd.read_csv(REPO_ROOT / folder / "index.csv")
        assert st["kept_high"] + st["kept_low"] == len(idx)
        assert idx.band.value_counts().to_dict() == {"high": st["kept_high"], "low": st["kept_low"]}
        window_skips = sum(v for k, v in st["skip_reasons"].items() if k != "no_overlap_bd")
        diff = st["window_scan_count"] - (window_skips + st["kept_high"] + st["kept_low"])
        if expect_zero_diff:
            assert diff == 0
        else:
            # In v2, 345 valid low-water windows hit MAX_TOTAL_LOW=40 prior to cap_low logging
            assert diff == 345

    # Every committed fine-tuning and v2 zero-shot CSV must satisfy 0 <= I <= U and unique keys
    for folder in ("a2_bd", "a2_bd_v2"):
        for name in ("tile_s1f11", "date_s1f11", "tile_imagenet", "date_imagenet"):
            df = pd.read_csv(REPO_ROOT / folder / f"bd_finetune_results_{name}.csv")
            assert (df["I"] >= 0).all() and (df["U"] >= df["I"]).all()
            assert not df.duplicated(subset=["seed", "id"]).any()
    for fname in (
        "bd_eval_robust_s20260927.csv",
        "bd_eval_robust_s1.csv",
        "bd_eval_robust_s2.csv",
        "bd_eval_l4_model.csv",
    ):
        df = pd.read_csv(REPO_ROOT / "a2_bd_v2" / fname)
        assert (df["unet_I"] >= 0).all() and (df["unet_U"] >= df["unet_I"]).all()
        assert (df["otsu_I"] >= 0).all() and (df["otsu_U"] >= df["otsu_I"]).all()
        assert not df["id"].duplicated().any()


def test_pyproject_packaging_metadata() -> None:
    if sys.version_info >= (3, 11):
        import tomllib
    else:
        tomllib = pytest.importorskip("tomli")

    cfg = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert cfg["build-system"]["build-backend"] == "setuptools.build_meta"
    assert cfg["project"]["license"] == "MIT"
    assert cfg["project"]["license-files"] == ["LICENSE"]
    py_modules = cfg["tool"]["setuptools"]["py-modules"]
    assert py_modules, "py-modules must list top-level modules for flat-layout editable install"
    for mod in py_modules:
        assert (REPO_ROOT / f"{mod}.py").is_file(), f"Missing declared module: {mod}.py"
    assert cfg["tool"]["setuptools"]["packages"] == []


def test_a2_summary_zero_union_guards_and_all_seed_fold_invariance() -> None:
    """Summary helpers must handle U==0 safely, and every committed fine-tune CSV must keep folds identical across seeds."""
    import numpy as np

    import a2_summary

    assert np.isnan(a2_summary._pooled_iou(pd.Series([0, 0]), pd.Series([0, 0])))
    empty_stats = a2_summary._seed_pooled_stats(pd.DataFrame(columns=["seed", "I", "U"]))
    assert empty_stats["per_seed"] == {} and np.isnan(empty_stats["mean"]) and np.isnan(empty_stats["sd"])

    zero_u_df = pd.DataFrame([{"seed": 1, "I": 0, "U": 0}, {"seed": 2, "I": 5, "U": 10}])
    zu_stats = a2_summary._seed_pooled_stats(zero_u_df)
    assert np.isnan(zu_stats["per_seed"][1]) and zu_stats["per_seed"][2] == pytest.approx(0.5)
    assert zu_stats["mean"] == pytest.approx(0.5)

    for folder in ("a2_bd", "a2_bd_v2"):
        for name in ("tile_s1f11", "date_s1f11", "tile_imagenet", "date_imagenet"):
            df = pd.read_csv(REPO_ROOT / folder / f"bd_finetune_results_{name}.csv")
            piv = df.pivot(index="id", columns="seed", values="fold")
            assert sorted(piv.columns) == [1, 2, 20260927]
            assert (piv.nunique(axis=1) == 1).all(), f"Fold assignment drifted across seeds in {folder}/{name}"


def test_readme_primary_source_dec2026_benchmarks_and_counts() -> None:
    """Verify internal arithmetic of Dec 2026 BBS/MoF benchmarks and exact A1/A2 counts cited in README.md."""
    # BBS final FY2025-26 clean rice reconciliation (signed 2026-12-21, checked 2026-12-25)
    aus_mt, aman_mt, boro_mt = 2_708_191, 17_358_980, 21_038_729
    total_rice_mt = aus_mt + aman_mt + boro_mt
    assert total_rice_mt == 41_105_900
    assert round((total_rice_mt - 40_629_884) / 40_629_884 * 100, 2) == pytest.approx(1.17)
    assert round(boro_mt / total_rice_mt * 100, 1) == pytest.approx(51.2)
    assert round(aman_mt / total_rice_mt * 100, 1) == pytest.approx(42.2)

    # MoF FY2026-27 climate budget adaptation reconciliation (checked 2026-12-25)
    climate_fy27_cr = 51_746.16
    climate_fy26_orig_cr = 41_208.97
    adapt_fy27_cr = 21_869.01 + 12_660.19 + 4_376.75
    assert adapt_fy27_cr == pytest.approx(38_905.95)
    assert round((climate_fy27_cr - climate_fy26_orig_cr) / climate_fy26_orig_cr * 100, 2) == pytest.approx(25.57)
    assert round(adapt_fy27_cr / climate_fy27_cr * 100, 2) == pytest.approx(75.19)
    assert round((4_376.75 - 2_379.05) / 2_379.05 * 100, 2) == pytest.approx(83.97)

    # Cross-check key headline counts and verified Dec 2026 figures in README.md
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    for token in (
        "1,675",
        "624",
        "41,105,900 MT",
        "21.039 million MT",
        "51,746.16 crore",
        "38,905.95 crore",
        "USD 230 billion",
        "USD 488 million",
        "17 river stations",
        "16 rain gauges",
        "45-test",
        "deluair/bd-open-data@115a61c",
    ):
        assert token in readme, f"Expected verified token missing from README.md: {token}"


def test_a2_summary_post_dedupe_v2_and_small_cluster_guard(tmp_path: Path) -> None:
    """summarize_a2() must work on post-dedupe v2 fine-tune CSVs (295 chips) without KeyError on dropped twins."""
    import shutil

    import numpy as np

    import a2_summary

    # Mirror the committed CSV artifacts into tmp_path and strip the 28 dropped twins from v2 fine-tune CSVs
    for sub in ("models", "a2_bd", "a2_bd_v2"):
        (tmp_path / sub).mkdir()
    for p in (REPO_ROOT / "models").glob("*.csv"):
        shutil.copy2(p, tmp_path / "models" / p.name)
    for sub in ("a2_bd", "a2_bd_v2"):
        for p in (REPO_ROOT / sub).glob("*.csv"):
            shutil.copy2(p, tmp_path / sub / p.name)

    dropped = set(pd.read_csv(tmp_path / "a2_bd_v2/dedupe_dropped.csv").id)
    for name in a2_summary.FINETUNE_VARIANTS:
        p = tmp_path / f"a2_bd_v2/bd_finetune_results_{name}.csv"
        df = pd.read_csv(p)
        df[~df.id.isin(dropped)].to_csv(p, index=False)

    s = a2_summary.summarize_a2(tmp_path)
    for name in a2_summary.FINETUNE_VARIANTS:
        assert s["v2_finetune"][name]["twin_pairs_present"] == 0
        assert s["v2_finetune"][name]["twin_same_fold"] == 0
        assert s["v2_finetune"][name]["deduped_295"]["mean"] == pytest.approx(
            s["v2_finetune"][name]["raw_323"]["mean"]
        )

    # Degenerate single-cluster case (< 2 clusters) must return NaN t-stat/p-value cleanly
    one_tile_id = pd.read_csv(tmp_path / "a2_bd_v2/bd_finetune_results_tile_s1f11.csv").id.iloc[0]
    for name in ("tile_s1f11", "tile_imagenet"):
        p = tmp_path / f"a2_bd_v2/bd_finetune_results_{name}.csv"
        df = pd.read_csv(p)
        df[df.id == one_tile_id].to_csv(p, index=False)
    s_small = a2_summary.summarize_a2(tmp_path)
    assert s_small["v2_cluster_tests"]["tile"]["n_clusters"] == 1
    assert np.isnan(s_small["v2_cluster_tests"]["tile"]["t_vs_otsu"])
    assert np.isnan(s_small["v2_cluster_tests"]["tile"]["p_vs_otsu"])


def test_readme_atlas_parts_12_13_15_arithmetic_invariants() -> None:
    """Re-derive every Part 12, 13, and 15 external benchmark ratio cited in README.md."""
    import math

    # Part 12: World Bank Pink Sheet (Nov 2026 actuals) & Global Climate Finance
    assert round((512.0 - 368.0) / 368.0 * 100, 2) == pytest.approx(39.13)
    assert round((414.4 - 856.9) / 856.9 * 100, 2) == pytest.approx(-51.64)
    assert round((414.4 - 409.3) / 409.3 * 100, 2) == pytest.approx(1.25)
    assert round((779.8 - 708.3) / 708.3 * 100, 2) == pytest.approx(10.09)
    assert round(488.0 / 22_000.0 * 100, 2) == pytest.approx(2.22)
    assert round(7.6 / 22.0 * 100, 2) == pytest.approx(34.55)
    ncqg_gap = 1300.0 - 460.0
    assert ncqg_gap == pytest.approx(840.0)

    # Part 15: Rural share, ND-GAIN 2026 formula, WRI 2026 geometric mean, DGHS Dengue CFR
    assert round(100.0 - 33.24, 2) == pytest.approx(66.76)
    nd_gap = 0.284277 - 0.543534
    assert round(nd_gap, 4) == pytest.approx(-0.2593)
    assert round((nd_gap + 1.0) * 50.0, 2) == pytest.approx(37.04)
    assert round(math.sqrt(15.91 * 41.51), 2) == pytest.approx(25.70)
    assert round(565 / 194_786 * 100, 4) == pytest.approx(0.2901)

    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    for token in (
        "USD 512.00/mt",
        "+39.13% YoY",
        "USD 414.40/mt",
        "USD 779.80/mt",
        "2,999.9 MMT",
        "32.6%",
        "265.7 million",
        "175.69 million",
        "177.82 million",
        "66.76%",
        "37.04",
        "14 / 193",
        "194,786",
        "0.2901%",
        "USD 22.0 billion",
        "USD 840 billion/yr",
    ):
        assert token in readme, f"Expected verified Part 12/13/15 token missing from README.md: {token}"
