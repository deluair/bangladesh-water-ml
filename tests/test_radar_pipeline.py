"""Unit tests for Stage A2 radar chipping, QC rendering, deduplication, eval, and fine-tuning."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import rasterio
import torch
from rasterio.crs import CRS
from rasterio.transform import from_origin
from shapely.geometry import box, mapping

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "a2_bd"))
sys.path.insert(0, str(REPO_ROOT / "a2_bd_v2"))

import bd_eval  # noqa: E402
import bd_finetune  # noqa: E402
import check_pilot_chips  # noqa: E402
import step1_search  # noqa: E402
import step2_chips  # noqa: E402
import step2b_reindex  # noqa: E402
import step2c_dedupe  # noqa: E402
import step3_qc  # noqa: E402


def _write_chip_pair(
    chips_dir: Path,
    chip_id: str,
    s1_arr: np.ndarray,
    label_arr: np.ndarray,
    dtype: str = "float32",
) -> tuple[Path, Path]:
    chips_dir.mkdir(parents=True, exist_ok=True)
    h, w = label_arr.shape
    tr = from_origin(90.0, 24.0, 0.0001, 0.0001)
    s1_path = chips_dir / f"{chip_id}_S1.tif"
    lbl_path = chips_dir / f"{chip_id}_Label.tif"
    with rasterio.open(
        s1_path,
        "w",
        driver="GTiff",
        dtype=dtype,
        count=s1_arr.shape[0],
        height=h,
        width=w,
        crs=CRS.from_epsg(4326),
        transform=tr,
    ) as dst:
        dst.write(s1_arr.astype(dtype))
    with rasterio.open(
        lbl_path,
        "w",
        driver="GTiff",
        dtype="int16",
        count=1,
        height=h,
        width=w,
        crs=CRS.from_epsg(4326),
        transform=tr,
        nodata=-1,
    ) as dst:
        dst.write(label_arr.astype("int16"), 1)
    return s1_path, lbl_path


def test_step1_iso_parsing_and_nearest_s1_selection() -> None:
    s2_dt = step1_search.parse_iso_utc("2024-09-12T04:27:01Z")
    s2_geom = box(90.0, 23.0, 91.0, 24.0)

    # Closer in time (1h) but disjoint spatially -> must be skipped
    s1_far_space = SimpleNamespace(
        id="S1_DISJOINT",
        properties={"datetime": "2024-09-12T05:27:01Z"},
        geometry=mapping(box(95.0, 23.0, 96.0, 24.0)),
    )
    # Intersecting, 6h gap
    s1_near = SimpleNamespace(
        id="S1_NEAR",
        properties={"datetime": "2024-09-11T22:27:01Z"},
        geometry=mapping(box(90.5, 23.5, 91.5, 24.5)),
    )
    # Intersecting, 12h gap
    s1_later = SimpleNamespace(
        id="S1_LATER",
        properties={"datetime": "2024-09-12T16:27:01Z"},
        geometry=mapping(box(90.2, 23.2, 91.2, 24.2)),
    )

    best, gap = step1_search.select_nearest_s1(s2_dt, s2_geom, [s1_far_space, s1_later, s1_near])
    assert best is not None and best.id == "S1_NEAR"
    assert gap == pytest.approx(6.0)


def test_step2_grid_extent_and_chip_labeling() -> None:
    tr, width, height = step2_chips.grid_extent(90.0, 23.0, 90.05, 23.05, step2_chips.PIXEL, pad_px=8)
    assert isinstance(width, int) and isinstance(height, int)
    assert width > 500 and height > 500
    assert tr.a == pytest.approx(step2_chips.PIXEL)

    # 32x32 synthetic arrays
    shape = (32, 32)
    b02 = np.full(shape, 500.0, dtype="float32")
    b03 = np.full(shape, 500.0, dtype="float32")
    b04 = np.full(shape, 500.0, dtype="float32")
    b08 = np.full(shape, 2000.0, dtype="float32")
    b11 = np.full(shape, 1500.0, dtype="float32")
    scl = np.full(shape, 4.0, dtype="float32")  # vegetation
    vv = np.full(shape, 0.1, dtype="float32")   # -10 dB
    vh = np.full(shape, 0.03, dtype="float32")

    # Mark 4 rows (12.5%) as water via MNDWI > 0 (b03 > b11)
    b03[:4, :] = 2000.0
    b11[:4, :] = 400.0
    # Mark 2 pixels as SCL=6 (water) and 2 pixels as SCL=9 (cloud -> -1)
    scl[10, 0:2] = 6.0
    scl[11, 0:2] = 9.0

    res = step2_chips.build_chip_arrays(b02, b03, b04, b08, b11, scl, vv, vh)
    assert res["skip_reason"] is None
    assert res["band"] == "high"
    assert res["vv_mean_db"] == pytest.approx(-10.0, abs=1e-4)
    assert res["label"][10, 0] == 1
    assert res["label"][11, 0] == -1
    assert res["water_frac"] == pytest.approx((4 * 32 + 2) / (32 * 32 - 2))

    # Cloud cover >= 2% must skip with nodata_frac
    scl_cloudy = scl.copy()
    scl_cloudy[:2, :] = 9.0  # 6.25% cloud
    assert step2_chips.build_chip_arrays(b02, b03, b04, b08, b11, scl_cloudy, vv, vh)["skip_reason"] == "nodata_frac"

    # >1% invalid S1 pixels must skip with s1_invalid
    vv_bad = vv.copy()
    vv_bad[:2, :] = 0.0
    assert step2_chips.build_chip_arrays(b02, b03, b04, b08, b11, scl, vv_bad, vh)["skip_reason"] == "s1_invalid"

    # Low water band (0.5% <= water_frac < 3%)
    b03_low = np.full(shape, 500.0, dtype="float32")
    b11_low = np.full(shape, 1500.0, dtype="float32")
    scl_clean = np.full(shape, 4.0, dtype="float32")
    b03_low[0, :15] = 2000.0  # 15/1024 = 1.46%
    b11_low[0, :15] = 400.0
    low_res = step2_chips.build_chip_arrays(b02, b03_low, b04, b08, b11_low, scl_clean, vv, vh)
    assert low_res["skip_reason"] is None
    assert low_res["band"] == "low"

    # 0% water must skip with water_frac_out_of_range
    b03_dry = np.full(shape, 500.0, dtype="float32")
    b11_dry = np.full(shape, 1500.0, dtype="float32")
    assert (
        step2_chips.build_chip_arrays(b02, b03_dry, b04, b08, b11_dry, scl_clean, vv, vh)["skip_reason"]
        == "water_frac_out_of_range"
    )


def test_step2b_reindex_and_check_pilot_chips(tmp_path: Path) -> None:
    s2_id = "S2A_MSIL2A_20240912T042701_R133_T46RDN_20240912T094948"
    chip_id = f"BD_20240912_{s2_id}_0"
    assert step2b_reindex.parse_chip_id(chip_id) == ("20240912", s2_id, "0")
    assert step2b_reindex.parse_chip_id("invalid_name") is None

    chips_dir = tmp_path / "chips"
    s1 = np.stack([np.full((16, 16), -12.0, dtype="float32"), np.full((16, 16), -18.0, dtype="float32")])
    lbl = np.zeros((16, 16), dtype="int16")
    lbl[:2, :] = 1  # 12.5% water -> high band
    lbl[15, 0] = -1
    s1_path, lbl_path = _write_chip_pair(chips_dir, chip_id, s1, lbl)

    pairs_path = tmp_path / "pairs.json"
    pairs_path.write_text(
        json.dumps(
            [
                {
                    "s2_id": s2_id,
                    "s1_id": "S1A_TEST",
                    "s2_datetime": "2024-09-12T04:27:01Z",
                    "s1_datetime": "2024-09-11T23:48:01Z",
                    "gap_hours": 4.65,
                }
            ]
        )
    )
    out_csv = tmp_path / "index.csv"
    df = step2b_reindex.reindex_chips(str(chips_dir), str(pairs_path), str(out_csv))
    assert len(df) == 1
    assert df.iloc[0]["id"] == chip_id
    assert df.iloc[0]["band"] == "high"
    assert df.iloc[0]["vv_mean_db"] == pytest.approx(-12.0)

    # Empty chips directory must write empty CSV with expected columns (no KeyError)
    empty_dir = tmp_path / "empty_chips"
    empty_dir.mkdir()
    empty_df = step2b_reindex.reindex_chips(str(empty_dir), str(pairs_path), str(tmp_path / "empty.csv"))
    assert empty_df.empty and list(empty_df.columns) == step2b_reindex.INDEX_COLUMNS

    # Sanity checker passes on valid chip pair and catches defects
    ok_res = check_pilot_chips.check_chip_pair(str(s1_path), str(lbl_path))
    assert ok_res["issues"] == []
    assert check_pilot_chips.check_chip_pair(str(s1_path), str(tmp_path / "missing.tif"))["issues"] == ["missing_label"]

    bad_lbl = lbl.copy()
    bad_lbl[0, 0] = 7
    bad_s1 = np.zeros((2, 16, 16), dtype="float32")
    bs1, blbl = _write_chip_pair(tmp_path / "bad_chips", "BD_BAD", bad_s1, bad_lbl)
    bad_res = check_pilot_chips.check_chip_pair(str(bs1), str(blbl))
    assert any("vv_zero_frac" in i for i in bad_res["issues"])
    assert any("label_values" in i for i in bad_res["issues"])


def test_step3_qc_rendering(tmp_path: Path) -> None:
    arr = np.array([[np.nan, 10.0], [20.0, 30.0]], dtype="float32")
    s = step3_qc.stretch(arr)
    assert s.dtype == np.uint8 and s.shape == (2, 2)
    assert step3_qc.stretch(np.full((4, 4), np.nan)).sum() == 0

    lbl = np.array([[0, 1], [-1, 0]], dtype="int16")
    im = step3_qc.label_img(lbl, size=2)
    px = np.array(im)
    assert tuple(px[0, 0]) == (255, 255, 255)
    assert tuple(px[0, 1]) == (30, 80, 220)
    assert tuple(px[1, 0]) == (220, 30, 30)

    # Full 4-panel strip from cached npz
    cid = "BD_TEST_0"
    np.savez_compressed(
        tmp_path / f".cache_{cid}.npz",
        b02=np.ones((8, 8), dtype="float32"),
        b03=np.ones((8, 8), dtype="float32") * 2,
        b04=np.ones((8, 8), dtype="float32") * 3,
        b08=np.ones((8, 8), dtype="float32") * 4,
        b11=np.ones((8, 8), dtype="float32") * 5,
        vv_db=np.full((8, 8), -12.0, dtype="float32"),
        label=np.zeros((8, 8), dtype="int16"),
    )
    strip = step3_qc.build_strip(cid, out_qc=str(tmp_path), size=16)
    assert strip.size == (64, 16)


def test_step2c_dedupe_logic_and_v2_reproduction() -> None:
    # Synthetic: keep latest processing baseline; rejected twin never triggers drop
    sample = pd.DataFrame(
        [
            {"id": "BD_20231016_S2B_MSIL2A_20231016T043749_R033_T45RYJ_20231016T094425_0", "decision": "keep"},
            {"id": "BD_20231016_S2B_MSIL2A_20231016T043749_R033_T45RYJ_20241108T183400_0", "decision": "keep"},
            {"id": "BD_20231016_S2B_MSIL2A_20231016T043749_R033_T45RYJ_20231016T094425_1", "decision": "reject"},
            {"id": "BD_20231016_S2B_MSIL2A_20231016T043749_R033_T45RYJ_20241108T183400_1", "decision": "keep"},
        ]
    )
    dropped, stats = step2c_dedupe.find_reprocessed_duplicates(sample)
    assert stats == {"qc_kept": 3, "unique_keys": 2, "duplicate_groups": 1, "dropped": 1, "final_size": 2}
    assert dropped.iloc[0]["id"].endswith("20231016T094425_0")
    assert dropped.iloc[0]["kept_twin_id"].endswith("20241108T183400_0")

    # Exact reproduction on real a2_bd_v2/qc_decisions.csv
    real_qc = pd.read_csv(REPO_ROOT / "a2_bd_v2/qc_decisions.csv")
    real_dropped, real_stats = step2c_dedupe.find_reprocessed_duplicates(real_qc)
    committed = pd.read_csv(REPO_ROOT / "a2_bd_v2/dedupe_dropped.csv")
    assert real_stats["qc_kept"] == 323
    assert real_stats["dropped"] == 28
    assert real_stats["final_size"] == 295
    pd.testing.assert_frame_equal(real_dropped, committed)


def test_bd_eval_preprocessing_otsu_and_dedupe_ids() -> None:
    # load_eval_ids respects sibling dedupe_dropped.csv in v2 and not in v1
    ids_v1 = bd_eval.load_eval_ids(str(REPO_ROOT / "a2_bd/qc_decisions.csv"))
    ids_v2 = bd_eval.load_eval_ids(str(REPO_ROOT / "a2_bd_v2/qc_decisions.csv"))
    assert len(ids_v1) == 61
    assert len(ids_v2) == 295

    raw = np.array([[[-80.0, np.nan], [10.0, -10.0]], [[-20.0, -15.0], [-5.0, 20.0]]], dtype="float32")
    clipped = bd_eval.preprocess_s1(raw)
    assert clipped.min() == -50.0 and clipped.max() == 5.0
    assert not np.isnan(clipped).any()

    # Bimodal VV chip: dark water (-20 dB) vs bright land (-6 dB) -> Otsu recovers water cleanly
    vv = np.full((20, 20), -6.0, dtype="float32")
    vv[:10, :] = -20.0
    valid = np.ones((20, 20), dtype=bool)
    mask, vo = bd_eval.otsu_water_mask(vv, valid)
    assert vo.all()
    assert mask[:10, :].all() and (~mask[10:, :]).all()

    # Constant VV chip must not raise ValueError inside threshold_otsu
    const_vv = np.full((8, 8), -12.0, dtype="float32")
    cmask, _ = bd_eval.otsu_water_mask(const_vv, np.ones((8, 8), dtype=bool))
    assert cmask.shape == (8, 8)

    # IoU counts must ignore masked pixels (valid == False)
    pred = np.array([[True, True], [False, True]])
    target = np.array([[True, False], [True, True]])
    val = np.array([[True, True], [True, False]])
    assert bd_eval.iou_counts(pred, target, val) == (1, 3)


def test_bd_finetune_folds_augmentation_and_loss() -> None:
    assert bd_finetune.select_device() in ("cuda", "mps", "cpu")

    # Verify grouped 2-fold assignment on real v1 & v2 kept chips: zero group leakage across folds
    q1 = bd_finetune.load_kept_frame(str(REPO_ROOT / "a2_bd/qc_decisions.csv"))
    q2 = bd_finetune.load_kept_frame(str(REPO_ROOT / "a2_bd_v2/qc_decisions.csv"))
    assert len(q1) == 61 and len(q2) == 295

    for q, split, expected_groups in [(q1, "tile", 19), (q1, "date", 8), (q2, "tile", 27), (q2, "date", 36)]:
        groups = bd_finetune.extract_group_key(q.id, split)
        folds = bd_finetune.assign_greedy_folds(groups, n_folds=2)
        assert groups.nunique() == expected_groups
        # Every group must map to exactly one fold
        assert (folds.groupby(groups).nunique() == 1).all()
        counts = folds.value_counts().sort_index().tolist()
        assert sum(counts) == len(q)

    with pytest.raises(ValueError, match="Unsupported SPLIT"):
        bd_finetune.extract_group_key(q1.id, "invalid")

    # Augmentation preserves shape, float32 dtype, and discrete label values
    np.random.seed(42)
    x = np.random.uniform(-22, -6, size=(2, 32, 32)).astype("float32")
    y = np.random.choice([-1, 0, 1], size=(32, 32)).astype("int64")
    ax, ay = bd_finetune.augment_chip(x, y)
    assert ax.shape == x.shape and ax.dtype == np.float32
    assert ay.shape == y.shape and set(np.unique(ay)).issubset({-1, 0, 1})

    # Masked BCE + Dice loss ignores label == -1 and produces valid gradients
    logits = torch.zeros((2, 1, 8, 8), requires_grad=True)
    target = torch.tensor(np.where(np.arange(128).reshape(2, 8, 8) % 3 == 0, -1, np.arange(128).reshape(2, 8, 8) % 2))
    loss = bd_finetune.loss_fn(logits, target)
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


def test_step2_inf_and_shape_validation() -> None:
    shape = (32, 32)
    b02 = np.full(shape, 500.0, dtype="float32")
    b03 = np.full(shape, 500.0, dtype="float32")
    b04 = np.full(shape, 500.0, dtype="float32")
    b08 = np.full(shape, 2000.0, dtype="float32")
    b11 = np.full(shape, 1500.0, dtype="float32")
    scl = np.full(shape, 4.0, dtype="float32")
    vv = np.full(shape, 0.1, dtype="float32")
    vh = np.full(shape, 0.03, dtype="float32")
    b03[:4, :] = 2000.0
    b11[:4, :] = 400.0

    # +inf in S1 must be treated as invalid and trigger s1_invalid above 1%
    vv_inf = vv.copy()
    vv_inf[:2, :] = np.inf
    assert step2_chips.build_chip_arrays(b02, b03, b04, b08, b11, scl, vv_inf, vh)["skip_reason"] == "s1_invalid"

    # +inf in S2 optical band must count as nodata_frac
    b03_inf = b03.copy()
    b03_inf[:2, :] = np.inf
    assert step2_chips.build_chip_arrays(b02, b03_inf, b04, b08, b11, scl, vv, vh)["skip_reason"] == "nodata_frac"

    # Mismatched shapes must raise ValueError
    with pytest.raises(ValueError, match="2D shape"):
        step2_chips.build_chip_arrays(b02, b03[:16, :16], b04, b08, b11, scl, vv, vh)


def test_step2b_out_of_range_and_all_nan_s1(tmp_path: Path) -> None:
    s2_id = "S2A_MSIL2A_20240912T042701_R133_T46RDN_20240912T094948"
    chip_id = f"BD_20240912_{s2_id}_0"
    chips_dir = tmp_path / "chips"
    s1_nan = np.full((2, 16, 16), np.nan, dtype="float32")
    lbl_dry = np.zeros((16, 16), dtype="int16")  # 0% water -> out_of_range
    _write_chip_pair(chips_dir, chip_id, s1_nan, lbl_dry)
    pairs_path = tmp_path / "pairs.json"
    pairs_path.write_text(
        json.dumps(
            [
                {
                    "s2_id": s2_id,
                    "s1_id": "S1A_TEST",
                    "s2_datetime": "2024-09-12T04:27:01Z",
                    "s1_datetime": "2024-09-11T23:48:01Z",
                    "gap_hours": 4.65,
                }
            ]
        )
    )
    df = step2b_reindex.reindex_chips(str(chips_dir), str(pairs_path), str(tmp_path / "index.csv"))
    assert df.iloc[0]["band"] == "out_of_range"
    assert np.isnan(df.iloc[0]["vv_mean_db"]) and np.isnan(df.iloc[0]["vh_mean_db"])


def test_step2c_dedupe_validation_and_twin_metadata_invariant() -> None:
    # Empty kept frame returns empty dropped frame cleanly
    empty_df = pd.DataFrame(columns=["id", "decision"])
    dropped, stats = step2c_dedupe.find_reprocessed_duplicates(empty_df)
    assert dropped.empty and stats["final_size"] == 0

    # Malformed chip IDs must raise ValueError instead of silently yielding NaN keys
    bad_df = pd.DataFrame([{"id": "BD_SHORT_ID", "decision": "keep"}])
    with pytest.raises(ValueError, match="9 '_'-delimited fields"):
        step2c_dedupe.find_reprocessed_duplicates(bad_df)

    # Every committed dropped twin must match platform/product/sensing/orbit/tile/chip# with older proc_time
    dd = pd.read_csv(REPO_ROOT / "a2_bd_v2/dedupe_dropped.csv")
    for _, r in dd.iterrows():
        p_drop = r.id.split("_")
        p_keep = r.kept_twin_id.split("_")
        assert len(p_drop) == 9 and len(p_keep) == 9
        assert p_drop[:7] == p_keep[:7] and p_drop[8] == p_keep[8]
        assert p_drop[7] < p_keep[7]


def test_check_pilot_chips_georegistration_and_empty_dir(tmp_path: Path) -> None:
    # Empty chips directory must fail sanity check instead of silently passing
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    bad_empty = check_pilot_chips.check_chips_dir(str(empty_dir))
    assert bad_empty and bad_empty[0][1] == ["no_s1_chips_found"]

    # Shape, CRS, transform, and >1% NaN defects must all be caught
    chips = tmp_path / "mismatch"
    chips.mkdir()
    s1_arr = np.full((2, 16, 16), -12.0, dtype="float32")
    s1_arr[0, :2, :] = np.nan  # 12.5% NaN -> violates s1_valid_frac >= 0.99
    s1_p = chips / "BD_MM_S1.tif"
    lbl_p = chips / "BD_MM_Label.tif"
    with rasterio.open(
        s1_p,
        "w",
        driver="GTiff",
        dtype="float32",
        count=2,
        height=16,
        width=16,
        crs=CRS.from_epsg(4326),
        transform=from_origin(90.0, 24.0, 0.0001, 0.0001),
    ) as dst:
        dst.write(s1_arr)
    with rasterio.open(
        lbl_p,
        "w",
        driver="GTiff",
        dtype="int16",
        count=1,
        height=8,
        width=8,
        crs=CRS.from_epsg(32646),
        transform=from_origin(500000.0, 2600000.0, 10.0, 10.0),
    ) as dst:
        dst.write(np.zeros((8, 8), dtype="int16"), 1)

    res = check_pilot_chips.check_chip_pair(str(s1_p), str(lbl_p))
    joined = " ".join(res["issues"])
    assert "s1_valid_frac=" in joined
    assert "shape_mismatch=" in joined
    assert "crs_mismatch=" in joined
    assert "transform_mismatch" in joined


def test_bd_eval_resolve_chips_dir_and_iou_validation(tmp_path: Path) -> None:
    sub = tmp_path / "checkset"
    (sub / "chips").mkdir(parents=True)
    qc = sub / "qc_decisions.csv"
    qc.write_text("id,decision\n")
    assert Path(bd_eval.resolve_chips_dir(str(qc))) == sub / "chips"

    # Empty valid mask returns (0, 0); shape mismatch raises ValueError
    a = np.ones((4, 4), dtype=bool)
    assert bd_eval.iou_counts(a, a, np.zeros((4, 4), dtype=bool)) == (0, 0)
    with pytest.raises(ValueError, match="Mismatched mask shapes"):
        bd_eval.iou_counts(a, np.ones((2, 2), dtype=bool), a)


def test_bd_finetune_validation_determinism_and_loss_edge_cases() -> None:
    # INIT validation fails fast on typos instead of silently loading s1f11 weights
    assert bd_finetune.validate_init("s1f11") == "s1f11"
    assert bd_finetune.validate_init("imagenet") == "imagenet"
    with pytest.raises(ValueError, match="Unsupported INIT"):
        bd_finetune.validate_init("s1f1")

    # Malformed chip IDs must fail fast in extract_group_key
    with pytest.raises(ValueError, match="Failed to extract"):
        bd_finetune.extract_group_key(pd.Series(["BAD_CHIP_ID"]), "tile")
    with pytest.raises(ValueError, match="Failed to extract"):
        bd_finetune.extract_group_key(pd.Series(["BAD_CHIP_ID"]), "date")

    # assign_greedy_folds must be 100% invariant to input row order
    q2 = bd_finetune.load_kept_frame(str(REPO_ROOT / "a2_bd_v2/qc_decisions.csv"))
    g_orig = bd_finetune.extract_group_key(q2.id, "tile")
    f_orig = dict(zip(q2.id, bd_finetune.assign_greedy_folds(g_orig, n_folds=2)))
    q2_rev = q2.iloc[::-1].reset_index(drop=True)
    g_rev = bd_finetune.extract_group_key(q2_rev.id, "tile")
    f_rev = dict(zip(q2_rev.id, bd_finetune.assign_greedy_folds(g_rev, n_folds=2)))
    assert f_orig == f_rev

    # Validation guards on assign_greedy_folds
    with pytest.raises(ValueError, match="n_folds"):
        bd_finetune.assign_greedy_folds(g_orig, n_folds=1)
    with pytest.raises(ValueError, match="distinct groups"):
        bd_finetune.assign_greedy_folds(pd.Series(["T46RDN", "T46RDN"]), n_folds=2)
    with pytest.raises(ValueError, match="NaN"):
        bd_finetune.assign_greedy_folds(pd.Series(["T46RDN", np.nan]), n_folds=2)

    # All-masked chip (-1 everywhere) must yield finite 0.0 loss with zero gradients
    logits = torch.zeros((1, 1, 8, 8), requires_grad=True)
    all_masked = torch.full((1, 8, 8), -1, dtype=torch.int64)
    loss_m = bd_finetune.loss_fn(logits, all_masked)
    assert torch.isfinite(loss_m) and loss_m.detach().item() == pytest.approx(0.0)
    loss_m.backward()
    assert logits.grad is not None and float(logits.grad.abs().max()) == 0.0

    # Binary target (y == 1) safely ignores any unexpected positive label code > 1
    lg2 = torch.zeros((1, 1, 4, 4))
    assert float(bd_finetune.loss_fn(lg2, torch.full((1, 4, 4), 2, dtype=torch.int64))) == pytest.approx(
        float(bd_finetune.loss_fn(lg2, torch.zeros((1, 4, 4), dtype=torch.int64)))
    )


def test_step2_uint16_bands_no_underflow_empty_and_grid_extent_guards() -> None:
    """Native uint16 Sentinel-2 bands must never underflow in (b03 - b11), and empty/bad extents must fail fast."""
    shape = (32, 32)
    b02 = np.full(shape, 500, dtype=np.uint16)
    b03 = np.full(shape, 500, dtype=np.uint16)
    b04 = np.full(shape, 500, dtype=np.uint16)
    b08 = np.full(shape, 2000, dtype=np.uint16)
    b11 = np.full(shape, 1500, dtype=np.uint16)
    scl = np.full(shape, 4, dtype=np.uint8)
    vv = np.full(shape, 0.1, dtype="float32")
    vh = np.full(shape, 0.03, dtype="float32")

    # Dry land (b03 < b11) in uint16 must yield 0.0 water_frac, NOT wrap around to 1.0
    dry_res = step2_chips.build_chip_arrays(b02, b03, b04, b08, b11, scl, vv, vh)
    assert dry_res["skip_reason"] == "water_frac_out_of_range"
    assert dry_res["water_frac"] == 0.0

    # Empty 2D chip must fail fast instead of triggering 0/0 RuntimeWarnings
    e0 = np.empty((0, 0), dtype="float32")
    with pytest.raises(ValueError, match="non-empty"):
        step2_chips.build_chip_arrays(e0, e0, e0, e0, e0, e0, e0, e0)

    # Degenerate grid_extent arguments must raise ValueError instead of negative dimensions
    with pytest.raises(ValueError, match="Inverted bounds"):
        step2_chips.grid_extent(91.0, 24.0, 90.0, 23.0, 0.001, pad_px=0)
    with pytest.raises(ValueError, match="positive"):
        step2_chips.grid_extent(90.0, 23.0, 91.0, 24.0, 0.0)
    with pytest.raises(ValueError, match="non-negative"):
        step2_chips.grid_extent(90.0, 23.0, 91.0, 24.0, 0.001, pad_px=-1)
    with pytest.raises(ValueError, match="finite"):
        step2_chips.grid_extent(float("nan"), 23.0, 91.0, 24.0, 0.001)


def test_s1_preprocess_and_otsu_inf_safety() -> None:
    """Both preprocess_s1 helpers must map +inf/-inf/NaN to -50.0, and Otsu must ignore +inf cleanly."""
    raw = np.array([[[np.inf, -np.inf], [np.nan, -12.0]], [[10.0, -80.0], [0.0, -18.0]]], dtype="float32")
    expected = np.array([[[-50.0, -50.0], [-50.0, -12.0]], [[5.0, -50.0], [0.0, -18.0]]], dtype="float32")
    np.testing.assert_array_equal(bd_eval.preprocess_s1(raw), expected)
    np.testing.assert_array_equal(bd_finetune.preprocess_s1(raw), expected)

    # compute_otsu_pooled_iou must ignore +inf without crashing threshold_otsu
    xs = np.full((1, 2, 16, 16), -6.0, dtype="float32")
    xs[0, 0, :8, :] = -20.0
    xs[0, 0, 0, 0] = np.inf
    ys = np.zeros((1, 16, 16), dtype="int64")
    ys[0, :8, :] = 1
    iou = bd_finetune.compute_otsu_pooled_iou(xs, ys)
    assert iou == pytest.approx(1.0)

    # All-masked labels yield NaN; mismatched sample counts raise ValueError
    assert np.isnan(bd_finetune.compute_otsu_pooled_iou(xs, np.full_like(ys, -1)))
    with pytest.raises(ValueError, match="Mismatched sample counts"):
        bd_finetune.compute_otsu_pooled_iou(xs, np.zeros((2, 16, 16), dtype="int64"))


def test_step2c_dedupe_rejects_exact_duplicate_ids_and_step3_stretch_guards() -> None:
    """Duplicate identical QC-kept IDs must raise ValueError rather than dropping both copies."""
    dup_df = pd.DataFrame(
        [
            {"id": "BD_20231016_S2B_MSIL2A_20231016T043749_R033_T45RYJ_20241108T183400_0", "decision": "keep"},
            {"id": "BD_20231016_S2B_MSIL2A_20231016T043749_R033_T45RYJ_20241108T183400_0", "decision": "keep"},
        ]
    )
    with pytest.raises(ValueError, match="Duplicate QC-kept chip IDs"):
        step2c_dedupe.find_reprocessed_duplicates(dup_df)

    # stretch handles uint16 cleanly without unsigned underflow and rejects invalid percentile bounds
    u16 = np.array([[100, 500], [1000, 2000]], dtype=np.uint16)
    stretched = step3_qc.stretch(u16, lo=0, hi=100)
    assert stretched.dtype == np.uint8 and stretched[0, 0] == 0 and stretched[1, 1] == 255
    with pytest.raises(ValueError, match="Percentile bounds"):
        step3_qc.stretch(u16, lo=90, hi=10)


def test_step1_search_naive_utc_malformed_items_and_24h_cap() -> None:
    """Both v1 and v2 step1_search helpers must normalize naive/z timestamps, skip malformed items, and cap at 24h."""
    import importlib.util

    v2_spec = importlib.util.spec_from_file_location("step1_search_v2", REPO_ROOT / "a2_bd_v2/step1_search.py")
    assert v2_spec is not None and v2_spec.loader is not None
    step1_v2 = importlib.util.module_from_spec(v2_spec)
    v2_spec.loader.exec_module(step1_v2)

    s2_geom = box(90.0, 23.0, 91.0, 24.0)
    for mod in (step1_search, step1_v2):
        # Naive and lowercase 'z' timestamps must both parse as UTC-aware and subtract without TypeError
        dt_z = mod.parse_iso_utc("2024-09-12T04:00:00z")
        dt_naive = mod.parse_iso_utc("2024-09-12T07:00:00")
        assert abs((dt_naive - dt_z).total_seconds()) == pytest.approx(10800.0)

        items = [
            SimpleNamespace(id="S1_NO_GEOM", properties={"datetime": "2024-09-12T04:30:00Z"}, geometry=None),
            SimpleNamespace(id="S1_NO_DT", properties={}, geometry=mapping(s2_geom)),
            SimpleNamespace(
                id="S1_TOO_FAR_TIME",
                properties={"datetime": "2024-09-13T10:00:00Z"},  # 30h > 24h cap
                geometry=mapping(s2_geom),
            ),
            SimpleNamespace(
                id="S1_VALID_NAIVE",
                properties={"datetime": "2024-09-12T10:00:00"},  # naive UTC, 6h gap
                geometry=mapping(s2_geom),
            ),
        ]
        best, gap = mod.select_nearest_s1(dt_z, s2_geom, items)
        assert best is not None and best.id == "S1_VALID_NAIVE"
        assert gap == pytest.approx(6.0)

        # If all intersecting items exceed max_gap_hours, return (None, None)
        none_best, none_gap = mod.select_nearest_s1(dt_z, s2_geom, items[:3], max_gap_hours=24.0)
        assert none_best is None and none_gap is None


def test_step3_qc_inf_consistency_and_path_traversal_guard(tmp_path: Path) -> None:
    """Non-finite values (+inf, -inf, NaN) must all map to black (0), and build_strip must block unsafe chip IDs."""
    arr = np.array([[np.inf, -np.inf], [np.nan, -12.5]], dtype="float32")
    st = step3_qc.stretch(arr)
    assert st[0, 0] == 0 and st[0, 1] == 0 and st[1, 0] == 0

    vv_im = np.array(step3_qc.vv_gray(arr, size=2))
    assert tuple(vv_im[0, 0]) == (0, 0, 0)
    assert tuple(vv_im[0, 1]) == (0, 0, 0)
    assert tuple(vv_im[1, 0]) == (0, 0, 0)
    assert vv_im[1, 1, 0] > 100  # -12.5 dB is midpoint of [-25, 0] -> ~127

    for bad_id in ("", "../escape", "sub/chip", "a\\b"):
        with pytest.raises(ValueError, match="Unsafe chip_id"):
            step3_qc.build_strip(bad_id, out_qc=str(tmp_path), size=16)
    with pytest.raises(ValueError, match="positive"):
        step3_qc.vv_gray(arr, size=0)
