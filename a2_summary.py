"""Summarize Stage A2 radar flood segmentation results directly from committed CSV artifacts.

Reproduces all Sen1Floods11, Bangladesh v1 (2024), and Bangladesh v2 (2019-2023) metrics offline,
including backscatter calibration shifts, zero-shot and fine-tuned pooled IoU (mean +- sample SD,
ddof=1), high- vs low-water regime stratification, and cluster-level paired inference across MGRS
tiles (G=27) and acquisition dates (G=36).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from scipy import stats

# Sen1Floods11 hand-labelled train-split VV/VH means (dB) from notebook 02
S1F11_TRAIN_MU_VV = -11.188685
S1F11_TRAIN_MU_VH = -17.898247

FINETUNE_VARIANTS = ("tile_s1f11", "date_s1f11", "tile_imagenet", "date_imagenet")
V2_ZEROSHOT_FILES = (
    ("robust_s20260927", "bd_eval_robust_s20260927.csv"),
    ("robust_s1", "bd_eval_robust_s1.csv"),
    ("robust_s2", "bd_eval_robust_s2.csv"),
    ("no_aug", "bd_eval_l4_model.csv"),
)


def _pooled_iou(inter: pd.Series, union: pd.Series) -> float:
    u = float(union.sum())
    return float(inter.sum()) / u if u > 0 else float("nan")


def _seed_pooled_stats(df: pd.DataFrame) -> dict:
    if df.empty:
        return {"per_seed": {}, "mean": float("nan"), "sd": float("nan")}
    totals = df.groupby("seed")[["I", "U"]].sum()
    per_seed = totals["I"].div(totals["U"].where(totals["U"] > 0))
    return {
        "per_seed": {int(k): float(v) for k, v in per_seed.items()},
        "mean": float(per_seed.mean()),
        "sd": float(per_seed.std(ddof=1)) if len(per_seed) >= 2 else float("nan"),
    }


def _checkset_metadata(folder: Path, exclude_dropped: bool = True) -> dict:
    idx = pd.read_csv(folder / "index.csv")
    qc = pd.read_csv(folder / "qc_decisions.csv")
    dd_path = folder / "dedupe_dropped.csv"
    dropped = set(pd.read_csv(dd_path).id) if (exclude_dropped and dd_path.exists()) else set()

    kept_pre = idx[idx.id.isin(qc[qc.decision == "keep"].id)]
    kept = kept_pre[~kept_pre.id.isin(dropped)]
    low = kept[kept.band == "low"]
    return {
        "candidate_chips": len(idx),
        "qc_kept": len(kept_pre),
        "qc_rejected": int((qc.decision == "reject").sum()),
        "dedupe_dropped": len(dropped),
        "final_chips": len(kept),
        "tiles": int(kept.id.str.extract(r"_(T\d\d[A-Z]{3})_")[0].nunique()),
        "dates": int(kept.id.str.extract(r"^BD_(\d{8})_")[0].nunique()),
        "bands": kept.band.value_counts().to_dict(),
        "gap_hours_all": (float(idx.gap_hours.min()), float(idx.gap_hours.max())),
        "gap_hours_final": (float(kept.gap_hours.min()), float(kept.gap_hours.max())),
        "lon_range": (float(kept.lon_center.min()), float(kept.lon_center.max())),
        "lat_range": (float(kept.lat_center.min()), float(kept.lat_center.max())),
        "vv_mean_db_all": float(kept.vv_mean_db.mean()),
        "vh_mean_db_all": float(kept.vh_mean_db.mean()),
        "vv_shift_land_db": float(low.vv_mean_db.mean() - S1F11_TRAIN_MU_VV) if len(low) else float("nan"),
        "vh_shift_land_db": float(low.vh_mean_db.mean() - S1F11_TRAIN_MU_VH) if len(low) else float("nan"),
    }


def summarize_a2(repo_root: str | Path = ".") -> dict:
    """Recompute all Stage A2 benchmark, check-set, regime, and cluster-inference summaries."""
    root = Path(repo_root)
    v1_dir = root / "a2_bd"
    v2_dir = root / "a2_bd_v2"

    # 1. Sen1Floods11 benchmarks
    robust = pd.read_csv(root / "models/a2_results_robust_s1f11.csv")
    base = pd.read_csv(root / "models/a2_results_s1f11.csv")

    # 2. Check-set metadata & backscatter shift
    meta_v1 = _checkset_metadata(v1_dir, exclude_dropped=False)
    meta_v2 = _checkset_metadata(v2_dir, exclude_dropped=True)

    # 3. v2 zero-shot (295 deduplicated & 323 raw committed)
    dd2_df = pd.read_csv(v2_dir / "dedupe_dropped.csv")
    dropped2 = set(dd2_df.id)
    idx1 = pd.read_csv(v1_dir / "index.csv")
    idx2 = pd.read_csv(v2_dir / "index.csv")

    v2_zero_shot: dict[str, dict[str, float]] = {}
    otsu_295 = otsu_323 = float("nan")
    ev2_ref: pd.DataFrame | None = None
    for key, fname in V2_ZEROSHOT_FILES:
        df = pd.read_csv(v2_dir / fname)
        f = df[~df.id.isin(dropped2)]
        v2_zero_shot[key] = {
            "pooled_295": _pooled_iou(f.unet_I, f.unet_U),
            "pooled_323": _pooled_iou(df.unet_I, df.unet_U),
            "chip_mean_295": float(f.unet_I.div(f.unet_U.where(f.unet_U > 0)).mean()),
            "chip_mean_323": float(df.unet_I.div(df.unet_U.where(df.unet_U > 0)).mean()),
        }
        otsu_295 = _pooled_iou(f.otsu_I, f.otsu_U)
        otsu_323 = _pooled_iou(df.otsu_I, df.otsu_U)
        if ev2_ref is None:
            ev2_ref = f.merge(idx2[["id", "band"]], on="id")
    assert ev2_ref is not None

    # 4. v1 and v2 fine-tuning (pooled IoU, band stratification, zero-leakage check)
    v1_ft: dict[str, dict] = {}
    for name in FINETUNE_VARIANTS:
        df = pd.read_csv(v1_dir / f"bd_finetune_results_{name}.csv")
        m = df.merge(idx1[["id", "band"]], on="id")
        v1_ft[name] = {
            **_seed_pooled_stats(df),
            "by_band": {b: _pooled_iou(g["I"], g["U"]) for b, g in m.groupby("band")},
        }

    v2_ft: dict[str, dict] = {}
    v2_frames: dict[str, pd.DataFrame] = {}
    for name in FINETUNE_VARIANTS:
        df = pd.read_csv(v2_dir / f"bd_finetune_results_{name}.csv")
        twin_same_by_seed = {}
        twin_present_by_seed = {}
        for sd in sorted(df.seed.unique()):
            fold_map = df[df.seed == sd].set_index("id")["fold"]
            present = [
                (r.id, r.kept_twin_id)
                for _, r in dd2_df.iterrows()
                if r.id in fold_map.index and r.kept_twin_id in fold_map.index
            ]
            twin_present_by_seed[int(sd)] = len(present)
            twin_same_by_seed[int(sd)] = int(sum(fold_map[a] == fold_map[b] for a, b in present))
        twin_same_fold = min(twin_same_by_seed.values()) if twin_same_by_seed else 0
        twin_pairs_present = min(twin_present_by_seed.values()) if twin_present_by_seed else 0
        f = df[~df.id.isin(dropped2)].copy()
        v2_frames[name] = f
        m = f.merge(idx2[["id", "band"]], on="id")
        v2_ft[name] = {
            "deduped_295": _seed_pooled_stats(f),
            "raw_323": _seed_pooled_stats(df),
            "twin_same_fold": twin_same_fold,
            "twin_pairs_present": twin_pairs_present,
            "by_band_295": {b: _pooled_iou(g["I"], g["U"]) for b, g in m.groupby("band")},
        }

    # 5. Otsu stratified by water band on v2 (295 unique chips)
    v2_otsu_by_band = {b: _pooled_iou(g.otsu_I, g.otsu_U) for b, g in ev2_ref.groupby("band")}

    # 6. Cluster-level paired inference on v2 (295 unique chips, clustered by MGRS tile or date)
    ev2_cl = ev2_ref.copy()
    ev2_cl["tile"] = ev2_cl.id.str.extract(r"_(T\d\d[A-Z]{3})_")[0]
    ev2_cl["date"] = ev2_cl.id.str.extract(r"^BD_(\d{8})_")[0]

    cluster_tests: dict[str, dict] = {}
    for split in ("tile", "date"):
        s1f = v2_frames[f"{split}_s1f11"].copy()
        img = v2_frames[f"{split}_imagenet"].copy()
        pattern = r"_(T\d\d[A-Z]{3})_" if split == "tile" else r"^BD_(\d{8})_"
        s1f["cluster"] = s1f.id.str.extract(pattern)[0]
        img["cluster"] = img.id.str.extract(pattern)[0]

        s1_cl = s1f.groupby("cluster")[["I", "U"]].sum()
        s1_iou = s1_cl["I"].div(s1_cl["U"].where(s1_cl["U"] > 0))
        im_cl = img.groupby("cluster")[["I", "U"]].sum()
        im_iou = im_cl["I"].div(im_cl["U"].where(im_cl["U"] > 0))
        ot_cl = ev2_cl.groupby(split)[["otsu_I", "otsu_U"]].sum()
        ot_iou = ot_cl["otsu_I"].div(ot_cl["otsu_U"].where(ot_cl["otsu_U"] > 0))

        common = s1_iou.dropna().index.intersection(ot_iou.dropna().index).intersection(im_iou.dropna().index)
        if len(common) >= 2:
            t_otsu = stats.ttest_rel(s1_iou.loc[common], ot_iou.loc[common])
            t_init = stats.ttest_rel(s1_iou.loc[common], im_iou.loc[common])
            t_vs_otsu, p_vs_otsu = float(t_otsu.statistic), float(t_otsu.pvalue)
            t_vs_init, p_vs_init = float(t_init.statistic), float(t_init.pvalue)
        else:
            t_vs_otsu = p_vs_otsu = t_vs_init = p_vs_init = float("nan")
        cluster_tests[split] = {
            "n_clusters": int(len(common)),
            "s1f11_beats_otsu": int((s1_iou.loc[common] > ot_iou.loc[common]).sum()),
            "mean_diff_vs_otsu": float((s1_iou.loc[common] - ot_iou.loc[common]).mean()) if len(common) else float("nan"),
            "t_vs_otsu": t_vs_otsu,
            "p_vs_otsu": p_vs_otsu,
            "mean_diff_s1f11_vs_imagenet": (
                float((s1_iou.loc[common] - im_iou.loc[common]).mean()) if len(common) else float("nan")
            ),
            "t_s1f11_vs_imagenet": t_vs_init,
            "p_s1f11_vs_imagenet": p_vs_init,
        }

    return {
        "s1f11_robust": robust,
        "s1f11_base": base,
        "v1_meta": meta_v1,
        "v2_meta": meta_v2,
        "v2_zero_shot": v2_zero_shot,
        "v2_otsu_295": otsu_295,
        "v2_otsu_323": otsu_323,
        "v2_otsu_by_band_295": v2_otsu_by_band,
        "v1_finetune": v1_ft,
        "v2_finetune": v2_ft,
        "v2_cluster_tests": cluster_tests,
    }


def main() -> None:
    repo = sys.argv[1] if len(sys.argv) > 1 else "."
    s = summarize_a2(repo)

    print("=== Stage A2 Summary (Reproduced Offline from Committed CSVs) ===")
    for label, key in [("Check set v1 (2024)", "v1_meta"), ("Check set v2 (2019-2023)", "v2_meta")]:
        m = s[key]
        print(
            f"{label}: {m['candidate_chips']} candidates -> {m['qc_kept']} QC-kept "
            f"({m['qc_rejected']} rejected) -> {m['final_chips']} unique ({m['dedupe_dropped']} deduped) | "
            f"{m['tiles']} tiles, {m['dates']} dates | land shift VV {m['vv_shift_land_db']:+.2f} dB, "
            f"VH {m['vh_shift_land_db']:+.2f} dB"
        )

    print("\n--- v2 Zero-Shot Pooled IoU (295 unique / 323 raw) ---")
    for k, vals in s["v2_zero_shot"].items():
        print(f"  {k:18s}: {vals['pooled_295']:.3f} / {vals['pooled_323']:.3f}")
    print(f"  {'otsu':18s}: {s['v2_otsu_295']:.3f} / {s['v2_otsu_323']:.3f}")
    print(
        f"  Otsu by water band (295): high={s['v2_otsu_by_band_295']['high']:.3f}, "
        f"low={s['v2_otsu_by_band_295']['low']:.3f}"
    )

    print("\n--- v1 Apple MPS Fine-Tuning (61 chips, mean +- sample SD ddof=1) ---")
    for name, vals in s["v1_finetune"].items():
        b = vals["by_band"]
        print(f"  {name:14s}: {vals['mean']:.3f} +- {vals['sd']:.3f}  (high={b['high']:.3f}, low={b['low']:.3f})")

    print("\n--- v2 Apple MPS Fine-Tuning (295 unique / 323 raw, mean +- sample SD ddof=1) ---")
    for name, vals in s["v2_finetune"].items():
        d295, d323, b = vals["deduped_295"], vals["raw_323"], vals["by_band_295"]
        print(
            f"  {name:14s}: {d295['mean']:.3f} +- {d295['sd']:.3f} / {d323['mean']:.3f} +- {d323['sd']:.3f} "
            f"(high={b['high']:.3f}, low={b['low']:.3f}, "
            f"twin_same_fold={vals['twin_same_fold']}/{vals['twin_pairs_present']})"
        )

    print("\n--- v2 Cluster-Level Paired Inference (295 unique chips) ---")
    for split, ct in s["v2_cluster_tests"].items():
        print(
            f"  {split:4s} (G={ct['n_clusters']}): S1F11 beats Otsu {ct['s1f11_beats_otsu']}/{ct['n_clusters']} "
            f"(diff={ct['mean_diff_vs_otsu']:+.3f}, t={ct['t_vs_otsu']:.2f}, p={ct['p_vs_otsu']:.2e}) | "
            f"S1F11 vs ImageNet diff={ct['mean_diff_s1f11_vs_imagenet']:+.4f} "
            f"(t={ct['t_s1f11_vs_imagenet']:.2f}, p={ct['p_s1f11_vs_imagenet']:.3f})"
        )


if __name__ == "__main__":
    main()
