"""Sanity check pilot chips: label values, S1 band count/dtype, no all-nan/zero S1."""
from __future__ import annotations

import glob
import os
import sys

import numpy as np
import rasterio


def check_chip_pair(s1_path: str, lbl_path: str) -> dict:
    """Validate one (S1.tif, Label.tif) chip pair and return issues plus diagnostics."""
    issues: list[str] = []
    if not os.path.exists(lbl_path):
        return {"issues": ["missing_label"], "label_values": [], "vv_zero_frac": 1.0, "vh_zero_frac": 1.0}

    with rasterio.open(s1_path) as ds:
        arr = ds.read()
        n_bands = ds.count
        dtype = ds.dtypes[0]

    if n_bands != 2:
        issues.append(f"n_bands={n_bands}")
    if dtype != "float32":
        issues.append(f"dtype={dtype}")

    if arr.shape[0] >= 2:
        vv, vh = arr[0], arr[1]
        vv_finite = np.isfinite(vv)
        vh_finite = np.isfinite(vh)
        vv_zero_frac = float((vv[vv_finite] == 0).mean()) if vv_finite.any() else 1.0
        vh_zero_frac = float((vh[vh_finite] == 0).mean()) if vh_finite.any() else 1.0
        if not vv_finite.any():
            issues.append("vv_all_nonfinite")
        if not vh_finite.any():
            issues.append("vh_all_nonfinite")
        if vv_zero_frac > 0.99:
            issues.append(f"vv_zero_frac={vv_zero_frac:.3f}")
        if vh_zero_frac > 0.99:
            issues.append(f"vh_zero_frac={vh_zero_frac:.3f}")
    else:
        vv_zero_frac = vh_zero_frac = 1.0

    with rasterio.open(lbl_path) as ds:
        label = ds.read(1)
    uniq = sorted(set(np.unique(label).tolist()))
    if not all(v in (-1, 0, 1) for v in uniq):
        issues.append(f"label_values={uniq}")

    return {
        "issues": issues,
        "label_values": uniq,
        "vv_zero_frac": vv_zero_frac,
        "vh_zero_frac": vh_zero_frac,
    }


def check_chips_dir(chips_dir: str = "chips") -> list[tuple[str, list[str]]]:
    s1_files = sorted(glob.glob(os.path.join(chips_dir, "*_S1.tif")))
    print(f"Found {len(s1_files)} S1 chips in {chips_dir}")

    bad: list[tuple[str, list[str]]] = []
    for s1_path in s1_files:
        base = s1_path[: -len("_S1.tif")]
        lbl_path = f"{base}_Label.tif"
        res = check_chip_pair(s1_path, lbl_path)
        if res["issues"]:
            bad.append((base, res["issues"]))
        else:
            print(
                f"OK {base}: label_values={res['label_values']} "
                f"vv_zero_frac={res['vv_zero_frac']:.4f} vh_zero_frac={res['vh_zero_frac']:.4f}"
            )
    return bad


def main() -> None:
    chips_dir = sys.argv[1] if len(sys.argv) > 1 else "chips"
    bad = check_chips_dir(chips_dir)
    print()
    if bad:
        print(f"BAD chips: {len(bad)}")
        for b, issues in bad:
            print(" ", b, issues)
        raise SystemExit(1)
    print("All chips passed sanity checks.")


if __name__ == "__main__":
    main()
