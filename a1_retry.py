"""Re-run rows whose status starts with 'error' (or optionally 'nodata') in a1_results.csv, patching in place."""
from __future__ import annotations

import os
import sys
import tempfile

import pandas as pd

import a1_border_water as a1

SEASON_FIELDS = ("status", "width_m", "scene", "cloud")


def _season_needs_retry(series: pd.Series, include_nodata: bool = False) -> pd.Series:
    s = series.fillna("").astype(str)
    mask = s.str.startswith("error")
    if include_nodata:
        mask = mask | s.eq("nodata")
    return mask


def select_retry_indices(results: pd.DataFrame, include_nodata: bool = False) -> pd.Index:
    """Return index values of rows needing a retry in dry or monsoon status."""
    mask = _season_needs_retry(results.dry_status, include_nodata) | _season_needs_retry(
        results.monsoon_status, include_nodata
    )
    return results.index[mask]


def retry_results(
    raw_dir: str,
    results_path: str = "a1_results.csv",
    crossings_path: str = "data/crossings.csv",
    include_nodata: bool = False,
) -> pd.DataFrame:
    out = pd.read_csv(results_path, index_col=0)
    dry_bad = _season_needs_retry(out.dry_status, include_nodata)
    mon_bad = _season_needs_retry(out.monsoon_status, include_nodata)
    bad_idx = out.index[dry_bad | mon_bad]
    if len(bad_idx) == 0:
        print("No rows require retry.")
        return out
    for season in a1.SEASONS:
        for field in ("status", "scene"):
            col = f"{season}_{field}"
            if col in out.columns:
                out[col] = out[col].astype("object")
        for field in ("width_m", "cloud"):
            col = f"{season}_{field}"
            if col in out.columns:
                out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")
    crossings_df = pd.read_csv(crossings_path)
    missing = bad_idx.difference(crossings_df.index)
    if len(missing) > 0:
        raise KeyError(f"Retry indices missing from {crossings_path}: {list(missing[:5])}")
    c = crossings_df.loc[bad_idx]
    border, bd = a1.load_border(raw_dir)
    for r in c.itertuples():
        seasons = [s for s, flag in (("dry", bool(dry_bad.loc[r.Index])), ("monsoon", bool(mon_bad.loc[r.Index]))) if flag]
        updated = a1.one(r, border, bd, seasons=seasons)
        for season in seasons:
            for field in SEASON_FIELDS:
                col = f"{season}_{field}"
                if col in out.columns and col in updated:
                    out.loc[r.Index, col] = updated[col]
    parent_dir = os.path.dirname(os.path.abspath(results_path)) or "."
    fd, tmp_path = tempfile.mkstemp(prefix=".a1_retry_", suffix=".csv", dir=parent_dir)
    os.close(fd)
    try:
        out.to_csv(tmp_path, index=True)
        os.replace(tmp_path, results_path)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise
    for s in a1.SEASONS:
        print(s, out[f"{s}_status"].value_counts().to_dict())
    return out


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python a1_retry.py <raw_dir> [--include-nodata]")
    raw_dir = sys.argv[1]
    include_nodata = "--include-nodata" in sys.argv[2:]
    retry_results(raw_dir, include_nodata=include_nodata)


if __name__ == "__main__":
    main()
