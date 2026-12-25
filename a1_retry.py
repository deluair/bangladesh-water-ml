"""Re-run rows whose status starts with 'error' (or optionally 'nodata') in a1_results.csv, patching in place."""
from __future__ import annotations

import sys

import pandas as pd

import a1_border_water as a1


def select_retry_indices(results: pd.DataFrame, include_nodata: bool = False) -> pd.Index:
    """Return index values of rows needing a retry in dry or monsoon status."""
    dry = results.dry_status.fillna("")
    mon = results.monsoon_status.fillna("")
    mask = dry.str.startswith("error") | mon.str.startswith("error")
    if include_nodata:
        mask = mask | dry.eq("nodata") | mon.eq("nodata")
    return results.index[mask]


def retry_results(
    raw_dir: str,
    results_path: str = "a1_results.csv",
    crossings_path: str = "data/crossings.csv",
    include_nodata: bool = False,
) -> pd.DataFrame:
    out = pd.read_csv(results_path, index_col=0)
    bad_idx = select_retry_indices(out, include_nodata=include_nodata)
    if len(bad_idx) == 0:
        print("No rows require retry.")
        return out
    c = pd.read_csv(crossings_path).loc[bad_idx]
    border, bd = a1.load_border(raw_dir)
    res = pd.DataFrame([a1.one(r, border, bd) for r in c.itertuples()]).set_index("idx")
    out.update(res)
    out.to_csv(results_path, index=True)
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
