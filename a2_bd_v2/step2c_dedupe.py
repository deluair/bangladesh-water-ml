"""Dedupe check-set v2 QC-kept chips that are the same acquisition reprocessed by ESA.

Chip id format: BD_<date>_<S2 platform>_<product level>_<sensing time>_<orbit>_<tile>_<processing time>_<chip#>,
e.g. BD_20231016_S2B_MSIL2A_20231016T043749_R033_T45RYJ_20231016T094425_0. Splitting on "_" gives field 4 =
Sentinel-2 sensing time, field 6 = tile, field 7 = processing timestamp, field 8 = chip number within the scene
pair. Two rows with the same (sensing time, tile, chip#) but a different processing timestamp are the SAME
acquisition, reprocessed to a newer ESA baseline; they are not independent chips.

Among the 323 QC-kept chips (`qc_decisions.csv`, decision == keep) this happens 28 times. Rule: for each
duplicate group keep the row with the LATEST processing timestamp (current processing baseline) and drop the
rest. Dedup is applied only within QC-kept chips (a QC-rejected chip never blocks or is blocked by its twin).

This script does not modify qc_decisions.csv (it still records the pre-dedupe QC decision for every candidate
chip); it writes `dedupe_dropped.csv` (id, kept_twin_id) listing the 28 dropped ids and the id of the twin that
was kept instead. `bd_eval.py` and `bd_finetune.py` additionally exclude any id listed in dedupe_dropped.csv,
when the file is present, so the final check set used for scoring is 323 - 28 = 295 chips.
"""
from __future__ import annotations

import sys

import pandas as pd


def find_reprocessed_duplicates(qc_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Identify older ESA-baseline duplicates among QC-kept chips.

    Returns (dropped_df with columns ['id', 'kept_twin_id'], stats dict).
    """
    kept = qc_df[qc_df.decision == "keep"].copy()
    if kept.empty:
        return pd.DataFrame(columns=["id", "kept_twin_id"]), {
            "qc_kept": 0,
            "unique_keys": 0,
            "duplicate_groups": 0,
            "dropped": 0,
            "final_size": 0,
        }

    dup_mask = kept["id"].duplicated()
    if dup_mask.any():
        dups = kept.loc[dup_mask, "id"].unique().tolist()[:5]
        raise ValueError(f"Duplicate QC-kept chip IDs detected: {dups}")

    parts = kept.id.astype(str).str.split("_")
    bad_mask = parts.str.len() != 9
    if bad_mask.any():
        bad_ids = kept.loc[bad_mask, "id"].tolist()[:5]
        raise ValueError(f"Expected 9 '_'-delimited fields in chip IDs, got malformed IDs: {bad_ids}")

    kept["sensing_time"] = parts.str[4]
    kept["tile"] = parts.str[6]
    kept["proc_time"] = parts.str[7]
    kept["chip_num"] = parts.str[8]
    kept["key"] = list(zip(kept.sensing_time, kept.tile, kept.chip_num))

    rows = []
    for _key, g in kept.groupby("key"):
        if len(g) == 1:
            continue
        g = g.sort_values("proc_time", kind="mergesort")
        keep_row = g.iloc[-1]  # latest processing timestamp = current ESA baseline
        keep_parts = keep_row.id.split("_")
        for _, r in g.iloc[:-1].iterrows():
            drop_parts = r.id.split("_")
            if drop_parts[:7] != keep_parts[:7] or drop_parts[8] != keep_parts[8]:
                raise ValueError(f"Twin metadata mismatch between {r.id} and {keep_row.id}")
            rows.append({"id": r.id, "kept_twin_id": keep_row.id})

    dropped = pd.DataFrame(rows, columns=["id", "kept_twin_id"]).sort_values("id").reset_index(drop=True)
    sizes = kept.groupby("key").size()
    stats = {
        "qc_kept": len(kept),
        "unique_keys": int(sizes.shape[0]),
        "duplicate_groups": int((sizes > 1).sum()),
        "dropped": len(dropped),
        "final_size": len(kept) - len(dropped),
    }
    return dropped, stats


def main() -> None:
    qc_csv = sys.argv[1] if len(sys.argv) > 1 else "qc_decisions.csv"
    out_csv = sys.argv[2] if len(sys.argv) > 2 else "dedupe_dropped.csv"
    q = pd.read_csv(qc_csv)
    dropped, stats = find_reprocessed_duplicates(q)
    dropped.to_csv(out_csv, index=False)
    print(
        f"QC-kept chips: {stats['qc_kept']} | unique (sensing time, tile, chip#) keys: {stats['unique_keys']} | "
        f"duplicate groups: {stats['duplicate_groups']} | dropped (excess) chips: {stats['dropped']} | "
        f"final check-set size: {stats['final_size']}"
    )


if __name__ == "__main__":
    main()
