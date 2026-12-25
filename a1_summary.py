"""Summarize Stage A1 border-river verification results from a1_results.csv."""
from __future__ import annotations

import sys

import pandas as pd


def _safe_median(series: pd.Series) -> float:
    valid = pd.to_numeric(series, errors="coerce").dropna()
    return float(valid.median()) if len(valid) > 0 else float("nan")


def summarize_a1(results_path: str = "a1_results.csv") -> dict:
    """Compute aggregate A1 crossing, river, JRC GSW, direction, Strahler, width, and division statistics."""
    d = pd.read_csv(results_path)
    dry_status = d.dry_status.fillna("").astype(str)
    mon_status = d.monsoon_status.fillna("").astype(str)
    dry_errors = int(dry_status.str.startswith("error").sum())
    mon_errors = int(mon_status.str.startswith("error").sum())
    dry_nodata = int(dry_status.eq("nodata").sum())
    mon_nodata = int(mon_status.eq("nodata").sum())

    for s, st in (("dry", dry_status), ("monsoon", mon_status)):
        d[f"{s}_c"] = st.eq("confirmed")
    d["both_c"] = d["dry_c"] & d["monsoon_c"]
    d["any_c"] = d["dry_c"] | d["monsoon_c"]

    g = d.groupby("RIVER_ID").agg(
        dry=("dry_c", "any"),
        mon=("monsoon_c", "any"),
        anyc=("any_c", "any"),
        occ=("gsw_max_occ", "max"),
        up=("UPLAND_SKM", "max"),
    )
    g["cls"] = pd.cut(g.occ, [-1, 10, 50, 101], right=False, labels=["<10", "10-49", ">=50"])

    direction_table = d.groupby("direction").agg(
        total=("HYRIV_ID", "count"),
        dry_c=("dry_c", "sum"),
        monsoon_c=("monsoon_c", "sum"),
        either_c=("any_c", "sum"),
    )
    direction_table["either_rate"] = direction_table["either_c"].div(
        direction_table["total"].where(direction_table["total"] > 0)
    ).round(3)

    strahler_table = d.groupby("ORD_STRA").agg(
        total=("HYRIV_ID", "count"),
        dry_c=("dry_c", "sum"),
        monsoon_c=("monsoon_c", "sum"),
        either_c=("any_c", "sum"),
    )
    strahler_table["either_rate"] = strahler_table["either_c"].div(
        strahler_table["total"].where(strahler_table["total"] > 0)
    ).round(3)

    return {
        "crossings_total": len(d),
        "errors_dry": dry_errors,
        "errors_monsoon": mon_errors,
        "nodata_dry": dry_nodata,
        "nodata_monsoon": mon_nodata,
        "crossings_dry_confirmed": int(d.dry_c.sum()),
        "crossings_monsoon_confirmed": int(d.monsoon_c.sum()),
        "crossings_both_confirmed": int(d.both_c.sum()),
        "crossings_dry_only": int((d.dry_c & ~d.monsoon_c).sum()),
        "crossings_monsoon_only": int((~d.dry_c & d.monsoon_c).sum()),
        "crossings_either_confirmed": int(d.any_c.sum()),
        "rivers_total": len(g),
        "rivers_dry_confirmed": int(g.dry.sum()),
        "rivers_monsoon_confirmed": int(g.mon.sum()),
        "rivers_either_confirmed": int(g.anyc.sum()),
        "median_width_dry_m": _safe_median(d.loc[d.dry_c, "dry_width_m"]),
        "median_width_monsoon_m": _safe_median(d.loc[d.monsoon_c, "monsoon_width_m"]),
        "confirmed_zero_width_dry": int((d.dry_c & pd.to_numeric(d["dry_width_m"], errors="coerce").eq(0)).sum()),
        "confirmed_zero_width_monsoon": int(
            (d.monsoon_c & pd.to_numeric(d["monsoon_width_m"], errors="coerce").eq(0)).sum()
        ),
        "gsw_table": g.groupby("cls", observed=True)[["dry", "mon", "anyc"]].agg(["sum", "count"]),
        "division_table": d.groupby("division")[["dry_c", "monsoon_c"]].sum(),
        "direction_table": direction_table,
        "strahler_table": strahler_table,
    }


def main() -> None:
    path = sys.argv[1] if len(sys.argv) > 1 else "a1_results.csv"
    s = summarize_a1(path)
    print("errors dry/monsoon:", s["errors_dry"], s["errors_monsoon"])
    print("nodata dry/monsoon:", s["nodata_dry"], s["nodata_monsoon"])
    print(
        "rivers:",
        s["rivers_total"],
        "dry-confirmed:",
        s["rivers_dry_confirmed"],
        "monsoon-confirmed:",
        s["rivers_monsoon_confirmed"],
        "either:",
        s["rivers_either_confirmed"],
    )
    print(s["gsw_table"])
    print(
        "crossings confirmed dry/monsoon/both/either:",
        s["crossings_dry_confirmed"],
        s["crossings_monsoon_confirmed"],
        s["crossings_both_confirmed"],
        s["crossings_either_confirmed"],
    )
    print("median width m dry/mon:", s["median_width_dry_m"], s["median_width_monsoon_m"])
    print("confirmed zero-width edge cases dry/mon:", s["confirmed_zero_width_dry"], s["confirmed_zero_width_monsoon"])
    print("\nBy direction:\n", s["direction_table"])
    print("\nBy Strahler order:\n", s["strahler_table"])
    print("\nBy division:\n", s["division_table"])


if __name__ == "__main__":
    main()
