"""Step 1: STAC search and S2/S1-RTC pairing for check set v2 (July–October, 2019–2023)."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import planetary_computer as pc
import pystac_client
from shapely.geometry import shape

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
BBOX = [88.0, 20.6, 92.7, 26.7]
WINDOWS = [
    "2019-07-01/2019-08-31",
    "2019-09-01/2019-10-31",
    "2020-07-01/2020-08-31",
    "2020-09-01/2020-10-31",
    "2021-07-01/2021-08-31",
    "2021-09-01/2021-10-31",
    "2022-07-01/2022-08-31",
    "2022-09-01/2022-10-31",
    "2023-07-01/2023-08-31",
    "2023-09-01/2023-10-31",
]


def parse_iso_utc(ts: str) -> datetime:
    """Parse ISO-8601 timestamp into timezone-aware UTC cleanly on Python 3.9+."""
    norm = ts[:-1] + "+00:00" if ts.endswith(("Z", "z")) else ts
    dt = datetime.fromisoformat(norm)
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def select_nearest_s1(
    s2_dt: datetime,
    s2_geom,
    s1_items,
    max_gap_hours: float | None = 24.0,
) -> tuple[object | None, float | None]:
    """Return the spatially intersecting S1 item nearest in time to s2_dt and its gap in hours."""
    s2_utc = s2_dt.replace(tzinfo=timezone.utc) if s2_dt.tzinfo is None else s2_dt.astimezone(timezone.utc)
    best = None
    best_gap: float | None = None
    for s1 in s1_items:
        ts = s1.properties.get("datetime") if getattr(s1, "properties", None) else None
        geom = getattr(s1, "geometry", None)
        if not ts or geom is None:
            continue
        s1_dt = parse_iso_utc(ts)
        s1_geom = shape(geom)
        if s1_geom.is_empty or not s1_geom.intersects(s2_geom):
            continue
        gap = abs((s1_dt - s2_utc).total_seconds()) / 3600.0
        if max_gap_hours is not None and gap > max_gap_hours:
            continue
        if best_gap is None or gap < best_gap:
            best_gap = gap
            best = s1
    return best, best_gap


def main() -> None:
    catalog = pystac_client.Client.open(STAC_URL, modifier=pc.sign_inplace)

    # --- Main S2 search across all ten windows ---
    s2_items = []
    window_counts: dict[str, int] = {}
    for w in WINDOWS:
        s = catalog.search(
            collections=["sentinel-2-l2a"],
            bbox=BBOX,
            datetime=w,
            query={"eo:cloud_cover": {"lt": 20}},
        )
        its = list(s.items())
        window_counts[w] = len(its)
        print(f"S2 window {w}: {len(its)} items")
        s2_items.extend(its)

    print("Total S2 candidates:", len(s2_items))

    # --- Pair each S2 item with S1 RTC item within 24h, footprint intersecting ---
    pairs = []
    for s2 in s2_items:
        s2_dt = parse_iso_utc(s2.properties["datetime"])
        s2_geom = shape(s2.geometry)
        t0 = (s2_dt - timedelta(hours=24)).isoformat()
        t1 = (s2_dt + timedelta(hours=24)).isoformat()
        try:
            s1_search = catalog.search(
                collections=["sentinel-1-rtc"],
                intersects=s2.geometry,
                datetime=f"{t0}/{t1}",
            )
            s1_items = list(s1_search.items())
        except Exception as e:  # noqa: BLE001 — keep search moving past transient STAC item errors
            print("S1 search error for", s2.id, e)
            continue
        best, best_gap = select_nearest_s1(s2_dt, s2_geom, s1_items)
        if best is not None:
            pairs.append(
                {
                    "s2_id": s2.id,
                    "s2_datetime": s2.properties["datetime"],
                    "s2_cloud": s2.properties.get("eo:cloud_cover"),
                    "s1_id": best.id,
                    "s1_datetime": best.properties["datetime"],
                    "gap_hours": best_gap,
                }
            )

    print("Total S2/S1-RTC pairs found:", len(pairs))
    with open("pairs.json", "w") as f:
        json.dump(pairs, f, indent=2)

    with open("s2_search_counts.json", "w") as f:
        json.dump(window_counts, f, indent=2)
    print("DONE_STEP1")


if __name__ == "__main__":
    main()
