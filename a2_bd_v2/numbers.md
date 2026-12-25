# Where each v0.2.0 number in the README comes from

All paths are relative to the repository root. "Pooled IoU" = sum of intersections / sum of unions over the chips named.
QC-kept chips = rows of `a2_bd_v2/qc_decisions.csv` with `decision == keep` (323), joined to `a2_bd_v2/index.csv` on `id`.
Check-set chips = QC-kept chips minus the 28 ids in `a2_bd_v2/dedupe_dropped.csv` (295).
Tile = the `T..XXX` MGRS code in `id`; date = characters 4 to 11 (`id[3:11]`, the Sentinel-2 date).

## Dedupe (`a2_bd_v2/step2c_dedupe.py`)

Some Sentinel-2 scenes were reprocessed by ESA to a newer processing baseline after the original chip was built. Chip
ids are `BD_<date>_<platform>_<product>_<sensing time>_<orbit>_<tile>_<processing time>_<chip#>`; splitting on `_`,
field 4 is the Sentinel-2 sensing time, field 6 the tile, field 7 the processing timestamp, field 8 the chip number.
Two rows sharing (field 4, field 6, field 8) but differing in field 7 are the same acquisition, not independent chips.

| Number | Source | Derivation |
|---|---|---|
| 358 reviewed | `a2_bd_v2/qc_decisions.csv` | row count |
| 323 kept by QC | `a2_bd_v2/qc_decisions.csv` `decision` | count of `keep` |
| 295 unique (sensing time, tile, chip#) keys among the 323 | `a2_bd_v2/qc_decisions.csv`, id parsed as above | `a2_bd_v2/step2c_dedupe.py` |
| 28 duplicate groups, 28 dropped | same | every duplicate group has exactly 2 members, so groups = excess chips dropped = 28 |
| 295 unique chips in the check set | 323 − 28 | `a2_bd_v2/dedupe_dropped.csv` has 28 rows (`id, kept_twin_id`); keeps the latest processing timestamp |

`a2_bd_v2/qc_decisions.csv` is not modified by dedupe (it records the pre-dedupe QC decision for every candidate chip:
323 keep / 35 reject). `a2_bd/bd_eval.py` and `a2_bd/bd_finetune.py` exclude any id listed in a sibling
`dedupe_dropped.csv` automatically when run on the extracted v2 tarball.

## Check set v2 metadata

| Number | Source | Derivation |
|---|---|---|
| 358 chips | `a2_bd_v2/qc_decisions.csv`, `a2_bd_v2/index.csv` | row count of each (358; identical id set) |
| 323 kept by QC, 35 rejected | `a2_bd_v2/qc_decisions.csv` `decision` | count of `keep` (323) and `reject` (35) |
| 21 / 11 / 3 reject reasons | `a2_bd_v2/qc_decisions.csv` `reason` where `decision == reject` | `unmasked cumulus` 21, `cloud shadow labelled water` 11, `haze/unmasked cumulus` 3 |
| 295 deduplicated check-set chips | 323 QC-kept − 28 deduped | `a2_bd_v2/dedupe_dropped.csv` |
| 27 tiles, 36 dates | check-set chips (295) | distinct tile codes 27; distinct dates 36 (unchanged by dedupe) |
| 88.26°E to 92.27°E, 21.59°N to 26.28°N | `a2_bd_v2/index.csv` `lon_center`, `lat_center` | min/max across the 295 check-set chips, 2 decimals (unchanged by dedupe) |
| 4.5 to 19.5 hours | `a2_bd_v2/index.csv` `gap_hours` | min 4.4934, max 19.5393 across the 295 check-set chips (4.4802–19.5393 across all 358) |
| 292 high, 31 low (323 QC-kept); 264 high, 31 low (295 deduped) | `a2_bd_v2/index.csv` `band` | all 28 dropped duplicates are `high` band |
| 2019 to 2023 | `a2_bd_v2/index.csv` `s2_datetime`; `a2_bd_v2/step1_search.py` `WINDOWS` | 295 check-set chips per year: 2019: 98, 2020: 21, 2021: 26, 2022: 105, 2023: 45 |
| 611 MB, sha256 `7bb45763…39af` | release asset `bd_s1_water_checkset_v2.tar.gz` | 611,004,939 bytes; `shasum -a 256` |

## Zero-shot scores on v2

The committed files `a2_bd_v2/bd_eval_<model>.csv` contain all **323 QC-kept rows** (matching `a2_bd_v2/bd_eval.log`).
Because zero-shot evaluation scores each chip independently, excluding the 28 ids in `a2_bd_v2/dedupe_dropped.csv`
directly from those CSVs gives the exact 295-chip pooled IoU (`sum(unet_I) / sum(unet_U)`, `sum(otsu_I) / sum(otsu_U)`):

| Model | File | 295 deduped chips (exact / rounded) | All 323 QC-kept rows (`bd_eval.log`) |
|---|---|---|---|
| Robust seed 20260927 | `a2_bd_v2/bd_eval_robust_s20260927.csv` | `0.2734` → **0.273** | `0.2659` → 0.266 |
| Robust seed 1 | `a2_bd_v2/bd_eval_robust_s1.csv` | `0.1661` → **0.166** | `0.1611` → 0.161 |
| Robust seed 2 | `a2_bd_v2/bd_eval_robust_s2.csv` | `0.1081` → **0.108** | `0.1058` → 0.106 |
| No radiometric augmentation (`unet_s1_water.pt`) | `a2_bd_v2/bd_eval_l4_model.csv` | `0.0547` → **0.055** | `0.0559` → 0.056 |
| Otsu baseline (identical across all 4 CSVs) | `a2_bd_v2/bd_eval_*.csv` | `0.4681` → **0.468** | `0.4719` → 0.472 |

## Fine-tuning on v2

**Provenance note (verified directly from committed files):** The committed files `a2_bd_v2/bd_finetune_results_*.csv`
(969 rows = 3 seeds × 323 chips; folds `[162, 161]`) and `a2_bd_v2/bd_finetune.log` record the Apple MPS fine-tuning run
executed on all 323 QC-kept chips prior to removing the 28 ESA-reprocessed twins. Because every reprocessed twin shares
both its MGRS tile and acquisition date with its kept counterpart, **28 / 28 twin pairs landed in the same fold** in
all four variants (zero train-to-test twin leakage). Scoring the committed CSVs strictly on the 295 unique check-set ids
(excluding `a2_bd_v2/dedupe_dropped.csv`) and over all 323 committed rows yields:

| Variant | File | 295 deduped IDs (seed 20260927 / 1 / 2 → mean ± sd) | All 323 rows (`bd_finetune.log`, mean ± sd) |
|---|---|---|---|
| Sen1Floods11 start, held-out tiles | `a2_bd_v2/bd_finetune_results_tile_s1f11.csv` | `0.7912 / 0.8052 / 0.8047` → **0.800 ± 0.008** | `0.7929 / 0.8063 / 0.8061` → 0.802 ± 0.008 |
| Sen1Floods11 start, held-out dates | `a2_bd_v2/bd_finetune_results_date_s1f11.csv` | `0.8019 / 0.8024 / 0.8076` → **0.804 ± 0.003** | `0.8032 / 0.8037 / 0.8086` → 0.805 ± 0.003 |
| ImageNet start, held-out tiles | `a2_bd_v2/bd_finetune_results_tile_imagenet.csv` | `0.8013 / 0.7940 / 0.7959` → **0.797 ± 0.004** | `0.8030 / 0.7960 / 0.7974` → 0.799 ± 0.004 |
| ImageNet start, held-out dates | `a2_bd_v2/bd_finetune_results_date_imagenet.csv` | `0.8081 / 0.8038 / 0.8058` → **0.806 ± 0.002** | `0.8094 / 0.8049 / 0.8076` → 0.807 ± 0.002 |
| Otsu baseline | `a2_bd_v2/bd_eval_*.csv`, `bd_finetune.log` | **0.468** (`0.4681`) | 0.472 (`0.4719`) |

Re-running `a2_bd/bd_finetune.py` (or `notebooks/03b_bangladesh_checkset_v2_finetune.ipynb`) on the extracted v0.2.0
release tarball automatically excludes `dedupe_dropped.csv` before fold assignment (~147–148 training chips per fold).

## v0.1.0 numbers kept for comparison

* **v1 zero-shot pooled IoU** (`0.235 / 0.147 / 0.092` robust 3 seeds, `0.049` no-aug, Otsu `0.525`): recorded in the
  executed output of `notebooks/03_bangladesh_checkset_finetune.ipynb` (cell 4). The committed v1 per-chip files
  `a2_bd/bd_eval_*.csv` (v0.1.0 schema: `id, water_frac, unet_iou, otsu_iou`) store per-chip IoUs (`chip-mean`:
  `0.276 / 0.226 / 0.179 / 0.099`, Otsu `0.478`).
* **v1 Apple MPS fine-tuning** (`a2_bd/bd_finetune_results_*.csv`, 183 rows = 3 seeds × 61 chips; `a2_bd/bd_finetune.log`
  and `a2_bd/bd_ablation.log`):
  - `tile / s1f11`: `0.8145 ± 0.0037` → **0.815 ± 0.004**
  - `date / s1f11`: `0.8230 ± 0.0095` → **0.823 ± 0.009**
  - `tile / imagenet`: `0.8137 ± 0.0115` → **0.814 ± 0.011**
  - `date / imagenet`: `0.8088 ± 0.0083` → **0.809 ± 0.008**
* **v1 Colab L4 fine-tuning**: executed outputs saved in `notebooks/03_bangladesh_checkset_finetune.ipynb` (cells 5–6):
  - `tile / s1f11`: **0.830 ± 0.004**
  - `date / s1f11`: **0.823 ± 0.009**
  - `tile / imagenet`: **0.820 ± 0.004**
  - `date / imagenet`: **0.801 ± 0.021**

## Water-regime stratification & cluster-level inference (`a2_summary.py`)

All numbers below are reproduced offline by `python3 a2_summary.py` directly from `a2_bd/` and `a2_bd_v2/` CSVs (standard deviations use `ddof=1`).

* **Backscatter calibration shift on land-dominated (`low`-band, 0.5–3% water) chips vs Sen1Floods11 hand-train `MU` (`-11.19 dB VV`, `-17.90 dB VH`):**
  - Check set v1 (`N = 11` low-band chips): **+3.81 dB VV**, **+4.20 dB VH** (`all 61`: `+1.09 dB VV`, `+1.92 dB VH`).
  - Check set v2 (`N = 31` low-band chips): **+3.48 dB VV**, **+3.86 dB VH** (`all 295`: `+1.05 dB VV`, `+1.79 dB VH`).
* **Pooled IoU stratified by water regime (`high`: 3–85% water; `low`: 0.5–3% water):**
  - v2 Otsu baseline (295 unique): `high` (`N = 264`) **0.522**, `low` (`N = 31`) **0.023** (unimodal histogram failure on land-dominated chips).
  - v2 fine-tuned (295 unique, 3-seed pooled): `tile / s1f11` **0.804 / 0.298**; `tile / imagenet` **0.800 / 0.301**; `date / s1f11` **0.807 / 0.298**; `date / imagenet` **0.809 / 0.292**.
  - v1 fine-tuned (61 chips, 3-seed pooled): `tile / s1f11` **0.819 / 0.315** vs `tile / imagenet` **0.821 / 0.173**; `date / s1f11` **0.827 / 0.284** vs `date / imagenet` **0.814 / 0.214**.
* **Cluster-level paired t-tests on v2 (295 unique chips, `(I, U)` pooled within each held-out cluster):**
  - Spatial MGRS tiles (`G = 27`): `s1f11` beats Otsu on **27 / 27** tiles (mean gain **+0.283**, `t = 10.34`, `p = 1.06e-10`); `s1f11` vs `imagenet` diff **-0.0007** (`t = -0.16`, `p = 0.875`).
  - Acquisition dates (`G = 36`): `s1f11` beats Otsu on **34 / 36** dates (mean gain **+0.255**, `t = 8.53`, `p = 4.56e-10`); `s1f11` vs `imagenet` diff **-0.0054** (`t = -1.10`, `p = 0.281`).
* **Scan accounting (`scan_stats.json`):** In v1, `window_scan_count (1,021) = window_skips (943) + kept (78)` exactly (`diff = 0`). In v2, `window_scan_count (7,558) - (window_skips 6,855 + kept 358) = 345`, reflecting 345 valid low-water windows skipped after `MAX_TOTAL_LOW = 40` was reached (now explicitly logged as `cap_low` in `a2_bd/step2_chips.py`).
