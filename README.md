# bangladesh-water-ml

Open satellite imagery and machine learning applied to two empirical surface-water questions in Bangladesh:

1. **Transboundary border rivers (Stage A1).** Hydrological river-network models place 1,675 modelled channel crossings along the Bangladesh–India border across 624 distinct rivers. At how many of these points does 10 m optical satellite imagery actually show one continuous water body crossing the international line in the dry season and in the monsoon?
2. **All-weather radar flood segmentation (Stage A2).** Cloud cover obscures Bangladesh's monsoon floods from optical satellites. Synthetic aperture radar (SAR) penetrates cloud, yet global flood-mapping models trained on Sen1Floods11 collapse when applied directly to Bangladesh Planetary Computer Sentinel-1 RTC imagery. Why does transfer fail, and how much local Bangladesh supervision is required to recover performance?

Every result below is derived directly from the public data, code, logs, and CSV artifacts committed in this repository and enforced by the local test suite (`bash scripts/verify.sh`).

---

## Architecture & Pipeline

```mermaid
flowchart LR
    subgraph A1["Stage A1: Border-River Verification (Optical 10 m)"]
        HR["HydroRIVERS v1.0 & BBS/geoBoundaries"] --> CR["data/crossings.csv (1,675 pts, 624 rivers)"]
        CR --> S2A["Planetary Computer Sentinel-2 L2A (Dry Jan-Mar <10% cloud; Monsoon Aug-Oct <40% cloud)"]
        S2A --> NDWI["NDWI > 0 + 3x3 Binary Opening + Connected Components"]
        NDWI --> BTEST["Both-Sides Border Test within 500 m (a1_border_water.py)"]
        BTEST --> A1OUT["a1_results.csv + a1_summary.py (257 dry / 371 monsoon / 405 either)"]
    end

    subgraph A2["Stage A2: Radar Flood Segmentation (SAR 10 m)"]
        S11["Sen1Floods11 v1.1 (4,384 weak + 252 hand chips)"] --> PRE["2-Stage ResNet-34 U-Net (Radiometric + Smoothing Aug, 3 Seeds)"]
        PC["Planetary Computer S1 RTC gamma0 (Nearest Warp) + S2 L2A MNDWI/SCL (<24 h gap)"] --> CHIPS["512x512 Chips (a2_bd/step2_chips.py)"]
        CHIPS --> QC["Optical Defect QC + ESA Baseline Dedupe (v1: 61 kept; v2: 323 QC-kept -> 295 unique)"]
        PRE --> ZS["Zero-Shot Eval vs Per-Chip Otsu (a2_bd/bd_eval.py)"]
        QC --> ZS
        PRE --> FT["2-Fold Grouped Fine-Tuning by Tile or Date (a2_bd/bd_finetune.py)"]
        QC --> FT
        IMG["Generic ImageNet ResNet-34 Encoder"] --> FT
    end
```

---

## Empirical Findings

### Stage A1 · Which modelled border rivers carry visible water across the line?

Intersecting HydroRIVERS v1.0 reaches (inclusion threshold: catchment `>= 10 km²` **or** average discharge `>= 0.1 m³/s`) with the India-facing Bangladesh boundary (BBS administrative lines `adm_level == 0`, nearer India than Myanmar) yields **1,675 crossing points** across **624 distinct rivers** (`961` flowing into Bangladesh, `714` flowing out; `445` crossings have catchment `< 10 km²` with modelled discharge `>= 0.106 m³/s`).

For each crossing, [`a1_border_water.py`](a1_border_water.py) selects the least-cloudy 2024 Sentinel-2 L2A scene in a dry window (Jan–Mar, `< 10%` cloud) and monsoon window (Aug–Oct, `< 40%` cloud), extracts a 1 km chip of B03/B08 at 10 m, computes `NDWI > 0` with one iteration of binary opening, and tests whether a single connected water component touches the buffered border within 500 m **and** has water pixels on both sides of the line. Crossing width is measured along the border line (`10 m` pixels).

| Metric | Dry season (Jan–Mar 2024) | Monsoon (Aug–Oct 2024) | Either season |
|---|---:|---:|---:|
| Confirmed crossings (of 1,675) | **257** | **371** | **405** |
| Confirmed distinct rivers (of 624) | **105** | **147** | **157** |
| Median water width at border (confirmed) | **160 m** | **220 m** | — |
| `nodata` chips (`> 20%` zero pixels) | 6 | 5 | — |
| Processing errors | 0 | 0 | 0 |

**Cross-check against JRC Global Surface Water (Landsat, 1984–present):**
* Rivers with max JRC occurrence `>= 50%` (`87` rivers): **80** confirmed in either season (`66` dry, `77` monsoon).
* Rivers with `10–49%` occurrence (`103` rivers): **56** confirmed (`32` dry, `53` monsoon).
* Rivers with `< 10%` occurrence (`434` rivers): **21** confirmed (`7` dry, `17` monsoon).

**Division distribution of confirmed crossings (dry / monsoon):** Rangpur (`82 / 118`), Sylhet (`77 / 96`), Khulna (`41 / 54`), Rajshahi (`31 / 54`), Chattogram (`23 / 44`), Mymensingh (`3 / 5`). Unconfirmed crossings reflect channels narrower than a 10 m pixel, seasonal dryness at the scene date, or HydroRIVERS delineation offsets rather than proof that a stream does not exist.

---

### Stage A2 · Radar flood mapping over Bangladesh

#### 1. Check sets built from Planetary Computer (zero overlap with Sen1Floods11)

Each 512 × 512 chip (`8.983e-5°`, ~10 m) pairs Sentinel-1 RTC (`VV`, `VH` in dB, nearest-neighbour reprojection to preserve radar speckle) with a coincident Sentinel-2 L2A scene (`< 20%` scene cloud, `< 24 h` time gap). Optical labels set `1` where `MNDWI(B03, B11) > 0` or `SCL == 6` (water), `0` otherwise, and `-1` (ignored) for `SCL ∈ {0, 1, 3, 8, 9, 10}` or missing pixels; chips with `>= 2%` nodata or `< 99%` valid S1 are rejected.

| Check set | Acquisition window | Candidate chips | Optical QC rejected | QC-kept | ESA baseline dedupe dropped | Final unique chips | Tiles / Dates | Geographic extent | S1–S2 gap | QC method |
|---|---|---:|---:|---:|---:|---:|---:|---|---|---|
| **v1 (2024)** | Aug–Oct 2024 | 78 | 17 (13 cumulus, 4 haze+cumulus) | 61 (50 high, 11 low) | 0 | **61** | 19 / 8 | 88.95°–92.26°E, 21.59°–25.26°N | 4.6–19.5 h | Manual eye inspection |
| **v2 (2019–2023)** | Jul–Oct 2019–2023 | 358 | 35 (21 cumulus, 11 cloud shadow, 3 haze+cumulus) | 323 (292 high, 31 low) | 28 (`step2c_dedupe.py`) | **295** (264 high, 31 low) | 27 / 36 | 88.26°–92.27°E, 21.59°–26.28°N | 4.5–19.5 h | VLM on contact sheets, spot-checked by 2nd VLM |

No chip in either check set was rejected for radar–optical disagreement; rejections strictly remove defective optical labels. In v2, 28 of the 323 QC-kept chips are duplicate Sentinel-2 acquisitions reprocessed by ESA to a newer baseline (same sensing time, MGRS tile, and chip number); [`a2_bd_v2/step2c_dedupe.py`](a2_bd_v2/step2c_dedupe.py) retains the latest processing timestamp and writes dropped IDs to [`a2_bd_v2/dedupe_dropped.csv`](a2_bd_v2/dedupe_dropped.csv).

#### 2. Zero-shot transfer fails on Bangladesh despite strong global scores

A ResNet-34 U-Net (`segmentation_models_pytorch.Unet('resnet34', in_channels=2, classes=1)`) was trained across 3 seeds (`20260927`, `1`, `2`) in two stages on Sen1Floods11 (12 epochs on 4,384 weak chips at lr `1e-3`, then 30 epochs on 252 hand chips at lr `2e-4`) using masked BCE + Dice loss and radiometric augmentation (±5 dB offset, ×0.75–1.25 contrast, 30% chance of 3 × 3 linear-power smoothing). All scores are **pooled IoU** (`sum(I) / sum(U)`) against a per-chip VV Otsu threshold baseline:

| Evaluation set | Robust U-Net (seeds `20260927 / 1 / 2`) | No-aug U-Net (`unet_s1_water.pt`) | Per-chip Otsu | Primary source |
|---|---|---|---|---|
| Sen1Floods11 test (90 chips) | **0.661 / 0.665 / 0.666** | 0.662 | 0.210 | [`models/a2_results_robust_s1f11.csv`](models/a2_results_robust_s1f11.csv), [`models/a2_results_s1f11.csv`](models/a2_results_s1f11.csv) |
| Bolivia hold-out (15 chips) | **0.648 / 0.698 / 0.697** | 0.721 | 0.351 | [`models/a2_results_robust_s1f11.csv`](models/a2_results_robust_s1f11.csv), [`models/a2_results_s1f11.csv`](models/a2_results_s1f11.csv) |
| **Bangladesh v1 (2024, 61 chips)** | **0.235 / 0.147 / 0.092** | 0.049 | **0.525** | [`notebooks/03_bangladesh_checkset_finetune.ipynb`](notebooks/03_bangladesh_checkset_finetune.ipynb) (cell 4) |
| **Bangladesh v2 (2019–2023, 295 deduped)** | **0.273 / 0.166 / 0.108** | 0.055 | **0.468** | [`a2_bd_v2/bd_eval_*.csv`](a2_bd_v2/numbers.md) minus `dedupe_dropped.csv` (323-row log: `0.266 / 0.161 / 0.106 / 0.056`, Otsu `0.472`) |

**Measured causes of failure:**
1. **Backscatter calibration shift:** Sen1Floods11 uses Google Earth Engine `sigma0`, whereas Planetary Computer serves terrain-corrected `gamma0` RTC, reading ~3.5 dB brighter in VV and ~5 dB brighter in VH over Bangladesh land. Per-chip Otsu is invariant to additive dB offsets; fixed-normalisation neural networks are miscalibrated.
2. **Speckle dependence:** Smoothing speckle out of an in-domain Sen1Floods11 India chip (`IoU 0.735`) collapses predictions to `0.03`. Bilinear reprojection creates the same smoothing artefact, so Bangladesh chips use nearest-neighbour reprojection.

#### 3. Local fine-tuning recovers ~0.80–0.83 IoU — and local labels dominate pre-training

Using 2-fold greedy-balanced splits grouped strictly by Sentinel-2 MGRS tile (unseen locations) or acquisition date (unseen days), every chip is scored out-of-group (`25` epochs, AdamW `1e-4`, batch `4`, 3 seeds):

| Fine-tuning variant | v1 (61 chips) Apple MPS | v1 (61 chips) Colab L4 | v1 Otsu | v2 (295 unique IDs, committed MPS run)* | v2 (all 323 rows, `bd_finetune.log`)* | v2 Otsu (295 / 323) |
|---|---|---|---|---|---|---|
| Sen1Floods11 init, held-out tiles | **0.815 ± 0.004** | **0.830 ± 0.004** | 0.525 | **0.800 ± 0.008** | 0.802 ± 0.008 | 0.468 / 0.472 |
| Sen1Floods11 init, held-out dates | **0.823 ± 0.009** | **0.823 ± 0.009** | 0.525 | **0.804 ± 0.003** | 0.805 ± 0.003 | 0.468 / 0.472 |
| ImageNet init, held-out tiles | 0.814 ± 0.011 | 0.820 ± 0.004 | 0.525 | **0.797 ± 0.004** | 0.799 ± 0.004 | 0.468 / 0.472 |
| ImageNet init, held-out dates | 0.809 ± 0.008 | 0.801 ± 0.021 | 0.525 | **0.806 ± 0.002** | 0.807 ± 0.002 | 0.468 / 0.472 |

*\*Provenance note on committed v2 fine-tuning files:* The committed files `a2_bd_v2/bd_finetune_results_*.csv` and [`a2_bd_v2/bd_finetune.log`](a2_bd_v2/bd_finetune.log) come from the 323-chip pre-dedupe Apple MPS run (folds `162 / 161`). Because every ESA-reprocessed twin shares both tile and date with its kept counterpart, **28 / 28 twin pairs landed in the same fold** (zero train–test twin leakage). Both the 295-unique-ID scores (excluding `dedupe_dropped.csv`) and the full 323-row log scores are shown above and verified in [`a2_bd_v2/numbers.md`](a2_bd_v2/numbers.md). Re-running [`a2_bd/bd_finetune.py`](a2_bd/bd_finetune.py) or [`notebooks/03b_bangladesh_checkset_v2_finetune.ipynb`](notebooks/03b_bangladesh_checkset_v2_finetune.ipynb) on the v0.2.0 checkset tarball automatically drops `dedupe_dropped.csv` before fold assignment (`~147–148` training chips per fold).

**Core takeaway:** ~30 local Bangladesh chips per fold lift radar segmentation from far below Otsu (`0.09–0.27`) to **`0.80–0.83` pooled IoU**, and starting from a generic ImageNet ResNet-34 performs within `0.003` IoU (v2) to `0.022` IoU (v1 Colab L4) of starting from Sen1Floods11 flood weights. Local calibration-matched labels do the heavy lifting.

---

## Quickstart & Reproducible CLI

### 1. Environment setup

Python `>= 3.9` (tested on Python 3.9 and 3.12). Core dependencies:

```bash
pip install numpy pandas scipy scikit-image shapely geopandas rasterio \
    pystac-client planetary-computer pillow nbformat torch segmentation-models-pytorch
```

### 2. Run local verification gate (offline, ~3 s)

```bash
bash scripts/verify.sh
```

Runs `py_compile`, `ruff check .`, the 19-test `pytest` suite (`tests/`), a privacy/path/secret leak scan, relative Markdown link checks, and notebook JSON validation.

### 3. Reproduce committed summaries & deduplication (offline)

```bash
# Stage A1 border-river summary from a1_results.csv
python3 a1_summary.py

# Stage A2 v2 ESA-baseline deduplication check (writes dropped pairs to /tmp)
python3 a2_bd_v2/step2c_dedupe.py a2_bd_v2/qc_decisions.csv /tmp/dedupe_check.csv
```

### 4. Run full pipelines or GPU evaluation/fine-tuning

```bash
# Stage A1: verify crossings (requires raw BBS + geoBoundaries shapefiles downloaded by notebook 01)
python3 a1_border_water.py data/crossings.csv raw/
python3 a1_retry.py raw/

# Stage A2: inside an extracted v1 or v2 check-set directory containing chips/ and qc_decisions.csv
python3 /path/to/a2_bd/bd_eval.py qc_decisions.csv models/unet_s1_water_robust_s20260927.pt eval_out.csv
SPLIT=tile INIT=s1f11 WEIGHTS=/path/to/models python3 /path/to/a2_bd/bd_finetune.py

# Regenerate unexecuted notebooks 02 and 03b from repo root
python3 notebooks/a2/build_nb.py
CHECKSET=v2 python3 notebooks/a2/build_nb03.py
```

[`a2_bd/bd_finetune.py`](a2_bd/bd_finetune.py) automatically selects CUDA, Apple Silicon MPS, or CPU.

---

## Repository Map

| Path | Role |
|---|---|
| [`data/crossings.csv`](data/crossings.csv) | 1,675 HydroRIVERS × BBS India-facing border crossings (`HYRIV_ID`, `RIVER_ID`, direction, catchment km², mean discharge m³/s, Strahler order, JRC GSW max occurrence %, division, lon/lat) |
| [`a0_pilot.py`](a0_pilot.py) | Stratified 300 m Sentinel-2 NDWI pilot at border crossings |
| [`a1_border_water.py`](a1_border_water.py) | Full Stage A1 dry/monsoon 10 m connected-component border crossing classifier |
| [`a1_retry.py`](a1_retry.py) | In-place retry utility for rows with `error:*` (or `--include-nodata`) in [`a1_results.csv`](a1_results.csv) |
| [`a1_summary.py`](a1_summary.py) | Prints every Stage A1 summary metric from [`a1_results.csv`](a1_results.csv) |
| [`a2_bd/step1_search.py`](a2_bd/step1_search.py) | Planetary Computer STAC search & `< 24 h` S2/S1-RTC pairing + CQL2 cloud-filter check (v1, 2024) |
| [`a2_bd/step2_chips.py`](a2_bd/step2_chips.py) | 512 × 512 Sen1Floods11-format chipper (`S1` nearest-neighbour dB + `MNDWI`/SCL labels) |
| [`a2_bd/step2b_reindex.py`](a2_bd/step2b_reindex.py) | Rebuilds `index.csv` directly from written GeoTIFF chips and `pairs.json` |
| [`a2_bd/step3_qc.py`](a2_bd/step3_qc.py) | Generates 4-panel QC strips (true colour, false colour, VV dB, label) and 8-row contact sheets |
| [`a2_bd/bd_eval.py`](a2_bd/bd_eval.py) | Zero-shot U-Net vs Otsu evaluator (`dedupe_dropped.csv`-aware, writes per-chip `I`/`U` counts) |
| [`a2_bd/bd_finetune.py`](a2_bd/bd_finetune.py) | 2-fold grouped tile/date fine-tuning (`SPLIT=tile\|date`, `INIT=s1f11\|imagenet`, CUDA/MPS/CPU) |
| [`a2_bd_v2/step1_search.py`](a2_bd_v2/step1_search.py) | 10-window monsoon STAC pairing across 2019–2023 for check set v2 |
| [`a2_bd_v2/step2c_dedupe.py`](a2_bd_v2/step2c_dedupe.py) | Drops older ESA-reprocessed twins among QC-kept v2 chips ([`a2_bd_v2/dedupe_dropped.csv`](a2_bd_v2/dedupe_dropped.csv)) |
| [`a2_bd_v2/check_pilot_chips.py`](a2_bd_v2/check_pilot_chips.py) | GeoTIFF chip integrity checker (band count, float32 dtype, finite/non-zero radar, `{-1, 0, 1}` labels) |
| [`a2_bd_v2/numbers.md`](a2_bd_v2/numbers.md) | Cell-level audit ledger mapping every v1 and v2 metric to its committed source file |
| [`notebooks/01_border_rivers_s2.ipynb`](notebooks/01_border_rivers_s2.ipynb) | Interactive Colab notebook for Stage A1 (`N = 40` sample by default; `N = 0` for all 1,675) |
| [`notebooks/01_border_rivers_s2_colab_executed.ipynb`](notebooks/01_border_rivers_s2_colab_executed.ipynb) | Archived executed Colab run of notebook 01 (40-crossing sample) |
| [`notebooks/02_flood_radar_unet.ipynb`](notebooks/02_flood_radar_unet.ipynb) | 3-seed Sen1Floods11 U-Net training & evaluation (built by [`notebooks/a2/build_nb.py`](notebooks/a2/build_nb.py)) |
| [`notebooks/03_bangladesh_checkset_finetune.ipynb`](notebooks/03_bangladesh_checkset_finetune.ipynb) | Executed Colab L4 run on Bangladesh check set v1 (primary source for v1 zero-shot & L4 fine-tune metrics) |
| [`notebooks/03b_bangladesh_checkset_v2_finetune.ipynb`](notebooks/03b_bangladesh_checkset_v2_finetune.ipynb) | Check set v2 notebook (built via `CHECKSET=v2 python3 notebooks/a2/build_nb03.py`) |
| [`tests/`](tests/test_data_integrity.py) | Offline `pytest` unit & data-integrity suite (`test_border_rivers.py`, `test_radar_pipeline.py`, `test_data_integrity.py`) |
| [`scripts/verify.sh`](scripts/verify.sh) | Local CI verification gate (syntax, Ruff lint, pytest, leak scan, link & notebook validation) |

---

## Release Assets (SHA-256 Verified)

### Release `v0.1.0`

| File | SHA-256 |
|---|---|
| `bd_s1_water_checkset_v1.tar.gz` (134 MB: 78 chips, `index.csv`, `qc_decisions.csv`) | `13ae52b3386822c19f34241eeacd92bcd1af4e799ff506129da07d3fc248b145` |
| `unet_s1_water_robust_s20260927.pt` | `63a67c3dac7b48c8ef2a013f3d8a8091c05552d1182142e89d1db4759ac44037` |
| `unet_s1_water_robust_s1.pt` | `6da558652150d6ceff160647611dec9294d4fb9f0c1490a6704d38de85ccde45` |
| `unet_s1_water_robust_s2.pt` | `5889a11b011c2491ba02c766bc761d074068503382baea05a213c7b8b74a16b4` |
| `unet_s1_water.pt` (earlier baseline without radiometric augmentation) | `b91dfdbfd8b00c8dcdbfd909cc5fd0657d230a3e3b378a39653084896dd11631` |

### Release `v0.2.0`

| File | SHA-256 |
|---|---|
| `bd_s1_water_checkset_v2.tar.gz` (611 MB: 358 chips, `index.csv`, `qc_decisions.csv`, `dedupe_dropped.csv`, `README_QC.md`) | `7bb45763c138f284a63da473f1db7df880b3fe8ca934f55a519e93e79d39f9af` |

Model weights remain attached to release `v0.1.0`.

---

## Limitations & Controls

* **Unmasked clouds in optical ground truth:** Every chip was screened strictly for optical defects (`17` rejected in v1 by human inspection; `35` rejected in v2 by VLM review with second-model spot-checks). Residual unmasked cloud/shadow risk is higher in v2 than in manually inspected v1.
* **S1–S2 temporal lag:** Paired acquisitions are `4.5–19.5 h` apart; rapid flood rise or drainage within that window introduces irreducible bidirectional label noise.
* **Small-sample uncertainty & non-comparability across vintages:** Check set v1 (`61` chips, 2024) and v2 (`295` unique chips, 2019–2023) span different flood regimes and spatial footprints; minor IoU differences between v1 and v2 are not a controlled sample-size ablation.
* **Zero test-set leakage:** Bangladesh chips were never used to select global Sen1Floods11 hyperparameters; all fine-tuning scores are strictly out-of-tile or out-of-date.
* **Optical border-river omissions:** Sub-10 m streams, cloud-occluded dates, and boundary-geometry jitter cause false negatives in Stage A1; dry+monsoon windows, a 500 m search radius, and JRC 40-year Landsat validation bound these misses.

---

## Data Sources & Licence

* **Sentinel-1 RTC (`sentinel-1-rtc`)**: Microsoft Planetary Computer (Catalyst, Microsoft), CC BY 4.0. Contains modified Copernicus Sentinel data 2019–2024.
* **Sentinel-2 L2A (`sentinel-2-l2a`)**: Microsoft Planetary Computer, Copernicus Sentinel data terms (2019–2024).
* **Sen1Floods11 v1.1** (`gs://sen1floods11`): Bonafilia et al. (2020), *CVPR Workshops*, 210–211. Downloaded directly in notebook 02; not redistributed here.
* **HydroRIVERS v1.0**: Lehner & Grill (2013), *Hydrological Processes* 27(15): 2171–2186 (`hydrosheds.org`).
* **JRC Global Surface Water**: Pekel et al. (2016), *Nature* 540: 418–422.
* **Administrative boundaries**: BBS via OCHA HDX; geoBoundaries IND & MMR ADM0.

Code is MIT licensed ([`LICENSE`](LICENSE)). Derived weights and check-set tarballs carry the upstream Copernicus/Planetary Computer attribution terms.

---

## Glossary

* **dB (decibel):** Logarithmic radar backscatter scale (`10 * log10(power)`); `+3 dB` is roughly `2×` returned power.
* **gamma0 RTC / sigma0:** Radiometric calibration conventions; `gamma0` RTC corrects backscatter for local terrain slope, shifting values relative to GEE `sigma0`.
* **MNDWI / NDWI:** Modified / Normalized Difference Water Index (`(B03 - B11)/(B03 + B11)` and `(B03 - B08)/(B03 + B08)`); positive values indicate open water.
* **Otsu threshold:** Automatic per-chip histogram cut-off separating dark (water) from bright (land) VV backscatter; invariant to additive calibration offsets.
* **Pooled IoU:** Sum of per-chip intersections divided by sum of per-chip unions across valid (`label >= 0`) pixels.
* **SCL (Scene Classification Layer):** Sentinel-2 L2A pixel classes (`6` = water; `{0, 1, 3, 8, 9, 10}` = nodata, saturated, cloud shadow, cloud, cirrus).
* **Speckle:** Coherent multiplicative radar grain; nearest-neighbour warping preserves it, while bilinear interpolation smooths it away.
