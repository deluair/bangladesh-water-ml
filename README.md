# bangladesh-water-ml

Open satellite imagery and machine learning applied to two empirical surface-water measurement problems in Bangladesh:

1. **Transboundary border rivers (Stage A1).** Hydrological river-network models place 1,675 modelled channel crossings along the Bangladesh–India border across 624 distinct rivers. At how many of these points does 10 m optical satellite imagery actually show one continuous water body crossing the international line in the dry season and in the monsoon?
2. **All-weather radar flood segmentation (Stage A2).** Cloud cover obscures Bangladesh's monsoon floods from optical satellites. Synthetic aperture radar (SAR) penetrates cloud, yet global flood-mapping models trained on Sen1Floods11 collapse when applied directly to Bangladesh Planetary Computer Sentinel-1 RTC imagery. Why does transfer fail, where do aggregate metrics mask regime heterogeneity, and how much local Bangladesh supervision is required to recover performance?

Every result below is derived directly from the public data, code, logs, and CSV artifacts committed in this repository and enforced by the offline verification gate (`bash scripts/verify.sh`).

---

## Economic & Policy Motivation

Surface-water measurement is a first-order economic and food-security input in Bangladesh, where dry-season transboundary inflows sustain irrigated Boro paddy and monsoon flood extent governs Aman crop damage across the Ganges–Brahmaputra–Meghna delta:

* **Seasonal rice production margin:** Final FY2025–26 clean rice production reached **41.106 million MT** (`41,105,900 MT`, `+1.17%` YoY), split between dry-season irrigated **Boro** (**21.039 million MT**, `51.2%` of total, `-1.33%` YoY) and monsoon **Aman** (**17.359 million MT**, `42.2%`, `+5.11%` YoY; Aus `2.708 million MT`, `-3.05%`; [BBS Agriculture Wing](https://bbs.gov.bd/pages/static-pages/6922e0f6933eb65569e29564), signed 2026-12-21, uploaded 2026-12-22, checked 2026-12-25).
* **Agrarian output margin:** Agriculture contributed **11.42%** of Bangladesh's GDP in 2025 ([World Bank WDI `NV.AGR.TOTL.ZS`](https://api.worldbank.org/v2/country/BGD/indicator/NV.AGR.TOTL.ZS?format=json), updated 2026-12-16, checked 2026-12-25); official National Accounts put real agricultural GDP growth at **2.78%** in FY2025–26 (provisional, vs 4.14% overall real GDP growth on a USD 501.07 billion economy), moderating to **1.73% YoY** in Q4 FY2025–26 (Apr–Jun 2026) ([BBS National Accounts](https://bbs.gov.bd/pages/static-pages/6922df6e933eb65569e21f3f), released June & October 2026, checked 2026-12-25).
* **Food-security, import-parity & fertilizer margin:** As of 23 December 2026, domestic public foodgrain stocks stood at **2.10 million MT** (`2,102,298 MT`, including `1,780,796 MT` of rice), with Dhaka coarse rice trading at **BDT 45–52/kg** retail on 24 December 2026 ([MoFood](https://mofood.gov.bd/) / DAM & [FPMU](https://fpmu.mofood.gov.bd/), checked 2026-12-25) amid **7.97%** YoY national CPI inflation (**6.44%** food, **8.09%** rural; [BBS CPI Nov 2026](https://bbs.gov.bd/pages/static-pages/6922de7a933eb65569e1ae8f), released 2026-12-07). External import-parity exposure remains steep: global Thai 5% broken rice surged **+39.13% YoY** to **USD 512.00/mt** in November 2026 while DAP fertilizer held at **USD 779.80/mt** (`+10.09%` YoY) and Urea eased **-51.64%** from its April peak (`USD 856.90/mt`) to **USD 414.40/mt** (`+1.25%` YoY; [World Bank Pink Sheet Dec 2026](https://thedocs.worldbank.org/en/doc/74e8be41ceb20fa0da750cda2f6b9e4e-0050012026/related/CMO-Historical-Data-Monthly.xlsx), released 2026-12-02)—even as 2026/27 world cereal output reaches **2,999.9 MMT** (`552.7 MMT` rice; record **979.9 MMT** ending stocks, **32.6%** stocks-to-use; [FAO CSDB Dec 2026](https://www.fao.org/media/docs/worldfoodsituationlibraries/wfs-library/csdb-data-2026-12.xlsx)) alongside **265.7 million** acutely food-insecure people globally ([GRFC 2026](https://www.fightfoodcrises.net/sites/default/files/resource/file/2026_GRFC_IN-BRIEF.pdf)).
* **Climate vulnerability, rural exposure & monsoon public-health spillovers:** Across **175.69 million** residents in 2025 (**177.82 million** mid-2026 UN WPP projection; **66.76%** rural vs `33.24%` urban share; [WB WDI `SP.POP.TOTL`](https://api.worldbank.org/v2/country/BGD/indicator/SP.POP.TOTL?format=json&mrv=5), [`SP.URB.TOTL.IN.ZS`](https://api.worldbank.org/v2/country/BGD/indicator/SP.URB.TOTL.IN.ZS?format=json&mrv=5)), Bangladesh ranks **159th** on [ND-GAIN 2026](https://gain.nd.edu/assets/647440/ndgain_countryindex_2026.zip) (score **37.04**: vulnerability **0.5435**, 30th most vulnerable, vs readiness **0.2843**, 156th; gap **-0.2593**), **14 / 193** on [WorldRiskIndex 2026](https://weltrisikobericht.de/download/5125/) (**25.70**), and **16th** long-term (`1996–2025`; **34th** in 2025) on [Germanwatch CRI 2027](https://www.germanwatch.org/sites/default/files/2026-11/CRI-2027-Full%20Report-English%20%286MB%29.pdf). Persistent monsoon and post-monsoon standing water also compounds vector-borne health risk: official DGHS bulletins verified **194,786** cumulative dengue cases and **565** deaths (**0.2901%** CFR) from 1 January through 23 December 2026 ([DGHS HEOC Dec 23 PDF](https://objectstorage.ap-dcc-gazipur-1.oraclecloud15.com/n/axvjbnqprylg/b/V2Ministry/o/office-dghs/2026/11/9eb1954a-90ef-4427-b7f6-f92df106df06.pdf)).
* **Climate adaptation & global financing margin:** The FY2026–27 climate budget across 25 ministries totals **BDT 51,746.16 crore** (`+25.57%` YoY; `5.52%` of national budget, `0.76%` of GDP), with **75.19%** (`BDT 38,905.95 crore`) targeting adaptation—including **BDT 4,376.75 crore** (`+83.97%` YoY) for Comprehensive Disaster Management and **BDT 12,660.19 crore** for climate-resilient infrastructure—against a National Adaptation Plan (`2023–2050`) financing need of **USD 230 billion** and **USD 488 million** in active Green Climate Fund allocations across 10 projects (`2.22%` of the **USD 22.0 billion** global GCF committed portfolio across **379** projects; `34.55%` / `USD 7.6 billion` disbursed; [MoF Climate Budget FY26–27](https://objectstorage.ap-dcc-gazipur-1.oraclecloud15.com/n/axvjbnqprylg/b/V2Ministry/o/office-mof/2026/5/ac6146fa-82a5-4c46-9036-52503d62b9d7.pdf); [GCF Bangladesh](https://www.greenclimate.fund/countries/bangladesh); [GCF Dashboard](https://www.greenclimate.fund/portfolio/dashboard)), while the UNFCCC NCQG targets **≥USD 300 billion/yr** core developed-country and **≥USD 1.3 trillion/yr** broader finance by 2035 (with COP31 Antalya closing 22 November 2026 without a pact amid an assessed **USD 840 billion/yr** shortfall; [UN News COP31 Finance](https://news.un.org/en/story/2026/11/1168802)). All external benchmarks are sealed in the Dec 25, 2026 primary-source atlas ([`deluair/bd-open-data@115a61c`](https://github.com/deluair/bd-open-data/commit/115a61c)).

Open, calibration-audited satellite pipelines fill a public-data gap where the Flood Forecasting & Warning Centre's dry-season weekly bulletin reports only **17 river stations** across 4 basins and **16 rain gauges** (with programmatic JSON endpoints returning HTTP 403; [FFWC](https://ffwc.gov.bd/), bulletin 2026-12-20, checked 2026-12-25), transboundary gauges are not shared at fine spatial resolution across 624 modelled border rivers, and monsoon clouds blind optical flood sensors during peak inundation.

---

## Architecture & Pipeline

```mermaid
flowchart LR
    subgraph A1["Stage A1: Border-River Verification (Optical 10 m)"]
        HR["HydroRIVERS v1.0 & BBS/geoBoundaries"] --> CR["data/crossings.csv (1,675 pts, 624 rivers)"]
        CR --> S2A["Planetary Computer Sentinel-2 L2A (Dry Jan-Mar <10% cloud; Monsoon Aug-Oct <40% cloud)"]
        S2A --> NDWI["NDWI > 0 (B03/B08 valid mask) + 3x3 Opening + Connected Components"]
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
        FT --> A2SUM["a2_summary.py (Pooled IoU, Water Regimes, Cluster Inference)"]
    end
```

---

## Empirical Findings

### Stage A1 · Which modelled border rivers carry visible water across the line?

Intersecting HydroRIVERS v1.0 reaches (inclusion threshold: catchment `>= 10 km²` **or** average discharge `>= 0.1 m³/s`) with the India-facing Bangladesh boundary (BBS administrative lines `adm_level == 0`, nearer India than Myanmar) yields **1,675 crossing points** across **624 distinct rivers** (`961` flowing into Bangladesh, `714` flowing out; `445` crossings have catchment `< 10 km²` with modelled discharge `>= 0.106 m³/s`).

For each crossing, [`a1_border_water.py`](a1_border_water.py) selects the least-cloudy 2024 Sentinel-2 L2A scene in a dry window (Jan–Mar, `< 10%` cloud) and monsoon window (Aug–Oct, `< 40%` cloud), extracts a 1 km chip of B03/B08 at 10 m, computes `NDWI > 0` with one iteration of binary opening, and tests whether a single connected water component touches the buffered border within 500 m **and** has water pixels on both sides of the line. Crossing width is measured along the border line (`10 m` pixels).

| Metric | Dry season (Jan–Mar 2024) | Monsoon (Aug–Oct 2024) | Either season |
|---|---:|---:|---:|
| Confirmed crossings (of 1,675) | **257** | **371** | **405** (`223` both, `34` dry-only, `148` monsoon-only) |
| Confirmed distinct rivers (of 624) | **105** | **147** | **157** |
| Median water width at border (confirmed) | **160 m** | **220 m** | — |
| `nodata` chips (`> 20%` missing pixels) | 6 | 5 | — |
| Processing errors | 0 | 0 | 0 |

**Hydrological validity checks (reproduced offline by [`a1_summary.py`](a1_summary.py)):**
* **JRC Global Surface Water (Landsat, 1984–present):**
  - Max occurrence `>= 50%` (`87` rivers): **80** confirmed in either season (`66` dry, `77` monsoon).
  - `10–49%` occurrence (`103` rivers): **56** confirmed (`32` dry, `53` monsoon).
  - `< 10%` occurrence (`434` rivers): **21** confirmed (`7` dry, `17` monsoon).
* **Strahler stream-order gradient:** Confirmation rises sharply with channel hierarchy — Orders 1–3 (`1,302` crossings, `77.7%` of sample) confirm at `13.4%–16.6%`; Order 4 (`234`) at `39.3%`; Order 5 (`83`) at `74.7%`; Order 6 (`44`) at `86.4%`; Order 8 (`12`) at `83.3%` (`10 / 12`, with the 2 unconfirmed Padma/Ganges border crossings sitting on migrating char braids with only `13–14%` JRC 40-year water occurrence).
* **Flow direction:** `into_BD` confirms on **218 / 961** (`22.7%`; `145` dry, `195` monsoon) and `out_of_BD` on **187 / 714** (`26.2%`; `112` dry, `176` monsoon).
* **Division distribution of confirmed crossings (dry / monsoon):** Rangpur (`82 / 118`), Sylhet (`77 / 96`), Khulna (`41 / 54`), Rajshahi (`31 / 54`), Chattogram (`23 / 44`), Mymensingh (`3 / 5`).
* **Audit note on committed `a1_results.csv`:** One confirmed monsoon crossing (`HYRIV_ID 41079631`, Chattogram) recorded `0.0 m` width in the original 2024 run due to integer floor truncation `int(1 / 2)` on a 1-pixel border touch; [`a1_border_water.py`](a1_border_water.py) now clamps confirmed width to `>= 1` pixel (`px_m`) and masks missing B08 (NIR) pixels alongside B03 so missing NIR can never yield false positive `NDWI = +1`.

---

### Stage A2 · Radar flood mapping over Bangladesh

#### 1. Check sets built from Planetary Computer (zero overlap with Sen1Floods11)

Each 512 × 512 chip (`8.983e-5°`, ~10 m) pairs Sentinel-1 RTC (`VV`, `VH` in dB, nearest-neighbour reprojection to preserve radar speckle) with a coincident Sentinel-2 L2A scene (`< 20%` scene cloud, `< 24 h` time gap). Optical labels set `1` where `MNDWI(B03, B11) > 0` or `SCL == 6` (water), `0` otherwise, and `-1` (ignored) for `SCL ∈ {0, 1, 3, 8, 9, 10}` or missing pixels; chips with `>= 2%` nodata or `< 99%` valid S1 are rejected.

| Check set | Acquisition window | Candidate chips | Optical QC rejected | QC-kept | ESA baseline dedupe dropped | Final unique chips | Tiles / Dates | Geographic extent | S1–S2 gap | QC method |
|---|---|---:|---:|---:|---:|---:|---:|---|---|---|
| **v1 (2024)** | Aug–Oct 2024 | 78 | 17 (13 cumulus, 4 haze+cumulus) | 61 (50 high, 11 low) | 0 | **61** | 19 / 8 | 88.95°–92.26°E, 21.59°–25.26°N | 4.6–19.5 h | Manual eye inspection |
| **v2 (2019–2023)** | Jul–Oct 2019–2023 | 358 | 35 (21 cumulus, 11 cloud shadow, 3 haze+cumulus) | 323 (292 high, 31 low) | 28 (`step2c_dedupe.py`) | **295** (264 high, 31 low) | 27 / 36 | 88.26°–92.27°E, 21.59°–26.28°N | 4.5–19.5 h | VLM on contact sheets, spot-checked by 2nd VLM |

No chip in either check set was rejected for radar–optical disagreement; rejections strictly remove defective optical labels. In v2, 28 of the 323 QC-kept chips are duplicate Sentinel-2 acquisitions reprocessed by ESA to a newer baseline (identical platform, sensing time, orbit, MGRS tile, and chip number); [`a2_bd_v2/step2c_dedupe.py`](a2_bd_v2/step2c_dedupe.py) retains the latest processing timestamp and writes dropped IDs to [`a2_bd_v2/dedupe_dropped.csv`](a2_bd_v2/dedupe_dropped.csv).

#### 2. Zero-shot transfer fails on Bangladesh despite strong global scores

A ResNet-34 U-Net (`segmentation_models_pytorch.Unet('resnet34', in_channels=2, classes=1)`) was trained across 3 seeds (`20260927`, `1`, `2`) in two stages on Sen1Floods11 (12 epochs on 4,384 weak chips at lr `1e-3`, then 30 epochs on 252 hand chips at lr `2e-4`) using masked BCE + Dice loss and radiometric augmentation (±5 dB offset, ×0.75–1.25 contrast, 30% chance of 3 × 3 linear-power smoothing). All headline scores are **pooled IoU** (`sum(I) / sum(U)`) against a per-chip VV Otsu threshold baseline:

| Evaluation set | Robust U-Net (seeds `20260927 / 1 / 2`) | No-aug U-Net (`unet_s1_water.pt`) | Per-chip Otsu | Primary source |
|---|---|---|---|---|
| Sen1Floods11 test (90 chips) | **0.661 / 0.665 / 0.666** | 0.662 | 0.210 | [`models/a2_results_robust_s1f11.csv`](models/a2_results_robust_s1f11.csv), [`models/a2_results_s1f11.csv`](models/a2_results_s1f11.csv) |
| Bolivia hold-out (15 chips) | **0.648 / 0.698 / 0.697** | 0.721 | 0.351 | [`models/a2_results_robust_s1f11.csv`](models/a2_results_robust_s1f11.csv), [`models/a2_results_s1f11.csv`](models/a2_results_s1f11.csv) |
| **Bangladesh v1 (2024, 61 chips)** | **0.235 / 0.147 / 0.092** | 0.049 | **0.525** | [`notebooks/03_bangladesh_checkset_finetune.ipynb`](notebooks/03_bangladesh_checkset_finetune.ipynb) (cell 4) |
| **Bangladesh v2 (2019–2023, 295 deduped)** | **0.273 / 0.166 / 0.108** | 0.055 | **0.468** | [`a2_bd_v2/bd_eval_*.csv`](a2_bd_v2/numbers.md) minus `dedupe_dropped.csv` (323-row log: `0.266 / 0.161 / 0.106 / 0.056`, Otsu `0.472`) |

**Measured causes of failure:**
1. **Backscatter calibration shift:** Sen1Floods11 uses Google Earth Engine `sigma0` (hand-train mean `-11.19 dB VV`, `-17.90 dB VH`), whereas Planetary Computer serves terrain-corrected `gamma0` RTC. Across land-dominated (`low`-band, >97% land) chips, Bangladesh RTC reads **+3.81 dB VV / +4.20 dB VH** brighter in v1 (`N = 11`) and **+3.48 dB VV / +3.86 dB VH** brighter in v2 (`N = 31`). Per-chip Otsu is invariant to additive dB offsets; fixed-normalisation neural networks are miscalibrated.
2. **Speckle dependence:** Smoothing speckle out of an in-domain Sen1Floods11 India chip (`IoU 0.735`) collapses predictions to `0.03`. Bilinear reprojection creates the same smoothing artefact, so Bangladesh chips use nearest-neighbour reprojection.

#### 3. Local fine-tuning recovers ~0.80–0.83 IoU — with water-regime heterogeneity & cluster-robust inference

Using 2-fold deterministic greedy-balanced splits grouped strictly by Sentinel-2 MGRS tile (unseen locations) or acquisition date (unseen days), every chip is scored out-of-group (`25` epochs, AdamW `1e-4`, batch `4`, 3 seeds; reported as `mean ± sample SD` with `ddof = 1`):

| Fine-tuning variant | v1 (61 chips) Apple MPS | v1 (61 chips) Colab L4 | v1 Otsu | v2 (295 unique IDs, committed MPS run)* | v2 (all 323 rows, `bd_finetune.log`)* | v2 Otsu (295 / 323) |
|---|---|---|---|---|---|---|
| Sen1Floods11 init, held-out tiles | **0.815 ± 0.004** | **0.830 ± 0.004** | 0.525 | **0.800 ± 0.008** | 0.802 ± 0.008 | 0.468 / 0.472 |
| Sen1Floods11 init, held-out dates | **0.823 ± 0.009** | **0.823 ± 0.009** | 0.525 | **0.804 ± 0.003** | 0.805 ± 0.003 | 0.468 / 0.472 |
| ImageNet init, held-out tiles | 0.814 ± 0.011 | 0.820 ± 0.004 | 0.525 | **0.797 ± 0.004** | 0.799 ± 0.004 | 0.468 / 0.472 |
| ImageNet init, held-out dates | 0.809 ± 0.008 | 0.801 ± 0.021 | 0.525 | **0.806 ± 0.002** | 0.807 ± 0.002 | 0.468 / 0.472 |

*\*Provenance note on committed v2 fine-tuning files:* The committed files `a2_bd_v2/bd_finetune_results_*.csv` and [`a2_bd_v2/bd_finetune.log`](a2_bd_v2/bd_finetune.log) come from the 323-chip pre-dedupe Apple MPS run (folds `162 / 161`). Because every ESA-reprocessed twin shares both tile and date with its kept counterpart, **28 / 28 twin pairs landed in the same fold** (zero train–test twin leakage). Both the 295-unique-ID scores and the full 323-row log scores are reproduced by [`a2_summary.py`](a2_summary.py) and audited in [`a2_bd_v2/numbers.md`](a2_bd_v2/numbers.md).

**Regime stratification & cluster-level inference (reproduced offline by [`a2_summary.py`](a2_summary.py)):**

| Diagnostic slice (v2, 295 unique chips) | Sen1Floods11 init | ImageNet init | Per-chip Otsu | Empirical takeaway |
|---|---:|---:|---:|---|
| **High-water chips (`3–85%` water, `N = 264`)** — tile / date | **0.804 / 0.807** | **0.800 / 0.809** | 0.522 | Drives aggregate pooled IoU; both initialisations converge within `0.004`. |
| **Low-water chips (`0.5–3%` water, `N = 31`)** — tile / date | **0.298 / 0.298** | **0.301 / 0.292** | **0.023** | Otsu suffers catastrophic unimodal histogram failure (`0.023`); fine-tuning delivers ~13× Otsu yet remains far below inundated performance. |
| **Small-sample low-water check (v1, `N = 11`)** — tile / date | **0.315 / 0.284** | **0.173 / 0.214** | — | At ~30 chips/fold (v1), Sen1Floods11 pre-training helps substantially on sparse-water chips (`+0.142` tile); at v2 scale (~161 chips/fold), the advantage disappears. |
| **Tile-clustered paired test (`G = 27` MGRS tiles)** | Beats Otsu **27 / 27** (`+0.283`, `t = 10.34`, `p = 1.1×10⁻¹⁰`) | `ImageNet − S1F11`: `+0.0007` (`t = +0.16`, `p = 0.875`) | — | Gains hold across 100% of spatial clusters; pre-training difference is statistically indistinguishable from zero. |
| **Date-clustered paired test (`G = 36` dates)** | Beats Otsu **34 / 36** (`+0.255`, `t = 8.53`, `p = 4.6×10⁻¹⁰`) | `ImageNet − S1F11`: `+0.0054` (`t = +1.10`, `p = 0.281`) | — | Gains hold across 94.4% of temporal clusters; local calibration-matched labels dominate pre-training. |

---

## Quickstart & Reproducible CLI

### 1. Environment setup

Python `>= 3.9` (tested on Python 3.12 and 3.13). Install editable with optional extras declared in [`pyproject.toml`](pyproject.toml):

```bash
# Offline summary CLIs only (numpy, pandas, scipy)
pip install -e .

# Full geospatial + PyTorch + notebook + test stack
pip install -e ".[all,dev]"
```

### 2. Run local verification gate (offline, ~12 s)

```bash
bash scripts/verify.sh
```

Executes 6 deterministic gates: `py_compile`, `ruff check .`, the **45-test** `pytest` suite (`tests/`), both offline summary CLIs (`a1_summary.py` and `a2_summary.py`), a privacy/path/secret leak scan, and Markdown link + notebook-builder parity + zero-billable-workflow checks. When the active `python3` lacks the optional geospatial/ML packages, `scripts/verify.sh` automatically falls back to `uv run` if installed (zero repository mutation).

### 3. Reproduce every committed empirical table offline

```bash
# Stage A1 border-river summary (crossings, rivers, JRC GSW, direction, Strahler, divisions)
python3 a1_summary.py

# Stage A2 radar flood summary (v1/v2 metadata, backscatter shift, zero-shot, fine-tune, regimes, cluster tests)
python3 a2_summary.py

# Stage A2 v2 ESA-baseline deduplication check (writes dropped pairs to /tmp)
python3 a2_bd_v2/step2c_dedupe.py a2_bd_v2/qc_decisions.csv /tmp/dedupe_check.csv
```

### 4. Run full remote-sensing pipelines or GPU evaluation/fine-tuning

```bash
# Stage A1: verify crossings (requires raw BBS + geoBoundaries shapefiles downloaded by notebook 01)
python3 a1_border_water.py data/crossings.csv raw/
python3 a1_retry.py raw/

# Stage A2: point directly at an extracted v1 or v2 check-set directory (auto-resolves sibling chips/ & dedupe_dropped.csv)
python3 a2_bd/bd_eval.py /path/to/checkset/qc_decisions.csv models/unet_s1_water_robust_s20260927.pt eval_out.csv
DATA_DIR=/path/to/checkset SPLIT=tile INIT=s1f11 WEIGHTS=./models python3 a2_bd/bd_finetune.py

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
| [`a1_retry.py`](a1_retry.py) | Season-scoped in-place retry utility for `error:*` (or `--include-nodata`) rows in [`a1_results.csv`](a1_results.csv) |
| [`a1_summary.py`](a1_summary.py) | Reproduces all Stage A1 summary tables (crossings, rivers, JRC GSW, direction, Strahler, divisions) offline |
| [`a2_summary.py`](a2_summary.py) | Reproduces all Stage A2 summary tables (v1/v2 metadata, backscatter shifts, zero-shot, fine-tune, water regimes, cluster-level inference) offline |
| [`a2_bd/step1_search.py`](a2_bd/step1_search.py) | Planetary Computer STAC search & `< 24 h` S2/S1-RTC pairing + CQL2 cloud-filter check (v1, 2024) |
| [`a2_bd/step2_chips.py`](a2_bd/step2_chips.py) | 512 × 512 Sen1Floods11-format chipper (`S1` nearest-neighbour dB + `MNDWI`/SCL labels) |
| [`a2_bd/step2b_reindex.py`](a2_bd/step2b_reindex.py) | Rebuilds `index.csv` directly from written GeoTIFF chips and `pairs.json` |
| [`a2_bd/step3_qc.py`](a2_bd/step3_qc.py) | Generates 4-panel QC strips (true colour, false colour, VV dB, label) and 8-row contact sheets |
| [`a2_bd/bd_eval.py`](a2_bd/bd_eval.py) | Zero-shot U-Net vs Otsu evaluator (`dedupe_dropped.csv`-aware, resolves sibling `chips/`, writes per-chip `I`/`U`) |
| [`a2_bd/bd_finetune.py`](a2_bd/bd_finetune.py) | 2-fold deterministic grouped tile/date fine-tuning (`DATA_DIR`, `SPLIT=tile\|date`, `INIT=s1f11\|imagenet`, CUDA/MPS/CPU) |
| [`a2_bd_v2/step1_search.py`](a2_bd_v2/step1_search.py) | 10-window monsoon STAC pairing across 2019–2023 for check set v2 |
| [`a2_bd_v2/step2c_dedupe.py`](a2_bd_v2/step2c_dedupe.py) | Drops older ESA-reprocessed twins among QC-kept v2 chips ([`a2_bd_v2/dedupe_dropped.csv`](a2_bd_v2/dedupe_dropped.csv)) |
| [`a2_bd_v2/check_pilot_chips.py`](a2_bd_v2/check_pilot_chips.py) | GeoTIFF chip integrity checker (band count, float32 dtype, `>= 99%` finite S1, CRS/transform/shape parity, `{-1, 0, 1}` labels) |
| [`a2_bd_v2/numbers.md`](a2_bd_v2/numbers.md) | Cell-level audit ledger mapping every v1 and v2 metric to its committed source file |
| [`notebooks/01_border_rivers_s2.ipynb`](notebooks/01_border_rivers_s2.ipynb) | Interactive Colab notebook for Stage A1 (`N = 40` sample by default; `N = 0` for all 1,675) |
| [`notebooks/01_border_rivers_s2_colab_executed.ipynb`](notebooks/01_border_rivers_s2_colab_executed.ipynb) | Archived executed Colab run of notebook 01 (40-crossing sample) |
| [`notebooks/02_flood_radar_unet.ipynb`](notebooks/02_flood_radar_unet.ipynb) | 3-seed Sen1Floods11 U-Net training & evaluation (built by [`notebooks/a2/build_nb.py`](notebooks/a2/build_nb.py)) |
| [`notebooks/03_bangladesh_checkset_finetune.ipynb`](notebooks/03_bangladesh_checkset_finetune.ipynb) | Executed Colab L4 run on Bangladesh check set v1 (primary source for v1 zero-shot & L4 fine-tune metrics) |
| [`notebooks/03b_bangladesh_checkset_v2_finetune.ipynb`](notebooks/03b_bangladesh_checkset_v2_finetune.ipynb) | Check set v2 notebook (built via `CHECKSET=v2 python3 notebooks/a2/build_nb03.py`) |
| [`tests/`](tests/test_data_integrity.py) | Offline 45-test `pytest` unit & data-integrity suite (`test_border_rivers.py`, `test_radar_pipeline.py`, `test_data_integrity.py`) |
| [`scripts/verify.sh`](scripts/verify.sh) | 6-stage local CI verification gate (syntax, Ruff lint, pytest, summary CLIs, leak scan, link/notebook/workflow checks) |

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
* **Low-water regime ceiling:** Aggregate pooled IoU (`0.800–0.806`) weights pixels by inundated area and reflects high-water chips (`0.800–0.809`). Sparse-water chips (`0.5–3%` water) remain around `0.292–0.301` pooled IoU (though ~13× Otsu's `0.023`).
* **Small-sample uncertainty & non-comparability across vintages:** Check set v1 (`61` chips, 2024) and v2 (`295` unique chips, 2019–2023) span different flood regimes and spatial footprints; minor headline IoU differences between v1 and v2 are not a controlled sample-size ablation.
* **Zero test-set leakage:** Bangladesh chips were never used to select global Sen1Floods11 hyperparameters; all fine-tuning scores are strictly out-of-tile or out-of-date with 28/28 ESA twins confined to the same fold.
* **Optical border-river omissions:** Sub-10 m streams, cloud-occluded dates, and braided char migration (such as the 2 unconfirmed Order-8 Padma crossings) cause false negatives in Stage A1; dry+monsoon windows, a 500 m search radius, and JRC 40-year Landsat validation bound these misses.

---

## Data Sources & Licence

* **Sentinel-1 RTC (`sentinel-1-rtc`)**: Microsoft Planetary Computer (Catalyst, Microsoft), CC BY 4.0. Contains modified Copernicus Sentinel data 2019–2024.
* **Sentinel-2 L2A (`sentinel-2-l2a`)**: Microsoft Planetary Computer, Copernicus Sentinel data terms (2019–2024).
* **Sen1Floods11 v1.1** (`gs://sen1floods11`): Bonafilia et al. (2020), *CVPR Workshops*, 210–211. Downloaded directly in notebook 02; not redistributed here.
* **HydroRIVERS v1.0**: Lehner & Grill (2013), *Hydrological Processes* 27(15): 2171–2186 (`hydrosheds.org`).
* **JRC Global Surface Water**: Pekel et al. (2016), *Nature* 540: 418–422.
* **Administrative boundaries**: BBS via OCHA HDX; geoBoundaries IND & MMR ADM0.
* **Macroeconomic, agricultural, climate, public-health & hydrological context**: Bangladesh Bureau of Statistics (BBS Agriculture Wing FY2025–26 final crop releases, National Accounts FY2025–26p / Q4 FY26 & CPI Nov 2026), World Bank WDI (`NV.AGR.TOTL.ZS`, `SP.POP.TOTL`, `SP.URB.TOTL.IN.ZS`, updated 2026-12-16) & Pink Sheet (Dec 2026 edition, Nov actuals), FAO Cereal Supply & Demand Brief (Dec 2026) & GRFC 2026, Ministry of Food / DAM / FPMU (daily stock & Dhaka market price bulletins), DGHS HEOC (Dec 23, 2026 dengue bulletin), ND-GAIN 2026, WorldRiskIndex 2026, Germanwatch CRI 2027, Ministry of Finance (Climate Financing for Sustainable Development FY2026–27), Green Climate Fund (Bangladesh portfolio & global dashboard), UNFCCC NCQG / COP31, and Flood Forecasting & Warning Centre (FFWC weekly dry-season bulletin), verified 2026-12-25 and archived in [`deluair/bd-open-data@115a61c`](https://github.com/deluair/bd-open-data/commit/115a61c).

Code is MIT licensed ([`LICENSE`](LICENSE)). Derived weights and check-set tarballs carry the upstream Copernicus/Planetary Computer attribution terms.

---

## Glossary

* **dB (decibel):** Logarithmic radar backscatter scale (`10 * log10(power)`); `+3 dB` is roughly `2×` returned power.
* **gamma0 RTC / sigma0:** Radiometric calibration conventions; `gamma0` RTC corrects backscatter for local terrain slope, shifting values relative to GEE `sigma0`.
* **MNDWI / NDWI:** Modified / Normalized Difference Water Index (`(B03 - B11)/(B03 + B11)` and `(B03 - B08)/(B03 + B08)`); positive values indicate open water.
* **Otsu threshold:** Automatic per-chip histogram cut-off separating dark (water) from bright (land) VV backscatter; invariant to additive calibration offsets, but fails on unimodal low-water histograms.
* **Pooled IoU:** Sum of per-chip intersections divided by sum of per-chip unions across valid (`label >= 0`) pixels.
* **SCL (Scene Classification Layer):** Sentinel-2 L2A pixel classes (`6` = water; `{0, 1, 3, 8, 9, 10}` = nodata, saturated, cloud shadow, cloud, cirrus).
* **Speckle:** Coherent multiplicative radar grain; nearest-neighbour warping preserves it, while bilinear interpolation smooths it away.
