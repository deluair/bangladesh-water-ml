"""Build notebook 03 or 03b (run from the repo root).

CHECKSET=v1 (default) writes notebooks/03_bangladesh_checkset_finetune.ipynb for the 2024 check set (release v0.1.0);
CHECKSET=v2 writes notebooks/03b_bangladesh_checkset_v2_finetune.ipynb for the 2019-2023 check set (release v0.2.0).
Model weights are always downloaded from release v0.1.0.
"""
from __future__ import annotations

import os

import nbformat as nbf

REL_V1 = "https://github.com/deluair/bangladesh-water-ml/releases/download/v0.1.0"
REL_V2 = "https://github.com/deluair/bangladesh-water-ml/releases/download/v0.2.0"

SET_SHAS = {
    "v1": "13ae52b3386822c19f34241eeacd92bcd1af4e799ff506129da07d3fc248b145",
    "v2": "7bb45763c138f284a63da473f1db7df880b3fe8ca934f55a519e93e79d39f9af",
}
OUT_PATHS = {
    "v1": "notebooks/03_bangladesh_checkset_finetune.ipynb",
    "v2": "notebooks/03b_bangladesh_checkset_v2_finetune.ipynb",
}

MD_V1 = """# 03 · Bangladesh check set: why Sen1Floods11 models fail here, and what fixes it

Stage A2, part 2. Notebook 02 trained Sentinel-1 water U-Nets on [Sen1Floods11](https://github.com/cloudtostreet/Sen1Floods11)
(IoU 0.66 on its test split). This notebook tests those models on **61 Bangladesh chips** that Sen1Floods11 does not contain,
then fine-tunes on Bangladesh chips with every chip scored by a model that never saw its tile (or its date).

**Check set** (release asset `bd_s1_water_checkset_v1.tar.gz`): 78 chips of 512 × 512 px, Aug–Oct 2024 flood season.
* Radar: Sentinel-1 RTC gamma0 (VV, VH, dB) from Microsoft Planetary Computer `sentinel-1-rtc`, resampled with nearest neighbour.
* Label: water from a coincident Sentinel-2 L2A scene (4.6–19.5 h apart): MNDWI (B03, B11) > 0 or scene class water;
  no-data, saturated, cloud-shadow, cloud and cirrus pixels (SCL 0, 1, 3, 8, 9, 10) set to -1 and ignored.
* Every chip was inspected by eye; 17 were rejected **only for optical defects** (13 unmasked cumulus, 4 haze with cumulus), never
  because the radar disagreed with the label. Decisions and reasons are in `qc_decisions.csv`; 61 are kept.

**Baseline:** Otsu threshold on VV, fitted per chip (offset-invariant, so it is immune to calibration shifts).

Runs on any Colab GPU in about 10 minutes."""

MD_V2 = """# 03b · Bangladesh check set v2 (2019–2023): Sen1Floods11 models, fine-tuning, Otsu

Same protocol as notebook 03, on the larger v2 check set. Notebook 02 trained Sentinel-1 water U-Nets on
[Sen1Floods11](https://github.com/cloudtostreet/Sen1Floods11); this notebook scores them on **295 Bangladesh chips**, then
fine-tunes on Bangladesh chips with every chip scored by a model that never saw its tile (or its date).

**Check set** (release asset `bd_s1_water_checkset_v2.tar.gz`): 358 chips of 512 × 512 px, July–October 2019–2023.
* Radar and label exactly as in v1 (same chipping code; only the search windows differ). Radar and optical scenes 4.5–19.5 h apart.
* 35 chips were rejected **only for optical defects** (21 unmasked cumulus, 11 cloud shadow labelled water, 3 haze with
  cumulus). The decisions were made by a vision-language model on contact sheets and spot-checked by a second model,
  not by a person (see `README_QC.md` in the tarball). 323 are kept by QC; 28 of those are the same acquisition
  reprocessed by ESA to a newer processing baseline and are dropped (`dedupe_dropped.csv`), leaving 295.

**Baseline:** Otsu threshold on VV, fitted per chip.

Five times more chips than v1, so fine-tuning takes about five times longer than notebook 03."""

READING_V1 = """**Reading the result.** The Sen1Floods11 models transfer badly to Planetary Computer RTC chips over Bangladesh: the
radar product is calibrated differently (gamma0 RTC, not the sigma0 GEE product Sen1Floods11 uses; over Bangladesh land
it reads about 3.8 dB (VV) and 4.2 dB (VH) brighter in v1) and the model leans on speckle texture. Otsu survives because a per-chip threshold
ignores calibration offsets. About 30 Bangladesh chips per fold are enough to lift the U-Net well past Otsu; whether the
encoder starts from Sen1Floods11 or ImageNet changes the result by at most about 0.02, so the local labels do the work."""

READING_V2 = """**Reading the result.** On check set v2 (295 deduplicated chips; committed evaluation files in `a2_bd_v2/`),
the Sen1Floods11 models score 0.273 / 0.166 / 0.108 as trained (0.055 without radiometric augmentation), against 0.468 for Otsu.
In the committed Apple MPS fine-tuning logs (`a2_bd_v2/bd_finetune_results_*.csv`, run over the 323 QC-kept chips before dedupe
with 0 cross-fold twin leakage), fine-tuning lifts the U-Net to 0.797–0.806 over the 295 unique chips (0.799–0.807 over all 323),
and the encoder starting point (Sen1Floods11 vs ImageNet) changes the result by at most 0.003. Running this notebook applies
`dedupe_dropped.csv` before splitting (~147–148 chips/fold); scores on a CUDA GPU will also vary slightly across hardware."""


def build_notebook(checkset: str = "v1") -> nbf.NotebookNode:
    if checkset not in ("v1", "v2"):
        raise ValueError(f"Unsupported checkset {checkset!r}; expected 'v1' or 'v2'")

    rel_set = REL_V1 if checkset == "v1" else REL_V2
    set_file = f"bd_s1_water_checkset_{checkset}.tar.gz"
    set_sha = SET_SHAS[checkset]
    dl_expr = "f'{REL}/{f}'" if checkset == "v1" else "(REL_SET if f.endswith('.tar.gz') else REL) + '/' + f"
    rel_line = "" if checkset == "v1" else f"\nREL_SET = '{rel_set}'  # check set v2 is a v0.2.0 asset; weights stay in v0.1.0"
    dedupe_code = (
        ""
        if checkset == "v1"
        else """
if os.path.exists('bd/dedupe_dropped.csv'):
    dropped = set(pd.read_csv('bd/dedupe_dropped.csv').id)
    q = q[~q.id.isin(dropped)].reset_index(drop=True)"""
    )

    cells = [
        nbf.v4.new_markdown_cell(MD_V1 if checkset == "v1" else MD_V2),
        nbf.v4.new_code_cell(
            """!pip -q install segmentation-models-pytorch rasterio scikit-image
import hashlib
import os
import tarfile
import urllib.request

import numpy as np
import pandas as pd
import rasterio
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F
from scipy.ndimage import uniform_filter
from skimage.filters import threshold_otsu

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
print(torch.cuda.get_device_name(0) if dev == 'cuda' else 'CPU only')"""
        ),
        nbf.v4.new_code_cell(
            f"""# Release assets, checked against their sha256
REL = '{REL_V1}'{rel_line}
ASSETS = {{
    '{set_file}': '{set_sha}',
    'unet_s1_water.pt': 'b91dfdbfd8b00c8dcdbfd909cc5fd0657d230a3e3b378a39653084896dd11631',
    'unet_s1_water_robust_s20260927.pt': '63a67c3dac7b48c8ef2a013f3d8a8091c05552d1182142e89d1db4759ac44037',
    'unet_s1_water_robust_s1.pt': '6da558652150d6ceff160647611dec9294d4fb9f0c1490a6704d38de85ccde45',
    'unet_s1_water_robust_s2.pt': '5889a11b011c2491ba02c766bc761d074068503382baea05a213c7b8b74a16b4',
}}
for f, h in ASSETS.items():
    if not os.path.exists(f):
        urllib.request.urlretrieve({dl_expr}, f)
    with open(f, 'rb') as fh:
        assert hashlib.sha256(fh.read()).hexdigest() == h, f
if not os.path.exists('bd/index.csv'):
    os.makedirs('bd', exist_ok=True)
    with tarfile.open('{set_file}') as tf:
        extract_kw = {{'filter': 'data'}} if hasattr(tarfile, 'data_filter') else {{}}
        tf.extractall('bd', **extract_kw)
q = pd.read_csv('bd/qc_decisions.csv')
print(q.decision.value_counts().to_dict())
print(q[q.decision != 'keep'].reason.value_counts().to_dict())"""
        ),
        nbf.v4.new_code_cell(
            """# Kept chips; normalisation = Sen1Floods11 hand-labelled train split (notebook 02)
MU = np.array([-11.188685, -17.898247], 'float32')
SD = np.array([6.83887, 6.5755134], 'float32')
q = q[q.decision == 'keep'].reset_index(drop=True)"""
            + dedupe_code
            + """


def rd(p):
    with rasterio.open(p) as d:
        return d.read()


def prep_s1(a):
    a = a.astype('float32')
    return np.where(np.isfinite(a), np.clip(a, -50.0, 5.0), -50.0).astype('float32')


X = np.stack([prep_s1(rd(f'bd/chips/{i}_S1.tif')) for i in q.id])
Y = np.stack([rd(f'bd/chips/{i}_Label.tif')[0].astype('int64') for i in q.id])
nrm = lambda x: (x - MU[:, None, None]) / SD[:, None, None]
print(X.shape, 'water share of labelled pixels', round(float((Y == 1).sum() / (Y >= 0).sum()), 3))


def predict(model, idx):
    model.eval()
    out = []
    with torch.no_grad():
        for i in idx:
            out.append((model(torch.from_numpy(nrm(X[i])[None]).to(dev))[0, 0] > 0).cpu().numpy())
    return out


def pooled(preds, idx):
    tot_i = tot_u = 0
    for p, i in zip(preds, idx):
        v = Y[i] >= 0
        t = Y[i] == 1
        tot_i += (p & t & v).sum()
        tot_u += ((p | t) & v).sum()
    return tot_i / tot_u if tot_u else float('nan')


oI = oU = 0
for i in range(len(q)):
    vv = X[i][0]
    v = (Y[i] >= 0) & np.isfinite(vv) & (vv > -50.0)
    t = Y[i] == 1
    vals = vv[v]
    if vals.size == 0:
        continue
    th = float(threshold_otsu(vals)) if np.unique(vals).size >= 2 else -18.0
    po = (vv < th) & v
    oI += (po & t & v).sum()
    oU += ((po | t) & v).sum()
OTSU = oI / oU if oU else float('nan')
print(f'Otsu (per-chip VV threshold) pooled IoU {OTSU:.3f}')"""
        ),
        nbf.v4.new_code_cell(
            """# 1. Sen1Floods11 models applied to Bangladesh as they are
def load(f):
    m = smp.Unet('resnet34', encoder_weights=None, in_channels=2, classes=1)
    m.load_state_dict(torch.load(f, map_location='cpu', weights_only=True))
    return m.to(dev)


allidx = np.arange(len(q))
rows = []
for f in ['unet_s1_water.pt'] + [f'unet_s1_water_robust_s{s}.pt' for s in (20260927, 1, 2)]:
    rows.append({'model': f, 'bd_pooled_iou': round(float(pooled(predict(load(f), allidx), allidx)), 3)})
zero_shot = pd.DataFrame(rows)
zero_shot.loc[len(zero_shot)] = ['Otsu baseline', round(float(OTSU), 3)]
zero_shot"""
        ),
        nbf.v4.new_code_cell(
            """# 2. Fine-tune on Bangladesh chips, 2-fold grouped split: each chip is scored by a model that never saw its group
def aug(x, y):
    med = np.median(x, axis=(1, 2), keepdims=True)
    x = (x - med) * np.random.uniform(0.75, 1.25, (2, 1, 1)) + med + np.random.uniform(-5, 5, (2, 1, 1))
    if np.random.rand() < 0.3:
        x = 10 * np.log10(np.maximum(uniform_filter(10 ** (x / 10), (1, 3, 3)), 1e-6))
    k = np.random.randint(4)
    x, y = np.rot90(x, k, (1, 2)), np.rot90(y, k)
    if np.random.rand() < 0.5:
        x, y = x[:, :, ::-1], y[:, ::-1]
    return x.astype('float32').copy(), y.copy()


def loss_fn(lg, y):
    m = (y >= 0).float()
    t = (y == 1).float()
    lg = lg[:, 0]
    bce = (F.binary_cross_entropy_with_logits(lg, t, reduction='none') * m).sum() / m.sum().clamp(min=1)
    p = torch.sigmoid(lg) * m
    return bce + 1 - (2 * (p * t).sum() + 1) / (p.sum() + (t * m).sum() + 1)


def folds(split):
    pat = r'_(T\\d\\d[A-Z]{3})_' if split == 'tile' else r'^BD_(\\d{8})_'  # S2 tile, or S2 date
    g = q.id.str.extract(pat)[0]
    assert not g.isna().any(), f'Malformed chip IDs for split={split}'
    ordered = sorted(g.value_counts().items(), key=lambda kv: (-int(kv[1]), str(kv[0])))
    fold, load_ = {}, [0, 0]
    for k, n in ordered:
        j = int(np.argmin(load_))
        fold[k] = j
        load_[j] += int(n)  # deterministic greedy balance
    return g.map(fold).values, g.nunique()


res = []
for split in ('tile', 'date'):
    fd, ng = folds(split)
    for init in ('s1f11', 'imagenet'):
        for seed in (20260927, 1, 2):
            preds, idxs = [], []
            for f in (0, 1):
                torch.manual_seed(seed)
                np.random.seed(seed)
                tr, te = np.where(fd != f)[0], np.where(fd == f)[0]
                m = (
                    smp.Unet('resnet34', encoder_weights='imagenet', in_channels=2, classes=1).to(dev)
                    if init == 'imagenet'
                    else load(f'unet_s1_water_robust_s{seed}.pt')
                )
                opt = torch.optim.AdamW(m.parameters(), 1e-4, weight_decay=1e-4)
                for _ep in range(25):
                    m.train()
                    perm = np.random.permutation(tr)
                    for b in range(0, len(perm), 4):
                        xb, yb = zip(*[aug(X[i], Y[i]) for i in perm[b : b + 4]])
                        loss = loss_fn(
                            m(torch.from_numpy(nrm(np.stack(xb))).to(dev)),
                            torch.from_numpy(np.stack(yb)).to(dev),
                        )
                        opt.zero_grad()
                        loss.backward()
                        opt.step()
                preds += predict(m, te)
                idxs += list(te)
            res.append({'split': split, 'groups': ng, 'init': init, 'seed': seed, 'iou': pooled(preds, idxs)})
            print(res[-1])
res = pd.DataFrame(res)
res.to_csv('bd_finetune_colab.csv', index=False)"""
        ),
        nbf.v4.new_code_cell(
            """summary = res.groupby(['split', 'init']).iou.agg(['mean', 'std', 'count']).round(3)
summary['otsu'] = round(float(OTSU), 3)
summary"""
        ),
        nbf.v4.new_markdown_cell(READING_V2 if checkset == "v2" else READING_V1),
    ]
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata = {
        "accelerator": "GPU",
        "colab": {"provenance": []},
        "kernelspec": {"name": "python3", "display_name": "Python 3"},
    }
    return nb


def main() -> None:
    checkset = os.environ.get("CHECKSET", "v1")
    nb = build_notebook(checkset)
    nbf.write(nb, OUT_PATHS[checkset])


if __name__ == "__main__":
    main()
