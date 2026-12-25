#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# Resolve a Python runner that has the test + geospatial/ML stack available.
# Order: explicit $PYTHON -> local .venv -> active python3 -> uv ephemeral runner (no repo mutation).
TEST_IMPORTS="import pytest, numpy, pandas, scipy, shapely, geopandas, rasterio, skimage, PIL, torch, nbformat, pystac_client, planetary_computer"
PY_RUN=()
if [[ -n "${PYTHON:-}" ]]; then
  PY_RUN=("$PYTHON")
elif [[ -x "$ROOT/.venv/bin/python" ]] && "$ROOT/.venv/bin/python" -c "$TEST_IMPORTS" >/dev/null 2>&1; then
  PY_RUN=("$ROOT/.venv/bin/python")
elif command -v python3 >/dev/null 2>&1 && python3 -c "$TEST_IMPORTS" >/dev/null 2>&1; then
  PY_RUN=("python3")
elif command -v uv >/dev/null 2>&1; then
  PY_RUN=(
    uv run --python 3.12 --no-project
    --with pytest --with numpy --with pandas --with scipy
    --with shapely --with geopandas --with rasterio
    --with scikit-image --with pillow --with torch
    --with nbformat --with pystac-client --with planetary-computer
    python
  )
else
  echo "ERROR: No Python environment with the test stack found. Install via: pip install -e '.[all,dev]'" >&2
  exit 1
fi

echo "==> [1/6] Python syntax check"
python3 -m py_compile \
  a0_pilot.py \
  a1_border_water.py \
  a1_retry.py \
  a1_summary.py \
  a2_summary.py \
  a2_bd/step1_search.py \
  a2_bd/step2_chips.py \
  a2_bd/step2b_reindex.py \
  a2_bd/step3_qc.py \
  a2_bd/bd_eval.py \
  a2_bd/bd_finetune.py \
  a2_bd_v2/step1_search.py \
  a2_bd_v2/step2c_dedupe.py \
  a2_bd_v2/check_pilot_chips.py \
  notebooks/a2/build_nb.py \
  notebooks/a2/build_nb03.py \
  tests/*.py

echo "==> [2/6] Ruff lint"
if command -v ruff >/dev/null 2>&1; then
  ruff check .
elif command -v uvx >/dev/null 2>&1; then
  uvx ruff check .
else
  echo "ERROR: ruff (or uvx) not found in PATH" >&2
  exit 1
fi

echo "==> [3/6] Pytest suite"
"${PY_RUN[@]}" -m pytest

echo "==> [4/6] Offline Stage A1 & A2 summary CLIs"
"${PY_RUN[@]}" a1_summary.py >/dev/null
"${PY_RUN[@]}" a2_summary.py >/dev/null
echo "OK: a1_summary.py and a2_summary.py completed cleanly."

echo "==> [5/6] Privacy, absolute-path, and secret leak scan"
python3 - <<'PY'
import pathlib, re, sys

ROOT = pathlib.Path(".").resolve()
PATTERNS = [
    ("macOS user path", re.compile(r"/Users/[A-Za-z0-9._-]+")),
    ("Linux home path", re.compile(r"/home/[A-Za-z0-9._-]+")),
    ("personal email", re.compile(r"[A-Za-z0-9._%+-]+@(?:gmail|yahoo|hotmail|outlook)\.com", re.I)),
    ("GitHub token", re.compile(r"\b(?:ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b")),
    ("OpenAI/Anthropic key", re.compile(r"\bsk-(?:proj-|ant-)?[A-Za-z0-9_-]{20,}\b")),
    ("Google API key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("AWS access key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("HuggingFace token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("private tailnet/RFC1918", re.compile(r"(?:tail[0-9a-f]+\.ts\.net|\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d+\.\d+\b)", re.I)),
]
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".ruff_cache", ".ipynb_checkpoints", ".venv"}
SKIP_FILES = {"scripts/verify.sh"}

hits = []
for p in sorted(ROOT.rglob("*")):
    if not p.is_file():
        continue
    rel = p.relative_to(ROOT).as_posix()
    if any(part in SKIP_DIRS for part in p.parts) or rel in SKIP_FILES:
        continue
    try:
        text = p.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        continue
    for label, rx in PATTERNS:
        for m in rx.finditer(text):
            line_no = text.count("\n", 0, m.start()) + 1
            hits.append(f"{rel}:{line_no}: [{label}] {m.group(0)}")

if hits:
    print("FAIL: leak scan found matches:", file=sys.stderr)
    for h in hits:
        print(" ", h, file=sys.stderr)
    sys.exit(1)
print("OK: 0 privacy/path/secret leaks across repository files.")
PY

echo "==> [6/6] Relative markdown links, notebook parity, and workflow guard"
"${PY_RUN[@]}" - <<'PY'
import json, pathlib, re, sys

ROOT = pathlib.Path(".").resolve()
LINK_RX = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
issues = []

for md in sorted(ROOT.rglob("*.md")):
    if ".git" in md.parts or ".venv" in md.parts:
        continue
    text = md.read_text(encoding="utf-8")
    for raw_target in LINK_RX.findall(text):
        target = raw_target.split("#", 1)[0].strip()
        if not target or target.startswith(("http://", "https://", "mailto:")):
            continue
        resolved = (md.parent / target).resolve()
        if not resolved.exists():
            issues.append(f"broken link: {md.relative_to(ROOT)} -> {raw_target}")

for nb_path in sorted((ROOT / "notebooks").glob("*.ipynb")):
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    if "cells" not in nb or not isinstance(nb["cells"], list):
        issues.append(f"invalid notebook structure: {nb_path.relative_to(ROOT)}")
    else:
        for idx, cell in enumerate(nb["cells"]):
            if not cell.get("id"):
                issues.append(f"missing cell id: {nb_path.relative_to(ROOT)} cell {idx}")

sys.path.insert(0, str(ROOT / "notebooks/a2"))
import build_nb, build_nb03  # noqa: E402

for path_str, expected_nb in [
    ("notebooks/02_flood_radar_unet.ipynb", build_nb.build_notebook()),
    ("notebooks/03b_bangladesh_checkset_v2_finetune.ipynb", build_nb03.build_notebook("v2")),
]:
    disk = json.loads((ROOT / path_str).read_text(encoding="utf-8"))
    gen = json.loads(json.dumps(expected_nb))
    disk_src = ["".join(c["source"]) if isinstance(c["source"], list) else c["source"] for c in disk["cells"]]
    gen_src = ["".join(c["source"]) if isinstance(c["source"], list) else c["source"] for c in gen["cells"]]
    if disk_src != gen_src:
        issues.append(f"notebook out of sync with builder: {path_str}")

wf_dir = ROOT / ".github/workflows"
if wf_dir.exists():
    for wf in sorted(wf_dir.glob("*.y*ml")):
        text = wf.read_text(encoding="utf-8")
        if re.search(r"runs-on:\s*(?:ubuntu|macos|windows)-", text) and re.search(r"\b(?:push|pull_request|schedule)\s*:", text):
            issues.append(f"billable hosted workflow trigger detected: {wf.relative_to(ROOT)}")

if issues:
    print("FAIL: verification issues found:", file=sys.stderr)
    for item in issues:
        print(" ", item, file=sys.stderr)
    sys.exit(1)
print("OK: all markdown links resolve, all 5 notebooks valid and synced, 0 billable workflow triggers.")
PY

echo "ALL VERIFICATION CHECKS PASSED."
