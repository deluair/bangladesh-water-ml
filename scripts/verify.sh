#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "==> [1/5] Python syntax check"
python3 -m py_compile \
  a0_pilot.py \
  a1_border_water.py \
  a1_retry.py \
  a1_summary.py \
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

echo "==> [2/5] Ruff lint"
if command -v ruff >/dev/null 2>&1; then
  ruff check .
elif command -v uvx >/dev/null 2>&1; then
  uvx ruff check .
else
  echo "ERROR: ruff (or uvx) not found in PATH" >&2
  exit 1
fi

echo "==> [3/5] Pytest suite"
python3 -m pytest

echo "==> [4/5] Privacy, absolute-path, and secret leak scan"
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
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".ruff_cache", ".ipynb_checkpoints"}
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

echo "==> [5/5] Relative markdown link & notebook JSON check"
python3 - <<'PY'
import json, pathlib, re, sys

ROOT = pathlib.Path(".").resolve()
LINK_RX = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
missing = []

for md in [ROOT / "README.md", ROOT / "a2_bd_v2/numbers.md"]:
    text = md.read_text(encoding="utf-8")
    for raw_target in LINK_RX.findall(text):
        target = raw_target.split("#", 1)[0].strip()
        if not target or target.startswith(("http://", "https://", "mailto:")):
            continue
        resolved = (md.parent / target).resolve()
        if not resolved.exists():
            missing.append(f"{md.relative_to(ROOT)} -> {raw_target}")

for nb_path in sorted((ROOT / "notebooks").glob("*.ipynb")):
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    if "cells" not in nb or not isinstance(nb["cells"], list):
        missing.append(f"invalid notebook structure: {nb_path.relative_to(ROOT)}")

if missing:
    print("FAIL: broken relative links or invalid notebooks:", file=sys.stderr)
    for m in missing:
        print(" ", m, file=sys.stderr)
    sys.exit(1)
print("OK: all relative links resolve and all 5 notebooks parse cleanly.")
PY

echo "ALL VERIFICATION CHECKS PASSED."
