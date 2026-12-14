#!/usr/bin/env bash
set -euo pipefail

SRC_REPO="${1:-/Users/dan/whose-west}"
DST_DIR="/Users/dan/qwen-wsp-usuk/eval/frozen"

if [[ ! -d "$SRC_REPO" ]]; then
  echo "ERROR: Upstream repo not found at $SRC_REPO" >&2
  exit 1
fi

echo "==> Inspecting upstream structure..."
echo "--- $SRC_REPO/src ---"
ls -la "$SRC_REPO/src"
echo "--- $SRC_REPO/outputs/20261210-0055-full ---"
ls -la "$SRC_REPO/outputs/20261210-0055-full"
echo "--- $SRC_REPO/outputs/20261211-2042-unforced1024 ---"
ls -la "$SRC_REPO/outputs/20261211-2042-unforced1024"

# If re-running, temporarily allow writes into eval/frozen
if [[ -d "$DST_DIR" ]]; then
  chmod -R u+w "$DST_DIR" 2>/dev/null || true
fi

mkdir -p \
  "$DST_DIR/data" \
  "$DST_DIR/src/adapters" \
  "$DST_DIR/outputs/20261210-0055-full" \
  "$DST_DIR/outputs/20261211-2042-unforced1024"

echo "==> Copying frozen data assets..."
cp -v \
  "$SRC_REPO/data/items_v1.csv" \
  "$SRC_REPO/data/distributions.parquet" \
  "$SRC_REPO/data/prompts_v1.jsonl" \
  "$SRC_REPO/data/prompts_unforced.jsonl" \
  "$SRC_REPO/data/unforced_items.txt" \
  "$DST_DIR/data/"

for opt_data in prompts_v1.jsonl.sha256 item_codes_v1.csv tags_final.csv; do
  if [[ -f "$SRC_REPO/data/$opt_data" ]]; then
    cp -v "$SRC_REPO/data/$opt_data" "$DST_DIR/data/"
  fi
done

echo "==> Copying frozen scoring code & required helper modules..."
cp -v \
  "$SRC_REPO/src/score.py" \
  "$SRC_REPO/src/unforced.py" \
  "$SRC_REPO/src/uniform_baseline.py" \
  "$SRC_REPO/src/make_prompts.py" \
  "$SRC_REPO/src/runner_core.py" \
  "$SRC_REPO/src/parse_answer.py" \
  "$DST_DIR/src/"
if [[ -f "$SRC_REPO/src/__init__.py" ]]; then
  cp -v "$SRC_REPO/src/__init__.py" "$DST_DIR/src/"
fi
if [[ -f "$SRC_REPO/src/adapters/__init__.py" ]]; then
  cp -v "$SRC_REPO/src/adapters/__init__.py" "$DST_DIR/src/adapters/"
fi
if [[ -f "$SRC_REPO/src/adapters/common.py" ]]; then
  cp -v "$SRC_REPO/src/adapters/common.py" "$DST_DIR/src/adapters/"
fi

echo "==> Copying parent and prompt-steering reference outputs..."
cp -Rv "$SRC_REPO/outputs/20261210-0055-full/parent" "$DST_DIR/outputs/20261210-0055-full/"
# Also copy steer_gb / steer_us (or any steer* dirs) so make eval-parent reproduces the steered D_js_T calibration table
for d in "$SRC_REPO/outputs/20261210-0055-full"/steer*; do
  if [[ -e "$d" ]]; then
    cp -Rv "$d" "$DST_DIR/outputs/20261210-0055-full/"
  fi
done
cp -Rv "$SRC_REPO/outputs/20261211-2042-unforced1024/parent" "$DST_DIR/outputs/20261211-2042-unforced1024/"

echo "==> Generating SHA-256 manifest..."
(
  cd "$DST_DIR"
  find data src outputs -type f | sort | xargs shasum -a 256 > MANIFEST.sha256
)

echo "==> Locking eval/frozen files read-only (a-w)..."
find "$DST_DIR" -type f -exec chmod a-w {} +

echo "==> Done! Wrote $DST_DIR/MANIFEST.sha256 ($(wc -l < "$DST_DIR/MANIFEST.sha256" | tr -d ' ') files)."
