#!/usr/bin/env bash
# Collect a completed GitHub Actions Gen-8 datagen run, pack to bulletformat .data,
# stage into testdata/kaggle_gen8/, and upload a new version of mharrow/chess-rs-gen8.
#
# Usage:
#   ./scripts/gen8_collect.sh <github_run_id> <batch_number>
# Example:
#   ./scripts/gen8_collect.sh 52085503691 5
set -euo pipefail

if [ "$#" -ne 2 ]; then
    echo "Usage: $0 <github_run_id> <batch_number>" >&2
    exit 2
fi

RUN_ID="$1"
BATCH_NUM="$2"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT_DATA="${REPO_ROOT}/testdata/gen8_gh_b${BATCH_NUM}.data"
STAGE_DIR="${REPO_ROOT}/testdata/kaggle_gen8"
TMP_DIR="/tmp/gen8_b${BATCH_NUM}_raw"
KAGGLE_BIN="${REPO_ROOT}/tools/kaggle-venv/bin/kaggle"
if [ ! -x "$KAGGLE_BIN" ]; then
    KAGGLE_BIN="/tmp/kaggle-venv/bin/kaggle"
fi

if [ ! -x "$KAGGLE_BIN" ]; then
    if command -v kaggle >/dev/null 2>&1; then
        KAGGLE_BIN="$(command -v kaggle)"
    else
        echo "Note: kaggle CLI not found at /tmp/kaggle-venv/bin/kaggle; will pack locally and skip upload." >&2
        KAGGLE_BIN=""
    fi
fi

echo "==> Checking GitHub Actions run ${RUN_ID}..."
gh run view "${RUN_ID}" --repo harrowm/chess-rs

echo "==> Downloading datagen shards from run ${RUN_ID}..."
rm -rf "${TMP_DIR}"
gh run download "${RUN_ID}" --repo harrowm/chess-rs -p 'datagen-shard-*' -D "${TMP_DIR}"

echo "==> Packing shards into ${OUT_DATA}..."
python3 "${REPO_ROOT}/kaggle/pack_bullet.py" --out "${OUT_DATA}" "${TMP_DIR}"/*/*.txt.gz
rm -rf "${TMP_DIR}"

mkdir -p "${STAGE_DIR}"
ln -f "${OUT_DATA}" "${STAGE_DIR}/gen8_gh_b${BATCH_NUM}.data"
if [ ! -f "${STAGE_DIR}/dataset-metadata.json" ]; then
    cat > "${STAGE_DIR}/dataset-metadata.json" <<'EOF'
{
  "title": "chess-rs NNUE Datagen (Gen-8 6k-node HL512)",
  "id": "mharrow/chess-rs-gen8",
  "licenses": [
    {
      "name": "CC0-1.0"
    }
  ]
}
EOF
fi

TOTAL_GEN8=$(python3 -c '
import glob, os, sys
files = sorted(glob.glob(os.path.join(sys.argv[1], "*.data")))
tot = sum(os.path.getsize(f) // 32 for f in files)
print(f"{tot:,d} positions across {len(files)} Gen-8 batch(es) ({tot*32/(1024**3):.2f} GiB) -> Combined Gen6+7+8 = {tot + 236_604_470:,d}")
' "${STAGE_DIR}")
echo "==> Gen-8 dataset total: ${TOTAL_GEN8}"

if [ -n "$KAGGLE_BIN" ]; then
    echo "==> Uploading new version to Kaggle dataset mharrow/chess-rs-gen8..."
    "${KAGGLE_BIN}" datasets version -p "${STAGE_DIR}" \
        -m "Add Gen-8 Batch ${BATCH_NUM} (${TOTAL_GEN8})" --dir-mode skip
    echo "==> Done! Wait ~60s for Kaggle to index the new version before running Colab/Kaggle."
fi
