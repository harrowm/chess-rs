#!/usr/bin/env bash
# Pack GitHub Actions datagen shards and upload/version them into a private Kaggle Dataset.
#
# Prerequisites:
#   pip install kaggle
#   ~/.kaggle/access_token  (or ~/.kaggle/kaggle.json) with chmod 600
#
# Usage:
#   KAGGLE_USER=your_kaggle_username ./kaggle/upload_dataset.sh \
#       chess-rs-datagen testdata/gen6_shards/*.txt.gz
set -euo pipefail

if [ "$#" -lt 2 ]; then
    echo "usage: KAGGLE_USER=<username> $0 <dataset-slug> <shard1.txt.gz> [shard2 ...]" >&2
    exit 2
fi

slug="$1"
shift

kaggle_user="${KAGGLE_USER:-}"
if [ -z "$kaggle_user" ]; then
    echo "error: set KAGGLE_USER=<your-kaggle-username>" >&2
    exit 2
fi

if [ -f "$HOME/.kaggle/access_token" ] && [ -z "${KAGGLE_API_TOKEN:-}" ]; then
    KAGGLE_API_TOKEN="$(cat "$HOME/.kaggle/access_token")"
    export KAGGLE_API_TOKEN
fi

stage_dir="$(mktemp -d "${TMPDIR:-/tmp}/chess-rs-kaggle-XXXXXX")"
trap 'rm -rf "$stage_dir"' EXIT

stamp="$(date -u +%Y%m%d-%H%M%S)"
format="${FORMAT:-bullet}"
if [ "$format" = "bullet" ]; then
    bin_out="$stage_dir/gen_${stamp}.data"
    python3 "$(dirname "$0")/pack_bullet.py" --out "$bin_out" "$@"
else
    bin_out="$stage_dir/gen_${stamp}.bin"
    python3 "$(dirname "$0")/pack_dataset.py" --out "$bin_out" "$@"
fi

cat > "$stage_dir/dataset-metadata.json" <<EOF
{
  "title": "chess-rs NNUE Datagen (${slug})",
  "id": "${kaggle_user}/${slug}",
  "licenses": [
    {
      "name": "CC0-1.0"
    }
  ]
}
EOF

echo "Uploading $bin_out to private Kaggle dataset ${kaggle_user}/${slug}..."
if kaggle datasets status "${kaggle_user}/${slug}" >/dev/null 2>&1; then
    kaggle datasets version -p "$stage_dir" -m "Add packed datagen shard ${stamp}" --dir-mode skip
else
    kaggle datasets create -p "$stage_dir" --dir-mode skip
fi
