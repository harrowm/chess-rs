#!/usr/bin/env bash
# Fetches a free Polyglot opening book (`gm2001.bin`, ~475 KB) into git-ignored `testdata/`.
set -euo pipefail

mkdir -p testdata
dest="testdata/gm2001.bin"
url="https://raw.githubusercontent.com/michaeldv/donna_opening_books/master/gm2001.bin"

if [ -f "$dest" ]; then
    echo "Opening book already present at $dest ($(wc -c < "$dest") bytes)."
    exit 0
fi

echo "Downloading gm2001.bin into $dest ..."
curl -fsSL "$url" -o "$dest"
echo "Done: $dest ($(wc -c < "$dest") bytes)."
