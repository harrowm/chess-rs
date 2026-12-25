#!/usr/bin/env bash
# Fetches the official Stockfish/OpenBench UHO opening suite (`UHO_Lichess_4852_v1.epd`)
# into git-ignored `testdata/` for pentanomial SPRT engine testing with `fastchess`.
set -euo pipefail

mkdir -p testdata
dest="testdata/UHO_Lichess_4852_v1.epd"
zip_dest="testdata/UHO_Lichess_4852_v1.epd.zip"
url="https://github.com/official-stockfish/books/raw/master/UHO_Lichess_4852_v1.epd.zip"

if [ -f "$dest" ]; then
    echo "UHO opening suite already present at $dest ($(wc -l < "$dest") positions)."
    exit 0
fi

echo "Downloading UHO_Lichess_4852_v1.epd.zip into testdata/ ..."
curl -fsSL --retry 5 --retry-delay 2 --retry-all-errors "$url" -o "$zip_dest"
unzip -oq "$zip_dest" -d testdata
rm -f "$zip_dest"
echo "Done: $dest ($(wc -l < "$dest") positions)."
