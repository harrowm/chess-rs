#!/usr/bin/env bash
# Optional helper to fetch external large EPD / Perft suites into testdata/ (git-ignored).
# Core tests are self-contained and run without external downloads; set REQUIRE_TEST_DATA=1
# when running extended external suites.
set -euo pipefail
mkdir -p testdata
echo "testdata/ directory ready. Place optional .epd or Syzygy files here."
