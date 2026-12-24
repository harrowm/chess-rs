#!/usr/bin/env bash
# Pentanomial SPRT & match runner powered by `fastchess` + Stockfish/OpenBench UHO openings.
# Follows Danny Hammer's Proper Chess Engine Testing methodology:
#   https://dannyhammer.github.io/engine-testing-guide/intro.html
#
# Usage:
#   ./scripts/sprt.sh <preset> <new_bin> <base_bin>
#
# Presets:
#   quick      tc=2+0.02   Hash=16  SPRT [0, 15]   (rapid sanity / large eval change)
#   stc        tc=8+0.08   Hash=16  SPRT [0, 10]   (standard STC progression test)
#   stc-tight  tc=8+0.08   Hash=16  SPRT [0, 5]    (fine-grained search/eval tuning)
#   ltc        tc=40+0.4   Hash=64  SPRT [0, 5]    (LTC confirmation test)
#   nonreg     tc=8+0.08   Hash=16  SPRT [-10, 0]  (simplification / refactor check)
#   calibrate  tc=8+0.08   Hash=16  1000 games     (Danny Hammer CCRL calibration; ROUNDS=1500 -> 3000g)
#   fixed      tc=8+0.08   Hash=16  fixed rounds   (Elo measurement, default ROUNDS=500 -> 1000g)
#
# Optional environment overrides:
#   CONCURRENCY=8  THREADS=1  HASH=16  TC=8+0.08  ROUNDS=5000
#   BOOK=testdata/UHO_Lichess_4852_v1.epd  PGN_OUT=testdata/sprt.pgn
#   NEW_OPTS="option.EvalFile=..."  BASE_OPTS="option.EvalFile=..."
set -euo pipefail

if [ "$#" -lt 3 ]; then
    sed -n '2,21p' "$0"
    exit 2
fi

preset="$1"
new_bin="$2"
base_bin="$3"

fastchess_bin="$(command -v fastchess 2>/dev/null || echo ./tools/fastchess/fastchess)"
if [ ! -x "$fastchess_bin" ]; then
    echo "error: fastchess not found in PATH or ./tools/fastchess/fastchess" >&2
    echo "Build it with: git clone --depth 1 https://github.com/Disservin/fastchess.git tools/fastchess && make -C tools/fastchess -j CXX=clang++" >&2
    exit 1
fi

book="${BOOK:-testdata/UHO_Lichess_4852_v1.epd}"
if [ ! -f "$book" ]; then
    echo "error: opening suite not found at $book" >&2
    echo "Fetch it with: ./scripts/fetch_uho.sh" >&2
    exit 1
fi

if [ -z "${CONCURRENCY:-}" ]; then
    ncpu="$(sysctl -n hw.ncpu 2>/dev/null || nproc 2>/dev/null || echo 4)"
    threads_per_eng="${THREADS:-1}"
    # Leave 2 cores free for OS + fastchess so engines never starve on clocks.
    avail=$(( ncpu > 2 ? ncpu - 2 : 1 ))
    concurrency=$(( avail / threads_per_eng ))
    [ "$concurrency" -lt 1 ] && concurrency=1
else
    concurrency="$CONCURRENCY"
fi

threads="${THREADS:-1}"
use_sprt=true
elo0="0"
elo1="10"
default_tc="8+0.08"
default_hash="16"
default_rounds="5000"

case "$preset" in
    quick)
        default_tc="2+0.02"
        default_hash="16"
        elo0="0"
        elo1="15"
        default_rounds="2000"
        ;;
    stc)
        default_tc="8+0.08"
        default_hash="16"
        elo0="0"
        elo1="10"
        default_rounds="5000"
        ;;
    stc-tight)
        default_tc="8+0.08"
        default_hash="16"
        elo0="0"
        elo1="5"
        default_rounds="10000"
        ;;
    ltc)
        default_tc="40+0.4"
        default_hash="64"
        elo0="0"
        elo1="5"
        default_rounds="5000"
        ;;
    nonreg)
        default_tc="8+0.08"
        default_hash="16"
        elo0="-10"
        elo1="0"
        default_rounds="5000"
        ;;
    calibrate|fixed)
        default_tc="8+0.08"
        default_hash="16"
        use_sprt=false
        default_rounds="500"
        ;;
    *)
        echo "error: unknown preset '$preset' (expected: quick|stc|stc-tight|ltc|nonreg|calibrate|fixed)" >&2
        exit 2
        ;;
esac

tc="${TC:-$default_tc}"
hash_mb="${HASH:-$default_hash}"
rounds="${ROUNDS:-$default_rounds}"

cmd=(
    "$fastchess_bin"
    -engine "cmd=$new_bin" "name=New"
)
if [ -n "${NEW_OPTS:-}" ]; then
    # shellcheck disable=SC2206
    new_extra=($NEW_OPTS)
    cmd+=("${new_extra[@]}")
fi

cmd+=(
    -engine "cmd=$base_bin" "name=Base"
)
if [ -n "${BASE_OPTS:-}" ]; then
    # shellcheck disable=SC2206
    base_extra=($BASE_OPTS)
    cmd+=("${base_extra[@]}")
fi

cmd+=(
    -each "tc=$tc" "option.Hash=$hash_mb" "option.Threads=$threads"
    -openings "file=$book" format=epd order=random
    -rounds "$rounds" -repeat
    -concurrency "$concurrency"
    -draw movenumber=40 movecount=8 score=10
    -resign movecount=3 score=500
    -ratinginterval 20
    -recover
)

if [ "$use_sprt" = true ]; then
    cmd+=(-sprt "elo0=$elo0" "elo1=$elo1" alpha=0.05 beta=0.05 model=normalized)
fi

if [ -n "${PGN_OUT:-}" ]; then
    cmd+=(-pgnout "file=$PGN_OUT" notation=san)
fi

echo "Running fastchess [$preset]: tc=$tc Hash=$hash_mb Threads=$threads concurrency=$concurrency book=$book"
exec "${cmd[@]}"
