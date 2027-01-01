#!/usr/bin/env bash
# Builds a Profile-Guided Optimized (PGO) release binary of `chess-rs` in pure safe Rust.
#
# Usage:
#   ./scripts/build_pgo.sh [--target <triple>]
#
# Honors any caller-supplied `RUSTFLAGS` (e.g. `-C target-feature=+avx2,...`) and
# `PGO_BENCH_DEPTH` (default: 14). Falls back cleanly to a normal release build if
# `llvm-profdata` cannot be located.
set -euo pipefail

TARGET_ARGS=()
TARGET_SUBDIR=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    --target)
      TARGET_ARGS=(--target "$2")
      TARGET_SUBDIR="$2/"
      shift 2
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

BENCH_DEPTH="${PGO_BENCH_DEPTH:-14}"
BASE_FLAGS="${RUSTFLAGS:-}"

find_llvm_profdata() {
  local sysroot
  sysroot="$(rustc --print sysroot)"
  local found
  found="$(find "$sysroot" -type f \( -name "llvm-profdata" -o -name "llvm-profdata.exe" \) 2>/dev/null | head -n 1 || true)"
  if [ -n "$found" ]; then
    printf '%s\n' "$found"
    return 0
  fi
  if command -v llvm-profdata >/dev/null 2>&1; then
    command -v llvm-profdata
    return 0
  fi
  return 1
}

LLVM_PROFDATA=""
if ! LLVM_PROFDATA="$(find_llvm_profdata)"; then
  if command -v rustup >/dev/null 2>&1; then
    echo "[pgo] installing rustup llvm-tools component..."
    rustup component add llvm-tools >/dev/null 2>&1 || true
    LLVM_PROFDATA="$(find_llvm_profdata || true)"
  fi
fi

if [ -z "$LLVM_PROFDATA" ]; then
  echo "[pgo] llvm-profdata unavailable; falling back to standard cargo build --release"
  RUSTFLAGS="$BASE_FLAGS" cargo build --release ${TARGET_ARGS[@]+"${TARGET_ARGS[@]}"}
  exit 0
fi

PGO_DIR="$(mktemp -d "${TMPDIR:-/tmp}/chess-rs-pgo.XXXXXX")"
trap 'rm -rf "$PGO_DIR"' EXIT
PGO_NATIVE="$PGO_DIR"
if command -v cygpath >/dev/null 2>&1; then
  PGO_NATIVE="$(cygpath -w "$PGO_DIR")"
fi

BIN_PATH="target/${TARGET_SUBDIR}release/chess-rs"
if [[ "${OS:-}" == "Windows_NT" ]]; then
  BIN_EXT=".exe"
else
  BIN_EXT=""
fi

echo "[pgo] step 1/3: building instrumented binary..."
RUSTFLAGS="${BASE_FLAGS} -C profile-generate=${PGO_NATIVE}" \
  cargo build --release ${TARGET_ARGS[@]+"${TARGET_ARGS[@]}"}

echo "[pgo] step 2/3: collecting profile on bench ${BENCH_DEPTH}..."
"${BIN_PATH}${BIN_EXT}" bench "${BENCH_DEPTH}"

echo "[pgo] merging profile data with ${LLVM_PROFDATA}..."
"${LLVM_PROFDATA}" merge -o "${PGO_NATIVE}/merged.profdata" "${PGO_DIR}"/*.profraw

echo "[pgo] step 3/3: building final PGO release binary..."
RUSTFLAGS="${BASE_FLAGS} -C profile-use=${PGO_NATIVE}/merged.profdata" \
  cargo build --release ${TARGET_ARGS[@]+"${TARGET_ARGS[@]}"}
