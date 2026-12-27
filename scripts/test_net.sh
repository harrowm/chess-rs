#!/usr/bin/env bash
# Wire up any trained CNUE v3 (8kb, HL=256/512/768/1024) network on an experiment branch,
# verify unit tests + bench 11, push to GitHub, restore main, and dispatch a 3,024-game AVX2 SPRT.
#
# Usage:
#   ./scripts/test_net.sh <path/to/model.cnue> <branch-name> [book_start]
# Examples:
#   ./scripts/test_net.sh ~/Downloads/nnue_gen8_hl512_sb120.cnue exp/gen8-hl512 30001
#   ./scripts/test_net.sh ~/Downloads/nnue_gen8_hl768_sb120.cnue exp/gen8-hl768 32001
#   ./scripts/test_net.sh ~/Downloads/nnue_gen8_hl1024_screlu_sb120.cnue exp/gen8-hl1024 34001
set -euo pipefail

if [ "$#" -lt 2 ] || [ "$#" -gt 3 ]; then
    echo "Usage: $0 <path/to/model.cnue> <branch-name> [book_start]" >&2
    exit 2
fi

NET_PATH="$1"
BRANCH="$2"
BOOK_START="${3:-30001}"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"

if [ ! -f "${NET_PATH}" ]; then
    echo "Error: file not found: ${NET_PATH}" >&2
    exit 1
fi

cd "${REPO_ROOT}"
if [ -n "$(git status --porcelain)" ]; then
    echo "Error: git working tree is not clean. Commit or stash changes first." >&2
    exit 1
fi

# Inspect CNUE header and validate size + fast SIMD constraint
read -r VER KB HL OB GZ_MB MAX_W < <(python3 -c '
import array, gzip, struct, sys
raw = open(sys.argv[1], "rb").read()
magic, ver, hl, ob, kb = struct.unpack("<4sHHHH", raw[:12])
assert magic == b"CNUE", f"bad magic {magic}"
assert ver == 3, f"expected CNUE v3 SCReLU, got v{ver}"
assert kb == 8 and ob == 8, f"expected KB=8 OB=8, got KB={kb} OB={ob}"
assert hl in (256, 512, 768, 1024), f"unexpected HL={hl}"
exp = 12 + (kb * 768 * hl + hl + ob * (2 * hl + 1)) * 2
assert len(raw) == exp, f"size mismatch {len(raw)} != {exp}"
vals = array.array("h"); vals.frombytes(raw[12:])
ft = kb * 768 * hl
l1w = vals[ft + hl : ft + hl + ob * 2 * hl]
max_w = max(abs(x) for x in l1w)
gz_mb = len(gzip.compress(raw, 6)) / (1024**2)
print(f"{ver} {kb} {hl} {ob} {gz_mb:.2f} {max_w}")
' "${NET_PATH}")

echo "==> Validated CNUE v${VER}: KB=${KB}, HL=${HL}, OB=${OB}, gz=${GZ_MB} MiB, max|l1w|=${MAX_W}"

mkdir -p testdata/gen8_nets
cp "${NET_PATH}" "testdata/gen8_nets/$(basename "${NET_PATH}")"

git checkout -B "${BRANCH}" main
cp "${NET_PATH}" src/eval/nnue_default.cnue

# Update HIDDEN_SIZE constant in src/eval/nnue.rs to match the network header
python3 -c '
import re, sys
p = "src/eval/nnue.rs"
txt = open(p).read()
new_txt, n = re.subn(r"pub const HIDDEN_SIZE: usize = \d+;", f"pub const HIDDEN_SIZE: usize = {sys.argv[1]};", txt, count=1)
assert n == 1, "failed to update HIDDEN_SIZE"
open(p, "w").write(new_txt)
' "${HL}"

echo "==> Running unit tests, NNUE integration tests, and bench 11..."
cargo test --lib -- nnue
cargo test --test m8_nnue_and_endgames
cargo run --release -- bench 11

git add src/eval/nnue.rs src/eval/nnue_default.cnue
git commit -m "Test ${BRANCH}: (8x768 -> ${HL})x2 -> 8 SCReLU NNUE ($(basename "${NET_PATH}"))"
git push -u --force-with-lease origin "${BRANCH}"

echo "==> Restoring main and rebuilding release binary for Lichess bot..."
git checkout main
cargo build --release

echo "==> Dispatching 3,024-game AVX2 SPRT (${BRANCH} vs main, 8+0.08s, book_start=${BOOK_START})..."
gh workflow run sprt-test.yml --repo harrowm/chess-rs \
    -f "new_ref=${BRANCH}" \
    -f base_ref=main \
    -f total_games=3000 \
    -f shards=18 \
    -f tc=8+0.08 \
    -f "book_start=${BOOK_START}"

echo "==> Done! Watch progress with: gh run list --workflow=sprt-test.yml --repo harrowm/chess-rs --limit 3"
