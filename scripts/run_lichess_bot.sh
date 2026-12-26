#!/usr/bin/env bash
# Launches chess-rs on Lichess using tools/lichess-bot and a private token in ~/.lichess/bot_token.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
if [ -n "${LICHESS_BOT_TOKEN_FILE:-}" ]; then
  TOKEN_FILE="$LICHESS_BOT_TOKEN_FILE"
elif [ -f "$HOME/.lichess/APItoken" ]; then
  TOKEN_FILE="$HOME/.lichess/APItoken"
else
  TOKEN_FILE="$HOME/.lichess/bot_token"
fi
BOT_DIR="$REPO_ROOT/tools/lichess-bot"
TEMPLATE="$REPO_ROOT/scripts/lichess-bot-config.yml"

if [ ! -f "$TOKEN_FILE" ]; then
  cat >&2 <<EOF
error: Lichess bot token file not found at $TOKEN_FILE

Setup steps (~3 minutes):
  1. Create a brand-new Lichess account (https://lichess.org/signup) — do NOT play any games!
  2. Create a Personal API Token (https://lichess.org/account/oauth/token/create) with scopes:
       bot:play, challenge:read, challenge:write (and optionally tournament:write)
  3. Upgrade the account to BOT (permanent, one-time):
       curl -X POST https://lichess.org/api/bot/account/upgrade \\
         -H "Authorization: Bearer <YOUR_TOKEN>"
  4. Save the token privately:
       mkdir -p ~/.lichess && chmod 700 ~/.lichess
       printf '%s\\n' '<YOUR_TOKEN>' > ~/.lichess/bot_token
       chmod 600 ~/.lichess/bot_token
  5. Re-run: ./scripts/run_lichess_bot.sh
EOF
  exit 1
fi

TOKEN="$(tr -d '[:space:]' < "$TOKEN_FILE")"
if [ -z "$TOKEN" ]; then
  echo "error: $TOKEN_FILE is empty" >&2
  exit 1
fi

if [ ! -x "$REPO_ROOT/target/release/chess-rs" ]; then
  echo "Building chess-rs (--release)..."
  cargo build --release --manifest-path "$REPO_ROOT/Cargo.toml"
fi

if [ ! -f "$REPO_ROOT/testdata/gm2001.bin" ]; then
  echo "Fetching gm2001.bin Polyglot opening book..."
  "$REPO_ROOT/scripts/fetch_book.sh"
fi

if [ ! -d "$BOT_DIR" ]; then
  echo "Cloning official lichess-bot into $BOT_DIR..."
  git clone --depth 1 https://github.com/lichess-bot-devs/lichess-bot.git "$BOT_DIR"
fi

if [ ! -x "$BOT_DIR/.venv/bin/python" ]; then
  echo "Creating Python venv and installing lichess-bot dependencies..."
  python3 -m venv "$BOT_DIR/.venv"
  "$BOT_DIR/.venv/bin/pip" install -r "$BOT_DIR/requirements.txt"
fi

RUNTIME_DIR="$(mktemp -d /tmp/chess-rs-lichess-bot.XXXXXX)"
chmod 700 "$RUNTIME_DIR"
RUNTIME_CFG="$RUNTIME_DIR/config.yml"
trap 'rm -rf "$RUNTIME_DIR"' EXIT

python3 - "$TEMPLATE" "$RUNTIME_CFG" "$REPO_ROOT" "$TOKEN" <<'PY'
import sys
tmpl, out, repo, tok = sys.argv[1:5]
txt = open(tmpl, encoding="utf-8").read()
txt = txt.replace("__REPO_ROOT__", repo).replace("__LICHESS_BOT_TOKEN__", tok)
with open(out, "w", encoding="utf-8") as f:
    f.write(txt)
PY

echo "Starting chess-rs Lichess bot (Press Ctrl-C to stop)..."
cd "$BOT_DIR"
exec "$BOT_DIR/.venv/bin/python" lichess-bot.py --config "$RUNTIME_CFG" "$@"
