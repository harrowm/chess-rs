# chess-rs

![Tests](badges/tests.svg)
![Coverage](badges/coverage.svg)

A highly efficient, clean-room UCI chess engine written in pure Rust (`#![forbid(unsafe_code)]`).

`chess-rs` is a **headless backend chess engine** — it has no built-in graphical board of its own
and instead communicates over the standard **UCI (Universal Chess Interface)** protocol so you can
plug it into any modern chess GUI such as [En Croissant](https://encroissant.org/), CuteChess,
BanksiaGUI, Nibbler, or a Lichess bot.

## Estimated Playing Strength

- **Current strength:** **~2865 Stockfish 19 `UCI_Elo`** *(single-threaded HCE, 64 MB hash, no opening book, `3s + 0.04s` blitz)*
- **60-game Stockfish 19 gauntlet:** `2800: +10 =3 -7 (57.5%)` · `2950: +6 =4 -10 (40.0%)` · `3100: +2 =4 -14 (20.0%)`
- Multi-threaded play (`Threads > 1`, Lazy SMP) and a Polyglot opening book (`gm2001.bin`) push practical game strength higher still. See [docs/benchmarks.md](docs/benchmarks.md) for the full milestone-by-milestone progression.

## Playing in En Croissant

1. **Build the optimized release binary** (and optionally fetch a free Polyglot opening book):
   ```sh
   cargo build --release
   ./scripts/fetch_book.sh   # downloads testdata/gm2001.bin (optional)
   ```
2. **Install and open [En Croissant](https://encroissant.org/)** (macOS / Linux / Windows).
3. Go to **Engines → Add New → Local** and select the compiled binary:
   ```text
   <path-to-repo>/target/release/chess-rs
   ```
4. *(Recommended)* Open the engine's UCI settings in En Croissant and configure:
   - **`Hash`**: `128`–`512` MB (default `16` MB)
   - **`Threads`**: `1`–`4` (uses lock-free Lazy SMP)
   - **`OwnBook`**: `true`
   - **`BookFile`**: `<path-to-repo>/testdata/gm2001.bin`
5. Start a new **Play** or **Analysis** board and pick **chess-rs** as your opponent or analysis engine.

## Features
- **High-speed bitboard core (`src/board/`):** Custom 64-bit bitboards, Magic Bitboards,
  compact `Move(u16)`, stack-allocated `MoveList`, incremental Zobrist + pawn hashes — **508M NPS**
  on Kiwipete Perft 5 and **435M NPS** on Startpos Perft 6 in pure safe Rust.
- **Modern alpha-beta search (`src/search/`):** Principal Variation Search (PVS), aspiration
  windows, lockless 16-byte XOR-verified Transposition Table, Static Exchange Evaluation (SEE),
  staged move ordering (TT, MVV-LVA/SEE, killers, countermove, butterfly + 1-ply/2-ply continuation
  history, capture history with malus), persistent cross-move history tables, pawn-structure
  static-eval correction history (`CorrHist`), check extensions, per-line-capped Singular
  Extensions & Multi-Cut, ProbCut, RFP, razoring, NMP, IIR, LMR, LMP, history leaf pruning,
  futility & quiet/capture SEE pruning, and **Lazy SMP** multi-threading (`Threads` UCI option).
- **Flexible evaluation (`src/eval/`):**
  - Default **Tapered HCE** with lockless `PawnTable`, pawn structure, passed-pawn dynamics
    (Tarrasch rook-behind-passer, unblocked/connected passers, king proximity), safe mobility, king
    safety, bishop pair, open-file/7th-rank rooks, knight outposts, OCB & pawnless drawishness
    scaling, smooth mop-up drive, and smooth 50-move urgency decay + pure-Rust multi-threaded
    **self-play datagen & Texel weight tuner**.
  - Optional quantized perspective `(768 -> 64)x2 -> 1` SCReLU **NNUE** with incremental
    accumulators and portable `CNUE` binary loading (`UseNNUE` / `EvalFile` UCI options).
- **Standard UCI protocol (`src/uci/`):** Adaptive clock management, endgame WDL oracle
  (`SyzygyPath`), and standard Polyglot `.bin` opening book support (`OwnBook` / `BookFile`).
- **Tested at every stage:** Unit tests, `proptest` invariants, full Perft suite, `shakmaty`
  differential oracle (dev-dependency only, keeping production code cleanly MIT/Apache-2.0), WAC
  tactical suite, built-in SPRT self-play harness, deterministic `bench`, ratcheted per-module line
  coverage floors (`cargo-llvm-cov`, >98% total), and sharded mutation testing (`cargo-mutants`).

## CLI Usage

```sh
# Build in release mode (LTO = fat, codegen-units = 1)
cargo build --release

# Start interactive UCI mode (default)
./target/release/chess-rs

# Run deterministic benchmark suite
./target/release/chess-rs bench 10

# Run Perft from the starting position (or a custom FEN)
./target/release/chess-rs perft 6

# Generate quiet self-play training samples (FEN | score_cp | wdl) for Texel or NNUE
./target/release/chess-rs datagen --output testdata/selfplay.txt --games 4000 --threads 8

# Tune HCE weights via multi-threaded Texel coordinate descent
./target/release/chess-rs tune --dataset testdata/selfplay.txt --epochs 6 --threads 8
```

## Development & Quality Gates

```sh
cargo fmt --all --check
cargo clippy --all-targets -- -D warnings
cargo test --no-fail-fast
cargo llvm-cov --no-report --no-fail-fast
./scripts/check_coverage.sh
```

See [plan.md](plan.md) for the architecture and milestone roadmap, [docs/decisions.md](docs/decisions.md)
for design decisions, and [docs/benchmarks.md](docs/benchmarks.md) for Perft/NPS/Elo tracking.

## Licence

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
