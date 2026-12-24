# chess-rs

![Tests](badges/tests.svg)
![Coverage](badges/coverage.svg)

A highly efficient, clean-room UCI chess engine written in pure Rust (`#![forbid(unsafe_code)]`).

`chess-rs` is a **headless backend chess engine** — it has no built-in graphical board of its own
and instead communicates over the standard **UCI (Universal Chess Interface)** protocol so you can
plug it into any modern chess GUI such as [En Croissant](https://encroissant.org/), CuteChess,
BanksiaGUI, Nibbler, or a Lichess bot.

## Estimated Playing Strength

- **1-CPU CCRL Blitz Calibration (`Threads = 1`, `Hash = 16 MB`, `8+0.08s`, 3,024 disjoint UHO games):**
  **`~3333 ± 9` CCRL Blitz** *(beats `Stash v34.0` (~3326 CCRL Blitz) **`+6.55 ± 9.27 Elo`**: `W: 1074, L: 1017, D: 933 (50.94%)`, `Ptnml [130, 297, 602, 352, 131]`; also beat `Stash v32.0` (~3250) `+46.1 ± 27.6` across 402 local Apple Silicon games; `2.60M NPS` at depth 11)*
- **4-CPU (`Threads = 4`, Lazy SMP):** **~3450+ CCRL Blitz** *(beats maxed-out Stockfish 19 `UCI_Elo=3190` **`+7 =10 -3 (60.0%)`** with 128 MB hash, no book)*
- Adding a Polyglot opening book (`gm2001.bin`) pushes practical game strength higher still. See [docs/benchmarks.md](docs/benchmarks.md) for the full milestone-by-milestone progression.

## Playing in En Croissant

1. **Install from crates.io, download a [GitHub Release](https://github.com/harrowm/chess-rs/releases), or build from source:**
   ```sh
   cargo install chess-rs-uci   # installs the `chess-rs` binary
   # — or from a clone —
   cargo build --release
   ./scripts/fetch_book.sh      # downloads testdata/gm2001.bin (optional)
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
  - Default quantized perspective **`(8×768 -> 256)x2 -> 8` SCReLU NNUE** (`UseNNUE = true`, 8
    horizontally-mirrored king buckets × 8 material-count output buckets, `QB = 128`) with
    per-perspective lazy deferred incremental accumulators, portable `i16 -> i32` auto-vectorized
    SCReLU (`smlal` on ARM64 NEON / `vpmaddwd` on x86-64 AVX2, zero `unsafe`), 50-move urgency
    decay, an embedded Stage 7 self-play-trained network
    ([nnue_default.cnue](src/eval/nnue_default.cnue), `3.01 MiB` `CNUE` v3, trained on **26.62M**
    quiet positions across 1,000,000 games on 20 parallel AVX2 runners), runtime loading (`EvalFile`),
    a pure-Rust multi-threaded **parallel factorized AdamW NNUE trainer** (`chess-rs train-nnue`),
    and a 20-runner x86-64 AVX2 GitHub Actions training workflow
    ([.github/workflows/train-nnue.yml](.github/workflows/train-nnue.yml)).
  - Selectable **Tapered HCE** (`UseNNUE = false`) with jointly 818-parameter Texel-tuned PST+HCE
    weights, lockless `PawnTable`, pawn structure, passed-pawn dynamics (Tarrasch rook-behind-passer,
    unblocked/connected passers, king proximity), safe mobility, king safety, bishop pair,
    open-file/7th-rank rooks, knight outposts, OCB & pawnless drawishness scaling, smooth mop-up
    drive, and pure-Rust multi-threaded **self-play datagen & Texel weight tuner**.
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

# Tune HCE weights via multi-threaded joint 818-parameter Adam Texel tuning
./target/release/chess-rs tune --dataset testdata/selfplay.txt --joint --epochs 600 --threads 8

# Train a quantized (768 -> 256)x2 -> 1 SCReLU NNUE network from self-play datasets
./target/release/chess-rs train-nnue --dataset testdata/selfplay.txt --output testdata/net.cnue --epochs 40 --threads 8 --blend-pct 70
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
