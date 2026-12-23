# chess-rs

![Tests](badges/tests.svg)
![Coverage](badges/coverage.svg)

A highly efficient, clean-room UCI chess engine written in pure Rust (`#![forbid(unsafe_code)]`).

## Features
- **High-speed bitboard core (`src/board/`):** Custom 64-bit bitboards, Magic Bitboards,
  compact `Move(u16)`, stack-allocated `MoveList`, incremental Zobrist + pawn hashes — **508M NPS**
  on Kiwipete Perft 5 and **435M NPS** on Startpos Perft 6 in pure safe Rust.
- **Modern alpha-beta search (`src/search/`):** Principal Variation Search (PVS), aspiration
  windows, lockless 16-byte XOR-verified Transposition Table, Static Exchange Evaluation (SEE),
  staged move ordering (TT, MVV-LVA/SEE, killers, countermove, gravity butterfly & capture history),
  check extensions, RFP, razoring, NMP, IIR, LMR, LMP, futility & SEE pruning, and **Lazy SMP**
  multi-threading (`Threads` UCI option).
- **Flexible evaluation (`src/eval/`):**
  - Default **Tapered HCE** with lockless `PawnTable`, pawn structure, safe mobility, king safety,
    bishop pair, open-file/7th-rank rooks, knight outposts, and OCB endgame scaling + pure-Rust
    **Texel weight tuner**.
  - Optional quantized perspective `(768 -> 64)x2 -> 1` SCReLU **NNUE** with incremental
    accumulators and portable `CNUE` binary loading (`UseNNUE` / `EvalFile` UCI options).
- **Standard UCI protocol (`src/uci/`):** Plugs straight into En Croissant, CuteChess, `fastchess`,
  BanksiaGUI, Arena, and Lichess bots, with adaptive clock management, endgame WDL oracle
  (`SyzygyPath`), and binary opening book support.
- **Tested at every stage:** Unit tests, `proptest` invariants, full Perft suite, `shakmaty`
  differential oracle, WAC tactical suite, built-in SPRT self-play harness, deterministic `bench`,
  ratcheted per-module line coverage floors (`cargo-llvm-cov`, >98% total), and sharded mutation
  testing (`cargo-mutants`).

## Usage

```sh
# Build in release mode (LTO = fat, codegen-units = 1)
cargo build --release

# Start interactive UCI mode (default)
./target/release/chess-rs

# Run deterministic benchmark suite
./target/release/chess-rs bench 8

# Run Perft from the starting position (or a custom FEN)
./target/release/chess-rs perft 6

# Download a free Polyglot opening book (gm2001.bin -> testdata/gm2001.bin)
./scripts/fetch_book.sh
# Then set UCI option `BookFile` to `/path/to/chess-rs/testdata/gm2001.bin` in your GUI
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
