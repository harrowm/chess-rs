# chess-rs

![Tests](badges/tests.svg)
![Coverage](badges/coverage.svg)

A highly efficient, clean-room UCI chess engine written in pure Rust.

## Features
- **Pure Rust, zero-unsafe core:** Custom 64-bit bitboards, Magic Bitboards, compact `Move(u16)`,
  and zero-allocation search hot paths.
- **Standard UCI protocol:** Works with En Croissant, CuteChess, `fastchess`, BanksiaGUI, Arena,
  and Lichess bots.
- **Tested at every stage:** Unit tests, `proptest` invariants, Perft suites, differential oracle
  verification, tactical EPD suites, deterministic `bench`, ratcheted per-module line coverage
  floors (`cargo-llvm-cov`), and sharded mutation testing (`cargo-mutants`).

## Usage

```sh
# Build in release mode (LTO = fat, codegen-units = 1)
cargo build --release

# Start interactive UCI mode (default)
./target/release/chess-rs

# Run deterministic benchmark suite
./target/release/chess-rs bench

# Run Perft from the starting position (or a custom FEN)
./target/release/chess-rs perft 5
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
