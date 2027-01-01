# chess-rs

![Tests](badges/tests.svg)
![Coverage](badges/coverage.svg)

A highly efficient, clean-room UCI chess engine written in pure safe Rust (`#![forbid(unsafe_code)]`) — calibrated at **`3636 ± 10` CCRL Blitz (1-CPU)** (`+25.2 ± 11.4 Elo` H2H over `v0.6.1`, `~3650` chained) / **`~3765+` (4-CPU Lazy SMP)**.

`chess-rs` is a **headless backend chess engine** — it has no built-in graphical board of its own
and instead communicates over the standard **UCI (Universal Chess Interface)** protocol so you can
plug it into any modern chess GUI such as [En Croissant](https://encroissant.org/), CuteChess,
BanksiaGUI, Nibbler, or a Lichess bot.

## Estimated Playing Strength

- **1-CPU CCRL Blitz Calibration (`v0.6.2`, `Threads = 1`, `Hash = 16 MB`, `8+0.08s`, 3,000 disjoint UHO games across 20 AVX2 runners):**
  **`3636 ± 10` CCRL Blitz anchored** (`+205.04 ± 10.04 Elo` vs `Stash v37.0` ~3431: `W: 1895, L: 305, D: 800 (76.50%)`, `Ptnml [5, 39, 316, 641, 499]`, `LOS 100.0%`) and **`+25.23 ± 11.42 Elo` H2H over `v0.6.1`** (`1,200` UHO games, `53.62%`, `Ptnml [11, 109, 283, 176, 21]`, `LOS 100.0%`, `LLR [0,10]=+3.84 PASS` — `~3650` H2H-chained) — powered by the **`8kb HL=768` Gen-12 Pure Gen-10 (`262.3M` clean 8k-node self-play positions, `wdl=0.08`, `sb=200`) SCReLU NNUE** (`+13.61 ± 8.20 Elo` over `v0.6.1` net across `2,400` games, `LOS 99.94%`, `LLR [0,10]=+3.60 PASS`) and **Stages 17–19b pure safe-Rust NPS speedups (`+8.6%` x86-64 AVX2, `+11%` Apple Silicon, `-64%+` indirect branch mispredicts, bit-exact)**.
- **4-CPU (`Threads = 4`, Lazy SMP):** **~3765+ CCRL Blitz** *(1-CPU calibrates at `3636 ± 10` anchored / `+25.2` H2H over `v0.6.1`; Lazy SMP adds `+115–145 Elo` on 4 cores)*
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
- **Modern alpha-beta search (`src/search/`):** Principal Variation Search (PVS), tight NNUE
  aspiration windows (`delta = 14`, fail-high depth reduction), lockless 16-byte XOR-verified
  Transposition Table with 1-bit `tt_pv` tracking and depth-0 quiescence storage, early-exit
  Static Exchange Evaluation (`see_ge`), lazy `CheckInfo` direct/discovered check detection,
  staged lazy `MovePicker` with `skip_quiets()` LMP cutoff, QSearch check-evasion ordering, and
  LIFO-pooled zero-`memset` `PlyScratch` buffers (TT, lazy-SEE good captures, killers, countermove,
  butterfly + 256-bucket pawn history + 1/2/4-ply continuation history with linear depth bonus,
  capture history with malus), persistent cross-move history tables, residual gravity multi-factor
  static-eval correction history (`CorrHist`: pawn, white/black non-pawn, minor/major, 1-ply & 2-ply
  continuation), check extensions,
  uncapped single & per-line-capped double/triple Singular Extensions & Multi-Cut, improving ProbCut,
  history-adjusted good-capture SEE, QSearch TT stand-pat refinement & capture-history cutoff updates,
  RFP, razoring, NMP, IIR, cut-node/TT-capture/capture LMR, LMP, LMR-depth futility/history/SEE
  quiet pruning, clock-neutral node-TM, and **Lazy SMP** multi-threading (`Threads` UCI option).
- **Flexible evaluation (`src/eval/`):**
  - Default quantized perspective **`(8×768 -> 768)x2 -> 8` SCReLU NNUE** (`UseNNUE = true`, 8
    horizontally-mirrored king buckets × 8 material-count output buckets, `QB = 128`) with a
    32-entry `[perspective][mirror][king_bucket]` **Finny Table**, 3-state lazy deferred
    incremental accumulators, single-pass fused delta+SCReLU evaluation (`smlal` on ARM64 NEON /
    `vpmaddwd` on x86-64 AVX2, zero `unsafe`), material-phase NNUE eval scaling & 50-move urgency decay, an embedded Gen-12 Pure Gen-10
    self-play-trained network ([nnue_default.cnue](src/eval/nnue_default.cnue), `9.03 MiB` `CNUE`
    v3, `5.3 MiB` `.crate`, trained on **262.3M** globally shuffled clean 8k-node v2-filtered Gen-10
    self-play positions for 200 superbatches at `wdl = 0.08` with `jw1912/bullet` CUDA), runtime loading (`EvalFile`),
    a pure-Rust multi-threaded **parallel factorized AdamW NNUE trainer** (`chess-rs train-nnue`),
    Kaggle/Colab GPU CUDA trainers (`kaggle/bullet/`), and sharded CI datagen workflows
    ([.github/workflows/train-nnue.yml](.github/workflows/train-nnue.yml),
    [.circleci/config.yml](.circleci/config.yml)).
  - Selectable **Tapered HCE** (`UseNNUE = false`) with jointly 818-parameter Texel-tuned PST+HCE
    weights, lockless `PawnTable`, pawn structure, passed-pawn dynamics (Tarrasch rook-behind-passer,
    unblocked/connected passers, king proximity), safe mobility, king safety, bishop pair,
    open-file/7th-rank rooks, knight outposts, OCB & pawnless drawishness scaling, smooth mop-up
    drive, and pure-Rust multi-threaded **self-play datagen & Texel weight tuner**.
- **Standard UCI protocol & tournament readiness (`src/uci/`, `src/engine/`):** Non-blocking UCI
  session with full **`Ponder`** (`go ponder`, `ponderhit`, `stop`, `bestmove <mv> ponder <pmv>`),
  calibrated **`UCI_ShowWDL`** (`wdl W D L` per-mille output), adaptive clock management, real
  **Syzygy 3–7 piece WDL & root DTZ** tablebase probing (`SyzygyPath` / `SyzygyProbeDepth` via
  MIT-licensed pure-Rust `pyrrhic-rs`), standard Polyglot `.bin` opening book support (`OwnBook` /
  `BookFile`), dedicated **`x86_64-avx2`** and **`x86_64-avx512`** release binaries, and a ready-to-run
  Lichess bot launcher (`./scripts/run_lichess_bot.sh`).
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
