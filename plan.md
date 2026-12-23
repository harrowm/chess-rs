# chess-rs: Architecture & Implementation Plan

> **Status (2026-12-23 — Approved):** Decisions locked in (`docs/decisions.md` D1–D6): crate & repo
> `chess-rs` (`https://github.com/harrowm/chess-rs`, public), **Option A** custom bitboard core
> verified against `shakmaty`, dual `MIT OR Apache-2.0`, pure UCI CLI engine, M0–M9 roadmap.

A highly efficient, clean-room chess engine written in pure Rust. It follows the same engineering
principles as `apple2gs-rs`:

- **Testing at every stage.** Every milestone ends with an objective verification gate (Perft,
  differential oracle, tactical suites, deterministic `bench`, or SPRT self-play Elo tests) plus
  `cargo fmt --all --check`, `cargo clippy --all-targets -- -D warnings`, and `cargo test`.
- **Per-module coverage floors** (`coverage-floors.txt`, checked via `cargo-llvm-cov` and
  `scripts/check_coverage.sh`; floors only go up), plus GitHub Actions CI, self-hosted SVG badges
  (`badges/tests.svg`, `badges/coverage.svg`), sharded mutation testing (`cargo-mutants`), and
  multi-platform GitHub Releases.
- **Strict layering & purity.** `cli/uci` -> `engine` -> `search` -> `eval` -> `board`. Lower
  layers never import upper layers, and core modules have zero I/O so every component is cleanly
  unit-tested in isolation.
- **Readability beats cleverness.** Every module starts with a doc comment explaining what it
  models and why. Core code starts `#![forbid(unsafe_code)]` (any future SIMD/prefetch `unsafe`
  must be isolated, benchmark-justified, and Miri-checked).
- **External data is git-ignored.** Large EPD test suites, opening books, or Syzygy tablebases
  live in `testdata/` (git-ignored, fetched via `scripts/fetch_tests.sh`). Tests needing them
  print `SKIPPED` unless `REQUIRE_TEST_DATA=1`.
- **Release & Git discipline.** Push, tag, GitHub releases, and workflow dispatches happen only
  on explicit go-ahead. Decisions are recorded in `docs/decisions.md`.

---

## 1. Requirements

| # | Requirement | Notes |
|---|---|---|
| R1 | Pure Rust, high-efficiency chess engine | Edition 2024, `lto = "fat"`, `codegen-units = 1`; target 100M+ Perft NPS and strong multi-million NPS search |
| R2 | Standard UCI protocol | Compatible with CuteChess, `fastchess`, En Croissant, Arena, BanksiaGUI, Lichess bots |
| R3 | Tested at every stage | Unit tests, property tests, Perft, differential oracle, EPD tactical suites, deterministic `bench`, SPRT self-play |
| R4 | CI, coverage floors & mutation testing | GitHub Actions `ci.yml`, `mutants.yml`, `release.yml`, `coverage-floors.txt`, SVG badges under `github.com/harrowm/<repo>` |
| R5 | Clean-room, readable architecture | MIT OR Apache-2.0; modular, zero-allocation hot paths, well-documented invariants |
| R6 | Measurable strength progression | Every search and eval feature verified by SPRT Elo gain before staying in the engine |
| R7 | Multi-threaded & modern | Clean path from single-threaded HCE to Texel-tuned HCE, Lazy SMP, and optional NNUE |

---

## 2. Crate Strategy (crates.io vs. Custom)

We should leverage mature crates from crates.io wherever they add reliability or developer velocity
without compromising hot-path control or testability, while keeping performance-critical chess
internals clean and directly controllable.

### Core architectural choice: Custom Bitboard Core vs. `cozy-chess`

| Option | Approach | Pros | Cons |
|---|---|---|---|
| **Option A (Recommended)** | **Custom bitboard + magic movegen** in `src/board/`, using `shakmaty` as a **`dev-dependency` oracle** | 100% control over incremental Zobrist, pawn-hash, PSQT/NNUE accumulators, make/unmake undo stack, and staged movegen; zero external abstraction overhead; movegen itself is a crisp, 100%-verifiable Perft showcase | ~1,200–1,500 lines to write and verify in M1 |
| **Option B** | Depend on **`cozy-chess`** (mirroring how `apple2gs-rs` depends on `m65c816`) | Instant battle-tested ~200M+ NPS magic bitboard movegen + Chess960 support; faster path to search/eval | Copy-make only; incremental pawn-hash and NNUE accumulator updates require a wrapper diffing board states |

*This plan is written assuming **Option A** (with M1 dedicated to a rock-solid custom bitboard core
cross-checked against `shakmaty`), but switching to Option B collapses M1 into a thin wrapper and
moves straight to M2 if you prefer.*

### Proposed crates.io dependencies

| Crate | Scope | Purpose |
|---|---|---|
| `clap` (derive) | runtime (CLI) | Clean CLI parsing (`--uci`, `bench`, `perft`, `selfplay` flags, `--help` smoke tests in Release CI) |
| `thiserror` | runtime | Structured error types for FEN, UCI, and option parsing |
| `rand` + `rand_chacha` | runtime / build | Deterministic ChaCha PRNG for Zobrist keys (or compile-time `const` PRNG with zero runtime dep) |
| `shakmaty-syzygy` | optional feature (`syzygy`) | Syzygy 3–6 piece endgame tablebase probing in M8 |
| `rayon` | optional feature (`tuning`) | Parallel Texel tuning / dataset evaluation (Lazy SMP search itself uses `std::thread` for zero-overhead thread control) |
| `shakmaty` | `dev-dependencies` | Independent differential-testing oracle for legal move generation, Perft, FEN, and game-over states |
| `proptest` | `dev-dependencies` | Property-based testing of board invariants, make/unmake round-trips, Zobrist parity, and eval color symmetry |
| `criterion` | `dev-dependencies` | Statistical microbenchmarks for Perft, movegen, SEE, eval, and TT probes |

*(UCI protocol parsing is intentionally kept custom in `src/uci/`: UCI has ~12 simple whitespace-delimited
commands, so a ~250-line pure parser is cleaner, 100% coverable by `cargo-llvm-cov`, and handles
quirky GUI inputs cleanly.)*

---

## 3. Architecture

### Layering

```mermaid
flowchart TD
    BIN["src/bin/chess.rs (CLI & stdin/stdout loop)"]
    UCI["src/uci/ (UCI parser, formatter, options)"]
    ENG["src/engine/ (Search orchestration, time manager, bench, Lazy SMP)"]
    SRC["src/search/ (PVS, Quiescence, TT, move ordering, pruning, SEE)"]
    EVL["src/eval/ (PeSTO PST -> Tapered HCE -> optional NNUE)"]
    BRD["src/board/ (Bitboards, Magic attacks, Movegen, Zobrist, FEN, Position)"]

    BIN --> UCI
    BIN --> ENG
    UCI --> ENG
    UCI --> BRD
    ENG --> SRC
    ENG --> EVL
    ENG --> BRD
    SRC --> EVL
    SRC --> BRD
    EVL --> BRD
```

### Repository layout (matching `apple2gs-rs`)

```text
chess-rs/
├── Cargo.toml                  # Edition 2024, release LTO=fat, test opt-level=3
├── plan.md                     # This plan
├── README.md                   # Overview, badges, usage, strength history
├── CLAUDE.md                   # Agent/working agreements, commands, release checklist
├── LICENSE-MIT                 # Dual license
├── LICENSE-APACHE
├── rustfmt.toml                # max_width = 100
├── coverage-floors.txt         # Ratcheted per-module line coverage floors
├── .gitignore
├── .cargo/
│   └── mutants.toml            # cargo-mutants config & provably equivalent exclusions
├── .github/
│   ├── release-notes.md
│   └── workflows/
│       ├── ci.yml              # fmt, clippy, test, no-default-features, llvm-cov, SVG badges
│       ├── mutants.yml         # Sharded manual-dispatch mutation testing
│       └── release.yml         # 5-target release archives + smoke tests + SHA256SUMS
├── badges/                     # tests.svg, coverage.svg (updated by CI on main)
├── scripts/
│   ├── check_coverage.sh       # Enforces/raises coverage-floors.txt via cargo-llvm-cov
│   ├── make_badge.sh           # Generates shields.io-style SVGs (works on private repos)
│   └── fetch_tests.sh          # Downloads external EPD/Perft suites into testdata/
├── docs/
│   ├── decisions.md            # Numbered architectural decisions (D1, D2, ...)
│   ├── todo.md                 # Open tasks
│   └── benchmarks.md           # Perft NPS, bench nodes, and SPRT Elo history
├── testdata/                   # git-ignored: EPD tactical suites, Perft suites, books
├── benches/                    # Criterion microbenchmarks (perft, movegen, eval, tt)
├── tests/                      # Integration tests (perft, differential, tactical EPD, UCI)
└── src/
    ├── lib.rs                  # Public library API
    ├── bin/
    │   └── chess.rs            # Thin binary wrapper (CLI + UCI stdio loop)
    ├── board/
    │   ├── mod.rs              # Position state, make/unmake, legality, draws
    │   ├── bitboard.rs         # Bitboard(u64) newtype, bit ops, iterators, shifts
    │   ├── types.rs            # Square, File, Rank, Color, Piece, CastlingRights
    │   ├── moves.rs            # Move(u16) encoding, MoveList (stack-allocated [Move; 256])
    │   ├── attacks.rs          # Precomputed king/knight/pawn + Magic Bitboard sliders
    │   ├── movegen.rs          # Pseudo-legal & legal movegen (all / captures / evasions)
    │   ├── zobrist.rs          # 64-bit Zobrist & pawn-hash keys (deterministic const)
    │   └── fen.rs              # FEN parser/formatter + startpos
    ├── eval/
    │   ├── mod.rs              # Evaluator trait & tapered score (Mg/Eg packed i32)
    │   ├── pesto.rs            # M2 baseline: incremental PeSTO material + PSTs
    │   ├── hce.rs              # M6: mobility, pawn structure, king safety, outposts, scaling
    │   ├── pawn_table.rs       # Fixed-size pawn structure hash cache
    │   └── nnue.rs             # M8 (optional): quantized (768->N)x2->1 SCReLU network
    ├── search/
    │   ├── mod.rs              # Iterative deepening, aspiration windows, PVS, quiescence
    │   ├── tt.rs               # Lockless atomic transposition table (16 bytes/entry)
    │   ├── ordering.rs         # Staged move picker: TT, MVV-LVA/SEE, killers, history
    │   ├── see.rs              # Static Exchange Evaluation (swap algorithm on bitboards)
    │   ├── history.rs          # Butterfly, continuation/countermove, capture history tables
    │   └── params.rs           # Search constants & LMR reduction table (tunable)
    ├── engine/
    │   ├── mod.rs              # Engine controller, game history, Lazy SMP worker pool
    │   ├── time.rs             # Soft/hard time allocation & node-interval abort checks
    │   └── bench.rs            # Deterministic 40-position benchmark suite + node signature
    └── uci/
        ├── mod.rs              # Pure UCI state machine (reads commands, emits responses)
        ├── parser.rs           # Command parser (`position`, `go`, `setoption`, ...)
        └── options.rs          # Typed UCI option registry (`Hash`, `Threads`, `Move Overhead`)
```

### Key Technical Design Decisions

1. **Zero-Allocation Hot Path.**
   - `Move(u16)` packs `from` (6 bits), `to` (6 bits), and `flags` (4 bits: quiet, double push,
     castle K/Q, capture, en passant, 4 promotions, 4 promo-captures).
   - `MoveList` uses a fixed stack buffer `[Move; 256]` + `len: usize` (the theoretical maximum
     number of legal moves in a reachable chess position is 218). Zero `Vec` allocations during
     search or perft.
   - `StateInfo` undo records live on a pre-allocated stack array per thread, storing only
     irreversible state (castling rights, en passant square, halfmove clock, captured piece,
     Zobrist hash, pawn hash, incremental eval scores, checkers/pinned bitboards).

2. **Board & Magic Bitboards.**
   - `Position` stores `pieces: [Bitboard; 6]`, `colors: [Bitboard; 2]`, and a 64-byte mailbox
     `squares: [Option<Piece>; 64]` for O(1) piece-at-square lookups during capture handling and
     SEE.
   - Sliding attacks (rook, bishop, queen) use **plain/fixed-shift Magic Bitboards** initialized
     once via `LazyLock` (~800 KB lookup table, single multiply + shift + index).
   - Checkers and pinned pieces are computed via bitboard rays so legal move generation avoids
     make/unmake legality checks on almost all moves (except king moves, pinned pieces, and
     en passant).

3. **Packed Tapered Evaluation (`Score(i32)`).**
   - Middlegame (`mg: i16`) and Endgame (`eg: i16`) scores are packed into a single `i32`
     (`(eg << 16) + mg` using Stockfish-style SWAR packing), allowing both phases to be updated
     in a single integer add/subtract during `make_move` / `unmake_move`.
   - Phase `0..=24` interpolates smoothly between middlegame and endgame with zero floating point
     in the hot path.

4. **Lockless Transposition Table (`src/search/tt.rs`).**
   - 16 bytes per entry: `AtomicU64` key (XORed with data for torn-read protection across Lazy SMP
     threads) + `AtomicU64` packed payload (best move 16b, score 16b, static eval 16b, depth 8b,
     bound + age 8b).
   - Mate scores are normalized relative to root ply on store and restored on probe so mate-in-N
     scores remain exact across transpositions.
   - Replacement policy favors exact bounds, deeper entries, and current-search-generation entries.

5. **Search Architecture (`src/search/`).**
   - **Iterative Deepening + Aspiration Windows** starting at depth 4–5 with progressive widening.
   - **PVS (Principal Variation Search)** with full-window search on the first move and zero-window
     probes on later moves.
   - **Quiescence Search** resolving captures and queen promotions with stand-pat, delta pruning,
     and SEE < 0 capture pruning to eliminate horizon effects.
   - **Staged Move Ordering** (lazy sorting via partial selection sort so beta cutoffs skip sorting
     unsearched moves):
     1. TT hash move
     2. Winning / equal captures (`SEE >= 0`, ordered by MVV-LVA + capture history)
     3. Killer moves (2 per ply)
     4. Countermove heuristic
     5. Quiet moves ordered by butterfly + continuation history (with gravity dampening)
     6. Losing captures (`SEE < 0`)
   - **Selectivity** (added one-by-one in M4, each verified by SPRT):
     - Check extensions
     - Reverse Futility Pruning (RFP / static null move pruning)
     - Null Move Pruning (NMP, guarded against zugzwang when only pawns remain)
     - Razoring & Futility Pruning
     - Internal Iterative Reductions (IIR)
     - Late Move Reductions (LMR) with precomputed log-table adjustments for PV, improving,
       killers, and history score
     - Late Move Pruning (LMP)

6. **Pure, Testable UCI Layer (`src/uci/`).**
   - `UciHandler` operates on generic `Read`/`Write` (or message channels) rather than hardcoding
     `stdin`/`stdout`, so the entire UCI protocol—including `stop`, `isready`, `setoption`,
     `position ... moves ...`, and `go movetime/depth/nodes`—is deterministically unit-tested.

---

## 4. Milestones

Every milestone ends with:
1. `cargo fmt --all --check`
2. `cargo clippy --all-targets -- -D warnings`
3. `cargo test`
4. `./scripts/check_coverage.sh` (and `--raise` to ratchet floors up)

### M0: Project Setup, CI & Engineering Harness
- `Cargo.toml` (edition 2024, `MIT OR Apache-2.0`, `[profile.release]` with `lto = "fat"`,
  `codegen-units = 1`, `[profile.test]` with `opt-level = 3`, `[profile.dev]` with `opt-level = 1`).
- `rustfmt.toml`, `.gitignore`, `LICENSE-MIT`, `LICENSE-APACHE`, `CLAUDE.md`, `README.md`.
- `docs/decisions.md`, `docs/todo.md`, `docs/benchmarks.md`.
- `scripts/check_coverage.sh`, `scripts/make_badge.sh`, `scripts/fetch_tests.sh`.
- `coverage-floors.txt`, `.cargo/mutants.toml`, initial `badges/{tests,coverage}.svg`.
- `.github/workflows/{ci,mutants,release}.yml` + `.github/release-notes.md`.
- Minimal `src/lib.rs` and `src/bin/chess.rs` (`--help` / `--version` CLI skeleton).
- **Gate:** Local lint, test, and coverage scripts pass cleanly; once pushed to GitHub (on your
  go-ahead), CI goes green and updates badges.

### M1: Board Representation, Bitboards & Legal Move Generation
- `board/types.rs`, `board/bitboard.rs`, `board/moves.rs`, `board/zobrist.rs`, `board/fen.rs`.
- `board/attacks.rs`: precomputed pawn/knight/king masks + Magic Bitboard tables for sliders.
- `board/movegen.rs` & `board/mod.rs`: `Position`, `make_move`/`unmake_move`, legal move generation
  (all moves + captures-only for quiescence), check/pin detection, draw detection (50-move,
  insufficient material, repetition tracking).
- **Tests:**
  - Table-driven unit tests for every piece attack pattern, castling legality, en passant pin edge
    cases (horizontal rook pin on rank 4/5), promotions, FEN round-trips.
  - `proptest` verifying make/unmake restoration, incremental Zobrist == from-scratch Zobrist, and
    bitboard/mailbox consistency across random playouts.
  - Standard Perft suite: Startpos (d1–d6), Kiwipete (d1–d5), Endgame/EP/Castling/Promotion
    positions (d1–d5), plus 100+ tricky EPD Perft positions.
  - Differential test comparing our legal move sets and Perft against `shakmaty`.
  - Criterion benchmark for Perft & movegen.
- **Gate:** 100% exact Perft across all suites, 0 discrepancies vs. `shakmaty`, >100M Perft NPS in
  release build, coverage ≥97% across `src/board/`.

### M2: Baseline Search, PeSTO Evaluation & UCI Engine
- `eval/mod.rs` & `eval/pesto.rs`: incrementally updated PeSTO material + tapered piece-square
  tables (mirror symmetry verified by unit test: flipping colors negates score identically).
- `search/mod.rs`: iterative deepening, Negamax with alpha-beta, quiescence search (captures +
  promotions), PV collection, mate score distance (`mate in N`), node counter.
- `uci/{parser,options,mod}.rs` & `engine/{mod,bench}.rs`: full UCI protocol (`uci`, `isready`,
  `ucinewgame`, `position`, `go depth/nodes/movetime/infinite`, `stop`, `quit`, `d`, `perft`,
  `bench`).
- **Tests:**
  - Eval color-symmetry property test + incremental vs. scratch eval parity.
  - Mate-in-1, Mate-in-2, Mate-in-3, stalemate avoidance, threefold repetition avoidance tests.
  - Pure UCI integration tests (simulated stdin/stdout conversations).
  - Deterministic `bench` node-count smoke test.
- **Gate:** Engine plays full legal games over UCI without illegal moves or crashes, solves
  Mate-in-1/2/3 suites, reaches ~1900–2100 Elo baseline.

### M3: Transposition Table, SEE & Move Ordering
- `search/tt.rs`: lockless 16-byte TT, configurable via UCI `Hash` option, age/depth replacement,
  exact mate score adjustment.
- `search/see.rs`: Static Exchange Evaluation on bitboards (used for quiescence pruning and
  separating winning vs. losing captures).
- `search/history.rs` & `search/ordering.rs`: staged move picker (TT move -> winning captures ->
  killers -> countermove -> quiet history -> losing captures).
- PVS (Principal Variation Search) + Aspiration Windows.
- **Tests:**
  - TT unit tests (pack/unpack round-trip, mate score ply normalization, replacement policy).
  - Table-driven SEE test suite (x-ray batteries, pinned defenders, promotions).
  - WAC (Win At Chess) 300-position tactical test suite.
- **Gate:** ≥5x–10x node reduction on `bench` vs. M2, verified positive SPRT Elo gain in
  `fastchess` self-play, ≥85% solved on WAC at short time per move.

### M4: Modern Search Selectivity & Pruning
Add each technique **individually**, testing each with unit/regression tests and SPRT self-play
(reverting or retuning anything that does not gain Elo):
1. Check Extensions
2. Reverse Futility Pruning (RFP)
3. Null Move Pruning (NMP) + zugzwang guard
4. Internal Iterative Reductions (IIR)
5. Late Move Reductions (LMR) with precomputed table + PV/improving/history adjustments
6. Futility Pruning & Razoring
7. Late Move Pruning (LMP)
8. Continuation history & capture history refinements
- **Gate:** Every retained pruning/extension feature has a logged SPRT result in
  `docs/benchmarks.md`; significant depth and Elo jump (~2400–2600+ Elo).

### M5: Time Management, Robustness & UCI Polish
- `engine/time.rs`: soft/hard time limits from `wtime`/`btime`/`winc`/`binc`/`movestogo`,
  `Move Overhead` option, time extension on score drops / best-move instability, early stop when
  only one legal move exists.
- Responsive `stop` handling via `AtomicBool` checked every 2048 nodes.
- Edge cases: 50-move draw vs. checkmate on move 100, 3-fold repetition in game history vs. 2-fold
  inside search tree, underpromotions, UCI `ponder` support (optional).
- **Gate:** Zero timeouts, zero illegal moves, and zero crashes across 500+ ultrabullet (e.g.
  `2s+0.05s`) games in `fastchess`.

### M6: Rich Tapered HCE & Texel Tuning
- `eval/pawn_table.rs` & `eval/hce.rs`:
  - Pawn structure (isolated, doubled, backward, connected, phalanx, passed pawns by rank & king
    proximity), cached in pawn hash table.
  - Piece mobility (knight, bishop, rook, queen safe mobility squares).
  - King safety (pawn shield, open files near king, virtual attacker weight table).
  - Structural terms (bishop pair, rook on open/semi-open file & 7th rank, knight outposts,
    trapped pieces, endgame scaling for opposite-colored bishops / drawn endgames).
- Texel tuning harness (behind `tuning` feature flag): optimizes all evaluation weights against a
  quiet labeled position dataset using Adam / coordinate descent, minimizing sigmoid MSE.
- **Gate:** Color symmetry & incremental invariants pass; +150–300 Elo over M4 PeSTO baseline in
  SPRT matches.

### M7: Parallel Search (Lazy SMP)
- Multi-threaded Lazy SMP worker pool via `std::thread` controlled by UCI `Threads` option.
- Shared lockless `TranspositionTable` + per-thread `SearchWorker` state (own undo stack,
  killers, history, pawn cache, varied depth/aspiration offsets).
- Deterministic single-thread mode (`Threads = 1`) preserved for `bench` and CI tests.
- **Tests:** Concurrent stress tests at 4–8 threads, TT torn-read safety tests, `stop` latency
  under multi-threading.
- **Gate:** Clean multi-threaded games with no data races, clear NPS scaling and +50–100+ Elo at
  4 threads vs. 1 thread.

### M8: Advanced Strength (Optional NNUE & Tablebases)
- **Syzygy Tablebases** (behind `syzygy` feature flag using `shakmaty-syzygy` + UCI `SyzygyPath`
  option): WDL probing inside search and DTZ probing at root.
- **NNUE Evaluation** (optional, cleanly behind the `Evaluator` trait):
  - Compact `(768 -> 256)x2 -> 1` or `(768 -> 512)x2 -> 1` SCReLU architecture with quantized `i16`
    accumulators incrementally updated on `make_move`/`unmake_move`.
  - Weights embedded via `include_bytes!` (trained clean-room via Bullet or self-play datagen).
  - Auto-vectorized slice operations (verifying LLVM NEON on Apple Silicon & AVX2 on x86_64).
- **Gate:** Verified Elo jump via SPRT; all existing eval symmetry & incremental parity tests pass
  for NNUE.

### M9: Mutation Testing, Profiling & Release
- Full `cargo-mutants` sweep via `.github/workflows/mutants.yml`; add tests for any non-equivalent
  missed mutants and document provably equivalent mutants in `.cargo/mutants.toml`.
- Profiling hot paths (`samply` / `cargo-flamegraph` / `criterion`), verifying cache locality and
  branch predictability.
- Multi-platform release verification (`linux-x86_64`, `macos-arm64`, `macos-x86_64`,
  `windows-x86_64`, `windows-arm64`) via `.github/workflows/release.yml` with `--help` and `bench`
  smoke tests.

---

## 5. Testing & Verification Strategy

| Layer | Technique | When It Runs |
|---|---|---|
| **Module correctness** | Unit tests per file (`bitboard`, `attacks`, `fen`, `see`, `tt`, `eval`, `time`, `uci`) | Every commit & CI |
| **Invariants** | `proptest` (make/unmake, Zobrist parity, eval symmetry, mailbox == bitboards) | Every commit & CI |
| **Move generation** | Standard Perft suite + differential comparison vs. `shakmaty` | Every commit & CI (deep Perft locally) |
| **Tactics & mates** | Mate-in-1/2/3/4, Bratko-Kopec, WAC EPD suites | CI (fast subset) & local (full) |
| **Regression & determinism** | `chess bench` fixed-depth node count & bestmove signature | Every commit, CI & Release smoke test |
| **Coverage** | `cargo-llvm-cov` + `./scripts/check_coverage.sh` against `coverage-floors.txt` | Every commit & CI |
| **Mutation testing** | `cargo-mutants` (20-shard GitHub workflow + local per-file runs) | Before milestones / releases |
| **Performance** | `criterion` microbenchmarks (`perft`, `movegen`, `eval`, `see`, `tt`) | Local & pre-merge |
| **Playing strength** | SPRT self-play & gauntlets via `fastchess` / `cutechess-cli` | Every search/eval change (M3+) |

---

## 6. CI, Coverage & Releases

Mirrors `apple2gs-rs/.github/workflows/`:

1. **`ci.yml`** (on push to `main`, PRs, `workflow_dispatch`):
   - `lint`: `cargo fmt --all --check` and `cargo clippy --all-targets -- -D warnings`.
   - `test`: `cargo test --no-fail-fast`, summary written to `$GITHUB_STEP_SUMMARY`, verifies
     `cargo build --no-default-features` and `chess bench` smoke test, updates `badges/tests.svg`
     on `main`.
   - `coverage`: `cargo llvm-cov --no-report --no-fail-fast`, checks `./scripts/check_coverage.sh`
     against `coverage-floors.txt`, updates `badges/coverage.svg` on `main`.
   - *(Bonus over `apple2gs-rs`: no Linux window/audio apt packages needed unless an optional GUI is
     added later, so CI runs fast!)*
2. **`mutants.yml`** (manual `workflow_dispatch`):
   - 20-shard round-robin `cargo-mutants` run with progress reporting and summary table; fails if
     any mutant is missed.
3. **`release.yml`** (on `v*` tag push or manual `workflow_dispatch`):
   - Builds and packages 5 targets (`linux-x86_64`, `macos-arm64`, `macos-x86_64`, `windows-x86_64`,
     `windows-arm64`), runs `--help` + `bench` smoke tests on native runners, generates
     `SHA256SUMS.txt`, and publishes a GitHub Release via `gh release create`.

---

## 7. Risks & Mitigations

| Risk | Mitigation |
|---|---|
| Subtle legal move bugs (en passant discovered check, castling rights lost on rook capture, promotion) | Perft edge-case suite + `shakmaty` differential oracle + `proptest` in M1 before writing any search code |
| Adding search heuristics that silently lose Elo | Strict rule in M4+: test one feature at a time with SPRT self-play; log results in `docs/benchmarks.md` |
| Lockless TT bugs or races under Lazy SMP | XOR key-verification + deterministic `Threads=1` baseline + multi-thread stress tests before enabling multi-threading |
| Time forfeits in fast time controls | Dedicated `Move Overhead`, hard node-check abort interval (every 2048 nodes), 500-game ultrabullet test in M5 |
| Coverage drag from untestable I/O or search heuristics | Keep UCI/engine I/O behind traits (`Read`/`Write`), exclude only thin `src/bin/chess.rs` from coverage like `apple2gs-rs` |
| Mutation testing runtime on heavy search tests | Keep unit tests fast (milliseconds) and mark slow deep-Perft/long-search tests `#[ignore]` so `cargo-mutants` stays snappy |

---

## 8. Locked-in Decisions (recorded in `docs/decisions.md`)

1. **Engine & crate name:** `chess-rs` (public GitHub repo `https://github.com/harrowm/chess-rs`,
   binary `chess-rs`, UCI `id name chess-rs <version>`).
2. **Board & movegen core:** **Option A** — custom bitboard + Magic Bitboard core in `src/board/`,
   verified against `shakmaty` as a `dev-dependency` differential oracle.
3. **Licence:** Dual `MIT OR Apache-2.0` (clean-room, matching `apple2gs-rs`).
4. **Interface:** Pure UCI CLI engine (zero GUI/window dependencies; plugs into En Croissant,
   CuteChess, `fastchess`, BanksiaGUI, Lichess).
5. **Strength roadmap:** PeSTO (M2) -> TT/SEE/PVS (M3) -> SPRT-verified pruning (M4) -> Time
   management (M5) -> Tapered HCE + Texel tuning (M6) -> Lazy SMP (M7) -> NNUE & Syzygy (M8) ->
   Mutation sweep, profiling & release (M9).
6. **GitHub repository:** Public (`https://github.com/harrowm/chess-rs`), tested and pushed at the
   end of every milestone.
