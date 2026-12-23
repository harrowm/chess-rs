# Architectural Decisions (`chess-rs`)

Numbered log of design decisions and their rationale.

- **D1 — Crate, binary & repository name:** Crate `chess-rs` (library `chess_rs`), binary
  `chess-rs`, public GitHub repository `https://github.com/harrowm/chess-rs`. Avoids shadowing any
  system command while keeping naming consistent with `apple2gs-rs`.
- **D2 — Custom bitboard core (Option A):** Implement custom 64-bit bitboards, Magic Bitboards,
  compact `Move(u16)`, and incremental Zobrist/eval state in `src/board/`, cross-checked against
  `shakmaty` as a `dev-dependency` differential oracle (when fetched) plus exhaustive Perft and
  `proptest` suites. Gives direct control over zero-allocation undo stacks, pawn-hash updates,
  and NNUE accumulators.
- **D3 — Licence:** Clean-room implementation dual-licensed `MIT OR Apache-2.0`, matching
  `apple2gs-rs`.
- **D4 — Pure UCI CLI interface:** No GUI/window dependencies (`eframe`/`egui`). Speaking standard
  UCI lets the engine plug straight into CuteChess, En Croissant, `fastchess`, BanksiaGUI, and
  Lichess while keeping CI builds fast and dependency-light.
- **D5 — Safe Rust core by default:** `#![forbid(unsafe_code)]` at the crate root. Any future
  `unsafe` (e.g., explicit SIMD intrinsics or prefetch) would require a clear benchmark gain,
  strict isolation, and Miri/audit verification.
- **D6 — Edition 2024 & MSRV 1.96:** Matches `apple2gs-rs` (`edition = "2024"`,
  `rust-version = "1.96"`), with `[profile.release]` `lto = "fat"`, `codegen-units = 1`,
  `[profile.test]` `opt-level = 3`, and `[profile.dev]` `opt-level = 1` so Perft and search tests
  run rapidly.
- **D7 — Built-in SPRT self-play runner:** Because external `fastchess` / `cutechess-cli` may not
  be installed on every machine, `chess-rs` includes an internal SPRT match harness (used in M3+)
  so search and eval changes can be statistically verified offline while still remaining 100% UCI
  compatible with external tournament managers.
- **D8 — Tactical pruning safeguards (M4):** Never apply LMP, Futility, or SEE pruning to moves
  that give check; never apply IIR while in check (so check extensions are never cancelled); limit
  Razoring to depth 1. Prevents horizon blindness on queen sacrifices and quiet checkmates while
  achieving >20x node reduction at depth 6.
- **D9 — Lazy SMP TT generation & coverage scaling (M7):** Only the main thread increments the
  shared TT generation counter (`tt.new_search()`) so Lazy SMP helper threads share a single
  generation without invalidating each other's entries. Multi-core wall-clock NPS scaling is
  asserted under `#[cfg(not(coverage))]` because `cargo-llvm-cov` global profile counters cause
  cross-thread cache-line contention.
- **D10 — HCE default + selectable quantized NNUE (`UseNNUE`/`EvalFile`) (M8):** Keep tuned HCE as
  the default evaluator for zero-setup strength while providing a complete quantized perspective
  `(768->64)x2->1` SCReLU NNUE with incremental accumulators and portable `CNUE` binary loading via
  UCI `UseNNUE`/`EvalFile`, plus an endgame `Tablebase` WDL interface (`SyzygyPath`) and binary
  `OpeningBook` reader.
- **D11 — Standard Polyglot `.bin` opening books:** Implement the official 781-key `Random64`
  Polyglot Zobrist hash (verified against all 9 canonical test vectors) and Polyglot move codec
  (including king-to-rook castling), wired into UCI `OwnBook`/`BookFile` with weighted random
  selection and silent `UCI_Chess960` handling. Downloaded `.bin` books stay git-ignored in
  `testdata/` via `scripts/fetch_book.sh`.
- **D12 — Endgame conversion evaluation:** Add Tarrasch's rook-behind-passer, unblocked/connected
  passed pawn bonuses, structural pawnless leading-side drawishness scaling (`npm_lead < 400`),
  smoothly ramped mop-up king-to-edge drive (200..400cp), and smooth linear 50-move urgency decay
  after ply 20 (`(220 - hmc) / 200`). Avoiding hard score cliffs proved essential for RFP,
  aspiration windows, and Stockfish 19 gauntlet performance (~2795–2800 Elo vs. ~2720–2750 base).
- **D13 — Stage 1A Search (Continuation & Capture History, Quiet SEE, TT-Adjusted Eval):** Add a
  576 KB heap-allocated `(color, piece, to) -> (piece, to)` continuation history table covering
  both 1-ply countermove and 2-ply followup history (disjoint color halves), capture history
  malus on all failed captures, main-search quiet SEE pruning (`-20 * d^2`), and TT-bound-refined
  static evaluation. Cut `bench 10` nodes by 7.4%, gained +35 Elo H2H over `75eb034`, and lifted
  Stockfish 19 gauntlet performance to ~2860–2870 Elo (`2800: +11 =4 -5`).
- **D14 — Stage 1B Search (Singular Extensions, Multi-Cut, ProbCut, History Leaf Pruning):** Add
  ProbCut (`depth >= 5`, `+200cp` margin), shallow history leaf pruning (`depth <= 3`,
  `combined_hist < -2048 * d`), and per-line-capped Singular Extensions (`depth >= 8`,
  `3 * depth` margin, max 2 cumulative SEs per line) with Multi-Cut. Keeping full move/node
  pruning enabled inside singular verification searches and capping per-line SE depth turned an
  initial -52 Elo tree explosion into a **+43.7 Elo H2H** gain (`+12 =21 -7`) over Stage 1A.
- **D15 — Stage 1C Search (Persistent History & Pawn Correction History `CorrHist`):** Keep
  `HistoryTables` and `HceEvaluator` persistent on `Engine` (aged between moves, cleared on
  `ucinewgame`, zero per-move 576 KB allocation) and add a 64 KB `[2][16384]` pawn-hash static-eval
  correction history table (`±128 cp` cap, depth-weighted EMA) applied before RFP/razoring/NMP/
  futility/ProbCut. Dropped NMP verification and sharper LMR after A/B testing showed -26 Elo.
  Stage 1C gained **+43.7 Elo H2H** over Stage 1B (`+16 =13 -11`) and converged tightly at
  **~2865 Stockfish 19 `UCI_Elo`** across 60 games (`2800: 57.5%`, `2950: 40.0%`, `3100: 20.0%`).
- **D16 — Stage 2 Self-Play Datagen & Parallel Texel Infrastructure:** Added multi-threaded
  `chess-rs datagen` (zero dependencies, ~1,740 quiet `FEN | score_cp | wdl` samples/sec on 8
  cores — reusable for both Texel tuning and NNUE training) and parallel `chess-rs tune`. A/B
  testing on 286,362 self-play samples showed that tuning only the 47 scalar HCE weights on top of
  frozen PeSTO PSTs lowers MSE (-3.5% to -5.2%) yet regresses vs. Stockfish 19 (~2785–2806 vs.
  ~2865) due to PeSTO PST / HCE feature overlap and eval-scale shift. Per Fishtest discipline,
  kept the proven ~2865 Stage 1C weights as defaults until full joint PST+HCE Adam tuning or NNUE
  training is run.
- **D17 — Stage 2A Joint 818-Parameter PST+HCE Analytical Adam Texel Tuning:** Unfroze all 768
  MG/EG piece-square table weights into `HceWeights` (`src/eval/hce_tables.rs`), implemented a
  verified sparse linear trace extractor (`HceTrace`) and parallel L2-regularized analytical Adam
  optimizer (`tune_joint_adam`, 600 epochs in 3.34s on 8 cores, `L2 = 2e-7`), and generated 16,000
  decorrelated self-play games (`--max-per-game 12` → 185,440 samples). Jointly tuning PST + HCE
  eliminated PeSTO overlap inversions and scale drift, cut `bench 10` nodes by 12.7%, beat Stage
  1C `+13 =18 -9` (**+35 Elo H2H**), and lifted single-threaded Stockfish 19 strength to
  **~2900 Elo** (`2800: 57.5%`, `2950: 45.0%`, `3100: 25.0%`).
- **D18 — Stage 3 Embedded `(768 -> 256)x2 -> 1` SCReLU NNUE + Pure-Rust AdamW Trainer:** Widened
  the quantized perspective NNUE from `HL = 64` to `HL = 256` (`394,762` bytes `CNUE` v1), wired a
  zero-allocation per-ply `Vec<Accumulator>` stack directly into `Searcher` (incrementally updating
  only on unpruned moves, running `bench 10` at **1.77M NPS** in pure safe Rust), added matching
  50-move urgency decay (`hmc > 20`), and implemented a zero-dependency multi-threaded AdamW
  trainer (`src/eval/nnue_train.rs`, `chess-rs train-nnue`, ~0.95s/epoch across 1.58M quiet samples
  on 8 cores). Exact Elo sigmoid calibration (`SIGMOID_SCALE_CP = 400 / ln(10)` so `RAW_TO_LOGIT =
  ln(10)`) proved essential to keep NNUE centipawn scale aligned 1:1 with alpha-beta pruning
  margins (+307 Elo turnaround vs. uncalibrated `exp(-cp/400)`). Fishtest A/B selected the
  40-epoch `blend=0.70` network (`v1.1`, `val_mse=0.012762`, rejecting overfit 60-epoch `v1.2` and
  narrowly edging 35-epoch `blend=0.80` `v1.3`): it beats Stage 2A HCE by **+64.5 Elo** over 120
  games (`+54 =34 -32`, 59.2%), cuts `bench 10` nodes by `-7.4%` (`1,083,783`), and is embedded via
  `include_bytes!("nnue_default.cnue")` as the default evaluator (`UseNNUE = true`, with HCE still
  selectable via `UseNNUE = false`).
