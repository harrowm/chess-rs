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
- **D19 — Portable Auto-Vectorized `i16->i32` SCReLU, Lazy Accumulators, Tuned Lazy SMP & Gen-2
  8-Output-Bucket NNUE:**
  1. Kept `#![forbid(unsafe_code)]` and zero CPU-architecture lock-in while replacing `i64` SCReLU
     widening with 64-byte-aligned `i16 -> i32` `screlu_dot_i16` (`|w| <= 127` guarantees no `i16`
     or `i32` overflow across 256 neurons) + single-pass fused `apply_move_from` (`sub1_add1` /
     `sub2_add1` / `sub2_add2`) + lazy deferred `NnueMoveDelta` evaluation and QSearch TT static-eval
     reuse. Verified LLVM emits 4x-unrolled ARM64 NEON `smax.8h`/`smin.8h`/`mul.8h`/`smlal.4s`/
     `smlal2.4s`, lifting `bench 11` from `2.11M` to **`2.82M NPS` (+33.6%)** with bit-for-bit
     identical node counts.
  2. Added Stockfish-style Lazy SMP helper depth-skip and aspiration window diversity in
     `src/search/mod.rs` and `src/search/smp.rs` (`+161.2 Elo` 4-CPU vs 1-CPU H2H).
  3. Upgraded NNUE to **8 material-count output buckets** (`(768->256)x2->8`, `CNUE` v2 with
     backward-compatible v1 loading, `401,946` bytes), switched `datagen` to NNUE self-play, and
     generated 60,000 Gen-2 NNUE games (`1,594,496` quiet samples at `nodes=4000`). Training on all
     **3,171,041** combined Gen-1 + Gen-2 samples (`35` epochs, `92.6s`, `blend=0.70`) beat NNUE
     v1.1 by **`+147.2 Elo` H2H** (`+31 =22 -7`, 60g), cut `bench 10` nodes by another `-15.6%`
     (`914,377` nodes in `0.392s`), lifted 1-CPU to **~2970–2990**, and lifted 4-CPU to
     **~3075–3090 Stockfish 19 `UCI_Elo`** (`3100: 44.4%`, `3190: 36.1%`).
- **D20 — Stage 5 Horizontally-Mirrored 4-King-Bucket Factorized NNUE (`CNUE` v3) + AVX2 Training
  Workflow:** Upgraded NNUE input representation to `4` mirrored king buckets (`a1..b2`, `c1..d2`,
  `a3..d4`, `a5..d8`, mirroring piece files horizontally whenever the perspective king is on
  `e..=h`) with per-perspective lazy valid-flag accumulator updates in `Searcher` (only refreshing
  the moving side's perspective when its king crosses a bucket/mirror boundary) and bumped output
  quantization `QB = 64 -> 128` (halving rounding error while keeping `|w| <= 127` for overflow-free
  NEON `smlal` / AVX2 `vpmaddwd`). Fishtest A/B rejected unfactorized `HL = 512` (`-114 Elo` due to
  overfitting + 25% NPS drop) and selected **factorized `HL = 256`** (`W_eff = ft_shared + ft_bucket`,
  folded at quantization time for zero runtime cost, unseen-game block validation, `lr = 0.0005`
  to account for the 2x factorized Adam step). Trained on **4,771,622** quiet samples (adding 60k
  Gen-3 king-bucket NNUE games), it beats `v0.1.0` by **`+52.5 Elo` H2H** (`+33 =26 -21`, 80g),
  cuts `bench 11` nodes by `-5.1%` (`1,740,564` in `0.675s`), and lifts **1-CPU** to **~3070–3100**
  (`2950: 52.5%`, **`3100: 55.0%`**, **`3190: 40.0%`**). Added `.github/workflows/train-nnue.yml`
  for manual 4-shard x86-64 AVX2 datagen and training on GitHub Actions.
