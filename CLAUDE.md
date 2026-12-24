# chess-rs: Agent & Engineering Rules

Clean-room, headless UCI chess engine written in pure safe Rust (`#![forbid(unsafe_code)]`),
dual-licensed `MIT OR Apache-2.0`.

- Architecture & milestone history: `plan.md`
- Numbered design decisions: `docs/decisions.md` (D1..D16+)
- Perft, `bench`, H2H, and Stockfish 19 Elo log: `docs/benchmarks.md`

## Architecture & Layering

`bin (src/bin/chess-rs.rs)` -> `uci` -> `engine` -> `search` -> `eval` -> `board`

- Lower layers never import upper layers.
- Core library uses `#![forbid(unsafe_code)]` and minimal runtime dependencies (`clap`, `thiserror`).
- **`shakmaty` is strictly a `[dev-dependencies]` differential test oracle** — never add GPL-3.0
  crates to `[dependencies]` so `MIT OR Apache-2.0` stays clean.
- Current search: Alpha-Beta PVS, lockless 16-byte XOR TT, SEE, staged move ordering (TT,
  MVV-LVA/SEE, killers, countermove, butterfly + 1-ply/2-ply/4-ply continuation history, capture
  history with malus), persistent cross-move `HistoryTables` & `HceEvaluator` on `Engine`,
  multi-factor static-eval correction history (`pawn_corr` + White/Black `non_pawn_corr` + 1-ply
  `cont_corr` in `pvs` and `quiescence`), clock-neutral root node-share time management
  (`Node-TM`), FIDE legal-en-passant Zobrist hashing, per-line-capped Single & Double Singular
  Extensions + Multi-Cut, ProbCut, RFP, razoring, NMP, IIR, LMR, LMP, history leaf pruning,
  futility & quiet/capture SEE pruning, Lazy SMP (`Threads = 1..64`).
- Current eval: Embedded quantized perspective `(8x768->256)x2->8` SCReLU NNUE (`src/eval/nnue.rs`,
  `src/eval/nnue_default.cnue`, 8 mirrored king buckets × 8 material output buckets, `QB = 128`,
  `UseNNUE = true` by default) with per-perspective lazy deferred incremental accumulators in
  `Searcher`, portable `i16->i32` auto-vectorized SCReLU (`smlal` / `vpmaddwd`), pure-Rust
  zero-alloc parallel factorized AdamW trainer (`src/eval/nnue_train.rs`, `chess-rs train-nnue`),
  NNUE-powered self-play datagen (`src/engine/datagen.rs`), 20-runner x86-64 AVX2 GitHub Actions
  training workflow (`.github/workflows/train-nnue.yml`), plus selectable jointly 818-param
  Texel-tuned Tapered HCE (`src/eval/hce.rs`, `UseNNUE = false`), standard Polyglot `.bin`
  opening books (`OwnBook` / `BookFile`), and elementary endgame WDL oracle.

## Verification & Quality Gates

Run before every commit (never pipe a gate command through `tail` — it hides the exit code):

```sh
cargo fmt --all --check
cargo clippy --all-targets -- -D warnings
REQUIRE_TEST_DATA=1 cargo test --no-fail-fast
cargo llvm-cov --no-report --no-fail-fast && ./scripts/check_coverage.sh
./scripts/check_coverage.sh --raise   # only AFTER check_coverage.sh passes cleanly
cargo build --release && ./target/release/chess-rs bench 10
```

## Strength & Tuning Workflow

- **Preferred: Parallel GitHub Actions Pentanomial SPRT (`.github/workflows/sprt-test.yml`)** —
  use the 18-runner AVX2 workflow instead of long local Mac runs so 2,000–3,000 UHO games finish
  in ~5–15 minutes without tying up local CPU or cluttering `main`:
  ```sh
  git checkout -b exp/sprt && git commit -am "exp: <feature>"
  git push -f origin exp/sprt
  gh workflow run sprt-test.yml -f new_ref=exp/sprt -f base_ref=main -f total_games=2000 -f tc=4+0.04 -f shards=18
  # Standard STC confirmation (8+0.08s, 3000 games):
  gh workflow run sprt-test.yml -f new_ref=exp/sprt -f base_ref=main -f total_games=3000 -f tc=8+0.08 -f shards=18
  ```
  Merge to `main` only when the aggregated pentanomial Elo / LLR passes; otherwise revert/discard
  `exp/sprt` (reuse the single `exp/sprt` scratch branch so old experiment branches never pile up).
- **CCRL Blitz Calibration (`.github/workflows/calibrate-elo.yml`):** Run 3,000 disjoint UHO games
  (`8+0.08s`, `1T`, `16MB`, `shards=18` to leave 2 slots free out of the 20-runner plan cap)
  against a CCRL-anchored Stash tag (`v34.0 ~3326`, `v35.0 ~3356`, `v36.0 ~3390`).
- **Local `fastchess` SPRT (`scripts/sprt.sh`):** Use for quick sanity checks or offline testing:
  ```sh
  ./scripts/fetch_uho.sh                                          # one-time 2.63M UHO openings
  ./tools/fastchess/fastchess --compliance ./target/release/chess-rs
  ./scripts/sprt.sh stc ./target/release/chess-rs /path/to/base   # tc=8+0.08 SPRT [0, 10]
  ./scripts/sprt.sh ltc ./target/release/chess-rs /path/to/base   # tc=40+0.4 SPRT [0, 5]
  ./scripts/sprt.sh nonreg ./target/release/chess-rs /path/to/base # simplification [-10, 0]
  ```
  Revert changes that fail SPRT (`H0`).
- **Large-Scale NNUE Training (GitHub Actions CPU datagen + Kaggle GPU training):**
  - Generate shards with 20-runner `.github/workflows/train-nnue.yml` (`skip_train=true` for datagen-only).
  - Pack shards and train on Kaggle's free NVIDIA P100/T4 GPUs via `kaggle/bullet/` (`jw1912/bullet`
    CUDA trainer + `kaggle/pack_bullet.py` + `kaggle/chess-rs-bullet-gpu.ipynb`, recommended for
    100M–1B+ positions) or `kaggle/train_nnue_gpu.py` (PyTorch + C99 decoder); both export drop-in
    `CNUE` v3 (`nnue_default.cnue`).
  - Local CPU pipeline (shared across Texel HCE tuning and small NNUE runs):
  ```sh
  ./target/release/chess-rs datagen --output testdata/selfplay.txt --games 16000 --threads 8
  ./target/release/chess-rs tune --dataset testdata/selfplay.txt --joint --epochs 600 --threads 8
  ./target/release/chess-rs train-nnue --dataset testdata/selfplay.txt --output src/eval/nnue_default.cnue --epochs 25 --threads 8 --blend-pct 70 --lr-e4 5
  ```
- External tools (`tools/fastchess`, `tools/stash`) and test data (`testdata/gm2001.bin`, `testdata/UHO_Lichess_4852_v1.epd`, self-play datasets) are git-ignored.

## Repository Conventions

- Always run `git pull --rebase origin main` before `git push origin main` (CI auto-commits
  updated SVG badges on `main`).
- Document non-trivial design decisions in `docs/decisions.md` and benchmark/Elo changes in
  `docs/benchmarks.md`.
- Module doc comment on every source file. Readability over cleverness.
- Coverage floors in `coverage-floors.txt` only ratchet upward unless code is deliberately removed.
  Add deterministic unit tests for edge/terminal branches so CI coverage never flaps.
- Mutation testing (`cargo-mutants`): add tests for missed mutants; exclude in `.cargo/mutants.toml`
  only when provably equivalent, with exact `file:line:col` and rationale.
