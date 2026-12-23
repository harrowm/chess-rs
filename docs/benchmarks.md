# Benchmarks & Strength Progression (`chess-rs`)

All single-threaded `bench` numbers are measured with `Threads = 1` in `--release` builds
(`lto = "fat"`, `codegen-units = 1`, `#![forbid(unsafe_code)]`).

## Perft Performance

| Milestone | Position | Depth | Nodes | Time | NPS |
|---|---|---|---|---|---|
| M1 | Startpos | 6 | 119,060,324 | 0.274s | 435.1M |
| M1 | Kiwipete | 5 | 193,690,690 | 0.381s | 508.2M |

## Deterministic `bench` & SPRT Elo Log

| Milestone | Feature / Change | `bench` Nodes | `bench` NPS | SPRT / Test Result |
|---|---|---|---|---|
| M2 | Baseline alpha-beta + QSearch + PeSTO (depth 5) | 5,277,823 | 11.3M | Solves M1/M2/M3 puzzles; legal UCI self-play |
| M3 | Lockless TT + SEE + PVS + Aspiration + Killers/History (depth 5 / 6) | 680,218 / 2,142,791 | 5.1M | **7.76x** node reduction vs. M2; >=85% WAC solved |
| M4 | Check Ext + RFP + Razoring + NMP + IIR + LMR + LMP + Futility + SEE Pruning (d5/d6/d8) | 50,940 / 98,096 / 353,473 | 0.9M* | **21.8x** d6 reduction vs. M3; beats M3 in equal-node match |
| M5 | Adaptive `TimeManager` + 50-move mate precedence + 2/3-fold repetition (d8) | 337,733 | 1.74M | Zero flags across ultrabullet clock stress suite; <25ms `stop` |
| M6 | Full Tapered HCE (`PawnTable` + mobility + king safety + outposts + OCB scaling) + Texel tuner (d8) | 375,321 | 1.72M | 100% symmetric; beats PeSTO in equal-node match |
| M7 | Lazy SMP multi-threaded search (`Threads = 1..64`, lockless shared TT) | Kiwipete d12 (1T, 151ms) -> d13 (4T, 75ms) | ~4.0M+ (1T) | Verified 4T scaling & concurrency safety |
| M8 | Quantized `(768->64)x2->1` SCReLU NNUE + `EndgameTablebase` WDL + `OpeningBook` | Bit-for-bit incremental accumulator parity | 99.2% NNUE cov | Verified symmetry, `CNUE` round-trip, UCI `UseNNUE`/`EvalFile`/`SyzygyPath` |
| M9 | Mutation testing (`cargo-mutants`) + deterministic CI coverage hardening + release smoke tests | 375,321 (d8) | 1.72M | 0 missed non-equivalent mutants on tested core; CI coverage flaps eliminated |
| Post-M9 | Endgame conversion HCE (Tarrasch rook, passer dynamics, smooth mop-up, structural pawnless scaling, smooth 50-move decay) | 1,186,345 (d10) | 3.03M | **~2795–2800 Stockfish 19 `UCI_Elo`** (up from ~2720–2750 baseline; see gauntlet below) |
| Stage 1A | 1-ply & 2-ply Continuation History + Capture History Malus + Quiet SEE Pruning + TT-Adjusted Eval | 1,096,188 (d10, -7.4%) | 2.51M | **+35 Elo H2H** vs. `75eb034` (`+14=16-10`); **~2860–2870 SF 19 `UCI_Elo`** (`2800: +11=4-5`) |
| Stage 1B | Per-line-capped Singular Extensions + Multi-Cut + ProbCut + History Leaf Pruning | 1,219,523 (d10) | 2.49M | **+44 Elo H2H** vs. Stage 1A (`+12=21-7`); SF 19: `2800: +7=6-7` (50%), `2950: +3=6-11` (30%) |
| Stage 1C | Persistent `HistoryTables`/`HceEvaluator` + Pawn-Structure Correction History (`CorrHist`) | 1,339,115 (d10) | 2.37M | **+44 Elo H2H** vs. Stage 1B (`+16=13-11`); **~2865 SF 19 `UCI_Elo`** (`2800: 57.5%`, `2950: 40.0%`, `3100: 20.0%`) |
| Stage 2 | Multi-threaded `datagen` (1,740 samples/s) + parallel `tune` CLI (`286k` samples, 18s/run) | 1,339,115 (d10) | 2.37M | 47-param scalar Texel on frozen PeSTO PSTs tested ~2785–2806 vs SF 19; kept proven ~2865 defaults (D16) |
| Stage 2A | Joint 818-param L2-regularized Adam Texel tune (PST + HCE jointly on 16k decorrelated games / 185k samples) | 1,169,695 (d10, -12.7%) | 2.16M | **+35 Elo H2H** vs. Stage 1C (`+13=18-9`); **~2900 SF 19 `UCI_Elo`** (`2800: 57.5%`, `2950: 45.0%`, `3100: 25.0%`) |
| Stage 3 | Embedded `(768->256)x2->1` SCReLU NNUE (`nnue_default.cnue`, 385 KB) + zero-alloc per-ply incremental accumulators + pure-Rust AdamW trainer (1.58M quiet samples, 40 epochs, `blend=0.70`) | 1,083,783 (d10, -7.4%) | 2.57M *(2.81M d11)* | **+64.5 Elo H2H** vs. Stage 2A HCE (`+54=34-32`, 120g); **+29–34% NPS** via portable `i16->i32` auto-vectorized SCReLU (`smlal`) + single-pass fused accumulator updates |

## Stockfish 19 `UCI_Elo` Gauntlet (Single-Threaded, 64 MB Hash, No Book, `3s + 0.04s`)

| Build | vs. SF 2600 | vs. SF 2800 | vs. SF 2950 | vs. SF 3100 | Estimated Elo |
|---|---|---|---|---|---|
| Baseline (`108b814`) | `+9 =0 -3` (75.0%, ~2791) | `+5 =0 -7` (41.7%, ~2742) | `+1 =2 -9` (16.7%, ~2670) | — | **~2720–2750** |
| Endgame conversion (`75eb034`, 60g) | `+15 =0 -5` (75.0%, ~2791) | `+8 =3 -9` (47.5%, ~2783) | `+4 =5 -11` (32.5%, ~2823) | — | **~2795–2800** |
| Stage 1A search (`c134318`, 40g) | — | `+11 =4 -5` (65.0%, ~2908) | `+4 =5 -11` (32.5%, ~2823) | — | **~2860–2870** |
| Stage 1B search (`fb310ad`, 40g) | — | `+7 =6 -7` (50.0%, ~2800) | `+3 =6 -11` (30.0%, ~2803) | — | **~2800–2870** |
| Stage 1C Phase 1 complete (`f985026`, 60g) | — | `+10 =3 -7` (57.5%, ~2853) | `+6 =4 -10` (40.0%, ~2880) | `+2 =4 -14` (20.0%, ~2859) | **~2865** |
| Stage 2A Joint 818-param Adam Texel HCE (60g) | — | `+8 =7 -5` (57.5%, ~2853) | `+8 =2 -10` (45.0%, ~2915) | `+4 =2 -14` (25.0%, ~2909) | **~2900** |
| **Stage 3 Embedded `(768->256)x2->1` NNUE v1.1 (60g / 120g)** | — | **`+8 =5 -7` (52.5%) / `+13 =11 -16` (46.3%)** | **`+7 =6 -7` (50.0%) / `+13 =10 -17` (45.0%)** | **`+2 =5 -13` (22.5%) / `+3 =10 -27` (20.0%)** | **~2900–2950** *(+64.5 H2H vs Stage 2A HCE)* |
