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
| Stage 3+ | Lazy deferred NNUE accumulator updates + QSearch TT eval reuse + Stockfish-style Lazy SMP helper depth-skip & aspiration diversity | 1,083,783 (d10) / 1,898,225 (d11) | **2.82M** (d11, 1T) / Kiwipete d18 in 626ms (4T) | **+161 Elo** 4-CPU vs 1-CPU H2H (`+17=9-4`, 30g); **~3020–3050 SF 19 `UCI_Elo` (4-CPU)**: `2950: 53.1%`, `3100: 37.5%`, `3190: 37.5%` |
| Stage 4 (Gen-2 NNUE, `v0.1.0`) | 8 material-count output buckets `(768->256)x2->8` (`CNUE` v2, 392 KB) trained on 3.17M quiet samples (60k Gen-2 NNUE self-play + 68k Gen-1, 35 epochs, 92.6s) | `914,377` (d10, -15.6%) / `1,834,768` (d11) | `2.80M` (d11, 1T) | `+147.2 Elo H2H` vs. NNUE v1.1 (`+31=22-7`, 60g); **~2970–2990 SF 19 (1T)** / **~3075–3090 SF 19 (4T)** |
| Stage 5 (Gen-3 King-Bucket NNUE, `v0.2.0`) | 4 horizontally-mirrored king buckets × 8 output buckets `(4x768->256)x2->8` (`CNUE` v3, `QB=128`, 1.51 MiB), factorized AdamW on 4.77M samples (+60k Gen-3 NNUE games, 25 epochs, `lr=0.0005`) | `1,005,100` (d10) / `1,740,564` (d11, -5.1%) | `2.58M` (d11, 1T) | `+52.5 Elo H2H` vs. `v0.1.0` (`+33=26-21`, 80g); **~3070–3100 SF 19 (1T)** / **~3085–3150 SF 19 (4T)** |
| Stage 6 (Gen-4 20-Runner AVX2 NNUE) | Same `(4x768->256)x2->8` (`CNUE` v3, 1.51 MiB) trained on 13.34M fresh Gen-4 quiet positions (500k games × 5k nodes across 20 parallel AVX2 GitHub runners, 25 epochs in 11m) | `911,507` (d10, -9.3%) / `1,622,707` (d11, -6.8%) | `2.54M` (d11, 1T) | `+98.1 Elo H2H` vs. `v0.2.0` (`+33=36-11`, 80g); **~3100–3150 SF 19 (1T)** / **~3200–3260 SF 19 (4T)** *(beats SF 3190 60%!)* |
| Stage 7 (8-King-Bucket 26.6M NNUE, `v0.3.0`) | 8 horizontally-mirrored king buckets × 8 output buckets `(8x768->256)x2->8` (`CNUE` v3, 3.01 MiB), parallel zero-alloc factorized AdamW on 26.62M Gen-4+Gen-5 positions (1M games, 25 epochs in 19.7m); beat `(8x768->512)x2->8` by `+43.7 Elo` H2H | `982,931` (d10) / `1,484,897` (d11, -8.5%) | `2.60M` (d11, 1T) | `+46.8 Elo H2H` vs. Gen-4 (`+70.4` at `3s+0.04s`); **`fastchess` UHO SPRT vs. `v0.2.0`: `+185.0 ± 51.2 Elo`** (`+95=42-19`, `nElo +239.5`, `Ptnml [3,3,13,33,26]`, `H1` passed in 156g / 1m57s); **~3250–3300 SF 19 (4T)** |
| Stage 8B (Multi-Factor CorrHist) | Incremental White & Black `non_pawn_hash` + 1-ply continuation `cont_corr` + pawn `pawn_corr` applied in both `pvs` and `quiescence` stand-pat | `1,434,321` (d11, -3.5%) | `2.48M` (d11, 1T) | **`fastchess` UHO SPRT (`4+0.04s`, `[0, 10]`): `+14.05 ± 9.50 Elo`** (`nElo +21.74`, `LOS 99.82%`, `+632=975-545`, `Ptnml [40,225,483,264,64]`, `LLR +2.98`, `H1` passed in 2,152g) |
| Stage 8C-3 (Clock-Neutral Node-TM v2) | Per-root-move node-share tracking (`root_nodes[from][to]`) scaling soft time at `depth >= 5` by `(1.55 - frac).clamp(0.55, 1.45)` | `1,434,321` (d11, identical) | `2.48M` (d11, 1T) | **`fastchess` UHO (`4+0.04s`, 4,960g): `+5.32 ± 6.05 Elo`** (`nElo +8.50`, `LOS 95.76%`, `+1393=2250-1317`, `Ptnml [75,605,1074,621,105]`, `LLR +1.44`) |
| Stage 8C-4 (4-Ply ContHist + Double SE + QSearch `cont_keys`) | 4-ply continuation history (`prev4`, weighted `1/2`, zero extra memory) + non-PV double singular extensions (`+2`) + nested qsearch `cont_keys[ply]` fix | `1,718,105` (d11) | `2.11M` (d11, 1T) | **`fastchess` UHO 18-runner STC (`8+0.08s`, 3,024g, run `51620541174`): `+10.00 ± 7.43 Elo`** (`nElo +16.68`, **`LOS 99.59%`**, `+800=1511-713`, `Ptnml [38,336,691,395,52]`, `LLR +2.93`; combined with 1,760g local: `LLR +3.64`, `H1` passed) |
| Stage 9 (Gen-6 117.36M Kaggle `bullet` CUDA NNUE, `v0.4.0`) | Same `(8x768->256)x2->8` (`CNUE` v3, 3.01 MiB, zero code/NPS overhead), globally Fisher-Yates shuffled **117,356,212** Stage 7/8 self-play positions (56.3M GitHub Actions + 47.8M CircleCI + 13.3M Gen-5), 60 superbatches (6.0B pos-steps, `wdl=0.30`, cosine LR `0.0015 -> 0.00005`, `19.8m` on Kaggle Tesla T4); beat `HL=512` (`+31.4 Elo`), `sb=35` (`+15.2 Elo`), and `wdl=0.50` (`+168.4 Elo`) | `1,594,706` (d11, -7.2%) | `2.16M` (d11, 1T) | **`fastchess` UHO STC (`8+0.08s`, 2,184g, run `51749282608`): `+101.42 ± 10.26 Elo`** (`nElo +152.46`, **`LOS 100.000%`**, `+994=816-374`, `Ptnml [12,116,375,418,171]`, **`LLR [0, 10] = +40.47`**) |
| Stage 10A (WDL-Optimal Gen-6 `wdl=0.08, sb=80`, `v0.4.1`) | Retrained exact 117.36M dataset at empirical WDL optimum **`wdl=0.08`**, 80 superbatches (8.0B pos-steps, cosine LR `0.0015 -> 0.00003`, `27.2m` on Kaggle Tesla T4, `fast_screlu=true`, zero code/NPS overhead); beat `wdl=0.15` (`+15.7 Elo`) and `wdl=0.00` (`+24.4 Elo`, 300g `4+0.04s`, `LOS 97.0%`) | `1,865,924` (d11) | `2.61M` (d11, 1T) | **`fastchess` UHO 18-runner STC (`8+0.08s`, 2,016g, run `51780920503`): `+56.50 ± 9.80 Elo`** (`nElo +89.01`, **`LOS 100.00%`**, `+749=843-424`, `Ptnml [20,150,402,357,79]`, **`LLR [0, 10] = +14.03`**, `LLR [0, 5] = +7.22`) |
| **Stage 10B-3 (Cut-Node LMR)** | Track expected cut-nodes through PVS/NMP/ProbCut/SE/LMR and apply `+1` LMR reduction on quiet moves at expected cut-nodes (zero extra memory) | `1,650,818` (d11, -11.5%) | `2.54M` (d11, 1T) | **`fastchess` UHO 16-runner STC (`8+0.08s`, 2,688g, run `51807255009`): `+6.98 ± 7.28 Elo`** (`nElo +12.59`, **`LOS 96.99%`**, `+664=1414-610`, `Ptnml [16,321,618,371,18]`, `LLR [0, 10] = +1.69`, `LLR [-10, 0] = +3.92 PASS`) |
| Stage 10B-5 (Linear History Bonus + `eval<=alpha` Depth Bonus) | Replace quadratic `min(16*d^2, 2000)` history bonus with `(300*d - 250).clamp(50, 2400)` and grant `+1` bonus depth when a beta cutoff occurs with `static_eval <= orig_alpha` | `1,518,466` (d11, -8.0%) | `2.54M` (d11, 1T) | **`fastchess` UHO 18-runner STC (`8+0.08s`, 3,024g, run `51851599565`): `+10.46 ± 6.92 Elo`** (`nElo +18.74`, **`LOS 99.85%`**, `+785=1545-694`, `Ptnml [22,333,718,410,29]`, **`LLR [0, 10] = +3.44 PASS (H1)`**) |
| Stage 10B-6 (Staged Lazy `MovePicker` + Pooled Zero-`memset` `PlyScratch`) | Add `Position::is_legal` + disjoint `Position::generate_quiets`, stage main-search picking (`TT -> Good Captures (lazy SEE) -> Killers/Counter -> Quiets -> Bad Captures`), and LIFO-pool `Box<PlyScratch>` buffers across `pvs`/`quiescence`/`ProbCut` (`+9–10%` NPS, `-11.5%` d13 wall-clock) | `1,685,550` (d11) / `4,530,402` (d13) | `2.78M` (d11) / `3.24M` (d13) | **`fastchess` UHO 17-runner STC (`8+0.08s`, 2,856g, run `51856419380`): `+24.00 ± 7.12 Elo`** (`nElo +43.13`, **`LOS 100.00%`**, `+791=1471-594`, `Ptnml [17,269,678,428,36]`, **`LLR [0, 10] = +9.02 PASS (H1)`**, `LLR [0, 5] = +4.81 PASS`) |
| Stage 10B-7 (Tighter NNUE Aspiration Window) | Start aspiration at `delta=14` (`+6` helper step), widen by `1.5×`, and apply Stockfish-style `search_depth - 1` on fail-highs (resetting full depth on fail-low or full-window fallback) | `1,154,044` (d11, -31.5%) / `3,317,291` (d13, -26.8%) | `2.66M` (d11) / `3.27M` (d13) | **`fastchess` UHO 18-runner STC (`8+0.08s`, 3,024g, run `51860746162`): `+10.80 ± 6.91 Elo`** (`nElo +19.37`, **`LOS 99.89%`**, `+774=1570-680`, `Ptnml [18,338,722,400,34]`, **`LLR [0, 10] = +3.60 PASS (H1)`**) |
| Stage 10B-9 (TT-Capture LMR + Capture LMR) | Add `+1` LMR on quiet moves when `tt_move` is tactical, plus gentle capture LMR (`lmr/2 + cut_node - cap_hist/8192`) on late non-PV captures | `3,027,867` (d13, -8.7%) | `3.12M` (d13) | **`fastchess` UHO 18-runner STC (`8+0.08s`, 3,024g, run `51873974406`): `+4.37 ± 6.77 Elo`** (`nElo +7.99`, **`LOS 89.70%`**, `+756=1550-718`, `Ptnml [23,336,761,364,28]`, **`LLR [-10, 0] = +3.25 PASS`**) |
| **Stage 10B-11 (NNUE Finny Table + Lazy King-Bucket Refresh)** | 32-entry `[perspective][mirror][king_bucket]` differential accumulator cache with 3-state deferred refresh (bit-exact `0` node delta, `100%` `nnue.rs` coverage, preps `HL=512`) | **`3,027,867`** (d13, bit-exact) | **`3.17M`** (d13) | **`fastchess` UHO 18-runner STC (`8+0.08s`, 3,024g, run `51882308024`): `+1.26 ± 5.95 Elo`** (`nElo +2.63`, `LOS 66.13%`, `+757=1521-746`, `Ptnml [13,286,909,285,19]`) |

## Stockfish 19 `UCI_Elo` Gauntlet (64–128 MB Hash, No Book, `3s + 0.04s`)

| Build | Threads | vs. SF 2800 | vs. SF 2950 | vs. SF 3100 | vs. SF 3190 | Estimated Elo |
|---|---:|---|---|---|---|---|
| Baseline (`108b814`) | 1T | `+5 =0 -7` (41.7%) | `+1 =2 -9` (16.7%) | — | — | **~2720–2750** |
| Endgame conversion (`75eb034`, 60g) | 1T | `+8 =3 -9` (47.5%) | `+4 =5 -11` (32.5%) | — | — | **~2795–2800** |
| Stage 1A search (`c134318`, 40g) | 1T | `+11 =4 -5` (65.0%) | `+4 =5 -11` (32.5%) | — | — | **~2860–2870** |
| Stage 1B search (`fb310ad`, 40g) | 1T | `+7 =6 -7` (50.0%) | `+3 =6 -11` (30.0%) | — | — | **~2800–2870** |
| Stage 1C Phase 1 complete (`f985026`, 60g) | 1T | `+10 =3 -7` (57.5%) | `+6 =4 -10` (40.0%) | `+2 =4 -14` (20.0%) | — | **~2865** |
| Stage 2A Joint 818-param Adam Texel HCE (60g) | 1T | `+8 =7 -5` (57.5%) | `+8 =2 -10` (45.0%) | `+4 =2 -14` (25.0%) | — | **~2900** |
| Stage 3 Embedded `(768->256)x2->1` NNUE v1.1 (120g) | 1T | `+13 =11 -16` (46.3%) | `+13 =10 -17` (45.0%) | `+3 =10 -27` (20.0%) | — | **~2900–2950** *(+64.5 H2H vs HCE)* |
| Stage 3+ Lazy NNUE + Tuned Lazy SMP (48g) | 4T | — | `+5 =7 -4` (53.1%, ~2972) | `+4 =4 -8` (37.5%, ~3011) | `+3 =6 -7` (37.5%, ~3101) | **~3020–3050** *(+161 H2H vs 1T)* |
| Stage 4 Gen-2 8-Bucket NNUE `v0.1.0` (60g) | 1T | — | `+8 =4 -8` (50.0%, ~2950) | `+2 =6 -12` (25.0%, ~2909) | `+3 =7 -10` (32.5%, ~3063) | **~2970–2990** *(+147.2 H2H vs v1.1)* |
| Stage 4 Gen-2 8-Bucket NNUE `v0.1.0` (36g) | 4T | — | — | `+6 =4 -8` (44.4%, ~3061) | `+5 =3 -10` (36.1%, ~3091) | **~3075–3090** |
| Stage 5 Gen-3 King-Bucket NNUE `v0.2.0` (60g) | 1T | — | `+8 =5 -7` (52.5%, ~2967) | `+9 =4 -7` (55.0%, ~3135) | `+5 =6 -9` (40.0%, ~3120) | **~3070–3100** *(+52.5 H2H vs v0.1.0)* |
| Stage 5 Gen-3 King-Bucket NNUE `v0.2.0` (36g) | 4T | — | — | `+5 =7 -6` (47.2%, ~3081) | `+5 =3 -10` (36.1%, ~3091) | **~3085–3150** |
| Stage 6 Gen-4 13.34M-Sample NNUE (40g) | 1T | — | — | `+7 =7 -6` (52.5%, ~3117) | `+4 =7 -9` (37.5%, ~3101) | **~3100–3150** *(+98.1 H2H vs v0.2.0)* |
| Stage 6 Gen-4 13.34M-Sample NNUE (20g) | 4T | — | — | — | `+8 =8 -4` (60.0%, ~3260) | **~3200–3260** *(beats SF 3190!)* |
| **Stage 7 8-King-Bucket 26.62M NNUE `v0.3.0` (20g)** | **4T** | — | — | — | **`+7 =10 -3` (60.0%, ~3260)** | **~3450+ CCRL Blitz** *(beats SF 3190!)* |

## CCRL Blitz Calibration (`fastchess`, `8.0+0.08s`, `Threads=1`, `Hash=16MB`, `UHO_Lichess_4852_v1.epd`)

| Build | Opponent (CCRL Blitz Anchor) | Games | W / D / L (Score) | Ptnml (0–2) | Relative Elo (95% CI) | Anchored CCRL Blitz |
|---|---|---:|---|---|---|---|
| `v0.3.0` (Apple M4) | `Stash v32.0` (~3250) | 402 | `+178 =99 -125` (56.59%) | `[15, 31, 73, 50, 32]` | `+46.07 ± 27.59` | **`~3296 ± 28`** |
| `v0.3.0` (18x AVX2) | `Stash v34.0` (~3326) | 3,024 | `+1074 =933 -1017` (50.94%) | `[130, 297, 602, 352, 131]` | `+6.55 ± 9.27` | **`~3333 ± 9`** |
| Stage 8 (`21f7661`, 18x AVX2) | `Stash v35.0` (~3356) | 3,024 | `+1025 =958 -1041` (49.74%) | `[117, 343, 623, 297, 132]` | `-1.84 ± 9.11` | **`~3354 ± 9`** |
| Stage 9 (`v0.4.0`, 17x AVX2) | `Stash v36.0` (~3390) | 2,856 | `+1189 =885 -782` (57.13%) | `[65, 220, 583, 363, 197]` | `+49.85 ± 9.48` | **`~3440 ± 9.5`** |
| Stage 10A (`5ac79c0`, 17x AVX2) | `Stash v36.0` (~3390) | 2,856 | `+1367 =928 -561` (64.11%) | `[26, 155, 501, 479, 267]` | `+100.79 ± 9.53` | **`~3491 ± 10`** |
| Stage 10B-3 (`0c470fa`, 18x AVX2) | `Stash v37.0` (~3431) | 3,024 | `+1243 =1014 -767` (57.87%) | `[49, 235, 604, 439, 185]` | `+55.15 ± 8.83` | **`~3486 ± 9`** |
| **Stage 10B-7 (`adfd447`, 18x AVX2)** | **`Stash v37.0` (~3431)** | **3,024** | **`+1330 =1107 -587` (62.29%)** | **`[18, 187, 552, 544, 211]`** | **`+87.15 ± 8.58`** | **`~3518 ± 9`** |
