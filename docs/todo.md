# Open Work (`chess-rs`)

Track active milestone progress against `plan.md`:

- [x] **M0:** Project setup, CI, coverage scripts, GitHub repo, initial push
- [x] **M1:** Board representation, Magic Bitboards, legal movegen, Perft & differential tests
- [x] **M2:** Baseline alpha-beta + quiescence search, PeSTO eval, UCI protocol, `bench`
- [x] **M3:** Lockless TT, SEE, staged move ordering, PVS, aspiration windows, WAC tactical suite
- [x] **M4:** Pruning & extensions (check ext, RFP, NMP, IIR, LMR, futility, razoring, LMP) + SPRT
- [x] **M5:** Time management, stop responsiveness, draw edge cases, 500-game fast-TC stress test
- [x] **M6:** Tapered HCE (pawn hash, mobility, king safety, outposts, scaling) + Texel tuning
- [x] **M7:** Lazy SMP multi-threaded search + concurrency stress tests
- [x] **M8:** Quantized NNUE evaluator + Syzygy tablebase probing interface
- [x] **M9:** Mutation testing sweep, profiling, release packaging

## Post-M9 & Future Enhancements

- [x] **Stage 1–2:** Search upgrades (CorrHist, Continuation History, Singular/Multi-Cut, ProbCut) + joint 818-param Adam Texel HCE (~2900 Elo)
- [x] **Stage 3–5:** Embedded quantized SCReLU NNUE (`v0.1.0` 8-bucket → `v0.2.0` Gen-3 mirrored 4-king-bucket, portable SIMD auto-vectorization, Lazy SMP)
- [x] **Stage 6:** 20-runner x86-64 AVX2 GitHub Actions datagen/training pipeline (Gen-4 13.34M samples, `+98.1 Elo`, ~3260 4-CPU)
- [x] **Stage 7:** 8 mirrored king buckets `(8x768 -> 256)x2 -> 8` trained on 26.62M Gen-4 + Gen-5 positions (`+46.8 Elo` H2H / `+70.4 Elo` LTC over Gen-4, beat `8kb x 512` by `+43.7 Elo`, `1.48M` d11 nodes @ `2.60M NPS`)
- [x] **Review Engine Testing Guide:** Read and applied best practices from [Danny Hammer's Engine Testing Guide](https://dannyhammer.github.io/engine-testing-guide/intro.html) — built `fastchess`, passed 40/40 `--compliance` checks, fetched 2.63M `UHO_Lichess_4852_v1.epd` openings (`scripts/fetch_uho.sh`), and added pentanomial SPRT harness (`scripts/sprt.sh`)
- [x] **Release `v0.3.0`:** Publish Stage 7 8-king-bucket champion (`+145 Elo` vs `v0.2.0`) to crates.io (`chess-rs-uci`) and GitHub Releases
- [x] **Stage 8:** High-Elo search & time-management upgrades verified via pentanomial SPRT (Multi-Factor CorrHist `+14.1`, Clock-Neutral Node-TM `+5.3`, 4-Ply ContHist + Double SE + QSearch `cont_keys` `+10.0 @ 8+0.08s`) + 18-runner GitHub Actions parallel SPRT workflow (`.github/workflows/sprt-test.yml`) + official 3,024-game `Stash v35.0` CCRL Blitz calibration (**`3,354 ± 9`** 1-CPU, up `+21 Elo` over `v0.3.0`)
- [x] **Stage 9:** Dual-cloud 117.36M datagen (GitHub Actions 18-runner + CircleCI 30-runner) + Kaggle Tesla T4 `bullet` CUDA Gen-6 NNUE (`+101.42 ± 10.26 Elo` STC SPRT vs Stage 8 across 2,184g, `LLR +40.47`; beat `Stash v36.0` (~3390) by **`+49.85 ± 9.48 Elo`** across 2,856g → **`~3,440 ± 9.5` CCRL Blitz 1-CPU**)
- [x] **Release `v0.4.0`:** Published Stage 8+9 champion (`~3,440 ± 9.5` CCRL Blitz 1-CPU, `+107 Elo` over `v0.3.0`) to crates.io (`chess-rs-uci`) and GitHub Releases
- [x] **Stage 10A:** WDL-curve optimization (`wdl=0.08, sb=80` on 117.36M Gen-6 dataset) — **`+56.50 ± 9.80 Elo`** STC SPRT over `v0.4.0` (2,016g, `LLR +14.03`) and **`+100.79 ± 9.53 Elo`** vs `Stash v36.0` (~3,390, 2,856g) → **`~3,491 ± 10` CCRL Blitz (1-CPU)**
- [x] **Stage 10B–C (`v0.5.0`):** Reached **`~3,568 ± 9` CCRL Blitz (1-CPU) / `~3,685+` (4-CPU)** (`+136.97 ± 9.19 Elo` vs `Stash v37.0` across 3,024 games, `+77 Elo` over `v0.4.1`, `+128 Elo` over `v0.4.0`): Cut-Node LMR (`+7.0`), Linear History Bonus (`+10.5`), Staged Lazy `MovePicker` + Pooled `PlyScratch` (`+24.0`), Tight NNUE Aspiration (`+10.8`), Capture LMR (`+4.4`), 32-entry NNUE Finny Table (`+1.3`), QSearch TT Store (`+5.2`), 1-bit `tt_pv` (`+6.0`), LMR-Depth Quiet Pruning (`+3.7`), Residual Gravity `CorrHist` (`+12.0`), and Gen-7 236.60M combined **`(8x768 -> 512)x2 -> 8`** SCReLU NNUE (`+31.2` + `+18.8` = **`+50.0 Elo`** STC SPRT over Gen-6!)
- [x] **Tournament Readiness (`v0.5.1`):** Dedicated `x86_64-avx2` / `x86_64-avx512` / `windows-x86_64-avx2` release builds, non-blocking UCI `Ponder` (`go ponder` / `ponderhit` / `bestmove <mv> ponder <pmv>`), calibrated `UCI_ShowWDL` (`wdl W D L`), real Syzygy 3–7 piece WDL + root DTZ probing (`pyrrhic-rs`, MIT pure Rust), and live Lichess bot launcher (`scripts/run_lichess_bot.sh` → `chess-rs-bot`)
- [x] **Stage 11A (Search Upgrades, `+27.1 Elo` stacked STC):** Negative Extensions + `depth >= 6` Singular Search (`+10.00 ± 6.70 Elo`, `LLR [0,10] = +3.38`), Threat-Aware Butterfly Quiet History with lazy enemy attack bitboards (`+12.64 ± 7.12 Elo`, `LLR [0,10] = +4.26`), and Deep NMP Verification Search `depth >= 12` + `min_nmp_ply` (`+4.48 ± 6.64 Elo`, `LOS 90.7%`, `LLR [-10,0] = +3.35`); rejected PawnHist (`-2.30`) and Fractional LMR (`-2.53`)
- [ ] **Stage 11B–C (Next):** Push past **3,625–3,700+ CCRL Blitz (1-CPU)** — 12–16 king buckets (zero NPS cost), Pairwise SCReLU/CReLU at `HL=768–1024`, small L2 hidden layer (`-> 16 -> 32 -> 1`), and Gen-8 3,595-Elo self-play datagen + Kaggle GPU training
