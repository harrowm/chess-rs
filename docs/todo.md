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
- [ ] **Stage 10B–C:** Push past **3,550–3,600+ CCRL Blitz (1-CPU)** — modern search upgrades (`improving`-scaled RFP/LMP/LMR/futility, 4-way aging-aware TT without qsearch write dilution, minor/major-piece `CorrHist`, negative extensions) + Gen-7 self-play bootstrap (~200M positions at 8k–10k nodes with ~3,520+ engine) + Finny Table & `HL=512` scaling
