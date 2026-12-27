# Self-Driving Playbook: GitHub Actions + Kaggle + Colab (No AI Needed)

Use this guide whenever you want to keep growing `chess-rs`'s Elo independently over several days across **GitHub Actions** (datagen + 3,024-game SPRT + CCRL calibration), **Kaggle** (dataset storage + free GPU training), and **Google Colab Pro** (fast A100/L4 GPU training).

> **Important rule:** GitHub Free gives **20 concurrent Linux runners**. Never run an 18-shard datagen job and an 18-shard SPRT job at the exact same time — wait for one to finish before starting the next!

---

## 1. Test Your Finished Colab Gen-8 Nets (One Command Each!)

After your Colab run finishes and you download `nnue_gen8_*.cnue` from Google Drive (`MyDrive/chess-rs-gen8/`) or Colab Files into `~/Downloads`, test them one-by-one (~35 min each on GitHub Actions):

```bash
cd ~/chess-rs

# Test Candidate 1 (HL=512, sb=120) — wait ~35 min for SPRT to finish
./scripts/test_net.sh ~/Downloads/nnue_gen8_hl512_sb120.cnue exp/gen8-hl512 30001

# Test Candidate 2 (HL=768, sb=120) — wait ~35 min for SPRT to finish
./scripts/test_net.sh ~/Downloads/nnue_gen8_hl768_sb120.cnue exp/gen8-hl768 32001

# Test Candidate 3 (HL=1024 SCReLU, sb=120) — wait ~35 min for SPRT to finish
./scripts/test_net.sh ~/Downloads/nnue_gen8_hl1024_screlu_sb120.cnue exp/gen8-hl1024 34001
```

**Check SPRT results (~35 min after launching):**
```bash
gh run list --workflow="sprt-test.yml" --repo harrowm/chess-rs --limit 5
gh run view <RUN_ID> --repo harrowm/chess-rs
# Open the URL printed at the bottom in your browser to see the clean Markdown Elo table!
```

---

## 2. Generate More Fresh Gen-8 Data on GitHub Actions (~12M Positions / Hour)

Our overnight test proved **data volume is king** for `HL=512` and `HL=768` (`236.6M` beat `119.3M` by `+37 Elo`, and `HL=768` already edged out `HL=512` at `+1.5 Elo` STC). Growing Gen-8 from **`47.6M` → `100M–150M+`** (total **`340M–390M`** combined) is the highest-Elo move available!

**Step A — Collect Batch 5 (already running in run `52085503691`, finishes ~`10:15 UTC`):**
```bash
cd ~/chess-rs
./scripts/gen8_collect.sh 52085503691 5
```

**Step B — Launch Batches 6 through 15 (one at a time, ~55–70 min each = `~11.9M` fresh `6,000`-node positions per batch!):**

Always use the next unused `seed_offset` below so every batch generates 100% unique games:

| Batch | `seed_offset` | Launch Command | After Collecting |
|---:|---:|---|---|
| **6** | `85000000` | `gh workflow run train-nnue.yml --repo harrowm/chess-rs -f shards=18 -f games_per_shard=25000 -f nodes=6000 -f skip_train=true -f seed_offset=85000000` | `~71.5M` Gen-8 (`308M` total) |
| **7** | `86000000` | `... -f seed_offset=86000000` | `~83.4M` Gen-8 (`320M` total) |
| **8** | `87000000` | `... -f seed_offset=87000000` | `~95.3M` Gen-8 (`332M` total) |
| **9** | `88000000` | `... -f seed_offset=88000000` | `~107.2M` Gen-8 (`344M` total) |
| **10** | `89000000` | `... -f seed_offset=89000000` | `~119.1M` Gen-8 (`356M` total) |
| **11** | `90000000` | `... -f seed_offset=90000000` | `~131.0M` Gen-8 (`368M` total) |
| **12** | `91000000` | `... -f seed_offset=91000000` | `~142.9M` Gen-8 (`380M` total) |

After each batch completes (~65 min), find its run ID and run `./scripts/gen8_collect.sh`:
```bash
gh run list --workflow="train-nnue.yml" --repo harrowm/chess-rs --limit 3
./scripts/gen8_collect.sh <RUN_ID> <BATCH_NUMBER>
```
*(Each call downloads all 18 shards, packs them into `testdata/gen8_gh_b<N>.data`, and uploads the updated `mharrow/chess-rs-gen8` dataset to Kaggle automatically!)*

> **Disk space tip:** Each batch adds `364 MB` locally (`12` batches ≈ `4.3 GB` total — tiny on your Mac).

---

## 3. Re-Train on Google Colab Pro (Fastest!) or Free Kaggle GPU

Once `mharrow/chess-rs-gen8` reaches **`~100M–140M`** (`~340M–380M` combined total):

### Option A: Google Colab Pro (Recommended — Zero Queue, A100 ~50m / L4 ~2h)
1. Open directly from GitHub:
   `https://colab.research.google.com/github/harrowm/chess-rs/blob/main/kaggle/chess-rs-gen8-colab.ipynb`
2. `Runtime → Change runtime type → A100 GPU` (or `L4 GPU`).
3. *(Optional one-time)* Save your Kaggle token in Colab **Secrets** (key icon, left bar) as `KAGGLE_API_TOKEN`.
4. `Runtime → Run all`.
   - Automatically downloads ALL `gen6 + gen7 + gen8` `.data` shards, shuffles with `<350 MB` RAM, prints 1 heartbeat line every 5 minutes, and backs up all 3 trained `.cnue` nets (`HL=512`, `HL=768`, `HL=1024`) to `Google Drive/MyDrive/chess-rs-gen8/`.
5. When done, click **`Runtime → Disconnect and delete runtime`** so you don't waste compute units!

### Option B: Free Kaggle GPU (Great Overnight — Zero Compute Units)
```bash
# Check status of the currently queued/running Gen-8 Kaggle GPU kernel:
/tmp/kaggle-venv/bin/kaggle kernels status mharrow/chess-rs-gen8-bullet-gpu

# Once COMPLETE, download outputs:
/tmp/kaggle-venv/bin/kaggle kernels output mharrow/chess-rs-gen8-bullet-gpu -p ~/chess-rs/testdata/gen8_kaggle_nets

# Re-push later after adding more Gen-8 batches to train on the bigger dataset:
/tmp/kaggle-venv/bin/kaggle kernels push -p /tmp/kaggle-kernel-gen8
```

---

## 4. Promote a Winning Net to `main` & Run CCRL Calibration

When an experiment branch passes `3,024`-game SPRT decisively (e.g. `> +10 Elo`, `LLR [0,10] >= +2.94` or `LOS > 99%`):

```bash
cd ~/chess-rs
git checkout main
git merge --ff-only exp/<winning-branch>

# Verify quality gates + all 35/35 coverage floors + UCI compliance:
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo llvm-cov clean --workspace && cargo llvm-cov --no-report --no-fail-fast
./scripts/check_coverage.sh
cargo build --release
./tools/fastchess/fastchess --compliance ./target/release/chess-rs

# Push to main!
git push origin main

# Clean up temporary experiment branches:
git branch -D exp/<branch>
git push origin --delete exp/<branch>

# Run official 3,024-game CCRL Blitz calibration vs Stash v37.0 (~35 min):
gh workflow run calibrate-elo.yml --repo harrowm/chess-rs \
    -f opponent_tag=v37.0 -f opponent_elo=3431 \
    -f total_games=3000 -f shards=18 -f tc=8+0.08 -f book_start=36001
```

---

## 5. Lichess Bot (`chess-rs-bot`)

Your live bot (`https://lichess.org/@/chess-rs-bot`) runs via `./scripts/run_lichess_bot.sh` using `./target/release/chess-rs`.
- Whenever you merge a stronger net onto `main` and run `cargo build --release`, the bot will automatically pick up the stronger binary on its next game (or restart it cleanly in a terminal tab with `./scripts/run_lichess_bot.sh`).
- Check live ratings anytime: `curl -s https://lichess.org/api/user/chess-rs-bot`
