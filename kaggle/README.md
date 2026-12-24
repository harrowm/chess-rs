# Kaggle GPU NNUE Training Pipeline (`chess-rs`)

This directory provides **two** GPU training pipelines for Kaggle's free **30 hrs/week NVIDIA GPU** (T4×2 or P100) + **100 GB free private dataset storage**, while keeping the core `chess-rs` crate 100% pure safe Rust (`#![forbid(unsafe_code)]`, dual `MIT OR Apache-2.0`):

1. **`bullet` CUDA Trainer (`kaggle/bullet/` + `kaggle/chess-rs-bullet-gpu.ipynb`) — Recommended for 100M–1B+ positions**
   - Powered by [`jw1912/bullet`](https://github.com/jw1912/bullet) custom sparse CUDA kernels (~50M–100M positions/sec on Kaggle P100/T4).
   - Uses `ChessBucketsMirrored` + `MaterialCount::<8>` + factoriser (`l0f`) matching `src/eval/nnue.rs` bit-for-bit, and writes **`CNUE` v3** (`nnue_default.cnue`) directly.
   - Dataset packer: `kaggle/pack_bullet.py` → native 32-byte `bulletformat::ChessBoard` `.data` shards.

2. **PyTorch + C99 Trainer (`kaggle/train_nnue_gpu.py` + `kaggle/chess-rs-nnue-gpu.ipynb`) — Zero-compile quick experiments**
   - Uses pre-installed PyTorch + an embedded C99 batch decoder (~2M–5M pos/s on T4/P100) with zero Rust/CUDA setup time.
   - Dataset packer: `kaggle/pack_dataset.py` → 32-byte `.bin` shards.

## End-to-End `bullet` Workflow (5 Steps)

1. **Generate high-volume self-play shards on GitHub Actions** (`20` parallel AVX2 runners via `.github/workflows/train-nnue.yml` with `skip_train=true`), then download shards via `gh run download <run_id>`.
2. **Pack shards into native 32-byte `bulletformat` `.data`:**
   ```bash
   python3 kaggle/pack_bullet.py --out testdata/gen6.data shards/*.txt.gz
   ```
3. **Upload to a private Kaggle Dataset** (via Kaggle UI or CLI):
   ```bash
   KAGGLE_USER=<your-username> FORMAT=bullet ./kaggle/upload_dataset.sh chess-rs-datagen shards/*.txt.gz
   ```
4. **Train on Kaggle GPU (`bullet`):**
   - Upload `kaggle/chess-rs-bullet-gpu.ipynb` to Kaggle Notebooks.
   - Enable **GPU P100** (or **GPU T4 x2**) + **Internet ON**, attach your `chess-rs-datagen` dataset, and click **Save & Run All**.
5. **Drop in & SPRT-verify:**
   - Download `/kaggle/working/nnue_default.cnue` → `src/eval/nnue_default.cnue`, rebuild `--release`, and verify with `./scripts/sprt.sh stc`.
