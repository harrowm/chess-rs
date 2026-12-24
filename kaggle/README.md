# Kaggle GPU NNUE Training Pipeline (`chess-rs`)

This directory lets you train large `chess-rs` NNUE networks on Kaggle's free **30 hrs/week NVIDIA GPU** (T4×2 or P100) with **100 GB free private dataset storage**, while keeping the Rust crate 100% pure safe Rust (`#![forbid(unsafe_code)]`, dual `MIT OR Apache-2.0`).

## Architecture & Compatibility

- **Packed dataset format (`pack_dataset.py`):** 32 bytes per position (`occ: u64`, 4-bit piece nibbles, `score_cp: i16`, `wdl`, `stm`, `w_king`, `b_king`, `piece_count`).
  - `26.6M` positions ≈ `850 MB`
  - `100M` positions ≈ `3.2 GB` (fits comfortably in Kaggle RAM & 100 GB dataset limit)
- **GPU trainer (`train_nnue_gpu.py`):**
  - Embeds a tiny C99 batch decoder (`gcc -O3 -shared -fPIC`) that decodes 16,384 positions into sparse `EmbeddingBag` indices in `< 0.5 ms`.
  - Mirrors `src/eval/nnue_train.rs` exactly: factorized `(768 + 8×768 -> HL) × 2 -> 8` SCReLU with separate king-bucket residual weight decay, cosine LR decay, and quantization-safe clamping (`QA=255`, `QB=128`, `|out_w| <= 127`).
  - Exports a drop-in **`CNUE` v3** binary (`nnue_default.cnue`) verified against exact integer-quantized validation MSE.

## End-to-End Workflow (5 Steps)

1. **Generate high-volume self-play shards on GitHub Actions** (`20` parallel AVX2 runners via `.github/workflows/train-nnue.yml` with `skip_train=true`), then download the shards with `gh run download <run_id>`.
2. **Pack shards into 32-byte `.bin` format:**
   ```bash
   python3 kaggle/pack_dataset.py --out testdata/gen6.bin shards/*.txt.gz
   ```
3. **Upload to a private Kaggle Dataset** (via Kaggle UI or CLI):
   ```bash
   KAGGLE_USER=<your-username> ./kaggle/upload_dataset.sh chess-rs-datagen shards/*.txt.gz
   ```
4. **Train on Kaggle GPU:**
   - Upload `kaggle/chess-rs-nnue-gpu.ipynb` to Kaggle Notebooks.
   - Enable **GPU P100** (or **GPU T4 x2**) + **Internet ON**, attach your `chess-rs-datagen` dataset, and click **Save & Run All**.
   - On a Kaggle P100/T4, 40 epochs on 100M positions finishes in ~15–25 minutes.
5. **Drop in & SPRT-verify:**
   - Download `/kaggle/working/nnue_default.cnue` → `src/eval/nnue_default.cnue`, rebuild `--release`, and verify with `./scripts/sprt.sh stc`.
