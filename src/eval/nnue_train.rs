//! Pure-Rust multi-threaded mini-batch Adam trainer for quantized `(768 -> HL)x2 -> 1` SCReLU NNUE.
//!
//! Reads one or more `FEN | score_cp | wdl` datasets produced by `chess-rs datagen`, extracts
//! compact sparse perspective features (`~136 B/sample`), trains in parallel across CPU cores with
//! cosine learning-rate decay and quantization-safe weight clamping, and exports portable `CNUE`
//! binaries loadable directly via UCI `EvalFile`.

use std::fs::File;
use std::io::{self, BufRead, BufReader, Write};
use std::path::Path;
use std::thread;
use std::time::{Duration, Instant};

use crate::board::Position;
use crate::board::types::{Color, Piece};
use crate::engine::datagen::DatagenSample;
use crate::eval::nnue::{
    BASE_FEATURES, EVAL_SCALE, HIDDEN_SIZE, INPUT_FEATURES, NnueNetwork, OUTPUT_BUCKETS, QA, QB,
    feature_indices_for_kings, output_bucket,
};

/// Compact sparse training sample (~136 bytes, side-to-move perspective target).
#[derive(Debug, Clone)]
pub struct NnueSample {
    pub white_feats: [u16; 32],
    pub black_feats: [u16; 32],
    pub len: u8,
    pub side: u8,
    pub bucket: u8,
    pub target: f32,
}

/// Configuration for pure-Rust multi-threaded NNUE training.
#[derive(Debug, Clone)]
pub struct NnueTrainConfig {
    pub epochs: usize,
    pub batch_size: usize,
    pub threads: usize,
    pub lr_start: f32,
    pub lr_end: f32,
    pub search_blend: f32,
    pub seed: u64,
    /// Optional intra-epoch progress heartbeat interval (flushed to stdout for CI monitoring).
    pub progress_interval: Option<Duration>,
}

impl Default for NnueTrainConfig {
    fn default() -> Self {
        Self {
            epochs: 25,
            batch_size: 16_384,
            threads: 8,
            lr_start: 0.0015,
            lr_end: 0.00015,
            search_blend: 0.5,
            seed: 0x4E4E_5545_7472_6169,
            progress_interval: Some(Duration::from_secs(300)),
        }
    }
}

/// Summary returned after training completes.
#[derive(Debug, Clone)]
pub struct NnueTrainResult {
    pub network: NnueNetwork,
    pub train_samples: usize,
    pub val_samples: usize,
    pub best_val_mse: f32,
    pub quantized_val_mse: f32,
}

/// Logistic scale constant (`400 / ln(10) ≈ 173.718`) so `eval_cp = +400` maps to ~91% expected
/// score, keeping NNUE centipawn scale aligned 1:1 with HCE and all alpha-beta pruning margins.
const SIGMOID_SCALE_CP: f32 = 400.0 / std::f32::consts::LN_10;
/// Raw output multiplier (`EVAL_SCALE / SIGMOID_SCALE_CP = ln(10)`).
const RAW_TO_LOGIT: f32 = (EVAL_SCALE as f32) / SIGMOID_SCALE_CP;

/// Standard Elo logistic sigmoid matching `1 / (1 + 10^(-cp / 400))`.
#[inline]
fn sigmoid_cp(cp: f32) -> f32 {
    1.0 / (1.0 + (-cp / SIGMOID_SCALE_CP).exp())
}

/// Deterministic SplitMix64 PRNG for weight init and epoch shuffling.
struct SplitMix64(u64);

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform float in `[-1.0, 1.0)`.
    #[inline]
    fn next_signed_f32(&mut self) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32;
        u * 2.0 - 1.0
    }
}

/// Extracts a compact sparse `NnueSample` from a parsed position and White-perspective labels.
#[must_use]
pub fn extract_nnue_sample(
    pos: &Position,
    white_cp: i32,
    white_wdl: f64,
    search_blend: f32,
) -> NnueSample {
    let mut white_feats = [0u16; 32];
    let mut black_feats = [0u16; 32];
    let mut len = 0usize;
    let w_king = pos.king_square(Color::White);
    let b_king = pos.king_square(Color::Black);
    for color in Color::ALL {
        for piece in Piece::ALL {
            for sq in pos.piece_bb(color, piece) {
                if len < 32 {
                    let (wi, bi) = feature_indices_for_kings(w_king, b_king, color, piece, sq);
                    white_feats[len] = wi as u16;
                    black_feats[len] = bi as u16;
                    len += 1;
                }
            }
        }
    }
    let side = pos.side_to_move();
    let (stm_cp, stm_wdl) = match side {
        Color::White => (white_cp as f32, white_wdl as f32),
        Color::Black => (-white_cp as f32, 1.0 - white_wdl as f32),
    };
    let blend = search_blend.clamp(0.0, 1.0);
    let target = (1.0 - blend) * stm_wdl + blend * sigmoid_cp(stm_cp);
    NnueSample {
        white_feats,
        black_feats,
        len: len as u8,
        side: side.index() as u8,
        bucket: output_bucket(len as u32) as u8,
        target,
    }
}

/// Loads one or more `FEN | score_cp | wdl` dataset files into compact sparse `NnueSample`s.
pub fn load_nnue_datasets(
    paths: &[&Path],
    search_blend: f32,
    threads: usize,
) -> io::Result<Vec<NnueSample>> {
    let mut lines = Vec::new();
    for path in paths {
        let file = File::open(path)?;
        for line in BufReader::new(file).lines() {
            lines.push(line?);
        }
    }
    if lines.is_empty() {
        return Ok(Vec::new());
    }
    let num_threads = threads.max(1).min(lines.len());
    let chunk_size = lines.len().div_ceil(num_threads);
    let samples = thread::scope(|scope| {
        let mut handles = Vec::with_capacity(num_threads);
        for chunk in lines.chunks(chunk_size) {
            handles.push(scope.spawn(move || {
                let mut local = Vec::with_capacity(chunk.len());
                for line in chunk {
                    if let Some(s) = DatagenSample::parse_line(line)
                        && let Ok(pos) = Position::from_fen(&s.fen)
                    {
                        local.push(extract_nnue_sample(&pos, s.score_cp, s.wdl, search_blend));
                    }
                }
                local
            }));
        }
        let mut all = Vec::with_capacity(lines.len());
        for h in handles {
            all.extend(h.join().unwrap());
        }
        all
    });
    Ok(samples)
}

/// Factorized floating-point training representation of `(4x768 -> HL)x2 -> 8` SCReLU NNUE.
///
/// Effective feature weight is `ft_shared[f % BASE_FEATURES] + ft_weights[f]`. Training with a
/// shared base + regularized per-king-bucket residuals prevents overfitting and keeps evaluations
/// smooth across king-bucket transitions (e.g., castling), then folds both tables together at
/// quantization time with zero inference overhead.
struct FloatNnue {
    ft_shared: Vec<[f32; HIDDEN_SIZE]>,
    ft_weights: Vec<[f32; HIDDEN_SIZE]>,
    ft_bias: [f32; HIDDEN_SIZE],
    out_weights: [[f32; HIDDEN_SIZE * 2]; OUTPUT_BUCKETS],
    out_bias: [f32; OUTPUT_BUCKETS],
}

impl FloatNnue {
    fn random_init(seed: u64) -> Self {
        let mut rng = SplitMix64::new(seed);
        let scale = (1.0 / 32.0_f32).sqrt() * 0.25;
        let mut ft_shared = vec![[0.0f32; HIDDEN_SIZE]; BASE_FEATURES];
        for row in &mut ft_shared {
            for w in row.iter_mut() {
                *w = rng.next_signed_f32() * scale;
            }
        }
        Self {
            ft_shared,
            ft_weights: vec![[0.0f32; HIDDEN_SIZE]; INPUT_FEATURES],
            ft_bias: [0.0f32; HIDDEN_SIZE],
            out_weights: [[0.0f32; HIDDEN_SIZE * 2]; OUTPUT_BUCKETS],
            out_bias: [0.0f32; OUTPUT_BUCKETS],
        }
    }

    #[inline]
    fn forward_raw(&self, sample: &NnueSample) -> ([f32; HIDDEN_SIZE], [f32; HIDDEN_SIZE], f32) {
        let mut stm_pre = self.ft_bias;
        let mut nstm_pre = self.ft_bias;
        let n = usize::from(sample.len);
        let (stm_f, nstm_f) = if sample.side == 0 {
            (&sample.white_feats[..n], &sample.black_feats[..n])
        } else {
            (&sample.black_feats[..n], &sample.white_feats[..n])
        };
        for &f in stm_f {
            let fi = usize::from(f);
            let srow = &self.ft_shared[fi % BASE_FEATURES];
            let brow = &self.ft_weights[fi];
            for j in 0..HIDDEN_SIZE {
                stm_pre[j] += srow[j] + brow[j];
            }
        }
        for &f in nstm_f {
            let fi = usize::from(f);
            let srow = &self.ft_shared[fi % BASE_FEATURES];
            let brow = &self.ft_weights[fi];
            for j in 0..HIDDEN_SIZE {
                nstm_pre[j] += srow[j] + brow[j];
            }
        }
        let b = usize::from(sample.bucket).min(OUTPUT_BUCKETS - 1);
        let ow = &self.out_weights[b];
        let mut raw = self.out_bias[b];
        for j in 0..HIDDEN_SIZE {
            let a1 = stm_pre[j].clamp(0.0, 1.0);
            let a2 = nstm_pre[j].clamp(0.0, 1.0);
            raw += a1 * a1 * ow[j] + a2 * a2 * ow[HIDDEN_SIZE + j];
        }
        (stm_pre, nstm_pre, raw)
    }

    fn eval_mse_par(&self, samples: &[NnueSample], threads: usize) -> f32 {
        if samples.is_empty() {
            return 0.0;
        }
        let num_threads = threads.max(1).min(samples.len());
        let chunk_size = samples.len().div_ceil(num_threads);
        let sum_sq: f64 = thread::scope(|scope| {
            let mut handles = Vec::with_capacity(num_threads);
            for chunk in samples.chunks(chunk_size) {
                handles.push(scope.spawn(move || {
                    let mut local = 0.0f64;
                    for s in chunk {
                        let (_, _, raw) = self.forward_raw(s);
                        let pred = 1.0 / (1.0 + (-raw * RAW_TO_LOGIT).exp());
                        let diff = f64::from(pred - s.target);
                        local += diff * diff;
                    }
                    local
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).sum()
        });
        (sum_sq / samples.len() as f64) as f32
    }

    fn quantize(&self) -> NnueNetwork {
        let qa = QA as f32;
        let qb = QB as f32;
        let mut ft_weights = vec![[0i16; HIDDEN_SIZE]; INPUT_FEATURES];
        for (fi, dst) in ft_weights.iter_mut().enumerate() {
            let shared = &self.ft_shared[fi % BASE_FEATURES];
            let residual = &self.ft_weights[fi];
            for j in 0..HIDDEN_SIZE {
                let folded = (shared[j] + residual[j]).clamp(-1.98, 1.98);
                dst[j] = (folded * qa).round() as i16;
            }
        }
        let mut ft_bias = [0i16; HIDDEN_SIZE];
        for (d, &s) in ft_bias.iter_mut().zip(&self.ft_bias) {
            *d = (s.clamp(-1.98, 1.98) * qa).round() as i16;
        }
        let mut out_weights = [[[0i16; HIDDEN_SIZE]; 2]; OUTPUT_BUCKETS];
        for (dst_b, src_b) in out_weights.iter_mut().zip(&self.out_weights) {
            for (d, &s) in dst_b[0].iter_mut().zip(&src_b[..HIDDEN_SIZE]) {
                // Keep |w| <= 127 so QA * |w| = 255 * 127 = 32,385 <= i16::MAX for SIMD i16 SCReLU.
                *d = (s * qb).round().clamp(-127.0, 127.0) as i16;
            }
            for (d, &s) in dst_b[1].iter_mut().zip(&src_b[HIDDEN_SIZE..]) {
                *d = (s * qb).round().clamp(-127.0, 127.0) as i16;
            }
        }
        let mut out_bias = [0i16; OUTPUT_BUCKETS];
        for (d, &s) in out_bias.iter_mut().zip(&self.out_bias) {
            *d = (s.clamp(-3.98, 3.98) * qb).round() as i16;
        }
        NnueNetwork::from_parts(ft_weights, ft_bias, out_weights, out_bias)
    }
}

/// Evaluates MSE of a quantized `NnueNetwork` on `samples` (verifying quantization fidelity).
#[must_use]
pub fn quantized_mse(net: &NnueNetwork, samples: &[NnueSample]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut sum_sq = 0.0f64;
    for s in samples {
        let n = usize::from(s.len);
        let mut white = net.ft_bias;
        let mut black = net.ft_bias;
        for i in 0..n {
            let ww = &net.ft_weights[usize::from(s.white_feats[i])];
            let bw = &net.ft_weights[usize::from(s.black_feats[i])];
            for j in 0..HIDDEN_SIZE {
                white[j] = white[j].wrapping_add(ww[j]);
                black[j] = black[j].wrapping_add(bw[j]);
            }
        }
        let (stm, nstm) = if s.side == 0 {
            (&white, &black)
        } else {
            (&black, &white)
        };
        let b = usize::from(s.bucket).min(OUTPUT_BUCKETS - 1);
        let ow = &net.out_weights[b];
        let mut acc_sum: i64 = 0;
        for j in 0..HIDDEN_SIZE {
            let v1 = i32::from(stm[j]).clamp(0, QA);
            acc_sum += i64::from(v1 * v1) * i64::from(ow[0][j]);
            let v2 = i32::from(nstm[j]).clamp(0, QA);
            acc_sum += i64::from(v2 * v2) * i64::from(ow[1][j]);
        }
        let scaled = acc_sum / i64::from(QA) + i64::from(net.out_bias[b]) * i64::from(QA);
        let cp = ((scaled * i64::from(EVAL_SCALE)) / (i64::from(QA) * i64::from(QB))) as f32;
        let pred = sigmoid_cp(cp);
        let diff = f64::from(pred - s.target);
        sum_sq += diff * diff;
    }
    (sum_sq / samples.len() as f64) as f32
}

/// Trains a quantized `(768 -> HIDDEN_SIZE)x2 -> 1` SCReLU NNUE using parallel mini-batch Adam.
pub fn train_nnue<F>(
    samples: &[NnueSample],
    config: &NnueTrainConfig,
    mut on_epoch: F,
) -> NnueTrainResult
where
    F: FnMut(usize, f32, f32, f32),
{
    if samples.is_empty() {
        return NnueTrainResult {
            network: NnueNetwork::default(),
            train_samples: 0,
            val_samples: 0,
            best_val_mse: 0.0,
            quantized_val_mse: 0.0,
        };
    }

    // Block-stratified 90/10 split (256-sample contiguous game blocks) so validation spans all
    // dataset files without leaking positions from the same game between train and validation.
    let mut indices: Vec<usize> = Vec::with_capacity((samples.len() * 9) / 10 + 1);
    let mut val_samples: Vec<NnueSample> = Vec::with_capacity(samples.len() / 10 + 1);
    for (i, s) in samples.iter().enumerate() {
        if samples.len() >= 1000 && (i / 256) % 10 == 9 {
            val_samples.push(s.clone());
        } else {
            indices.push(i);
        }
    }
    if val_samples.is_empty() {
        val_samples = samples.to_vec();
    }
    let mut rng = SplitMix64::new(config.seed ^ 0xA5A5_5A5A_1234_5678);

    let mut net = FloatNnue::random_init(config.seed);
    let mut m_sh = vec![[0.0f32; HIDDEN_SIZE]; BASE_FEATURES];
    let mut v_sh = vec![[0.0f32; HIDDEN_SIZE]; BASE_FEATURES];
    let mut m_ft = vec![[0.0f32; HIDDEN_SIZE]; INPUT_FEATURES];
    let mut v_ft = vec![[0.0f32; HIDDEN_SIZE]; INPUT_FEATURES];
    let mut m_fb = [0.0f32; HIDDEN_SIZE];
    let mut v_fb = [0.0f32; HIDDEN_SIZE];
    let mut m_ow = [[0.0f32; HIDDEN_SIZE * 2]; OUTPUT_BUCKETS];
    let mut v_ow = [[0.0f32; HIDDEN_SIZE * 2]; OUTPUT_BUCKETS];
    let mut m_ob = [0.0f32; OUTPUT_BUCKETS];
    let mut v_ob = [0.0f32; OUTPUT_BUCKETS];

    let batch_size = config.batch_size.max(1);
    let threads = config.threads.max(1);

    let beta1 = 0.9f32;
    let beta2 = 0.999f32;
    let eps = 1e-8f32;
    let weight_decay = 1e-4f32;
    let bucket_decay = 5e-4f32;
    let mut step = 0i32;

    let mut best_val_mse = f32::INFINITY;
    let mut best_quantized = net.quantize();
    let train_start = Instant::now();
    let mut last_report = Instant::now();
    let total_batches = indices.len().div_ceil(batch_size);
    // Pre-allocate per-worker FT gradient buffers once across all epochs/batches to avoid
    // tens of thousands of multi-megabyte heap allocations when scaling to 8kb x 512.
    let mut worker_ft: Vec<Vec<[f32; HIDDEN_SIZE]>> = (0..threads)
        .map(|_| vec![[0.0f32; HIDDEN_SIZE]; INPUT_FEATURES])
        .collect();

    for epoch in 1..=config.epochs {
        // Fisher-Yates shuffle of training sample indices.
        for i in (1..indices.len()).rev() {
            let j = (rng.next_u64() as usize) % (i + 1);
            indices.swap(i, j);
        }

        let frac = if config.epochs <= 1 {
            1.0
        } else {
            (epoch - 1) as f32 / (config.epochs - 1) as f32
        };
        let cosine = 0.5 * (1.0 + (std::f32::consts::PI * frac).cos());
        let lr = config.lr_end + (config.lr_start - config.lr_end) * cosine;

        let mut epoch_sq = 0.0f64;

        for (batch_idx, batch_ids) in indices.chunks(batch_size).enumerate() {
            step += 1;
            let num_workers = threads.min(batch_ids.len());
            let worker_chunk = batch_ids.len().div_ceil(num_workers);

            let (b_sq, g_fb, g_ow, g_ob) = thread::scope(|scope| {
                let mut handles = Vec::with_capacity(num_workers);
                let net_ref = &net;
                for (l_ft, sub) in worker_ft
                    .iter_mut()
                    .take(num_workers)
                    .zip(batch_ids.chunks(worker_chunk))
                {
                    handles.push(scope.spawn(move || {
                        for row in l_ft.iter_mut() {
                            row.fill(0.0);
                        }
                        let mut l_sq = 0.0f64;
                        let mut l_fb = [0.0f32; HIDDEN_SIZE];
                        let mut l_ow = [[0.0f32; HIDDEN_SIZE * 2]; OUTPUT_BUCKETS];
                        let mut l_ob = [0.0f32; OUTPUT_BUCKETS];

                        for &idx in sub {
                            let s = &samples[idx];
                            let (stm_pre, nstm_pre, raw) = net_ref.forward_raw(s);
                            let pred = 1.0 / (1.0 + (-raw * RAW_TO_LOGIT).exp());
                            let err = pred - s.target;
                            l_sq += f64::from(err * err);

                            let b = usize::from(s.bucket).min(OUTPUT_BUCKETS - 1);
                            let ow_ref = &net_ref.out_weights[b];
                            let ow_grad = &mut l_ow[b];

                            let d_raw = 2.0 * err * pred * (1.0 - pred) * RAW_TO_LOGIT;
                            l_ob[b] += d_raw;

                            let mut d_stm = [0.0f32; HIDDEN_SIZE];
                            let mut d_nstm = [0.0f32; HIDDEN_SIZE];
                            for j in 0..HIDDEN_SIZE {
                                let a1 = stm_pre[j].clamp(0.0, 1.0);
                                let a2 = nstm_pre[j].clamp(0.0, 1.0);
                                ow_grad[j] += d_raw * a1 * a1;
                                ow_grad[HIDDEN_SIZE + j] += d_raw * a2 * a2;
                                let g1 = if stm_pre[j] > 0.0 && stm_pre[j] < 1.0 {
                                    d_raw * ow_ref[j] * 2.0 * stm_pre[j]
                                } else {
                                    0.0
                                };
                                let g2 = if nstm_pre[j] > 0.0 && nstm_pre[j] < 1.0 {
                                    d_raw * ow_ref[HIDDEN_SIZE + j] * 2.0 * nstm_pre[j]
                                } else {
                                    0.0
                                };
                                d_stm[j] = g1;
                                d_nstm[j] = g2;
                                l_fb[j] += g1 + g2;
                            }

                            let n = usize::from(s.len);
                            let (stm_f, nstm_f) = if s.side == 0 {
                                (&s.white_feats[..n], &s.black_feats[..n])
                            } else {
                                (&s.black_feats[..n], &s.white_feats[..n])
                            };
                            for &f in stm_f {
                                let row = &mut l_ft[usize::from(f)];
                                for j in 0..HIDDEN_SIZE {
                                    row[j] += d_stm[j];
                                }
                            }
                            for &f in nstm_f {
                                let row = &mut l_ft[usize::from(f)];
                                for j in 0..HIDDEN_SIZE {
                                    row[j] += d_nstm[j];
                                }
                            }
                        }
                        (l_sq, l_fb, l_ow, l_ob)
                    }));
                }

                let mut tot_sq = 0.0f64;
                let mut acc_fb = [0.0f32; HIDDEN_SIZE];
                let mut acc_ow = [[0.0f32; HIDDEN_SIZE * 2]; OUTPUT_BUCKETS];
                let mut acc_ob = [0.0f32; OUTPUT_BUCKETS];
                for h in handles {
                    let (sq, fb, ow, ob) = h.join().unwrap();
                    tot_sq += sq;
                    for b in 0..OUTPUT_BUCKETS {
                        acc_ob[b] += ob[b];
                        for j in 0..HIDDEN_SIZE * 2 {
                            acc_ow[b][j] += ow[b][j];
                        }
                    }
                    for j in 0..HIDDEN_SIZE {
                        acc_fb[j] += fb[j];
                    }
                }
                (tot_sq, acc_fb, acc_ow, acc_ob)
            });

            epoch_sq += b_sq;
            let inv_b = 1.0 / batch_ids.len() as f32;
            let bc1 = 1.0 - beta1.powi(step);
            let bc2 = 1.0 - beta2.powi(step);

            let decay = 1.0 - lr * weight_decay;
            let res_decay = 1.0 - lr * bucket_decay;
            let active_ft = &worker_ft[..num_workers];

            // Parallelized reduction + factorized AdamW update for both `ft_shared` and `ft_weights`.
            thread::scope(|scope| {
                let sh_chunk = BASE_FEATURES.div_ceil(threads);
                for (ci, ((w_sh, m_c), v_c)) in net
                    .ft_shared
                    .chunks_mut(sh_chunk)
                    .zip(m_sh.chunks_mut(sh_chunk))
                    .zip(v_sh.chunks_mut(sh_chunk))
                    .enumerate()
                {
                    let base_offset = ci * sh_chunk;
                    scope.spawn(move || {
                        for local in 0..w_sh.len() {
                            let bf = base_offset + local;
                            let mut g_row = [0.0f32; HIDDEN_SIZE];
                            for w_buf in active_ft {
                                let mut fi = bf;
                                while fi < INPUT_FEATURES {
                                    let src = &w_buf[fi];
                                    for j in 0..HIDDEN_SIZE {
                                        g_row[j] += src[j];
                                    }
                                    fi += BASE_FEATURES;
                                }
                            }
                            for j in 0..HIDDEN_SIZE {
                                let g = g_row[j] * inv_b;
                                m_c[local][j] = beta1 * m_c[local][j] + (1.0 - beta1) * g;
                                v_c[local][j] = beta2 * v_c[local][j] + (1.0 - beta2) * g * g;
                                w_sh[local][j] = (w_sh[local][j] * decay
                                    - lr * (m_c[local][j] / bc1)
                                        / ((v_c[local][j] / bc2).sqrt() + eps))
                                    .clamp(-1.98, 1.98);
                            }
                        }
                    });
                }

                let ft_chunk = INPUT_FEATURES.div_ceil(threads);
                for (ci, ((w_ft, m_c), v_c)) in net
                    .ft_weights
                    .chunks_mut(ft_chunk)
                    .zip(m_ft.chunks_mut(ft_chunk))
                    .zip(v_ft.chunks_mut(ft_chunk))
                    .enumerate()
                {
                    let base_offset = ci * ft_chunk;
                    scope.spawn(move || {
                        for local in 0..w_ft.len() {
                            let f = base_offset + local;
                            let mut g_row = [0.0f32; HIDDEN_SIZE];
                            for w_buf in active_ft {
                                let src = &w_buf[f];
                                for j in 0..HIDDEN_SIZE {
                                    g_row[j] += src[j];
                                }
                            }
                            for j in 0..HIDDEN_SIZE {
                                let g = g_row[j] * inv_b;
                                m_c[local][j] = beta1 * m_c[local][j] + (1.0 - beta1) * g;
                                v_c[local][j] = beta2 * v_c[local][j] + (1.0 - beta2) * g * g;
                                w_ft[local][j] = (w_ft[local][j] * res_decay
                                    - lr * (m_c[local][j] / bc1)
                                        / ((v_c[local][j] / bc2).sqrt() + eps))
                                    .clamp(-1.98, 1.98);
                            }
                        }
                    });
                }
            });
            for j in 0..HIDDEN_SIZE {
                let g = g_fb[j] * inv_b;
                m_fb[j] = beta1 * m_fb[j] + (1.0 - beta1) * g;
                v_fb[j] = beta2 * v_fb[j] + (1.0 - beta2) * g * g;
                net.ft_bias[j] = (net.ft_bias[j]
                    - lr * (m_fb[j] / bc1) / ((v_fb[j] / bc2).sqrt() + eps))
                    .clamp(-1.98, 1.98);
            }
            for b in 0..OUTPUT_BUCKETS {
                for j in 0..HIDDEN_SIZE * 2 {
                    let g = g_ow[b][j] * inv_b;
                    m_ow[b][j] = beta1 * m_ow[b][j] + (1.0 - beta1) * g;
                    v_ow[b][j] = beta2 * v_ow[b][j] + (1.0 - beta2) * g * g;
                    net.out_weights[b][j] = (net.out_weights[b][j] * decay
                        - lr * (m_ow[b][j] / bc1) / ((v_ow[b][j] / bc2).sqrt() + eps))
                        .clamp(-1.98, 1.98);
                }
                let g = g_ob[b] * inv_b;
                m_ob[b] = beta1 * m_ob[b] + (1.0 - beta1) * g;
                v_ob[b] = beta2 * v_ob[b] + (1.0 - beta2) * g * g;
                net.out_bias[b] = (net.out_bias[b]
                    - lr * (m_ob[b] / bc1) / ((v_ob[b] / bc2).sqrt() + eps))
                    .clamp(-3.98, 3.98);
            }

            if let Some(interval) = config.progress_interval
                && last_report.elapsed() >= interval
            {
                let done_batches = batch_idx + 1;
                let pct = (done_batches as f64 / total_batches.max(1) as f64) * 100.0;
                println!(
                    "  [train] epoch {:2}/{:2} | batch {}/{} ({:.1}%) | elapsed={:.0}s",
                    epoch,
                    config.epochs,
                    done_batches,
                    total_batches,
                    pct,
                    train_start.elapsed().as_secs_f64()
                );
                let _ = io::stdout().flush();
                last_report = Instant::now();
            }
        }

        let train_mse = (epoch_sq / indices.len() as f64) as f32;
        let val_mse = net.eval_mse_par(&val_samples, threads);
        if val_mse < best_val_mse {
            best_val_mse = val_mse;
            best_quantized = net.quantize();
        }
        last_report = Instant::now();
        on_epoch(epoch, train_mse, val_mse, lr);
    }

    let q_mse = quantized_mse(&best_quantized, &val_samples);
    NnueTrainResult {
        network: best_quantized,
        train_samples: indices.len(),
        val_samples: val_samples.len(),
        best_val_mse,
        quantized_val_mse: q_mse,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nnue_trainer_reduces_mse_and_exports_valid_quantized_network() {
        let cfg = NnueTrainConfig::default();
        assert_eq!(cfg.epochs, 25);

        let empty = train_nnue(&[], &cfg, |_, _, _, _| {});
        assert_eq!(empty.train_samples, 0);
        assert_eq!(quantized_mse(&empty.network, &[]), 0.0);

        let tmp = std::env::temp_dir().join("chess_rs_nnue_train_unit_test.txt");
        let lines = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 | 0 | 0.5",
            "4k3/8/8/8/3Q4/8/8/4K3 w - - 0 1 | 900 | 1.0",
            "4k3/8/8/8/3q4/8/8/4K3 w - - 0 1 | -900 | 0.0",
            "4k3/8/8/8/3R4/8/8/4K3 b - - 0 1 | 500 | 1.0",
            "4k3/8/8/8/3r4/8/8/4K3 b - - 0 1 | -500 | 0.0",
            "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1 | 500 | 1.0",
            "6k1/5ppp/8/8/8/r7/5PPP/6K1 b - - 0 1 | -500 | 0.0",
            "4k3/8/8/4P3/8/8/8/4K3 w - - 0 1 | 150 | 0.8",
            "4k3/8/8/4p3/8/8/8/4K3 b - - 0 1 | -150 | 0.2",
            "r1bqkbnr/pppppppp/2n5/8/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 2 2 | 20 | 0.5",
        ];
        std::fs::write(&tmp, lines.join("\n")).unwrap();
        let samples = load_nnue_datasets(&[tmp.as_path()], 0.5, 2).unwrap();
        assert_eq!(samples.len(), 10);

        let train_cfg = NnueTrainConfig {
            epochs: 12,
            batch_size: 8,
            threads: 2,
            lr_start: 0.01,
            lr_end: 0.002,
            search_blend: 0.5,
            seed: 7,
            progress_interval: Some(Duration::ZERO),
        };
        let mut first_mse = 0.0f32;
        let mut last_mse = 0.0f32;
        let res = train_nnue(&samples, &train_cfg, |ep, tmse, _vmse, _lr| {
            if ep == 1 {
                first_mse = tmse;
            }
            last_mse = tmse;
        });
        assert!(last_mse < first_mse);
        assert!(res.quantized_val_mse.is_finite());

        // Serialized CNUE bytes round-trip cleanly.
        let bytes = res.network.to_bytes();
        let decoded = NnueNetwork::from_bytes(&bytes).expect("valid trained CNUE");
        assert_eq!(decoded, res.network);
        let _ = std::fs::remove_file(&tmp);
    }
}
