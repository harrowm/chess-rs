//! Ultra-fast CUDA NNUE trainer for `chess-rs` powered by `bullet_lib` (`jw1912/bullet`).
//!
//! Trains the exact `(8x768 -> HL)x2 -> 8` SCReLU architecture of `src/eval/nnue.rs` with
//! mirrored king buckets, factorised virtual base weights (`l0f`), material-count output buckets,
//! and overflow-safe SIMD quantization (`QA = 255`, `QB = 128`, `|l1w_q| <= 127`), then wraps the
//! final quantized checkpoint with the 12-byte `CNUE` v3 header directly into `nnue_default.cnue`.
//!
//! Usage (on Kaggle GPU):
//!     cargo run --release -- \
//!         --data /kaggle/input/chess-rs-datagen/gen6.data \
//!         --out /kaggle/working/nnue_default.cnue \
//!         --superbatches 80 --lr-start 0.0015 --lr-end 0.0001 --wdl 0.50

use std::env;
use std::fs::{self, File};
use std::io::Write;
use std::path::PathBuf;

use bullet_lib::{
    game::{
        inputs::{ChessBucketsMirrored, get_num_buckets},
        outputs::MaterialCount,
    },
    nn::{
        InitSettings, Shape,
        optimiser::{AdamW, AdamWParams},
    },
    trainer::{
        save::SavedFormat,
        schedule::{TrainingSchedule, TrainingSteps, lr, wdl},
        settings::LocalSettings,
    },
    value::{ValueTrainerBuilder, loader::DirectSequentialDataLoader},
};

/// Exact 8-mirrored-king-bucket geometry matching `src/eval/nnue.rs`.
#[rustfmt::skip]
const BUCKET_LAYOUT_8: [usize; 32] = [
    0, 0, 1, 1, // rank 1 (a1..b1 -> 0, c1..d1 -> 1; mirrored e1..f1 -> 1, g1..h1 -> 0)
    2, 2, 3, 3, // rank 2
    4, 4, 5, 5, // rank 3
    4, 4, 5, 5, // rank 4
    6, 6, 6, 6, // rank 5
    6, 6, 6, 6, // rank 6
    7, 7, 7, 7, // rank 7
    7, 7, 7, 7, // rank 8
];

/// 16-mirrored-king-bucket geometry: dedicated buckets for every mirrored square on ranks 1–2,
/// plus wing/center splits on ranks 3, 4, 5–6, and 7–8.
#[rustfmt::skip]
const BUCKET_LAYOUT_16: [usize; 32] = [
     0,  1,  2,  3, // rank 1
     4,  5,  6,  7, // rank 2
     8,  8,  9,  9, // rank 3
    10, 10, 11, 11, // rank 4
    12, 12, 13, 13, // rank 5
    12, 12, 13, 13, // rank 6
    14, 14, 15, 15, // rank 7
    14, 14, 15, 15, // rank 8
];

const NUM_OUTPUT_BUCKETS: usize = 8;
const QA: i16 = 255;
const QB: i16 = 128;

struct CliArgs {
    data_paths: Vec<String>,
    out_cnue: PathBuf,
    checkpoints_dir: String,
    net_id: String,
    king_buckets: usize,
    pairwise: bool,
    hl_size: usize,
    superbatches: usize,
    batches_per_superbatch: usize,
    batch_size: usize,
    lr_start: f32,
    lr_end: f32,
    wdl_weight: f32,
    threads: usize,
    save_rate: usize,
    resume_dir: Option<String>,
    start_superbatch: usize,
}

fn parse_args() -> CliArgs {
    let mut args = CliArgs {
        data_paths: Vec::new(),
        out_cnue: PathBuf::from("nnue_default.cnue"),
        checkpoints_dir: "checkpoints".to_string(),
        net_id: "chess_rs_8kb".to_string(),
        king_buckets: 8,
        pairwise: false,
        hl_size: 256,
        superbatches: 80,
        batches_per_superbatch: 6_104, // ~100M positions per superbatch at batch_size = 16,384
        batch_size: 16_384,
        lr_start: 0.0015,
        lr_end: 0.0001,
        wdl_weight: 0.50,
        threads: 4,
        save_rate: 10,
        resume_dir: None,
        start_superbatch: 1,
    };

    let mut it = env::args().skip(1);
    while let Some(flag) = it.next() {
        let next_val = |it: &mut std::iter::Skip<env::Args>, name: &str| -> String {
            it.next()
                .unwrap_or_else(|| panic!("missing value for {name}"))
        };
        match flag.as_str() {
            "--data" => args.data_paths.push(next_val(&mut it, "--data")),
            "--out" => args.out_cnue = PathBuf::from(next_val(&mut it, "--out")),
            "--checkpoints" => args.checkpoints_dir = next_val(&mut it, "--checkpoints"),
            "--net-id" => args.net_id = next_val(&mut it, "--net-id"),
            "--king-buckets" => {
                args.king_buckets = next_val(&mut it, "--king-buckets").parse().unwrap();
            }
            "--pairwise" => args.pairwise = true,
            "--hidden-size" => {
                args.hl_size = next_val(&mut it, "--hidden-size").parse().unwrap();
            }
            "--superbatches" => {
                args.superbatches = next_val(&mut it, "--superbatches").parse().unwrap();
            }
            "--batches-per-sb" => {
                args.batches_per_superbatch =
                    next_val(&mut it, "--batches-per-sb").parse().unwrap();
            }
            "--batch-size" => {
                args.batch_size = next_val(&mut it, "--batch-size").parse().unwrap();
            }
            "--lr-start" => {
                args.lr_start = next_val(&mut it, "--lr-start").parse().unwrap();
            }
            "--lr-end" => {
                args.lr_end = next_val(&mut it, "--lr-end").parse().unwrap();
            }
            "--wdl" => {
                args.wdl_weight = next_val(&mut it, "--wdl").parse().unwrap();
            }
            "--threads" => {
                args.threads = next_val(&mut it, "--threads").parse().unwrap();
            }
            "--save-rate" => {
                args.save_rate = next_val(&mut it, "--save-rate").parse().unwrap();
            }
            "--resume" => {
                args.resume_dir = Some(next_val(&mut it, "--resume"));
            }
            "--start-superbatch" => {
                args.start_superbatch = next_val(&mut it, "--start-superbatch").parse().unwrap();
            }
            other => panic!("unknown flag: {other}"),
        }
    }

    assert!(
        !args.data_paths.is_empty(),
        "provide at least one --data <path.data> argument"
    );
    args
}

/// Wraps `bullet`'s raw quantized binary checkpoint with `chess-rs`'s 12-byte `CNUE` v3/v4 header.
/// Version 3 = SCReLU (`2 * HL` output weights per bucket); Version 4 = Pairwise CReLU (`HL` output weights per bucket).
fn wrap_as_cnue(
    raw_quantised_path: &PathBuf,
    out_cnue: &PathBuf,
    num_kb: usize,
    hl_size: usize,
    pairwise: bool,
) {
    let raw = fs::read(raw_quantised_path).unwrap_or_else(|e| {
        panic!(
            "failed to read bullet quantised checkpoint {}: {e}",
            raw_quantised_path.display()
        )
    });

    let l1_in = if pairwise { hl_size } else { 2 * hl_size };
    let expected_body = (num_kb * 768 * hl_size + hl_size + NUM_OUTPUT_BUCKETS * (l1_in + 1)) * 2;
    let padded_body = expected_body.next_multiple_of(64);
    assert!(
        raw.len() == expected_body || raw.len() == padded_body,
        "quantised body byte length mismatch (got {}, expected {expected_body} or 64B-padded {padded_body})",
        raw.len()
    );
    let body = &raw[..expected_body];

    if let Some(parent) = out_cnue.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).expect("failed to create output directory");
    }

    let version: u16 = if pairwise { 4 } else { 3 };
    let mut fout = File::create(out_cnue).expect("failed to create output .cnue file");
    fout.write_all(b"CNUE").unwrap();
    fout.write_all(&version.to_le_bytes()).unwrap();
    fout.write_all(&(hl_size as u16).to_le_bytes()).unwrap();
    fout.write_all(&(NUM_OUTPUT_BUCKETS as u16).to_le_bytes())
        .unwrap();
    fout.write_all(&(num_kb as u16).to_le_bytes()).unwrap();
    fout.write_all(body).unwrap();

    println!(
        "Exported CNUE v{version} network: {} ({} bytes, KB={num_kb}, HL={hl_size}, OB={NUM_OUTPUT_BUCKETS}, pairwise={pairwise})",
        out_cnue.display(),
        12 + body.len()
    );
}

fn main() {
    let args = parse_args();
    let hl_size = args.hl_size;
    let pairwise = args.pairwise;
    let layout = match args.king_buckets {
        8 => BUCKET_LAYOUT_8,
        16 => BUCKET_LAYOUT_16,
        other => panic!("unsupported --king-buckets {other} (supported: 8, 16)"),
    };
    let num_kb = get_num_buckets(&layout);
    assert_eq!(num_kb, args.king_buckets);
    let l1_in = if pairwise { hl_size } else { 2 * hl_size };

    let mut trainer = ValueTrainerBuilder::default()
        .dual_perspective()
        .optimiser(AdamW)
        .inputs(ChessBucketsMirrored::new(layout))
        .output_buckets(MaterialCount::<NUM_OUTPUT_BUCKETS>)
        .save_format(&[
            // Fold factoriser base weights `l0f` into every king bucket of `l0w`, then quantise by QA=255.
            SavedFormat::id("l0w")
                .transform(move |store, weights| {
                    let factoriser = store.get("l0f").values.f32().repeat(num_kb);
                    weights
                        .into_iter()
                        .zip(factoriser)
                        .map(|(a, b)| (a + b).clamp(-1.98, 1.98))
                        .collect()
                })
                .round()
                .quantise::<i16>(QA),
            SavedFormat::id("l0b").round().quantise::<i16>(QA),
            // Transpose [OB, l1_in] column-major -> [OB][l1_in] row-major and quantise by QB=128.
            SavedFormat::id("l1w")
                .round()
                .quantise::<i16>(QB)
                .transpose(),
            // `src/eval/nnue.rs` multiplies `out_bias` by QA at inference, so store quantised by QB=128.
            SavedFormat::id("l1b").round().quantise::<i16>(QB),
        ])
        .loss_fn(|output, target| output.sigmoid().squared_error(target))
        .build(|builder, stm_inputs, ntm_inputs, output_buckets| {
            let l0f = builder.new_weights("l0f", Shape::new(hl_size, 768), InitSettings::Zeroed);
            let expanded_factoriser = l0f.repeat(num_kb);

            let mut l0 = builder.new_affine("l0", 768 * num_kb, hl_size);
            l0.init_with_effective_input_size(32);
            l0.weights = l0.weights + expanded_factoriser;

            let l1 = builder.new_affine("l1", l1_in, NUM_OUTPUT_BUCKETS);

            let hidden_layer = if pairwise {
                let ft = |input, start, end| l0.slice(start, end).forward(input).crelu();
                let stm_hidden =
                    ft(stm_inputs, 0, hl_size / 2) * ft(stm_inputs, hl_size / 2, hl_size);
                let ntm_hidden =
                    ft(ntm_inputs, 0, hl_size / 2) * ft(ntm_inputs, hl_size / 2, hl_size);
                stm_hidden.concat(ntm_hidden)
            } else {
                let stm_hidden = l0.forward(stm_inputs).screlu();
                let ntm_hidden = l0.forward(ntm_inputs).screlu();
                stm_hidden.concat(ntm_hidden)
            };
            l1.forward(hidden_layer).select(output_buckets)
        });

    // Factoriser + overflow-safe SIMD output weight bounds (`|l1w_q| <= 127` for i16 SCReLU).
    let ft_clip = AdamWParams {
        max_weight: 0.99,
        min_weight: -0.99,
        ..Default::default()
    };
    let out_clip = AdamWParams {
        max_weight: 127.0 / f32::from(QB),
        min_weight: -127.0 / f32::from(QB),
        ..Default::default()
    };
    trainer.optimiser.set_params_for_weight("l0w", ft_clip);
    trainer.optimiser.set_params_for_weight("l0f", ft_clip);
    trainer.optimiser.set_params_for_weight("l1w", out_clip);

    if let Some(ref resume_path) = args.resume_dir {
        println!(
            "Resuming from checkpoint {} at superbatch {}/{}",
            resume_path, args.start_superbatch, args.superbatches
        );
        trainer.load_from_checkpoint(resume_path);
    }

    let schedule = TrainingSchedule {
        net_id: args.net_id.clone(),
        eval_scale: 400.0,
        steps: TrainingSteps {
            batch_size: args.batch_size,
            batches_per_superbatch: args.batches_per_superbatch,
            start_superbatch: args.start_superbatch,
            end_superbatch: args.superbatches,
        },
        wdl_scheduler: wdl::ConstantWDL {
            value: args.wdl_weight,
        },
        lr_scheduler: lr::CosineDecayLR {
            initial_lr: args.lr_start,
            final_lr: args.lr_end,
            final_superbatch: args.superbatches,
        },
        save_rate: args.save_rate,
    };

    let settings = LocalSettings {
        threads: args.threads,
        test_set: None,
        output_directory: &args.checkpoints_dir,
        batch_queue_size: 32,
    };

    let path_refs: Vec<&str> = args.data_paths.iter().map(String::as_str).collect();
    let dataloader = DirectSequentialDataLoader::new(&path_refs);

    trainer.run(&schedule, &settings, &dataloader);

    // Bullet writes the final checkpoint to `<checkpoints>/<net_id>-<superbatches>/quantised.bin`.
    let final_raw = PathBuf::from(&args.checkpoints_dir)
        .join(format!("{}-{}", args.net_id, args.superbatches))
        .join("quantised.bin");
    wrap_as_cnue(&final_raw, &args.out_cnue, num_kb, hl_size, pairwise);
}
