#[path = "advanced/filter.rs"]
mod filter;
#[path = "ti_inputs.rs"]
mod inputs;

use std::sync::Arc;
use bullet_lib::{
    game::{
        formats::bulletformat::ChessBoard,
        inputs::{ChessBucketsMirrored, SparseInputType},
        outputs::{MaterialCount, OutputBuckets},
    },
    trainer::schedule::{
        lr::{self, LrScheduler},
        wdl,
    },
    value::{
        loader::{ViriBinpackLoader, viribinpack::ViriFilter},
        save::save_to_checkpoint,
    },
    wdl::WdlScheduler,
};
use bullet_trainer::{
    model::{
        DenseInput, InitSettings, ModelDefinition, ModelEvaluator, ModelInputs,
        ModelInputsMapper, ModelWeights, SavedFormat, SparseInput,
    },
    optimiser::{
        Optimiser,
        Parallelism,
        adam::{AdamW, AdamWParams},
    },
    reader::ReadMapLoader,
    run::{DefaultDevice, HostPool, TrainingSchedule, TrainingSteps, train},
};

const L1_SIZE: usize = 384;
const L2_SIZE: usize = 16;
const L3_SIZE: usize = 32;
const NUM_OUTPUT_BUCKETS: usize = 8;

const SCALE: f32 = 400.0;
const Q0: i16 = 255;
const Q1: i16 = 128;
const Q: i16 = 64;

#[rustfmt::skip]
const BUCKET_LAYOUT: [usize; 32] = [
    0, 0, 1, 1,
    2, 2, 2, 2,
    3, 3, 3, 3,
    3, 3, 3, 3,
    3, 3, 3, 3,
    3, 3, 3, 3,
    3, 3, 3, 3,
    3, 3, 3, 3,
];
const NUM_INPUT_BUCKETS: usize = 4;

const FT_SHIFT: usize = 8;
const FT_SHIFT_SCALE: f32 = Q0 as f32 / ((1 << FT_SHIFT) as f32);
const L1_RANGE: f32 = (i8::MAX as f32 / Q1 as f32) * FT_SHIFT_SCALE * FT_SHIFT_SCALE;

struct EvoArgs {
    start_sb: usize,
    end_sb: usize,
    total_sb: usize,
    wdl_start: f32,
    wdl_end: f32,
    lr_mult: f32,
    resume: Option<String>,
    out_dir: String,
    data_path: Option<String>,
    buffer_mb: usize,
    loader_threads: usize,
    mapper_threads: usize,
}

fn parse_args() -> EvoArgs {
    let args: Vec<String> = std::env::args().collect();
    let get = |flag: &str| -> Option<String> {
        args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1)).cloned()
    };

    let wdl_start: f32 = get("--wdl").map(|s| s.parse().unwrap()).unwrap_or(0.45);
    // --wdl-end verilmezse sabit WDL (evrimsel mod), verilirse lineer WDL (baseline kıyaslaması için!)
    let wdl_end: f32 = get("--wdl-end").map(|s| s.parse().unwrap()).unwrap_or(wdl_start);

    EvoArgs {
        start_sb: get("--start-sb").map(|s| s.parse().unwrap()).unwrap_or(1),
        end_sb: get("--end-sb").map(|s| s.parse().unwrap()).unwrap_or(40),
        total_sb: get("--total-sb").map(|s| s.parse().unwrap()).unwrap_or(480),
        wdl_start,
        wdl_end,
        lr_mult: get("--lr-mult").map(|s| s.parse().unwrap()).unwrap_or(1.0),
        resume: get("--resume"),
        out_dir: get("--out").unwrap_or_else(|| "checkpoints/evo_out".to_string()),
        data_path: get("--data"),
        buffer_mb: get("--buffer-mb").map(|s| s.parse().unwrap()).unwrap_or(4096),
        loader_threads: get("--loader-threads").map(|s| s.parse().unwrap()).unwrap_or(6),
        mapper_threads: get("--mapper-threads").map(|s| s.parse().unwrap()).unwrap_or(5),
    }
}

fn build_bbs(pos: &ChessBoard) -> [u64; 8] {
    let mut bbs = [0u64; 8];
    for (pc, sq) in pos.into_iter() {
        let bit = 1 << sq;
        bbs[usize::from(pc & 8 > 0)] |= bit;
        bbs[2 + usize::from(pc & 7)] |= bit;
    }
    bbs
}

#[derive(Clone)]
struct ThreatInputs {
    threats: Arc<inputs::Threats>,
}

impl ThreatInputs {
    fn new() -> Self {
        Self { threats: Arc::new(inputs::Threats::new()) }
    }
    fn num_inputs(&self) -> usize {
        self.threats.num_inputs()
    }
    fn max_active(&self) -> usize {
        self.threats.max_active()
    }
    fn map_features(&self, pos: &ChessBoard, on_stm: impl FnMut(usize), on_ntm: impl FnMut(usize)) {
        let bbs = build_bbs(pos);
        self.threats.map(bbs, on_stm, on_ntm);
    }
}

pub type InputTy = ((((SparseInput, SparseInput), SparseInput), SparseInput), DenseInput<f32>);

fn main() {
    let args = parse_args();
    let is_kaggle = std::path::Path::new("/kaggle").exists();

    let default_data_path = if is_kaggle {
        "/kaggle/input/datasets/adrianladoni/combined-multilayer-60m-ti-30m-games/combined-multilayer-60m-ti-30m-games.vf"
    } else {
        "../combined-multilayer-45m-games.vf"
    };

    let data_path_owned = args.data_path.clone().unwrap_or_else(|| default_data_path.to_string());
    let data_path = data_path_owned.as_str();
    let (loader_threads, mapper_threads) = (args.loader_threads, args.mapper_threads);
    let buffer_size_mb = args.buffer_mb;

    println!(
        "Evo config: SB {} -> {} (total={}) | WDL {:.2}->{:.2} | lr_mult={:.3} | buf={}MB | threads=({},{}) | out={}",
        args.start_sb, args.end_sb, args.total_sb,
        args.wdl_start, args.wdl_end, args.lr_mult,
        buffer_size_mb, loader_threads, mapper_threads, args.out_dir
    );

    let psqt = ChessBucketsMirrored::new(BUCKET_LAYOUT);
    let threats = ThreatInputs::new();
    let output_buckets = MaterialCount::<NUM_OUTPUT_BUCKETS>;

    let model_inputs = ModelInputs::default()
        .add_sparse("stm/threats", (threats.num_inputs(), 1), threats.max_active())
        .add_sparse("ntm/threats", (threats.num_inputs(), 1), threats.max_active())
        .add_sparse("stm/psqt", (psqt.num_inputs(), 1), psqt.max_active())
        .add_sparse("ntm/psqt", (psqt.num_inputs(), 1), psqt.max_active())
        .add_sparse("buckets", (NUM_OUTPUT_BUCKETS, 1), 1)
        .add_dense("targets", (1, 1));

    let defn = ModelDefinition::build(
        &model_inputs,
        |builder, (((((stm_threats, ntm_threats), stm_psqt), ntm_psqt), output_buckets), target)| {
            let mut l0_psqt = builder.new_weights(
                "l0/psqt",
                (L1_SIZE, psqt.num_inputs()),
                InitSettings::Normal { mean: 0.0, stdev: (2f32 / 32.0).sqrt() },
            );
            let l0_threats = builder.new_affine("l0/threats", threats.num_inputs(), L1_SIZE);

            let l0f = builder.new_weights("l0/fac", (L1_SIZE, 768), InitSettings::Zeroed);
            l0_psqt = l0_psqt + l0f.repeat(NUM_INPUT_BUCKETS);

            let l1 = builder.new_affine("l1", 2 * L1_SIZE, NUM_OUTPUT_BUCKETS * L2_SIZE);
            let l2 = builder.new_affine("l2", L2_SIZE, NUM_OUTPUT_BUCKETS * L3_SIZE);
            let l3 = builder.new_affine("l3", L3_SIZE, NUM_OUTPUT_BUCKETS);

            let stm_hidden = (l0_psqt.matmul(stm_psqt) + l0_threats.forward(stm_threats)).screlu();
            let ntm_hidden = (l0_psqt.matmul(ntm_psqt) + l0_threats.forward(ntm_threats)).screlu();

            let hidden_layer = stm_hidden.concat(ntm_hidden);

            let l1_out = l1.forward(hidden_layer).select(output_buckets).screlu();
            let l2_out = l2.forward(l1_out).select(output_buckets).crelu();
            let output = l3.forward(l2_out).select(output_buckets);

            let loss = output.sigmoid().squared_error(target);

            (Some(loss.reduce_sum_batch()), vec![("output".to_string(), output)])
        },
    );

    let num_devices = DefaultDevice::count().unwrap();
    println!("Detected {num_devices} device(s)");
    let devices: Vec<_> = (0..num_devices).map(|id| DefaultDevice::new(id as i32).unwrap()).collect();
    let device = devices[0].clone();

    let parallelism = if devices.len() > 1 {
        println!("Using Tensor Parallelism across {} devices", devices.len());
        Parallelism::Tensor
    } else {
        println!("Using Single Device / Data Parallelism");
        Parallelism::Data
    };

    let weights = ModelWeights::new(&defn, 12412421);
    let params = AdamWParams::default();
    let mut evaluator = ModelEvaluator::new(&defn, device.clone()).unwrap();
    let mut optimiser =
        Optimiser::<_, AdamW<_>>::with_parallelism(defn, weights, &devices, parallelism, params).unwrap();

    if let Some(ref resume_dir) = args.resume {
        let state_path = format!("{resume_dir}/optimiser_state");
        println!("Resuming optimiser state from [{state_path}]...");
        optimiser
            .load_from_checkpoint(&state_path)
            .expect("Failed to load optimiser checkpoint!");
    }

    let saved_format = vec![
        SavedFormat::id("l0/psqt")
            .transform(|store, weights| {
                let factoriser = store.get("l0/fac").values.f32().repeat(NUM_INPUT_BUCKETS);
                weights.into_iter().zip(factoriser).map(|(a, b)| a + b).collect()
            })
            .round()
            .quantise::<i16>(Q0),
        SavedFormat::id("l0/threatsw").round().quantise::<i16>(Q0),
        SavedFormat::id("l0/threatsb").round().quantise::<i16>(Q0),
        SavedFormat::id("l1w")
            .transform(|_, values| {
                values.iter().map(|f| f / (FT_SHIFT_SCALE * FT_SHIFT_SCALE)).collect()
            })
            .round()
            .quantise::<i8>(Q1),
        SavedFormat::id("l1b").round().quantise::<i32>(i32::from(Q) * 256),
        SavedFormat::id("l2w").round().quantise::<i32>(i32::from(Q)),
        SavedFormat::id("l2b").round().quantise::<i32>(i32::from(Q).pow(3)),
        SavedFormat::id("l3w").round().quantise::<i32>(i32::from(Q)),
        SavedFormat::id("l3b").round().quantise::<i32>(i32::from(Q).pow(4)),
    ];

    let l0_clip = AdamWParams { max_weight: 0.99, min_weight: -0.99, ..Default::default() };
    optimiser.set_params_for_weight("l0/psqt", l0_clip);
    optimiser.set_params_for_weight("l0/fac", l0_clip);
    optimiser.set_params_for_weight("l0/threatsw", l0_clip);

    let l1_clip = AdamWParams { max_weight: L1_RANGE, min_weight: -L1_RANGE, ..Default::default() };
    optimiser.set_params_for_weight("l1w", l1_clip);

    let cosine = lr::CosineDecayLR {
        initial_lr: 0.001 * args.lr_mult,
        final_lr: 0.001 * 0.3f32.powi(5) * args.lr_mult,
        final_superbatch: args.total_sb,
    };

    let lr_schedule = if args.start_sb == 1 {
        lr::Warmup { inner: cosine, warmup_batches: 800 }.boxed()
    } else {
        cosine.boxed()
    };

    let schedule = TrainingSchedule {
        steps: TrainingSteps {
            batch_size: 16_384,
            batches_per_superbatch: 6104,
            start_superbatch: args.start_sb,
            end_superbatch: args.end_sb,
        },
        lr_schedule,
        log_rate: 256,
        track_grad_norms: false,
    };

    let reader = ViriBinpackLoader::new(
        data_path,
        buffer_size_mb,
        loader_threads,
        ViriFilter::Custom(filter::should_keep),
    );

    let wdl_start = args.wdl_start;
    let wdl_end = args.wdl_end;
    let total_sb = args.total_sb;

    let make_mapper = |psqt: ChessBucketsMirrored,
                       threats: ThreatInputs,
                       output_buckets: MaterialCount<NUM_OUTPUT_BUCKETS>| {
        ModelInputsMapper::build(
            &model_inputs,
            move |pos, step, (((((stm_threats, ntm_threats), stm_psqt), ntm_psqt), buckets), target)| {
                let mut cnt = 0;
                psqt.map_features(pos, |stm, ntm| {
                    stm_psqt[cnt] = stm.try_into().unwrap();
                    ntm_psqt[cnt] = ntm.try_into().unwrap();
                    cnt += 1;
                });
                if cnt < psqt.max_active() {
                    stm_psqt[cnt] = -1;
                    ntm_psqt[cnt] = -1;
                }

                let mut stm_cnt = 0;
                let mut ntm_cnt = 0;
                threats.map_features(
                    pos,
                    |stm| {
                        stm_threats[stm_cnt] = stm.try_into().unwrap();
                        stm_cnt += 1;
                    },
                    |ntm| {
                        ntm_threats[ntm_cnt] = ntm.try_into().unwrap();
                        ntm_cnt += 1;
                    },
                );
                if stm_cnt < threats.max_active() {
                    stm_threats[stm_cnt] = -1;
                }
                if ntm_cnt < threats.max_active() {
                    ntm_threats[ntm_cnt] = -1;
                }

                let bucket = output_buckets.bucket(pos);
                buckets[0] = bucket as i32;

                let result = f32::from(pos.result) / 2.0;
                let score = 1.0 / (1.0 + (f32::from(-pos.score) / SCALE).exp());
                let wdl_scheduler = wdl::LinearWDL { start: wdl_start, end: wdl_end };
                let lambda = wdl_scheduler.blend(step.batch(), step.superbatch(), total_sb);
                target[0] = lambda * result + (1. - lambda) * score;
            },
        )
    };

    let mapper = make_mapper(psqt, threats.clone(), output_buckets);
    let eval_mapper = make_mapper(psqt, threats, output_buckets);

    let out_dir = args.out_dir.clone();
    let end_sb = args.end_sb;

    train(
        &mut optimiser,
        schedule,
        ReadMapLoader::new(reader, mapper, mapper_threads as u8),
        |_, _, _| {},
        |optimiser, step| {
            let superbatch = step.superbatch();
            if superbatch == end_sb {
                std::fs::create_dir_all(&out_dir).unwrap();
                save_to_checkpoint(optimiser, &saved_format, &out_dir);
                println!("Saved evolution checkpoint -> [{out_dir}] (sb={superbatch})");
            }
        },
    )
    .unwrap();

    evaluator.load_device_weights(optimiser.weights()).unwrap();
    let pool = HostPool::new(device.clone());

    for fen in [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    ] {
        let pos = format!("{fen} | 0 | 0.0").parse().unwrap();
        let inputs = eval_mapper
            .map(&pool, &[pos], Default::default(), 1)
            .unwrap()
            .to_device(&device)
            .unwrap();
        let output = evaluator.evaluate(&inputs).unwrap().get("output").unwrap();
        let [value] = output.to_host().unwrap().f32()[..] else { panic!() };
        println!("SANITY EVAL [{fen}] => {:.1} cp", SCALE * value);
    }
}