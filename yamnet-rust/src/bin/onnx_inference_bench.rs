use anyhow::{Context, Result};
use clap::{Parser, ValueEnum};
use serde::Serialize;
use std::fs::File;
use std::hint::black_box;
use std::io::BufWriter;
use std::path::PathBuf;
use std::time::Instant;
use yamnet_rust::inference::{YamnetModel, EMBEDDING_LEN, INPUT_LEN};

#[derive(Parser, Debug)]
#[command(
    author,
    version,
    about = "Offline ONNX inference benchmark for single-vs-batched scoring"
)]
struct Args {
    /// Path to an ONNX model file.
    #[arg(long)]
    model: PathBuf,

    /// Number of times to measure each path.
    #[arg(long, default_value_t = 50)]
    iterations: usize,

    /// Number of warmup iterations to run before timing.
    #[arg(long, default_value_t = 10)]
    warmup_iterations: usize,

    /// Number of spectrograms to compare in the batched run.
    #[arg(long, default_value_t = 3)]
    batch_size: usize,

    /// ONNX Runtime intra-op thread count.
    #[arg(long)]
    ort_threads: Option<usize>,

    /// Benchmark the scores-only path, embeddings path, or auto-select embeddings when available.
    #[arg(long, value_enum, default_value_t = BenchmarkMode::Auto)]
    mode: BenchmarkMode,

    /// Optional JSON summary output path.
    #[arg(long)]
    summary_json: Option<PathBuf>,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum BenchmarkMode {
    Auto,
    Scores,
    Embeddings,
}

#[derive(Clone, Copy, Debug, Serialize)]
enum ResolvedBenchmarkMode {
    Scores,
    Embeddings,
}

#[derive(Debug, Serialize)]
struct PathStats {
    total_ms: f64,
    per_frame_us: f64,
    frames_per_sec: f64,
}

#[derive(Debug, Serialize)]
struct BenchmarkSummary {
    model: String,
    resolved_mode: ResolvedBenchmarkMode,
    model_has_embeddings: bool,
    batch_size: usize,
    iterations: usize,
    warmup_iterations: usize,
    ort_threads: usize,
    total_frames: usize,
    single: PathStats,
    batched: PathStats,
    speedup: f64,
}

fn main() -> Result<()> {
    let args = Args::parse();
    if args.iterations == 0 {
        anyhow::bail!("--iterations must be >= 1");
    }
    if args.batch_size == 0 {
        anyhow::bail!("--batch-size must be >= 1");
    }

    let ort_threads = args.ort_threads.unwrap_or_else(|| {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .clamp(1, 4)
    });

    let mut model = YamnetModel::new(&args.model, ort_threads)?;
    let resolved_mode = resolve_mode(args.mode, model.has_embeddings())?;

    let mut single_input = vec![0.0f32; INPUT_LEN];
    synth_spectrogram(0, &mut single_input);
    let mut batched_input = vec![0.0f32; INPUT_LEN * args.batch_size];
    for chunk in batched_input.chunks_mut(INPUT_LEN) {
        chunk.copy_from_slice(&single_input);
    }

    for _ in 0..args.warmup_iterations {
        run_single_call(&mut model, resolved_mode, &single_input)?;
        run_batch_call(&mut model, resolved_mode, &batched_input, args.batch_size)?;
    }

    let single_start = Instant::now();
    for _ in 0..args.iterations {
        for _ in 0..args.batch_size {
            run_single_call(&mut model, resolved_mode, &single_input)?;
        }
    }
    let single_elapsed = single_start.elapsed();

    let batch_start = Instant::now();
    for _ in 0..args.iterations {
        run_batch_call(&mut model, resolved_mode, &batched_input, args.batch_size)?;
    }
    let batch_elapsed = batch_start.elapsed();

    let total_frames = args.iterations * args.batch_size;
    let single_stats = to_stats(single_elapsed, total_frames);
    let batched_stats = to_stats(batch_elapsed, total_frames);
    let speedup = if batched_stats.total_ms > 0.0 {
        single_stats.total_ms / batched_stats.total_ms
    } else {
        f64::INFINITY
    };

    let summary = BenchmarkSummary {
        model: args.model.display().to_string(),
        resolved_mode,
        model_has_embeddings: model.has_embeddings(),
        batch_size: args.batch_size,
        iterations: args.iterations,
        warmup_iterations: args.warmup_iterations,
        ort_threads,
        total_frames,
        single: single_stats,
        batched: batched_stats,
        speedup,
    };

    print_summary(&summary);

    if let Some(path) = args.summary_json.as_ref() {
        write_summary_json(path, &summary)?;
        println!("Summary JSON written to {}", path.display());
    }

    Ok(())
}

fn resolve_mode(mode: BenchmarkMode, has_embeddings: bool) -> Result<ResolvedBenchmarkMode> {
    match mode {
        BenchmarkMode::Scores => Ok(ResolvedBenchmarkMode::Scores),
        BenchmarkMode::Embeddings => {
            if has_embeddings {
                Ok(ResolvedBenchmarkMode::Embeddings)
            } else {
                anyhow::bail!(
                    "Requested embeddings mode but the model does not expose a 1024-d embedding output"
                );
            }
        }
        BenchmarkMode::Auto => {
            if has_embeddings {
                Ok(ResolvedBenchmarkMode::Embeddings)
            } else {
                Ok(ResolvedBenchmarkMode::Scores)
            }
        }
    }
}

fn run_single_call(
    model: &mut YamnetModel,
    mode: ResolvedBenchmarkMode,
    single_input: &[f32],
) -> Result<()> {
    match mode {
        ResolvedBenchmarkMode::Scores => {
            let scores = model.predict(black_box(single_input))?;
            black_box(scores.len());
        }
        ResolvedBenchmarkMode::Embeddings => {
            let view = model.predict_with_embeddings(black_box(single_input))?;
            black_box(view.scores.len());
            if let Some(embeddings) = view.embeddings {
                black_box(embeddings.len());
                black_box(EMBEDDING_LEN);
            }
        }
    }
    Ok(())
}

fn run_batch_call(
    model: &mut YamnetModel,
    mode: ResolvedBenchmarkMode,
    batched_input: &[f32],
    batch_size: usize,
) -> Result<()> {
    match mode {
        ResolvedBenchmarkMode::Scores => {
            let scores = model.predict_batch_scores(black_box(batched_input), batch_size)?;
            black_box(scores.len());
        }
        ResolvedBenchmarkMode::Embeddings => {
            let view = model.predict_batch_with_embeddings(black_box(batched_input), batch_size)?;
            black_box(view.len());
            if let Some(embeddings) = view.embeddings {
                black_box(embeddings.len());
                black_box(EMBEDDING_LEN);
            }
        }
    }
    Ok(())
}

fn synth_spectrogram(seed: u64, out: &mut [f32]) {
    let seed_f = seed as f32;
    for (idx, value) in out.iter_mut().enumerate() {
        let t = idx as f32 + seed_f * 13.0;
        let a = (t * 0.0173).sin();
        let b = (t * 0.0097 + seed_f * 0.1).cos();
        let c = (t * 0.0031).sin();
        *value = 0.08 * a + 0.04 * b + 0.02 * c;
    }
}

fn to_stats(elapsed: std::time::Duration, total_frames: usize) -> PathStats {
    let total_ms = elapsed.as_secs_f64() * 1000.0;
    let per_frame_us = if total_frames == 0 {
        0.0
    } else {
        elapsed.as_secs_f64() * 1_000_000.0 / total_frames as f64
    };
    let frames_per_sec = if elapsed.as_secs_f64() > 0.0 {
        total_frames as f64 / elapsed.as_secs_f64()
    } else {
        0.0
    };
    PathStats {
        total_ms,
        per_frame_us,
        frames_per_sec,
    }
}

fn print_summary(summary: &BenchmarkSummary) {
    println!(
        "ONNX inference benchmark: model='{}' mode={:?} embeddings={} batch_size={} iterations={} warmup={} ort_threads={} total_frames={}",
        summary.model,
        summary.resolved_mode,
        summary.model_has_embeddings,
        summary.batch_size,
        summary.iterations,
        summary.warmup_iterations,
        summary.ort_threads,
        summary.total_frames
    );
    println!(
        "Single  : {:8.2} ms total | {:8.2} us/frame | {:8.1} frames/s",
        summary.single.total_ms, summary.single.per_frame_us, summary.single.frames_per_sec
    );
    println!(
        "Batched  : {:8.2} ms total | {:8.2} us/frame | {:8.1} frames/s",
        summary.batched.total_ms, summary.batched.per_frame_us, summary.batched.frames_per_sec
    );
    println!("Speedup  : {:8.2}x", summary.speedup);
}

fn write_summary_json(path: &PathBuf, summary: &BenchmarkSummary) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("failed to create {}", parent.display()))?;
        }
    }

    let file =
        File::create(path).with_context(|| format!("failed to create {}", path.display()))?;
    let writer = BufWriter::new(file);
    serde_json::to_writer_pretty(writer, summary)
        .with_context(|| format!("failed to write {}", path.display()))?;
    Ok(())
}
