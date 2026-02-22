use clap::Parser;
use std::time::{Duration, Instant};
use yamnet_rust::{
    feature_extraction::FeatureExtractor, inference::YamnetModel, CHUNK_DURATION_SEC,
    CHUNK_SAMPLES, MEL_BANDS, PATCH_FRAMES,
};

#[derive(Parser, Debug)]
#[command(
    author,
    version,
    about = "Offline speed-pass harness (no microphone) for FFT+inference timing and deadline misses"
)]
struct Args {
    /// Path to ONNX model.
    #[arg(long, default_value = "../yamnet_with_embeddings.onnx")]
    model: String,

    /// Run duration in seconds (excluding warmup).
    #[arg(long, default_value_t = 30.0)]
    seconds: f32,

    /// Emulated runtime hop budget (seconds per decision).
    #[arg(long, default_value_t = 0.48)]
    hop_sec: f32,

    /// Number of beam-equivalent spectrograms per inference call.
    ///
    /// 1 = mono. Values >1 emulate multi-beam batch inference cost.
    #[arg(long, default_value_t = 1)]
    batch_size: usize,

    /// ONNX Runtime intra-op thread count.
    #[arg(long)]
    ort_threads: Option<usize>,

    /// Warmup frames excluded from reported stats.
    #[arg(long, default_value_t = 12)]
    warmup_frames: usize,

    /// Artificial delay after FFT stage, in milliseconds.
    #[arg(long, default_value_t = 0.0)]
    simulate_fft_delay_ms: f32,

    /// Artificial delay after inference stage, in milliseconds.
    #[arg(long, default_value_t = 0.0)]
    simulate_inference_delay_ms: f32,
}

fn parse_optional_delay_ms(value_ms: f32, arg_name: &str) -> anyhow::Result<Option<Duration>> {
    if !value_ms.is_finite() || value_ms < 0.0 {
        anyhow::bail!("{arg_name} must be finite and >= 0.0, got {value_ms}");
    }
    if value_ms == 0.0 {
        return Ok(None);
    }
    Ok(Some(Duration::from_secs_f64(value_ms as f64 / 1000.0)))
}

#[inline]
fn maybe_simulate_delay(delay: Option<Duration>) {
    if let Some(d) = delay {
        std::thread::sleep(d);
    }
}

fn emit_synth_waveform(frame_idx: u64, out: &mut [f32]) {
    let t0 = frame_idx as f32 * out.len() as f32;
    for (i, dst) in out.iter_mut().enumerate() {
        let t = t0 + i as f32;
        let s1 = (t * 0.0041).sin();
        let s2 = (t * 0.0117).sin();
        let s3 = (t * 0.0173).cos();
        *dst = 0.05 * s1 + 0.03 * s2 + 0.02 * s3;
    }
}

fn summarize_ms(samples: &[Duration]) -> Option<(f32, f32, f32, f32, f32)> {
    if samples.is_empty() {
        return None;
    }
    let mut ms: Vec<f32> = samples.iter().map(|d| d.as_secs_f32() * 1000.0).collect();
    ms.sort_by(f32::total_cmp);
    let len = ms.len();
    let mean = ms.iter().sum::<f32>() / len as f32;
    let p50 = ms[len / 2];
    let p95 = ms[((len as f32 * 0.95).ceil() as usize)
        .saturating_sub(1)
        .min(len - 1)];
    let p99 = ms[((len as f32 * 0.99).ceil() as usize)
        .saturating_sub(1)
        .min(len - 1)];
    let max = ms[len - 1];
    Some((mean, p50, p95, p99, max))
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    if !args.seconds.is_finite() || args.seconds <= 0.0 {
        anyhow::bail!("--seconds must be finite and > 0.0, got {}", args.seconds);
    }
    if !args.hop_sec.is_finite() || args.hop_sec <= 0.0 {
        anyhow::bail!("--hop-sec must be finite and > 0.0, got {}", args.hop_sec);
    }
    if args.batch_size == 0 {
        anyhow::bail!("--batch-size must be >= 1");
    }

    let fft_delay = parse_optional_delay_ms(args.simulate_fft_delay_ms, "--simulate-fft-delay-ms")?;
    let inference_delay = parse_optional_delay_ms(
        args.simulate_inference_delay_ms,
        "--simulate-inference-delay-ms",
    )?;

    let ort_threads = args.ort_threads.unwrap_or_else(|| {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .clamp(1, 4)
    });
    let hop_sec = args.hop_sec.clamp(0.01, CHUNK_DURATION_SEC);
    let hop = Duration::from_secs_f32(hop_sec);
    let measured_frames = (args.seconds / hop_sec).ceil() as usize;
    let total_frames = measured_frames.saturating_add(args.warmup_frames);

    println!(
        "Speed pass: model='{}' hop={:.3}s frames={} warmup={} batch_size={} ort_threads={} sim_fft_delay_ms={:.2} sim_inference_delay_ms={:.2}",
        args.model,
        hop_sec,
        measured_frames,
        args.warmup_frames,
        args.batch_size,
        ort_threads,
        args.simulate_fft_delay_ms,
        args.simulate_inference_delay_ms
    );

    let mut extractor = FeatureExtractor::new();
    let mut model = YamnetModel::new(&args.model, ort_threads)?;
    let mut waveform = vec![0.0f32; CHUNK_SAMPLES];
    let spec_len = PATCH_FRAMES * MEL_BANDS;
    let mut batch_spec = vec![0.0f32; spec_len * args.batch_size];

    let mut fft_samples: Vec<Duration> = Vec::with_capacity(measured_frames);
    let mut inf_samples: Vec<Duration> = Vec::with_capacity(measured_frames);
    let mut stage_samples: Vec<Duration> = Vec::with_capacity(measured_frames);
    let mut deadline_misses = 0usize;
    let mut max_lateness = Duration::ZERO;

    let start = Instant::now();
    let mut next_deadline = start + hop;

    for frame_idx in 0..total_frames {
        emit_synth_waveform(frame_idx as u64, &mut waveform);

        let fft_start = Instant::now();
        let spec = extractor.compute_log_mel_spectrogram(&waveform);
        maybe_simulate_delay(fft_delay);
        let fft_elapsed = fft_start.elapsed();

        let infer_start = Instant::now();
        if args.batch_size == 1 {
            let _ = model.predict(spec)?;
        } else {
            for chunk in batch_spec.chunks_exact_mut(spec_len) {
                chunk.copy_from_slice(spec);
            }
            let _ = model.predict_batch_scores(&batch_spec, args.batch_size)?;
        }
        maybe_simulate_delay(inference_delay);
        let inference_elapsed = infer_start.elapsed();
        let stage_elapsed = fft_elapsed + inference_elapsed;

        let now = Instant::now();
        if frame_idx >= args.warmup_frames {
            if now > next_deadline {
                deadline_misses = deadline_misses.saturating_add(1);
                let late = now.duration_since(next_deadline);
                if late > max_lateness {
                    max_lateness = late;
                }
            }
            fft_samples.push(fft_elapsed);
            inf_samples.push(inference_elapsed);
            stage_samples.push(stage_elapsed);
        }

        if now < next_deadline {
            std::thread::sleep(next_deadline - now);
        }
        next_deadline += hop;
        while next_deadline <= Instant::now() {
            next_deadline += hop;
        }
    }

    let elapsed = start.elapsed();
    let (fft_mean, fft_p50, fft_p95, fft_p99, fft_max) =
        summarize_ms(&fft_samples).unwrap_or((0.0, 0.0, 0.0, 0.0, 0.0));
    let (inf_mean, inf_p50, inf_p95, inf_p99, inf_max) =
        summarize_ms(&inf_samples).unwrap_or((0.0, 0.0, 0.0, 0.0, 0.0));
    let (stage_mean, stage_p50, stage_p95, stage_p99, stage_max) =
        summarize_ms(&stage_samples).unwrap_or((0.0, 0.0, 0.0, 0.0, 0.0));

    let budget_ms = hop_sec * 1000.0;
    let miss_pct = if measured_frames == 0 {
        0.0
    } else {
        deadline_misses as f32 * 100.0 / measured_frames as f32
    };

    println!(
        "FFT ms      mean/p50/p95/p99/max = {:.2}/{:.2}/{:.2}/{:.2}/{:.2}",
        fft_mean, fft_p50, fft_p95, fft_p99, fft_max
    );
    println!(
        "Inference ms mean/p50/p95/p99/max = {:.2}/{:.2}/{:.2}/{:.2}/{:.2}",
        inf_mean, inf_p50, inf_p95, inf_p99, inf_max
    );
    println!(
        "Stage ms    mean/p50/p95/p99/max = {:.2}/{:.2}/{:.2}/{:.2}/{:.2} (budget {:.2}ms, utilization {:.1}%)",
        stage_mean,
        stage_p50,
        stage_p95,
        stage_p99,
        stage_max,
        budget_ms,
        if budget_ms > 0.0 {
            stage_mean * 100.0 / budget_ms
        } else {
            0.0
        }
    );
    println!(
        "Deadline misses: {}/{} ({:.1}%), max lateness {:.2}ms",
        deadline_misses,
        measured_frames,
        miss_pct,
        max_lateness.as_secs_f32() * 1000.0
    );
    println!(
        "Elapsed wall time: {:.2}s (target {:.2}s)",
        elapsed.as_secs_f32(),
        args.seconds
    );

    Ok(())
}
