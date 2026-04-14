use clap::Parser;
use serde::Serialize;
use std::fs::File;
use std::io::BufWriter;
use std::path::PathBuf;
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

    /// Optional path for a machine-readable summary JSON artifact.
    #[arg(long)]
    summary_json: Option<PathBuf>,
}

use yamnet_rust::maybe_simulate_delay;
use yamnet_rust::parse_optional_delay_ms;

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

fn summarize_ms(samples: &[Duration]) -> Option<TimingStats> {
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
    Some(TimingStats {
        mean_ms: mean,
        p50_ms: p50,
        p95_ms: p95,
        p99_ms: p99,
        max_ms: max,
    })
}

#[derive(Debug, Serialize, Clone, Copy)]
struct TimingStats {
    mean_ms: f32,
    p50_ms: f32,
    p95_ms: f32,
    p99_ms: f32,
    max_ms: f32,
}

#[derive(Debug, Serialize)]
struct SpeedPassReport {
    model: String,
    seconds: f32,
    hop_sec: f32,
    batch_size: usize,
    ort_threads: usize,
    warmup_frames: usize,
    simulate_fft_delay_ms: f32,
    simulate_inference_delay_ms: f32,
    measured_frames: usize,
    total_frames: usize,
    scheduled_total_sec: f32,
    elapsed_wall_sec: f32,
    deadline_misses: usize,
    deadline_miss_pct: f32,
    max_lateness_ms: f32,
    budget_ms: f32,
    timings: SpeedPassTimings,
}

#[derive(Debug, Serialize)]
struct SpeedPassTimings {
    fft: TimingStats,
    inference: TimingStats,
    stage: TimingStats,
}

struct BuildReportInputs {
    hop_sec: f32,
    measured_frames: usize,
    total_frames: usize,
    elapsed: Duration,
    deadline_misses: usize,
    max_lateness: Duration,
    fft_stats: TimingStats,
    inf_stats: TimingStats,
    stage_stats: TimingStats,
}

fn build_report(args: &Args, inputs: BuildReportInputs) -> SpeedPassReport {
    let BuildReportInputs {
        hop_sec,
        measured_frames,
        total_frames,
        elapsed,
        deadline_misses,
        max_lateness,
        fft_stats,
        inf_stats,
        stage_stats,
    } = inputs;
    let budget_ms = hop_sec * 1000.0;
    let deadline_miss_pct = if measured_frames == 0 {
        0.0
    } else {
        deadline_misses as f32 * 100.0 / measured_frames as f32
    };

    SpeedPassReport {
        model: args.model.clone(),
        seconds: args.seconds,
        hop_sec,
        batch_size: args.batch_size,
        ort_threads: args.ort_threads.unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
                .clamp(1, 4)
        }),
        warmup_frames: args.warmup_frames,
        simulate_fft_delay_ms: args.simulate_fft_delay_ms,
        simulate_inference_delay_ms: args.simulate_inference_delay_ms,
        measured_frames,
        total_frames,
        scheduled_total_sec: total_frames as f32 * hop_sec,
        elapsed_wall_sec: elapsed.as_secs_f32(),
        deadline_misses,
        deadline_miss_pct,
        max_lateness_ms: max_lateness.as_secs_f32() * 1000.0,
        budget_ms,
        timings: SpeedPassTimings {
            fft: fft_stats,
            inference: inf_stats,
            stage: stage_stats,
        },
    }
}

fn write_summary_json(path: &PathBuf, report: &SpeedPassReport) -> anyhow::Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let file = File::create(path)?;
    let writer = BufWriter::new(file);
    serde_json::to_writer_pretty(writer, report)?;
    Ok(())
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
    let fft_stats = summarize_ms(&fft_samples).unwrap_or(TimingStats {
        mean_ms: 0.0,
        p50_ms: 0.0,
        p95_ms: 0.0,
        p99_ms: 0.0,
        max_ms: 0.0,
    });
    let inf_stats = summarize_ms(&inf_samples).unwrap_or(TimingStats {
        mean_ms: 0.0,
        p50_ms: 0.0,
        p95_ms: 0.0,
        p99_ms: 0.0,
        max_ms: 0.0,
    });
    let stage_stats = summarize_ms(&stage_samples).unwrap_or(TimingStats {
        mean_ms: 0.0,
        p50_ms: 0.0,
        p95_ms: 0.0,
        p99_ms: 0.0,
        max_ms: 0.0,
    });
    let report = build_report(
        &args,
        BuildReportInputs {
            hop_sec,
            measured_frames,
            total_frames,
            elapsed,
            deadline_misses,
            max_lateness,
            fft_stats,
            inf_stats,
            stage_stats,
        },
    );

    println!(
        "FFT ms      mean/p50/p95/p99/max = {:.2}/{:.2}/{:.2}/{:.2}/{:.2}",
        report.timings.fft.mean_ms,
        report.timings.fft.p50_ms,
        report.timings.fft.p95_ms,
        report.timings.fft.p99_ms,
        report.timings.fft.max_ms
    );
    println!(
        "Inference ms mean/p50/p95/p99/max = {:.2}/{:.2}/{:.2}/{:.2}/{:.2}",
        report.timings.inference.mean_ms,
        report.timings.inference.p50_ms,
        report.timings.inference.p95_ms,
        report.timings.inference.p99_ms,
        report.timings.inference.max_ms
    );
    println!(
        "Stage ms    mean/p50/p95/p99/max = {:.2}/{:.2}/{:.2}/{:.2}/{:.2} (budget {:.2}ms, utilization {:.1}%)",
        report.timings.stage.mean_ms,
        report.timings.stage.p50_ms,
        report.timings.stage.p95_ms,
        report.timings.stage.p99_ms,
        report.timings.stage.max_ms,
        report.budget_ms,
        if report.budget_ms > 0.0 {
            report.timings.stage.mean_ms * 100.0 / report.budget_ms
        } else {
            0.0
        }
    );
    println!(
        "Deadline misses: {}/{} ({:.1}%), max lateness {:.2}ms",
        report.deadline_misses,
        report.measured_frames,
        report.deadline_miss_pct,
        report.max_lateness_ms
    );
    println!(
        "Elapsed wall time: {:.2}s (scheduled {:.2}s, measured target {:.2}s)",
        report.elapsed_wall_sec, report.scheduled_total_sec, report.seconds
    );

    if let Some(path) = args.summary_json.as_ref() {
        write_summary_json(path, &report)?;
        println!("Summary JSON written to {}", path.display());
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{build_report, summarize_ms, BuildReportInputs, TimingStats};
    use std::fs;
    use std::time::Duration;

    #[test]
    fn summarize_ms_computes_expected_percentiles() {
        let stats = summarize_ms(&[
            Duration::from_millis(10),
            Duration::from_millis(20),
            Duration::from_millis(30),
            Duration::from_millis(40),
        ])
        .expect("stats");

        assert_eq!(stats.mean_ms, 25.0);
        assert_eq!(stats.p50_ms, 30.0);
        assert_eq!(stats.p95_ms, 40.0);
        assert_eq!(stats.p99_ms, 40.0);
        assert_eq!(stats.max_ms, 40.0);
    }

    #[test]
    fn summary_json_round_trips_and_keeps_config() {
        let args = super::Args {
            model: "model.onnx".to_string(),
            seconds: 12.5,
            hop_sec: 0.48,
            batch_size: 3,
            ort_threads: Some(2),
            warmup_frames: 4,
            simulate_fft_delay_ms: 1.5,
            simulate_inference_delay_ms: 6.0,
            summary_json: None,
        };
        let report = build_report(
            &args,
            BuildReportInputs {
                hop_sec: 0.48,
                measured_frames: 8,
                total_frames: 12,
                elapsed: Duration::from_secs_f32(13.0),
                deadline_misses: 2,
                max_lateness: Duration::from_millis(7),
                fft_stats: TimingStats {
                    mean_ms: 1.0,
                    p50_ms: 1.0,
                    p95_ms: 1.0,
                    p99_ms: 1.0,
                    max_ms: 1.0,
                },
                inf_stats: TimingStats {
                    mean_ms: 2.0,
                    p50_ms: 2.0,
                    p95_ms: 2.0,
                    p99_ms: 2.0,
                    max_ms: 2.0,
                },
                stage_stats: TimingStats {
                    mean_ms: 3.0,
                    p50_ms: 3.0,
                    p95_ms: 3.0,
                    p99_ms: 3.0,
                    max_ms: 3.0,
                },
            },
        );

        let json = serde_json::to_value(&report).expect("json");
        assert_eq!(json["model"], "model.onnx");
        assert_eq!(json["timings"]["stage"]["mean_ms"], 3.0);
        assert_eq!(json["deadline_misses"], 2);
        assert_eq!(json["budget_ms"], 480.0);
        let scheduled = json["scheduled_total_sec"]
            .as_f64()
            .expect("scheduled_total_sec");
        assert!(
            (scheduled - 5.76).abs() < 1e-6,
            "scheduled_total_sec={scheduled}"
        );

        let path = std::env::temp_dir().join(format!(
            "speed_pass_summary_{}_{}.json",
            std::process::id(),
            chrono::Utc::now().timestamp_nanos_opt().unwrap_or_default()
        ));
        let writer = super::write_summary_json(&path, &report);
        assert!(writer.is_ok());
        let parsed: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&path).expect("read json")).expect("parse");
        assert_eq!(parsed["ort_threads"], 2);
        assert_eq!(parsed["timings"]["fft"]["max_ms"], 1.0);
        let _ = fs::remove_file(path);
    }
}
