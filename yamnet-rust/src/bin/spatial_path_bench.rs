use anyhow::Result;
use clap::{Parser, ValueEnum};
use serde::Serialize;
use std::fs::File;
use std::io::BufWriter;
use std::path::PathBuf;
use std::time::{Duration, Instant};
use yamnet_rust::{
    feature_extraction::FeatureExtractor,
    inference::YamnetModel,
    resampler::Resampler,
    ring_buffer::InterleavedRingBuffer,
    spatial::{DoaSector, MicPreset, SpatialFilterScaffold, LINEAR2_DEFAULT_SPACING_M},
    spatial_calibration::{apply_channel_calibration, SpatialCalibrationArtifact},
    CHUNK_SAMPLES, MEL_BANDS, PATCH_FRAMES, SAMPLE_RATE,
};

const LOG_MEL_LEN: usize = PATCH_FRAMES * MEL_BANDS;

#[derive(Parser, Debug)]
#[command(
    author,
    version,
    about = "Offline spatial-path benchmark for 16-channel transpose, calibration, and beam batching/per-beam work"
)]
struct Args {
    /// Benchmark mode.
    #[arg(long, value_enum, default_value_t = BenchMode::SpatialBatch)]
    mode: BenchMode,

    /// Number of measured iterations.
    #[arg(long, default_value_t = 20)]
    iterations: usize,

    /// Warmup iterations excluded from the reported stats.
    #[arg(long, default_value_t = 5)]
    warmup: usize,

    /// Sample rate used to derive the spatial device chunk size.
    ///
    /// The default mirrors the live runtime's 48 kHz capture path.
    #[arg(long, default_value_t = 48_000)]
    device_rate: u32,

    /// Spatial channel count to simulate.
    #[arg(long, default_value_t = 16)]
    channels: usize,

    /// Number of beams to synthesize for the spatial path.
    #[arg(long, default_value_t = 3)]
    beams: usize,

    /// Mic geometry preset used for beam steering.
    #[arg(long, value_enum, default_value_t = MicPresetArg::Uma16)]
    mic_preset: MicPresetArg,

    /// Optional ONNX model path.
    ///
    /// When omitted or when `--skip-inference` is set, the harness only measures the
    /// spatial preparation path and skips ONNX calls.
    #[arg(long, default_value = "../yamnet_with_embeddings.onnx")]
    model: PathBuf,

    /// Skip ONNX inference and benchmark spatial preparation only.
    #[arg(long, default_value_t = false)]
    skip_inference: bool,

    /// Also apply synthetic per-channel calibration in the measured path.
    #[arg(long, default_value_t = false)]
    calibrated: bool,

    /// Optional summary JSON output path.
    #[arg(long)]
    summary_json: Option<PathBuf>,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
#[value(rename_all = "kebab-case")]
enum BenchMode {
    Transpose,
    TransposeCalibrated,
    SpatialBatch,
    SpatialBatchCalibrated,
    SpatialPerBeam,
    SpatialPerBeamCalibrated,
}

impl BenchMode {
    fn uses_spatial(self) -> bool {
        !matches!(self, Self::Transpose | Self::TransposeCalibrated)
    }

    fn calibrated(self) -> bool {
        matches!(
            self,
            Self::TransposeCalibrated
                | Self::SpatialBatchCalibrated
                | Self::SpatialPerBeamCalibrated
        )
    }

    fn batch_inference(self) -> bool {
        matches!(self, Self::SpatialBatch | Self::SpatialBatchCalibrated)
    }
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum MicPresetArg {
    Default,
    Linear2,
    Uma16,
    Uma16Mirrored,
    Square4,
}

impl MicPresetArg {
    fn resolve(self) -> MicPreset {
        match self {
            MicPresetArg::Default => MicPreset::Default,
            MicPresetArg::Linear2 => MicPreset::Linear2,
            MicPresetArg::Uma16 => MicPreset::Uma16,
            MicPresetArg::Uma16Mirrored => MicPreset::Uma16Mirrored,
            MicPresetArg::Square4 => MicPreset::Square4,
        }
    }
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
struct PhaseStats {
    latest_copy_ms: TimingStats,
    transpose_ms: TimingStats,
    calibration_ms: Option<TimingStats>,
    beam_ms: Option<TimingStats>,
    inference_ms: Option<TimingStats>,
    total_ms: TimingStats,
}

#[derive(Debug, Serialize)]
struct SpatialPathBenchReport {
    mode: String,
    iterations: usize,
    warmup: usize,
    device_rate_hz: u32,
    device_chunk: usize,
    channels: usize,
    beams: usize,
    mic_preset: String,
    calibrated: bool,
    skip_inference: bool,
    model: Option<String>,
    model_has_embeddings: Option<bool>,
    observed_beams: usize,
    checksum: f64,
    last_doa_deg: Option<f32>,
    phases: PhaseStats,
}

fn main() -> Result<()> {
    let args = Args::parse();
    if args.iterations == 0 {
        anyhow::bail!("--iterations must be >= 1");
    }
    if args.warmup > args.iterations {
        anyhow::bail!("--warmup must be <= --iterations");
    }
    if args.channels == 0 {
        anyhow::bail!("--channels must be >= 1");
    }
    if args.beams == 0 {
        anyhow::bail!("--beams must be >= 1");
    }
    if args.device_rate == 0 {
        anyhow::bail!("--device-rate must be >= 1");
    }

    let device_chunk =
        ((CHUNK_SAMPLES as f32) * (args.device_rate as f32 / SAMPLE_RATE as f32)).ceil() as usize;
    let spec_len = LOG_MEL_LEN;
    let calibrated = args.calibrated || args.mode.calibrated();
    let inference_enabled = args.mode.uses_spatial() && !args.skip_inference;
    let batch_inference = args.mode.batch_inference();

    let mut spatial_ring = InterleavedRingBuffer::new(device_chunk * 2, args.channels);
    let source = synth_interleaved_block(args.device_rate, args.channels, device_chunk, 0);
    spatial_ring.push_interleaved(&source);
    spatial_ring.push_interleaved(&source);
    spatial_ring.push_interleaved(&source);

    let mut spatial = SpatialFilterScaffold::from_preset_with_options(
        args.beams,
        args.device_rate,
        args.channels,
        args.mic_preset.resolve(),
        LINEAR2_DEFAULT_SPACING_M,
        DoaSector::Full,
    );
    let resampler = Resampler::new(args.device_rate);
    let mut feature_extractor = FeatureExtractor::new();

    let synthetic_calibration =
        calibrated.then(|| synthetic_calibration(args.channels, args.device_rate));
    let calibration_ref = synthetic_calibration.as_ref();

    let mut model = if inference_enabled {
        Some(YamnetModel::new(&args.model, default_ort_threads())?)
    } else {
        None
    };
    let model_has_embeddings = model.as_ref().map(YamnetModel::has_embeddings);

    let mut latest_interleaved = vec![0.0f32; device_chunk * args.channels];
    let mut planar_channels = vec![0.0f32; device_chunk * args.channels];
    let mut calibrated_planar_channels = vec![0.0f32; device_chunk * args.channels];
    let mut resampled_buf = Vec::with_capacity(CHUNK_SAMPLES);
    let mut beam_spec_scratch = Vec::with_capacity(spec_len);
    let mut beam_specs_flat = Vec::with_capacity(spec_len * args.beams);
    let mut beam_specs_per_beam: Vec<Vec<f32>> = (0..args.beams)
        .map(|_| Vec::with_capacity(spec_len))
        .collect();

    let effective_beams = spatial.effective_beams();
    let mut latest_copy_samples = Vec::with_capacity(args.iterations.saturating_sub(args.warmup));
    let mut transpose_samples = Vec::with_capacity(args.iterations.saturating_sub(args.warmup));
    let mut calibration_samples = Vec::with_capacity(args.iterations.saturating_sub(args.warmup));
    let mut beam_samples = Vec::with_capacity(args.iterations.saturating_sub(args.warmup));
    let mut inference_samples = Vec::with_capacity(args.iterations.saturating_sub(args.warmup));
    let mut total_samples = Vec::with_capacity(args.iterations.saturating_sub(args.warmup));
    let mut checksum = 0.0f64;
    let mut last_doa_deg = None;

    let measured_iters = args.iterations - args.warmup;
    println!(
        "Spatial bench: mode={} iters={} warmup={} device_rate={}Hz device_chunk={} channels={} beams={} calibrated={} inference={} model={}",
        mode_name(args.mode),
        args.iterations,
        args.warmup,
        args.device_rate,
        device_chunk,
        args.channels,
        args.beams,
        calibrated,
        inference_enabled,
        args.model.display()
    );

    for iter in 0..args.iterations {
        let t_total = Instant::now();

        let t_copy = Instant::now();
        spatial_ring.latest_into_frames(device_chunk, &mut latest_interleaved);
        checksum += latest_interleaved.first().copied().unwrap_or_default() as f64;
        let latest_copy = t_copy.elapsed();

        let t_transpose = Instant::now();
        transpose_interleaved_to_planar(
            &latest_interleaved,
            args.channels,
            device_chunk,
            &mut planar_channels,
        );
        checksum += planar_channels.first().copied().unwrap_or_default() as f64;
        let transpose = t_transpose.elapsed();

        let calibration = if calibrated {
            let t_cal = Instant::now();
            let source_planar = planar_channels.as_slice();
            calibrated_planar_channels.resize(planar_channels.len(), 0.0);
            for ch in 0..args.channels {
                let start = ch * device_chunk;
                let end = start + device_chunk;
                let gain = calibration_ref
                    .and_then(|artifact| artifact.gain_multipliers.get(ch))
                    .copied()
                    .unwrap_or(1.0);
                let advance = calibration_ref
                    .and_then(|artifact| artifact.advance_samples.get(ch))
                    .copied()
                    .unwrap_or(0.0);
                apply_channel_calibration(
                    &source_planar[start..end],
                    &mut calibrated_planar_channels[start..end],
                    gain,
                    advance,
                );
            }
            checksum += calibrated_planar_channels
                .first()
                .copied()
                .unwrap_or_default() as f64;
            Some(t_cal.elapsed())
        } else {
            None
        };

        if matches!(
            args.mode,
            BenchMode::Transpose | BenchMode::TransposeCalibrated
        ) {
            if iter >= args.warmup {
                latest_copy_samples.push(latest_copy);
                transpose_samples.push(transpose);
                if let Some(value) = calibration {
                    calibration_samples.push(value);
                }
                total_samples.push(t_total.elapsed());
            }
            continue;
        }

        let (beam_elapsed, inference_elapsed, doa_estimate) = {
            let planar_source: &[f32] = if calibrated {
                calibrated_planar_channels.as_slice()
            } else {
                planar_channels.as_slice()
            };
            let mut channel_views: Vec<&[f32]> = Vec::with_capacity(args.channels);
            for geom_ch in 0..args.channels {
                let audio_ch = geom_ch.min(args.channels.saturating_sub(1));
                channel_views
                    .push(&planar_source[audio_ch * device_chunk..(audio_ch + 1) * device_chunk]);
            }

            beam_specs_flat.clear();
            for spec in &mut beam_specs_per_beam {
                spec.clear();
            }

            let t_beam = Instant::now();
            let doa_estimate = spatial.process_multichannel(
                &channel_views,
                |beam_idx, _steer_deg, beam_device| {
                    let beam_16k = resampler.process(beam_device, &mut resampled_buf);
                    let spec_out = if batch_inference {
                        &mut beam_spec_scratch
                    } else {
                        beam_specs_per_beam
                            .get_mut(beam_idx)
                            .expect("beam index in range")
                    };
                    feature_extractor.compute_log_mel_spectrogram_into(beam_16k, spec_out);
                    checksum += spec_out.first().copied().unwrap_or_default() as f64;
                    if batch_inference {
                        beam_specs_flat.extend_from_slice(spec_out);
                    }
                },
            );
            let beam_elapsed = t_beam.elapsed();

            let t_infer = Instant::now();
            if inference_enabled {
                let model = model
                    .as_mut()
                    .expect("model should exist when inference is enabled");
                if batch_inference {
                    let batch_size = beam_specs_flat.len() / spec_len;
                    if model_has_embeddings.unwrap_or(false) {
                        let pred =
                            model.predict_batch_with_embeddings(&beam_specs_flat, batch_size)?;
                        checksum += pred.scores.first().copied().unwrap_or_default() as f64;
                        if let Some(embeddings) = pred.embeddings {
                            checksum += embeddings.first().copied().unwrap_or_default() as f64;
                        }
                    } else {
                        let scores = model.predict_batch_scores(&beam_specs_flat, batch_size)?;
                        checksum += scores.first().copied().unwrap_or_default() as f64;
                    }
                } else {
                    for spec in &beam_specs_per_beam[..effective_beams] {
                        if model_has_embeddings.unwrap_or(false) {
                            let pred = model.predict_with_embeddings(spec)?;
                            checksum += pred.scores.first().copied().unwrap_or_default() as f64;
                            if let Some(embeddings) = pred.embeddings {
                                checksum += embeddings.first().copied().unwrap_or_default() as f64;
                            }
                        } else {
                            let scores = model.predict(spec)?;
                            checksum += scores.first().copied().unwrap_or_default() as f64;
                        }
                    }
                }
            }
            let inference_elapsed = t_infer.elapsed();
            (beam_elapsed, inference_elapsed, doa_estimate)
        };
        last_doa_deg = doa_estimate.map(|d| d.raw_deg);

        if iter >= args.warmup {
            latest_copy_samples.push(latest_copy);
            transpose_samples.push(transpose);
            if let Some(value) = calibration {
                calibration_samples.push(value);
            }
            beam_samples.push(beam_elapsed);
            if inference_enabled {
                inference_samples.push(inference_elapsed);
            }
            total_samples.push(t_total.elapsed());
        }
    }

    let report = SpatialPathBenchReport {
        mode: mode_name(args.mode).to_string(),
        iterations: measured_iters,
        warmup: args.warmup,
        device_rate_hz: args.device_rate,
        device_chunk,
        channels: args.channels,
        beams: args.beams,
        mic_preset: mic_preset_name(args.mic_preset).to_string(),
        calibrated,
        skip_inference: args.skip_inference,
        model: if inference_enabled {
            Some(args.model.display().to_string())
        } else {
            None
        },
        model_has_embeddings,
        observed_beams: effective_beams,
        checksum,
        last_doa_deg,
        phases: PhaseStats {
            latest_copy_ms: summarize_ms(&latest_copy_samples).unwrap_or_else(zero_stats),
            transpose_ms: summarize_ms(&transpose_samples).unwrap_or_else(zero_stats),
            calibration_ms: if calibration_samples.is_empty() {
                None
            } else {
                Some(summarize_ms(&calibration_samples).unwrap_or_else(zero_stats))
            },
            beam_ms: if beam_samples.is_empty() {
                None
            } else {
                Some(summarize_ms(&beam_samples).unwrap_or_else(zero_stats))
            },
            inference_ms: if inference_samples.is_empty() {
                None
            } else {
                Some(summarize_ms(&inference_samples).unwrap_or_else(zero_stats))
            },
            total_ms: summarize_ms(&total_samples).unwrap_or_else(zero_stats),
        },
    };

    println!(
        "Latest copy ms mean/p50/p95/p99/max = {:.2}/{:.2}/{:.2}/{:.2}/{:.2}",
        report.phases.latest_copy_ms.mean_ms,
        report.phases.latest_copy_ms.p50_ms,
        report.phases.latest_copy_ms.p95_ms,
        report.phases.latest_copy_ms.p99_ms,
        report.phases.latest_copy_ms.max_ms
    );
    println!(
        "Transpose ms    mean/p50/p95/p99/max = {:.2}/{:.2}/{:.2}/{:.2}/{:.2}",
        report.phases.transpose_ms.mean_ms,
        report.phases.transpose_ms.p50_ms,
        report.phases.transpose_ms.p95_ms,
        report.phases.transpose_ms.p99_ms,
        report.phases.transpose_ms.max_ms
    );
    if let Some(stats) = report.phases.calibration_ms.as_ref() {
        println!(
            "Calibration ms  mean/p50/p95/p99/max = {:.2}/{:.2}/{:.2}/{:.2}/{:.2}",
            stats.mean_ms, stats.p50_ms, stats.p95_ms, stats.p99_ms, stats.max_ms
        );
    }
    if let Some(stats) = report.phases.beam_ms.as_ref() {
        println!(
            "Beam ms         mean/p50/p95/p99/max = {:.2}/{:.2}/{:.2}/{:.2}/{:.2}",
            stats.mean_ms, stats.p50_ms, stats.p95_ms, stats.p99_ms, stats.max_ms
        );
    }
    if let Some(stats) = report.phases.inference_ms.as_ref() {
        println!(
            "Inference ms    mean/p50/p95/p99/max = {:.2}/{:.2}/{:.2}/{:.2}/{:.2}",
            stats.mean_ms, stats.p50_ms, stats.p95_ms, stats.p99_ms, stats.max_ms
        );
    }
    println!(
        "Total ms        mean/p50/p95/p99/max = {:.2}/{:.2}/{:.2}/{:.2}/{:.2}",
        report.phases.total_ms.mean_ms,
        report.phases.total_ms.p50_ms,
        report.phases.total_ms.p95_ms,
        report.phases.total_ms.p99_ms,
        report.phases.total_ms.max_ms
    );
    println!(
        "Checksum: {:.6} | observed beams: {} | last DoA deg: {}",
        report.checksum,
        report.observed_beams,
        report
            .last_doa_deg
            .map(|value| format!("{value:.2}"))
            .unwrap_or_else(|| "n/a".to_string())
    );

    if let Some(path) = args.summary_json.as_ref() {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let file = File::create(path)?;
        let writer = BufWriter::new(file);
        serde_json::to_writer_pretty(writer, &report)?;
        println!("Summary JSON written to {}", path.display());
    }

    Ok(())
}

fn mode_name(mode: BenchMode) -> &'static str {
    match mode {
        BenchMode::Transpose => "transpose",
        BenchMode::TransposeCalibrated => "transpose-calibrated",
        BenchMode::SpatialBatch => "spatial-batch",
        BenchMode::SpatialBatchCalibrated => "spatial-batch-calibrated",
        BenchMode::SpatialPerBeam => "spatial-per-beam",
        BenchMode::SpatialPerBeamCalibrated => "spatial-per-beam-calibrated",
    }
}

fn mic_preset_name(preset: MicPresetArg) -> &'static str {
    match preset {
        MicPresetArg::Default => "default",
        MicPresetArg::Linear2 => "linear2",
        MicPresetArg::Uma16 => "uma16",
        MicPresetArg::Uma16Mirrored => "uma16-mirrored",
        MicPresetArg::Square4 => "square4",
    }
}

fn zero_stats() -> TimingStats {
    TimingStats {
        mean_ms: 0.0,
        p50_ms: 0.0,
        p95_ms: 0.0,
        p99_ms: 0.0,
        max_ms: 0.0,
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

fn synth_interleaved_block(
    device_rate: u32,
    channels: usize,
    frames: usize,
    seed: u64,
) -> Vec<f32> {
    let mut out = vec![0.0f32; frames * channels];
    let rate_scale = device_rate as f32 / 48_000.0;
    let seed_scale = seed as f32 * 0.0031;
    for frame in 0..frames {
        let t = frame as f32 * rate_scale;
        for ch in 0..channels {
            let phase = seed_scale + ch as f32 * 0.17;
            let a = ((t * 0.0017) + phase).sin();
            let b = ((t * 0.0039) + phase * 0.7).cos();
            let c = ((t * 0.0071) + phase * 1.3).sin();
            out[frame * channels + ch] = 0.06 * a + 0.03 * b + 0.02 * c;
        }
    }
    out
}

fn transpose_interleaved_to_planar(
    interleaved: &[f32],
    channels: usize,
    device_chunk: usize,
    planar: &mut Vec<f32>,
) {
    planar.resize(device_chunk * channels, 0.0);
    for t in 0..device_chunk {
        let base = t * channels;
        for ch in 0..channels {
            planar[ch * device_chunk + t] = interleaved[base + ch];
        }
    }
}

fn synthetic_calibration(channels: usize, sample_rate: u32) -> SpatialCalibrationArtifact {
    SpatialCalibrationArtifact {
        version: 1,
        sample_rate,
        channels,
        reference_channel: 0,
        gain_multipliers: (0..channels).map(|ch| 1.0 + ch as f32 * 0.01).collect(),
        advance_samples: (0..channels).map(|ch| (ch as f32 % 4.0) * 0.15).collect(),
        source_angle_deg: Some(0.0),
    }
}

fn default_ort_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .clamp(1, 4)
}
