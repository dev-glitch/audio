//! YAMNet real-time audio classifier - Orange Pi 5 Pro optimized
//! Supports UMA-16 (16ch @ 48kHz) and other audio devices.

use anyhow::Context;
use clap::{Parser, ValueEnum};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
use std::time::{Duration, Instant};
use yamnet_rust::{
    audio_capture::{AudioCapture, ChannelMode},
    classifier::Classifier,
    custom_head::CustomHead,
    display::{CustomHeadView, Display},
    feature_extraction::FeatureExtractor,
    inference::YamnetModel,
    spatial::SpatialFilterScaffold,
    temporal::{Hysteresis, MovingAverage},
    CHUNK_DURATION_SEC, CHUNK_SAMPLES, SAMPLE_RATE,
};

#[derive(Parser)]
#[command(author, version, about = "YAMNet real-time audio classifier")]
struct Args {
    /// Path to ONNX model
    #[arg(short, long, default_value = "../yamnet.onnx")]
    model: String,

    /// Path to class map CSV  
    #[arg(short, long, default_value = "../yamnet_class_map.csv")]
    class_map: String,

    /// Optional custom head JSON (trained on YAMNet embeddings)
    #[arg(long)]
    custom_head: Option<String>,

    /// Custom-head hysteresis on-threshold
    #[arg(long, default_value_t = 0.60)]
    custom_head_on: f32,

    /// Custom-head hysteresis off-threshold
    #[arg(long, default_value_t = 0.45)]
    custom_head_off: f32,

    /// Print model I/O (including whether embeddings are present) and exit
    #[arg(long, default_value_t = false)]
    inspect_model: bool,

    /// Display threshold
    #[arg(short, long, default_value_t = 0.15)]
    threshold: f32,

    /// Moving-average window size over model scores (frames)
    #[arg(long, default_value_t = 4)]
    smooth_window: usize,

    /// Hysteresis on-threshold (must be >= off-threshold)
    #[arg(long, default_value_t = 0.18)]
    hysteresis_on: f32,

    /// Hysteresis off-threshold
    #[arg(long, default_value_t = 0.10)]
    hysteresis_off: f32,

    /// EMA factor for adaptive noise floor (higher means slower updates)
    #[arg(long, default_value_t = 0.97)]
    noise_alpha: f32,

    /// Spectral subtraction strength in mel domain
    #[arg(long, default_value_t = 0.10)]
    noise_reduction: f32,

    /// RMS threshold under which frames update the noise floor
    #[arg(long, default_value_t = 0.03)]
    noise_update_rms: f32,

    /// Inference hop (seconds). 0.48 gives YAMNet-style overlap for 0.96s patches.
    #[arg(long, default_value_t = 0.48)]
    hop_sec: f32,

    /// Number of beams to run in the multi-beam scaffold.
    #[arg(long, default_value_t = 1)]
    num_beams: usize,

    /// ONNX Runtime intra-op thread count (defaults to min(available, 4))
    #[arg(long)]
    ort_threads: Option<usize>,

    /// Channel processing mode for multi-channel capture
    #[arg(long, value_enum, default_value_t = ChannelArg::First)]
    channel_mode: ChannelArg,

    /// Select a specific input channel (0-indexed), overrides --channel-mode
    #[arg(long)]
    channel_index: Option<usize>,
}

/// Fast linear interpolation resampling (e.g., 48kHz -> 16kHz)
#[inline]
fn resample_linear(input: &[f32], ratio: f32, output: &mut Vec<f32>) {
    let out_len = (input.len() as f32 / ratio) as usize;
    output.resize(out_len, 0.0);

    for (i, sample) in output.iter_mut().enumerate().take(out_len) {
        let pos = i as f32 * ratio;
        let idx = pos as usize;
        let frac = pos - idx as f32;
        let next_idx = (idx + 1).min(input.len() - 1);
        *sample = input[idx] * (1.0 - frac) + input[next_idx] * frac;
    }
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum ChannelArg {
    First,
    Average,
}

enum ResamplerMode {
    Identity,
    Decimate { ratio: usize, taps: Vec<f32> },
    Linear { ratio: f32 },
}

struct Resampler {
    mode: ResamplerMode,
}

impl Resampler {
    fn new(device_rate: u32) -> Self {
        if device_rate == SAMPLE_RATE {
            return Self {
                mode: ResamplerMode::Identity,
            };
        }

        let ratio = device_rate as f32 / SAMPLE_RATE as f32;
        let rounded_ratio = ratio.round();
        if (ratio - rounded_ratio).abs() < 0.01 && rounded_ratio >= 2.0 {
            let int_ratio = rounded_ratio as usize;
            // Slightly conservative cutoff to suppress aliasing.
            let cutoff = 0.45 / int_ratio as f32;
            let taps = design_lowpass_fir(31, cutoff);
            return Self {
                mode: ResamplerMode::Decimate {
                    ratio: int_ratio,
                    taps,
                },
            };
        }

        Self {
            mode: ResamplerMode::Linear { ratio },
        }
    }

    fn process<'a>(&self, input: &'a [f32], output: &'a mut Vec<f32>) -> &'a [f32] {
        match &self.mode {
            ResamplerMode::Identity => input,
            ResamplerMode::Decimate { ratio, taps } => {
                decimate_fir(input, *ratio, taps, output);
                clamp_to_chunk(output);
                output.as_slice()
            }
            ResamplerMode::Linear { ratio } => {
                resample_linear(input, *ratio, output);
                clamp_to_chunk(output);
                output.as_slice()
            }
        }
    }
}

fn clamp_to_chunk(samples: &mut Vec<f32>) {
    if samples.len() < CHUNK_SAMPLES {
        samples.resize(CHUNK_SAMPLES, 0.0);
    } else if samples.len() > CHUNK_SAMPLES {
        samples.truncate(CHUNK_SAMPLES);
    }
}

fn decimate_fir(input: &[f32], ratio: usize, taps: &[f32], output: &mut Vec<f32>) {
    output.clear();
    if ratio == 0 || input.is_empty() {
        return;
    }

    let out_len = input.len() / ratio;
    let half = taps.len() / 2;
    output.resize(out_len, 0.0);

    for (out_idx, dst) in output.iter_mut().enumerate() {
        let center = out_idx * ratio;
        let mut acc = 0.0f32;

        for (tap_idx, &coef) in taps.iter().enumerate() {
            let src = center as isize + tap_idx as isize - half as isize;
            let src = src.clamp(0, (input.len() - 1) as isize) as usize;
            acc += input[src] * coef;
        }

        *dst = acc;
    }
}

fn design_lowpass_fir(num_taps: usize, cutoff: f32) -> Vec<f32> {
    let mut taps = vec![0.0; num_taps];
    let center = (num_taps - 1) as f32 * 0.5;

    for (i, tap) in taps.iter_mut().enumerate() {
        let n = i as f32 - center;
        let sinc = if n == 0.0 {
            2.0 * cutoff
        } else {
            (2.0 * std::f32::consts::PI * cutoff * n).sin() / (std::f32::consts::PI * n)
        };
        let window =
            0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / (num_taps as f32 - 1.0)).cos();
        *tap = sinc * window;
    }

    let norm: f32 = taps.iter().sum();
    if norm != 0.0 {
        for tap in &mut taps {
            *tap /= norm;
        }
    }

    taps
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();

    // Ctrl+C handler
    let running = Arc::new(AtomicBool::new(true));
    let r = running.clone();
    ctrlc::set_handler(move || r.store(false, Ordering::SeqCst))?;

    let ort_threads = args.ort_threads.unwrap_or_else(|| {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(4)
    });
    let mut model = YamnetModel::new(&args.model, ort_threads)?;

    if args.inspect_model {
        println!("{}", model.describe_io());
        return Ok(());
    }

    let display = Display::new();
    display.print_welcome()?;
    println!("ONNX Runtime threads: {}", ort_threads);

    if model.has_embeddings() {
        println!("Embeddings output detected: enabled for custom-head training/pipelines.");
    } else {
        println!("Embeddings output missing: using class-score output only.");
    }

    let mut custom_head = if let Some(path) = args.custom_head.as_deref() {
        if !model.has_embeddings() {
            anyhow::bail!(
                "Custom head requested via --custom-head, but model has no embeddings output. \
Use a model with embeddings such as yamnet_with_embeddings.onnx."
            );
        }
        let head = CustomHead::from_json(path)
            .with_context(|| format!("Failed to load custom head from {}", path))?;
        println!(
            "Custom head loaded: {} (feature dim: {})",
            head.positive_label(),
            head.feature_dim()
        );
        Some(head)
    } else {
        None
    };

    let channel_mode = if let Some(idx) = args.channel_index {
        ChannelMode::Select(idx)
    } else {
        match args.channel_mode {
            ChannelArg::First => ChannelMode::First,
            ChannelArg::Average => ChannelMode::Average,
        }
    };

    // Initialize audio (auto-detects UMA-16 or other devices)
    let capture = AudioCapture::with_channel_mode(CHUNK_SAMPLES * 12, channel_mode)?;
    let device_rate = capture.actual_sample_rate;
    let channels = capture.actual_channels;

    println!("Capture: {}ch @ {}Hz", channels, device_rate);
    let resampler = Resampler::new(device_rate);

    // Components
    let mut feature_extractor = FeatureExtractor::with_preprocessing(
        args.noise_alpha,
        args.noise_reduction,
        args.noise_update_rms,
    );
    let classifier = Classifier::new(&args.class_map)?;
    let mut smoother = MovingAverage::new(args.smooth_window);
    let mut hysteresis = Hysteresis::new(args.hysteresis_on, args.hysteresis_off);
    let mut custom_smoother = custom_head
        .as_ref()
        .map(|_| MovingAverage::new(args.smooth_window));
    let mut custom_hysteresis = custom_head
        .as_ref()
        .map(|_| Hysteresis::new(args.custom_head_on, args.custom_head_off));
    let mut spatial = SpatialFilterScaffold::new(args.num_beams);

    // Pre-sized buffers.
    let resample_ratio = device_rate as f32 / SAMPLE_RATE as f32;
    let device_chunk = ((CHUNK_SAMPLES as f32) * resample_ratio).ceil() as usize;
    let mut audio_buf: Vec<f32> = Vec::with_capacity(device_chunk * 4);
    let mut window_start = 0usize;
    let mut resampled_buf: Vec<f32> = Vec::with_capacity(CHUNK_SAMPLES);

    let hop_sec = args.hop_sec.clamp(0.05, CHUNK_DURATION_SEC);
    println!(
        "Inference hop: {:.2}s (patch {:.2}s), beams: {}",
        hop_sec,
        CHUNK_DURATION_SEC,
        spatial.num_beams()
    );

    let chunk_duration = Duration::from_secs_f32(hop_sec);
    let mut next_process = Instant::now() + chunk_duration;

    while running.load(Ordering::Relaxed) {
        // Drain audio queue.
        while let Some(s) = capture.buffer_queue.pop() {
            audio_buf.push(s);
        }

        // Keep a sliding view into the latest device-sized chunk.
        if audio_buf.len().saturating_sub(window_start) > device_chunk {
            window_start = audio_buf.len() - device_chunk;
        }
        if window_start > device_chunk * 8 {
            audio_buf.drain(0..window_start);
            window_start = 0;
        }

        let dropped = capture.take_dropped_samples();
        if dropped > 0 {
            eprintln!("Warning: audio queue overflow, dropped {} samples", dropped);
        }

        let now = Instant::now();
        let available = audio_buf.len().saturating_sub(window_start);

        if available >= device_chunk && now >= next_process {
            let device_audio = &audio_buf[window_start..];
            let audio = resampler.process(device_audio, &mut resampled_buf);

            let rms: f32 = (audio.iter().map(|x| x * x).sum::<f32>() / audio.len() as f32).sqrt();
            if rms > 0.001 {
                let mut fused_scores: Vec<f32> = Vec::new();
                let mut fused_custom_prob: Option<f32> = None;
                let mut ok_beams = 0usize;
                let mut disable_custom_head = false;

                spatial.process_mono(audio, |_beam_id, _doa_deg, beam_samples| {
                    let spec = feature_extractor.compute_log_mel_spectrogram(beam_samples);
                    if let Ok(pred_view) = model.predict_with_embeddings(spec) {
                        if fused_scores.len() != pred_view.scores.len() {
                            fused_scores.clear();
                            fused_scores.resize(pred_view.scores.len(), 0.0);
                        }

                        for (dst, src) in fused_scores.iter_mut().zip(pred_view.scores.iter()) {
                            if *src > *dst {
                                *dst = *src;
                            }
                        }

                        if !disable_custom_head {
                            if let Some(head) = custom_head.as_ref() {
                                match pred_view.embeddings {
                                    Some(embeddings) => match head.score_prob(embeddings) {
                                        Ok(prob) => {
                                            fused_custom_prob = Some(match fused_custom_prob {
                                                Some(prev) => prev.max(prob),
                                                None => prob,
                                            });
                                        }
                                        Err(err) => {
                                            eprintln!("Disabling custom head: {}", err);
                                            disable_custom_head = true;
                                        }
                                    },
                                    None => {
                                        eprintln!(
                                            "Disabling custom head: model output missing embeddings"
                                        );
                                        disable_custom_head = true;
                                    }
                                }
                            }
                        }

                        ok_beams += 1;
                    }
                });

                if disable_custom_head {
                    custom_head = None;
                    custom_smoother = None;
                    custom_hysteresis = None;
                }

                if ok_beams > 0 {
                    let smoothed = smoother.update(&fused_scores);
                    let states = hysteresis.update(smoothed);

                    let targets = classifier.check_targets_from_state(smoothed, states);
                    let mut top_k = classifier.get_top_k(smoothed, 5);
                    top_k.retain(|(class_id, score)| {
                        let active = states.get(*class_id).copied().unwrap_or(false);
                        *score >= args.threshold || active
                    });

                    let mut custom_view = None;
                    if let Some(raw_prob) = fused_custom_prob {
                        if let (Some(head), Some(smoother), Some(hysteresis)) = (
                            custom_head.as_ref(),
                            custom_smoother.as_mut(),
                            custom_hysteresis.as_mut(),
                        ) {
                            let smoothed_prob = smoother.update(&[raw_prob])[0];
                            let active = hysteresis.update(&[smoothed_prob])[0];
                            if active || smoothed_prob >= args.custom_head_off {
                                custom_view = Some(CustomHeadView {
                                    label: head.positive_label(),
                                    score: smoothed_prob,
                                    active,
                                });
                            }
                        }
                    }

                    if let Err(err) =
                        display.update(&classifier, &targets, &top_k, rms, custom_view)
                    {
                        eprintln!("Display error: {}", err);
                    }
                } else {
                    eprintln!("Inference warning: no beam produced a valid prediction");
                }
            }

            next_process += chunk_duration;
            while next_process <= now {
                next_process += chunk_duration;
            }
            continue;
        }

        let sleep_for = if now < next_process {
            (next_process - now).min(Duration::from_millis(10))
        } else {
            Duration::from_millis(2)
        };
        std::thread::sleep(sleep_for);
    }

    println!("\nStopped.");
    Ok(())
}
