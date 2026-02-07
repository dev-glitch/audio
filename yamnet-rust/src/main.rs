//! YAMNet real-time audio classifier - Orange Pi 5 Pro optimized
//! Supports UMA-16 (16ch @ 48kHz) and other audio devices.

use clap::{ArgAction, Parser, ValueEnum};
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
#[cfg(feature = "rknn")]
use yamnet_rust::rknn_runtime::RKNNRuntime;

#[derive(Parser)]
#[command(author, version, about = "YAMNet real-time audio classifier")]
struct Args {
    /// Inference backend (RKNN requires build with --features rknn)
    #[arg(long, value_enum, default_value_t = BackendArg::Auto)]
    backend: BackendArg,

    /// Path to ONNX model
    #[arg(short, long, default_value = "../yamnet.onnx")]
    model: String,

    /// Path to RKNN model (used for --backend rknn/auto when available)
    #[arg(long, default_value = "../yamnet.rknn")]
    rknn_model: String,

    /// Path to class map CSV  
    #[arg(short, long, default_value = "../yamnet_class_map.csv")]
    class_map: String,

    /// Optional custom head JSON(s), repeat flag or comma-separate paths
    #[arg(long = "custom-head", action = ArgAction::Append, value_delimiter = ',')]
    custom_heads: Vec<String>,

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

    /// Enable performance profiling output
    #[arg(long, default_value_t = false)]
    profile: bool,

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

#[derive(Clone, Copy, Debug, ValueEnum)]
enum BackendArg {
    Auto,
    Onnx,
    Rknn,
}

enum ModelRuntime {
    Onnx(YamnetModel),
    #[cfg(feature = "rknn")]
    Rknn(RKNNRuntime),
}

impl ModelRuntime {
    fn backend_name(&self) -> &'static str {
        match self {
            ModelRuntime::Onnx(_) => "onnx",
            #[cfg(feature = "rknn")]
            ModelRuntime::Rknn(_) => "rknn",
        }
    }

    fn has_embeddings(&self) -> bool {
        match self {
            ModelRuntime::Onnx(model) => model.has_embeddings(),
            #[cfg(feature = "rknn")]
            ModelRuntime::Rknn(_) => false,
        }
    }

    fn describe_io(&self) -> String {
        match self {
            ModelRuntime::Onnx(model) => model.describe_io(),
            #[cfg(feature = "rknn")]
            ModelRuntime::Rknn(_) => {
                "RKNN backend: spectrogram input [1,96,64], scores output [1,521]".to_string()
            }
        }
    }
}

enum ResamplerMode {
    Identity,
    Decimate { ratio: usize, taps: Vec<f32> },
    Linear { ratio: f32 },
}

struct Resampler {
    mode: ResamplerMode,
}

struct AudioRingBuffer {
    buffer: Vec<f32>,
    write_idx: usize,
    len: usize,
}

struct CustomHeadRuntime {
    head: CustomHead,
    smoother: MovingAverage,
    hysteresis: Hysteresis,
    enabled: bool,
}

impl AudioRingBuffer {
    fn new(capacity: usize) -> Self {
        let cap = capacity.max(1);
        Self {
            buffer: vec![0.0; cap],
            write_idx: 0,
            len: 0,
        }
    }

    fn len(&self) -> usize {
        self.len
    }

    fn push_slice(&mut self, samples: &[f32]) {
        let cap = self.buffer.len();
        for &sample in samples {
            self.buffer[self.write_idx] = sample;
            self.write_idx += 1;
            if self.write_idx == cap {
                self.write_idx = 0;
            }
            if self.len < cap {
                self.len += 1;
            }
        }
    }

    fn latest_into(&self, count: usize, out: &mut Vec<f32>) {
        let n = count.min(self.len);
        out.clear();
        out.resize(n, 0.0);
        if n == 0 {
            return;
        }

        let cap = self.buffer.len();
        let end = self.write_idx;
        let start = (end + cap - n) % cap;
        if start + n <= cap {
            out.copy_from_slice(&self.buffer[start..start + n]);
        } else {
            let first = cap - start;
            out[..first].copy_from_slice(&self.buffer[start..]);
            out[first..].copy_from_slice(&self.buffer[..(n - first)]);
        }
    }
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

    let mut model = match args.backend {
        BackendArg::Onnx => ModelRuntime::Onnx(YamnetModel::new(&args.model, ort_threads)?),
        BackendArg::Auto => {
            #[cfg(feature = "rknn")]
            {
                if std::path::Path::new(&args.rknn_model).exists() {
                    println!("Backend auto-select: using RKNN model {}", args.rknn_model);
                    ModelRuntime::Rknn(RKNNRuntime::new(&args.rknn_model)?)
                } else {
                    ModelRuntime::Onnx(YamnetModel::new(&args.model, ort_threads)?)
                }
            }
            #[cfg(not(feature = "rknn"))]
            {
                ModelRuntime::Onnx(YamnetModel::new(&args.model, ort_threads)?)
            }
        }
        BackendArg::Rknn => {
            #[cfg(feature = "rknn")]
            {
                ModelRuntime::Rknn(RKNNRuntime::new(&args.rknn_model)?)
            }
            #[cfg(not(feature = "rknn"))]
            {
                anyhow::bail!(
                    "RKNN backend requested, but this binary was built without RKNN support. \
Rebuild with: cargo build --release --features rknn"
                );
            }
        }
    };

    if args.inspect_model {
        println!("{}", model.describe_io());
        return Ok(());
    }

    let display = Display::new();
    display.print_welcome()?;
    println!("Backend: {}", model.backend_name());
    if matches!(&model, ModelRuntime::Onnx(_)) {
        println!("ONNX Runtime threads: {}", ort_threads);
    }

    if model.has_embeddings() {
        println!("Embeddings output detected: enabled for custom-head training/pipelines.");
    } else {
        println!("Embeddings output missing: using class-score output only.");
    }

    let mut custom_heads: Vec<CustomHeadRuntime> = Vec::new();
    if !args.custom_heads.is_empty() {
        if !model.has_embeddings() {
            anyhow::bail!(
                "Custom head requested via --custom-head, but model has no embeddings output. \
Use a model with embeddings such as yamnet_with_embeddings.onnx."
            );
        }

        for path in &args.custom_heads {
            match CustomHead::from_json(path) {
                Ok(head) => {
                    println!(
                        "✓ Custom head loaded: {} (feature dim: {}) from {}",
                        head.positive_label(),
                        head.feature_dim(),
                        path
                    );
                    custom_heads.push(CustomHeadRuntime {
                        head,
                        smoother: MovingAverage::new(args.smooth_window),
                        hysteresis: Hysteresis::new(args.custom_head_on, args.custom_head_off),
                        enabled: true,
                    });
                }
                Err(e) => {
                    eprintln!("⚠ Warning: Failed to load custom head from {}: {}", path, e);
                    eprintln!("   Continuing without this head...");
                }
            }
        }
    }

    let channel_mode = if let Some(idx) = args.channel_index {
        ChannelMode::Select(idx)
    } else {
        match args.channel_mode {
            ChannelArg::First => ChannelMode::First,
            ChannelArg::Average => ChannelMode::Average,
        }
    };

    // Initialize audio (auto-detects UMA-16 or other devices)
    let capture = AudioCapture::with_channel_mode(64, channel_mode)?;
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
    let spatial = SpatialFilterScaffold::new(args.num_beams);

    // Pre-sized buffers.
    let resample_ratio = device_rate as f32 / SAMPLE_RATE as f32;
    let device_chunk = ((CHUNK_SAMPLES as f32) * resample_ratio).ceil() as usize;
    let mut audio_ring = AudioRingBuffer::new(device_chunk * 8);
    let mut latest_device_audio: Vec<f32> = Vec::with_capacity(device_chunk);
    let mut resampled_buf: Vec<f32> = Vec::with_capacity(CHUNK_SAMPLES);
    let mut fused_scores: Vec<f32> = Vec::with_capacity(521); // Pre-allocate max YAMNet classes
    let mut fused_custom_probs: Vec<Option<f32>> = vec![None; custom_heads.len()];

    let hop_sec = args.hop_sec.clamp(0.05, CHUNK_DURATION_SEC);
    println!(
        "Inference hop: {:.2}s (patch {:.2}s), beams: {} (effective: {})",
        hop_sec,
        CHUNK_DURATION_SEC,
        spatial.num_beams(),
        spatial.effective_beams()
    );

    let chunk_duration = Duration::from_secs_f32(hop_sec);
    let mut next_process = Instant::now() + chunk_duration;
    let mut frame_counter = 0u64;

    while running.load(Ordering::Relaxed) {
        // Drain audio queue.
        while let Some(chunk) = capture.buffer_queue.pop() {
            audio_ring.push_slice(&chunk);
        }
        // Periodically check for dropped audio samples (queue overflow)
        frame_counter += 1;
        if frame_counter % 100 == 0 {
            let dropped = capture.take_dropped_samples();
            if dropped > 0 {
                eprintln!(
                    "⚠ Warning: Dropped {} audio samples in last 100 frames",
                    dropped
                );
                eprintln!("   Consider: reducing --hop-sec or increasing buffer size");
            }
        }

        let now = Instant::now();
        let available = audio_ring.len();

        if available >= device_chunk && now >= next_process {
            audio_ring.latest_into(device_chunk, &mut latest_device_audio);
            let device_audio = latest_device_audio.as_slice();
            let audio = resampler.process(device_audio, &mut resampled_buf);

            let rms: f32 = (audio.iter().map(|x| x * x).sum::<f32>() / audio.len() as f32).sqrt();
            
            // Validate RMS is finite before processing
            if !rms.is_finite() {
                eprintln!("Warning: Invalid RMS value detected, skipping frame");
                continue;
            }
            
            if rms > 0.001 {
                fused_scores.clear();
                fused_custom_probs.fill(None);
                let mut ok_beams = 0usize;
                let mut missing_embeddings_once = false;
                
                let mut total_fft_time = Duration::default();
                let mut total_inference_time = Duration::default();

                spatial.process_mono(audio, |_beam_id, _doa_deg, beam_samples| {
                    let spec = if args.profile {
                        let t_fft_start = Instant::now();
                        let spec = feature_extractor.compute_log_mel_spectrogram(beam_samples);
                        total_fft_time += t_fft_start.elapsed();
                        spec
                    } else {
                        feature_extractor.compute_log_mel_spectrogram(beam_samples)
                    };

                    let t_inf_start = if args.profile {
                        Some(Instant::now())
                    } else {
                        None
                    };

                    match &mut model {
                        ModelRuntime::Onnx(onnx_model) => {
                            if let Ok(pred_view) = onnx_model.predict_with_embeddings(spec) {
                                if fused_scores.len() != pred_view.scores.len() {
                                    fused_scores.clear();
                                    fused_scores.resize(pred_view.scores.len(), 0.0);
                                }

                                for (dst, src) in fused_scores.iter_mut().zip(pred_view.scores.iter()) {
                                    if *src > *dst {
                                        *dst = *src;
                                    }
                                }

                                if !custom_heads.is_empty() {
                                    match pred_view.embeddings {
                                        Some(embeddings) => {
                                            for (idx, runtime) in custom_heads.iter_mut().enumerate() {
                                                if !runtime.enabled {
                                                    continue;
                                                }
                                                match runtime.head.score_prob(embeddings) {
                                                    Ok(prob) => {
                                                        fused_custom_probs[idx] = Some(
                                                            match fused_custom_probs[idx] {
                                                                Some(prev) => prev.max(prob),
                                                                None => prob,
                                                            },
                                                        );
                                                    }
                                                    Err(err) => {
                                                        eprintln!(
                                                            "Disabling custom head '{}': {}",
                                                            runtime.head.positive_label(),
                                                            err
                                                        );
                                                        runtime.enabled = false;
                                                    }
                                                }
                                            }
                                        }
                                        None => {
                                            if !missing_embeddings_once {
                                                eprintln!(
                                                    "Disabling all custom heads: model output missing embeddings"
                                                );
                                                missing_embeddings_once = true;
                                            }
                                            for runtime in &mut custom_heads {
                                                runtime.enabled = false;
                                            }
                                        }
                                    }
                                }

                                ok_beams += 1;
                            }
                        }
                        #[cfg(feature = "rknn")]
                        ModelRuntime::Rknn(rknn_model) => {
                            if let Ok(scores) = rknn_model.predict(spec) {
                                if fused_scores.len() != scores.len() {
                                    fused_scores.clear();
                                    fused_scores.resize(scores.len(), 0.0);
                                }

                                for (dst, src) in fused_scores.iter_mut().zip(scores.iter()) {
                                    if *src > *dst {
                                        *dst = *src;
                                    }
                                }
                                ok_beams += 1;
                            }
                        }
                    }

                    if let Some(t0) = t_inf_start {
                        total_inference_time += t0.elapsed();
                    }
                });

                if ok_beams > 0 {
                    if args.profile {
                        eprintln!(
                            "FFT: {:.2}ms | Inference: {:.2}ms",
                            total_fft_time.as_secs_f32() * 1000.0,
                            total_inference_time.as_secs_f32() * 1000.0
                        );
                    }
                    
                    let smoothed = smoother.update(&fused_scores);
                    let states = hysteresis.update(smoothed);

                    let targets = classifier.check_targets_from_state(smoothed, states);
                    let mut top_k = classifier.get_top_k(smoothed, 5);
                    top_k.retain(|(class_id, score)| {
                        let active = states.get(*class_id).copied().unwrap_or(false);
                        *score >= args.threshold || active
                    });

                    let mut custom_views: Vec<CustomHeadView<'_>> =
                        Vec::with_capacity(custom_heads.len());
                    for (idx, runtime) in custom_heads.iter_mut().enumerate() {
                        if !runtime.enabled {
                            continue;
                        }
                        if let Some(raw_prob) = fused_custom_probs[idx] {
                            let smoothed_prob = runtime.smoother.update(&[raw_prob])[0];
                            let active = runtime.hysteresis.update(&[smoothed_prob])[0];
                            if active || smoothed_prob >= args.custom_head_off {
                                custom_views.push(CustomHeadView {
                                    label: runtime.head.positive_label(),
                                    score: smoothed_prob,
                                    active,
                                });
                            }
                        }
                    }

                    if let Err(err) =
                        display.update(&classifier, &targets, &top_k, rms, &custom_views)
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
