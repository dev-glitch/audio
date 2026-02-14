//! YAMNet real-time audio classifier - Orange Pi 5 Pro optimized
//! Supports UMA-16 (16ch @ 48kHz) and other audio devices.

use clap::{ArgAction, Parser, ValueEnum};
use smallvec::SmallVec;
use std::collections::VecDeque;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
use std::time::{Duration, Instant};
#[cfg(feature = "rknn")]
use yamnet_rust::rknn_runtime::RKNNRuntime;
use yamnet_rust::{
    audio_capture::{AudioCapture, ChannelMode},
    classifier::Classifier,
    custom_head::CustomHead,
    display::{CustomHeadView, Display},
    feature_extraction::FeatureExtractor,
    inference::YamnetModel,
    max7219::{Max7219Config, Max7219Scaffold},
    spatial::{MicPreset, SpatialFilterScaffold},
    temporal::{Hysteresis, MovingAverage},
    CHUNK_DURATION_SEC, CHUNK_SAMPLES, SAMPLE_RATE,
};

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

    /// Runtime profile for target hardware tuning.
    #[arg(long, value_enum, default_value_t = RuntimeProfileArg::Auto)]
    runtime_profile: RuntimeProfileArg,

    /// Enable performance profiling output
    #[arg(long, default_value_t = false)]
    profile: bool,

    /// Optional CSV file path for per-frame latency debug logs.
    ///
    /// If set, timing capture is enabled even when `--profile` is off.
    #[arg(long)]
    latency_log_file: Option<String>,

    /// Seconds between aggregated latency summary prints.
    #[arg(long, default_value_t = 5.0)]
    latency_report_sec: f32,

    /// Number of recent frames used for latency summary statistics.
    #[arg(long, default_value_t = 256)]
    latency_report_window: usize,

    /// Channel processing mode for multi-channel capture
    #[arg(long, value_enum, default_value_t = ChannelArg::First)]
    channel_mode: ChannelArg,

    /// Select a specific input channel (0-indexed), overrides --channel-mode
    #[arg(long)]
    channel_index: Option<usize>,

    /// List available input devices and exit
    #[arg(long, default_value_t = false)]
    list_input_devices: bool,

    /// Select input device by substring match (case-insensitive), or numeric index from --list-input-devices
    #[arg(long)]
    input_device: Option<String>,

    /// Apply gain to captured audio before inference/spatial processing.
    #[arg(long, default_value_t = 1.0)]
    input_gain: f32,

    /// Capture queue capacity (mono and interleaved queues). Overrides profile defaults.
    #[arg(long)]
    capture_queue_capacity: Option<usize>,

    /// Capture pool capacity (mono and interleaved pools). Overrides profile defaults.
    #[arg(long)]
    capture_pool_capacity: Option<usize>,

    /// Allow startup fallbacks (instead of failing fast on channel/silence checks).
    #[arg(long, default_value_t = false)]
    lenient_startup: bool,

    /// Startup silence check window in seconds (`0` disables startup silence validation).
    #[arg(long, default_value_t = 1.0)]
    startup_silence_sec: f32,

    /// Minimum RMS required during startup silence validation.
    #[arg(long, default_value_t = 0.0015)]
    startup_silence_rms: f32,

    /// Minimum RMS required to run inference (set 0 to always run inference)
    #[arg(long, default_value_t = 0.0)]
    min_rms: f32,

    /// Number of channels to use for spatial processing (DoA/beamforming). Set 1 to disable.
    #[arg(long, default_value_t = 1)]
    spatial_channels: usize,

    /// Optional mapping to reorder captured spatial channels before DoA/beamforming.
    ///
    /// Provide a comma-separated list of indices of length `--spatial-channels`, where each entry
    /// maps `geometry_channel_index -> captured_audio_channel_index`.
    ///
    /// Example (swap first two channels): `--spatial-channel-map 1,0,2,3`
    #[arg(long, value_delimiter = ',')]
    spatial_channel_map: Vec<usize>,

    /// Microphone geometry preset for spatial processing.
    ///
    /// `auto` selects UMA-16 geometry when the selected input device name looks like UMA-16,
    /// otherwise uses a generic default geometry (square for 4ch, circle for Nch).
    #[arg(long, value_enum, default_value_t = MicPresetArg::Auto)]
    mic_preset: MicPresetArg,

    /// Rotate (offset) DoA angle by this many degrees before display/output.
    ///
    /// Useful to align "0 deg" with your physical forward direction.
    #[arg(long, default_value_t = 0.0)]
    doa_offset_deg: f32,

    /// Smooth DoA on the unit circle with exponential moving average.
    ///
    /// 0 disables smoothing, 0.8 is fairly stable, 0.95 is very stable (but slower to react).
    #[arg(long, default_value_t = 0.0)]
    doa_smooth_alpha: f32,

    /// Optional output file for MAX7219 2x2 frame scaffold (writes on direction bucket change).
    #[arg(long)]
    max7219_frame_file: Option<String>,

    /// Optional bridge file/FIFO for MAX7219 writer integration.
    #[arg(long)]
    max7219_bridge_file: Option<String>,

    /// Optional health status output file for MAX7219 runtime path.
    #[arg(long)]
    max7219_health_file: Option<String>,

    /// Consecutive RKNN inference failure threshold before auto-fallback to ONNX in --backend auto mode.
    #[arg(long, default_value_t = 5)]
    backend_fallback_threshold: u32,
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
    Auto,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum BackendArg {
    Auto,
    Onnx,
    Rknn,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum MicPresetArg {
    Auto,
    Default,
    Uma16,
    Uma16Mirrored,
    Square4,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum RuntimeProfileArg {
    Auto,
    Orangepi,
    M4,
}

#[derive(Clone, Copy, Debug)]
enum RuntimeProfile {
    OrangePi,
    M4,
    Generic,
}

enum ModelRuntime {
    Onnx(YamnetModel),
    #[cfg(feature = "rknn")]
    Rknn(RKNNRuntime),
}

fn detect_runtime_profile(requested: RuntimeProfileArg) -> RuntimeProfile {
    match requested {
        RuntimeProfileArg::Orangepi => RuntimeProfile::OrangePi,
        RuntimeProfileArg::M4 => RuntimeProfile::M4,
        RuntimeProfileArg::Auto => {
            if cfg!(target_os = "linux") && std::env::consts::ARCH == "aarch64" {
                let candidates = [
                    "/proc/device-tree/model",
                    "/sys/firmware/devicetree/base/model",
                ];
                for path in candidates {
                    if let Ok(model) = std::fs::read_to_string(path) {
                        let lower = model.to_lowercase();
                        if lower.contains("orange pi")
                            || lower.contains("rk3588")
                            || lower.contains("rockchip")
                        {
                            return RuntimeProfile::OrangePi;
                        }
                    }
                }
            }
            if cfg!(target_os = "macos") && std::env::consts::ARCH == "aarch64" {
                return RuntimeProfile::M4;
            }
            RuntimeProfile::Generic
        }
    }
}

fn default_ort_threads(profile: RuntimeProfile, user_override: Option<usize>) -> usize {
    if let Some(v) = user_override {
        return v.max(1);
    }
    let avail = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    match profile {
        RuntimeProfile::OrangePi => 2usize.min(avail).max(1),
        RuntimeProfile::M4 => 6usize.min(avail).max(1),
        RuntimeProfile::Generic => 4usize.min(avail).max(1),
    }
}

fn default_capture_capacities(
    profile: RuntimeProfile,
    queue_override: Option<usize>,
    pool_override: Option<usize>,
) -> (usize, usize) {
    let default_queue = match profile {
        RuntimeProfile::OrangePi => 128,
        RuntimeProfile::M4 => 64,
        RuntimeProfile::Generic => 64,
    };
    let queue = queue_override.unwrap_or(default_queue).max(4);
    let default_pool = match profile {
        RuntimeProfile::OrangePi => queue.saturating_mul(3),
        RuntimeProfile::M4 => queue.saturating_mul(2),
        RuntimeProfile::Generic => queue.saturating_mul(2),
    }
    .max(8);
    let pool = pool_override.unwrap_or(default_pool).max(queue);
    (queue, pool)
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

struct InterleavedRingBuffer {
    buffer: Vec<f32>,
    write_frame: usize,
    len_frames: usize,
    channels: usize,
}

struct DoaSmoother {
    alpha: f32,
    state_xy: Option<(f32, f32)>,
}

#[derive(Clone, Copy)]
struct LatencySample {
    fft_ms: f32,
    inference_ms: f32,
    stage_ms: f32,
    loop_ms: f32,
    frame_period_ms: f32,
}

struct LatencyRecordInput<'a> {
    frame_start: Instant,
    frame_done: Instant,
    backend: &'a str,
    ok_beams: usize,
    rms: f32,
    total_fft: Duration,
    total_inference: Duration,
}

struct LatencyDebug {
    samples: VecDeque<LatencySample>,
    window_cap: usize,
    report_interval: Duration,
    last_report: Instant,
    last_frame_start: Option<Instant>,
    start_time: Instant,
    writer: Option<BufWriter<File>>,
}

impl LatencyDebug {
    fn maybe_new(
        enabled: bool,
        log_path: Option<&str>,
        report_interval_sec: f32,
        window_cap: usize,
    ) -> anyhow::Result<Option<Self>> {
        if !enabled {
            return Ok(None);
        }

        let mut writer = if let Some(path) = log_path {
            let file = File::create(path).map_err(|err| {
                anyhow::anyhow!("failed to create latency log file '{}': {}", path, err)
            })?;
            Some(BufWriter::new(file))
        } else {
            None
        };

        if let Some(w) = writer.as_mut() {
            writeln!(
                w,
                "t_sec,backend,ok_beams,rms,fft_ms,inference_ms,stage_ms,loop_ms,frame_period_ms"
            )
            .map_err(|err| anyhow::anyhow!("failed to write latency CSV header: {}", err))?;
            w.flush()
                .map_err(|err| anyhow::anyhow!("failed to flush latency CSV header: {}", err))?;
        }

        let interval = Duration::from_secs_f32(report_interval_sec.clamp(0.1, 120.0));
        let now = Instant::now();
        Ok(Some(Self {
            samples: VecDeque::with_capacity(window_cap.max(16)),
            window_cap: window_cap.max(16),
            report_interval: interval,
            last_report: now,
            last_frame_start: None,
            start_time: now,
            writer,
        }))
    }

    fn record(&mut self, input: LatencyRecordInput<'_>) {
        let fft_ms = input.total_fft.as_secs_f32() * 1000.0;
        let inference_ms = input.total_inference.as_secs_f32() * 1000.0;
        let stage_ms = fft_ms + inference_ms;
        let loop_ms = input
            .frame_done
            .duration_since(input.frame_start)
            .as_secs_f32()
            * 1000.0;
        let frame_period_ms = self
            .last_frame_start
            .map(|prev| input.frame_start.duration_since(prev).as_secs_f32() * 1000.0)
            .unwrap_or(f32::NAN);
        self.last_frame_start = Some(input.frame_start);

        if self.samples.len() == self.window_cap {
            let _ = self.samples.pop_front();
        }
        self.samples.push_back(LatencySample {
            fft_ms,
            inference_ms,
            stage_ms,
            loop_ms,
            frame_period_ms,
        });

        if let Some(w) = self.writer.as_mut() {
            let t_sec = input.frame_done.duration_since(self.start_time).as_secs_f32();
            if let Err(err) = writeln!(
                w,
                "{:.3},{},{},{:.6},{:.3},{:.3},{:.3},{:.3},{:.3}",
                t_sec,
                input.backend,
                input.ok_beams,
                input.rms,
                fft_ms,
                inference_ms,
                stage_ms,
                loop_ms,
                frame_period_ms
            ) {
                eprintln!(
                    "Latency debug warning: disabling CSV logging after write failure: {}",
                    err
                );
                self.writer = None;
            }
        }

        self.maybe_report(input.frame_done);
    }

    fn maybe_report(&mut self, now: Instant) {
        if now.duration_since(self.last_report) < self.report_interval {
            return;
        }
        self.last_report = now;

        let (fft_mean, fft_p50, fft_p95) = match self.stats(|s| s.fft_ms) {
            Some(v) => v,
            None => return,
        };
        let (inf_mean, inf_p50, inf_p95) = match self.stats(|s| s.inference_ms) {
            Some(v) => v,
            None => return,
        };
        let (stage_mean, stage_p50, stage_p95) = match self.stats(|s| s.stage_ms) {
            Some(v) => v,
            None => return,
        };
        let (loop_mean, loop_p50, loop_p95) = match self.stats(|s| s.loop_ms) {
            Some(v) => v,
            None => return,
        };
        let (period_mean, period_p50, period_p95) = self
            .stats(|s| s.frame_period_ms)
            .unwrap_or((f32::NAN, f32::NAN, f32::NAN));

        eprintln!(
            "Latency stats (n={}): fft ms mean/p50/p95={:.2}/{:.2}/{:.2} | inf ms mean/p50/p95={:.2}/{:.2}/{:.2} | stage ms mean/p50/p95={:.2}/{:.2}/{:.2} | loop ms mean/p50/p95={:.2}/{:.2}/{:.2} | frame_period ms mean/p50/p95={:.2}/{:.2}/{:.2}",
            self.samples.len(),
            fft_mean,
            fft_p50,
            fft_p95,
            inf_mean,
            inf_p50,
            inf_p95,
            stage_mean,
            stage_p50,
            stage_p95,
            loop_mean,
            loop_p50,
            loop_p95,
            period_mean,
            period_p50,
            period_p95
        );

        if let Some(w) = self.writer.as_mut() {
            let _ = w.flush();
        }
    }

    fn stats<F>(&self, map: F) -> Option<(f32, f32, f32)>
    where
        F: Fn(&LatencySample) -> f32,
    {
        let mut values: Vec<f32> = self
            .samples
            .iter()
            .map(map)
            .filter(|v| v.is_finite())
            .collect();
        if values.is_empty() {
            return None;
        }
        values.sort_by(f32::total_cmp);
        let len = values.len();
        let mean = values.iter().sum::<f32>() / len as f32;
        let p50 = values[len / 2];
        let p95_idx = ((len as f32 * 0.95).ceil() as usize)
            .saturating_sub(1)
            .min(len.saturating_sub(1));
        let p95 = values[p95_idx];
        Some((mean, p50, p95))
    }
}

impl DoaSmoother {
    fn new(alpha: f32) -> Self {
        Self {
            alpha: alpha.clamp(0.0, 0.9999),
            state_xy: None,
        }
    }

    fn update_deg(&mut self, doa_deg: f32) -> f32 {
        if self.alpha <= 0.0 {
            return doa_deg;
        }
        let rad = doa_deg.to_radians();
        let x = rad.cos();
        let y = rad.sin();
        let (sx, sy) = match self.state_xy {
            None => (x, y),
            Some((sx, sy)) => {
                let a = self.alpha;
                let nx = a * sx + (1.0 - a) * x;
                let ny = a * sy + (1.0 - a) * y;
                // Re-normalize to keep a stable direction vector.
                let norm = (nx * nx + ny * ny).sqrt().max(1e-9);
                (nx / norm, ny / norm)
            }
        };
        self.state_xy = Some((sx, sy));
        sy.atan2(sx).to_degrees()
    }
}

#[inline]
fn normalize_angle_deg(mut deg: f32) -> f32 {
    while deg <= -180.0 {
        deg += 360.0;
    }
    while deg > 180.0 {
        deg -= 360.0;
    }
    deg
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

impl InterleavedRingBuffer {
    fn new(capacity_frames: usize, channels: usize) -> Self {
        let ch = channels.max(1);
        let cap_frames = capacity_frames.max(1);
        Self {
            buffer: vec![0.0; cap_frames * ch],
            write_frame: 0,
            len_frames: 0,
            channels: ch,
        }
    }

    fn len_frames(&self) -> usize {
        self.len_frames
    }

    fn push_interleaved(&mut self, interleaved: &[f32]) {
        let ch = self.channels;
        if ch == 0 {
            return;
        }
        let frame_count = interleaved.len() / ch;
        if frame_count == 0 {
            return;
        }

        let cap_frames = self.buffer.len() / ch;
        let mut frames_remaining = frame_count.min(cap_frames);

        // If input block is larger than capacity, keep only the tail.
        let start_sample = (frame_count - frames_remaining) * ch;
        let src = &interleaved[start_sample..start_sample + frames_remaining * ch];

        let first_frames = frames_remaining.min(cap_frames - self.write_frame);
        let first_samples = first_frames * ch;
        let dst_start = self.write_frame * ch;
        self.buffer[dst_start..dst_start + first_samples].copy_from_slice(&src[..first_samples]);
        self.write_frame = (self.write_frame + first_frames) % cap_frames;
        frames_remaining -= first_frames;

        if frames_remaining > 0 {
            let remaining_samples = frames_remaining * ch;
            self.buffer[..remaining_samples]
                .copy_from_slice(&src[first_samples..first_samples + remaining_samples]);
            self.write_frame = frames_remaining % cap_frames;
        }

        self.len_frames = (self.len_frames + frame_count).min(cap_frames);
    }

    fn latest_into_frames(&self, frames: usize, out: &mut Vec<f32>) {
        let ch = self.channels;
        let n = frames.min(self.len_frames);
        out.clear();
        out.resize(n * ch, 0.0);
        if n == 0 {
            return;
        }

        let cap_frames = self.buffer.len() / ch;
        let end = self.write_frame;
        let start = (end + cap_frames - n) % cap_frames;
        if start + n <= cap_frames {
            out.copy_from_slice(&self.buffer[start * ch..(start + n) * ch]);
        } else {
            let first = cap_frames - start;
            out[..first * ch].copy_from_slice(&self.buffer[start * ch..]);
            out[first * ch..].copy_from_slice(&self.buffer[..(n - first) * ch]);
        }
    }
}

fn compute_rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    (samples.iter().map(|x| x * x).sum::<f32>() / samples.len() as f32).sqrt()
}

fn drain_capture_queues(
    capture: &AudioCapture,
    audio_ring: &mut AudioRingBuffer,
    mut spatial_ring: Option<&mut InterleavedRingBuffer>,
) -> bool {
    let mut received_any = false;
    while let Some(chunk) = capture.buffer_queue.pop() {
        audio_ring.push_slice(&chunk);
        capture.recycle_mono_chunk(chunk);
        received_any = true;
    }

    if let (Some(q), Some(ring)) = (capture.interleaved_queue.as_ref(), spatial_ring.as_mut()) {
        while let Some(chunk) = q.pop() {
            ring.push_interleaved(&chunk);
            capture.recycle_interleaved_chunk(chunk);
            received_any = true;
        }
    }

    received_any
}

fn resolve_spatial_channels(
    requested_channels: usize,
    available_channels: usize,
    strict_startup: bool,
) -> anyhow::Result<usize> {
    if requested_channels <= 1 {
        return Ok(1);
    }
    if available_channels >= requested_channels {
        return Ok(requested_channels);
    }
    if strict_startup {
        anyhow::bail!(
            "Requested --spatial-channels {} but selected device can only provide {} spatial channel(s).",
            requested_channels,
            available_channels
        );
    }
    Ok(available_channels)
}

fn run_startup_silence_check(
    capture: &AudioCapture,
    audio_ring: &mut AudioRingBuffer,
    spatial_ring: Option<&mut InterleavedRingBuffer>,
    window_sec: f32,
    min_rms: f32,
    strict_startup: bool,
) -> anyhow::Result<Option<f32>> {
    if window_sec <= 0.0 || min_rms <= 0.0 {
        return Ok(None);
    }

    let target_samples = ((capture.actual_sample_rate as f32 * window_sec).ceil() as usize).max(1);
    let startup_deadline =
        Instant::now() + Duration::from_secs_f32(window_sec.clamp(0.1, 10.0) + 2.0);
    let mut window = Vec::with_capacity(target_samples);
    let mut spatial_ring = spatial_ring;

    while Instant::now() < startup_deadline {
        let got_any = drain_capture_queues(capture, audio_ring, spatial_ring.as_deref_mut());
        if audio_ring.len() >= target_samples {
            break;
        }
        if !got_any {
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    if audio_ring.len() < target_samples {
        let msg = format!(
            "Startup audio validation timed out before collecting {} samples (received {}).",
            target_samples,
            audio_ring.len()
        );
        if strict_startup {
            anyhow::bail!(msg);
        }
        eprintln!("⚠ {msg}");
        return Ok(None);
    }

    audio_ring.latest_into(target_samples, &mut window);
    let rms = compute_rms(&window);
    if !rms.is_finite() || rms < min_rms {
        let msg = format!(
            "Startup audio validation failed: RMS {:.6} below threshold {:.6} over {:.2}s window.",
            rms, min_rms, window_sec
        );
        if strict_startup {
            anyhow::bail!(msg);
        }
        eprintln!("⚠ {msg}");
        return Ok(Some(rms));
    }

    Ok(Some(rms))
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();

    if args.list_input_devices {
        AudioCapture::list_input_devices()?;
        return Ok(());
    }

    // Ctrl+C handler
    let running = Arc::new(AtomicBool::new(true));
    let r = running.clone();
    ctrlc::set_handler(move || r.store(false, Ordering::SeqCst))?;

    let runtime_profile = detect_runtime_profile(args.runtime_profile);
    let ort_threads = default_ort_threads(runtime_profile, args.ort_threads);
    let (capture_queue_capacity, capture_pool_capacity) = default_capture_capacities(
        runtime_profile,
        args.capture_queue_capacity,
        args.capture_pool_capacity,
    );

    #[allow(unused_variables)]
    let backend_auto = matches!(args.backend, BackendArg::Auto);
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
            ChannelArg::Auto => ChannelMode::Auto,
        }
    };

    let want_spatial = args.spatial_channels > 1;
    let strict_startup = !args.lenient_startup;

    if !args.input_gain.is_finite() || args.input_gain <= 0.0 {
        anyhow::bail!(
            "--input-gain must be finite and > 0.0, got {}",
            args.input_gain
        );
    }
    if args.backend_fallback_threshold == 0 {
        anyhow::bail!("--backend-fallback-threshold must be >= 1");
    }
    if args.latency_report_sec <= 0.0 {
        anyhow::bail!("--latency-report-sec must be > 0.0");
    }
    if args.latency_report_window == 0 {
        anyhow::bail!("--latency-report-window must be >= 1");
    }
    let input_gain = args.input_gain;
    let latency_enabled = args.profile || args.latency_log_file.is_some();
    let mut latency_debug = LatencyDebug::maybe_new(
        latency_enabled,
        args.latency_log_file.as_deref(),
        args.latency_report_sec,
        args.latency_report_window,
    )?;

    // If we're doing spatial processing (multi-channel) and the user didn't pin an input device,
    // prefer UMA-16 by name when present (common deployment target), otherwise fall back to default.
    let prefer_uma16 = args.input_device.is_none()
        && (want_spatial
            || matches!(
                args.mic_preset,
                MicPresetArg::Uma16 | MicPresetArg::Uma16Mirrored
            ));

    // Initialize audio. If spatial is requested, also enable interleaved capture.
    let capture =
        AudioCapture::with_device_and_channel_mode_and_interleaved_prefer_and_gain_with_capacities(
        capture_queue_capacity,
        channel_mode,
        args.input_device.as_deref(),
        if want_spatial { Some(args.spatial_channels) } else { None },
        prefer_uma16,
        input_gain,
        if want_spatial { Some(args.spatial_channels) } else { None },
        Some(capture_queue_capacity),
        Some(capture_pool_capacity),
    )
    .map_err(|err| {
        // Provide a more actionable error on macOS where CoreAudio errors can be vague.
        anyhow::anyhow!(
            "{}\n\nAudio capture failed. If you're on macOS, ensure your terminal/IDE has Microphone permission:\n  System Settings -> Privacy & Security -> Microphone\nand verify an input device is available (try `--list-input-devices`).",
            err
        )
    })?;
    let device_rate = capture.actual_sample_rate;
    let channels = capture.actual_channels;
    let available_spatial_channels = capture.interleaved_channels as usize;
    let spatial_channels = resolve_spatial_channels(
        args.spatial_channels,
        available_spatial_channels,
        strict_startup,
    )?;
    let spatial_enabled =
        want_spatial && spatial_channels >= 2 && capture.interleaved_queue.is_some();
    let device_name = capture.device_name.clone();
    let mut startup_fallbacks: Vec<String> = Vec::new();

    println!("Capture: {channels}ch @ {device_rate}Hz");
    if want_spatial && spatial_channels < args.spatial_channels {
        startup_fallbacks.push(format!(
            "spatial channels reduced from {} to {}",
            args.spatial_channels, spatial_channels
        ));
    }
    if want_spatial && !spatial_enabled {
        let msg = format!(
            "Spatial requested (--spatial-channels {}), but resolved spatial channels = {}.",
            args.spatial_channels, spatial_channels
        );
        if strict_startup {
            anyhow::bail!(msg);
        }
        startup_fallbacks.push("spatial processing disabled".to_string());
        eprintln!("⚠ {msg} Running mono fallback (lenient startup mode).");
    }
    if spatial_enabled {
        println!(
            "Spatial processing channels: {} (from input channels 0..{})",
            spatial_channels,
            spatial_channels.saturating_sub(1)
        );
    }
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
    let mut spatial = if spatial_enabled {
        let preset = match args.mic_preset {
            MicPresetArg::Auto => {
                // Heuristic: UMA-16 device names typically include UMA-16/minidsp.
                let lower = device_name.to_lowercase();
                if lower.contains("uma-16") || lower.contains("uma16") || lower.contains("minidsp")
                {
                    MicPreset::Uma16
                } else if spatial_channels == 4 {
                    MicPreset::Square4
                } else {
                    MicPreset::Default
                }
            }
            MicPresetArg::Default => MicPreset::Default,
            MicPresetArg::Uma16 => MicPreset::Uma16,
            MicPresetArg::Uma16Mirrored => MicPreset::Uma16Mirrored,
            MicPresetArg::Square4 => MicPreset::Square4,
        };
        println!("Mic preset: {:?} (device: {})", preset, device_name);
        SpatialFilterScaffold::from_preset(args.num_beams, device_rate, spatial_channels, preset)
    } else {
        SpatialFilterScaffold::new(args.num_beams)
    };
    let mut max7219 = Max7219Scaffold::new(Max7219Config {
        frame_path: args.max7219_frame_file.clone(),
        bridge_path: args.max7219_bridge_file.clone(),
        health_path: args.max7219_health_file.clone(),
    })?;

    // Pre-sized buffers.
    let resample_ratio = device_rate as f32 / SAMPLE_RATE as f32;
    let device_chunk = ((CHUNK_SAMPLES as f32) * resample_ratio).ceil() as usize;
    let mut audio_ring = AudioRingBuffer::new(device_chunk * 8);
    let mut spatial_ring = if spatial_enabled {
        Some(InterleavedRingBuffer::new(
            device_chunk * 8,
            spatial_channels,
        ))
    } else {
        None
    };
    let mut latest_device_audio: Vec<f32> = Vec::with_capacity(device_chunk);
    let mut latest_interleaved: Vec<f32> =
        Vec::with_capacity(device_chunk * spatial_channels.max(1));
    let mut planar_channels: Vec<f32> = Vec::with_capacity(device_chunk * spatial_channels.max(1));
    let mut resampled_buf: Vec<f32> = Vec::with_capacity(CHUNK_SAMPLES);
    let mut fused_scores: Vec<f32> = Vec::with_capacity(521); // Pre-allocate max YAMNet classes
    let mut fused_custom_probs: Vec<Option<f32>> = vec![None; custom_heads.len()];
    let mut targets: Vec<(usize, f32)> = Vec::with_capacity(4);
    let mut top_k_raw: Vec<(usize, f32)> = Vec::with_capacity(5);
    let mut top_k: Vec<(usize, f32)> = Vec::with_capacity(5);

    let hop_sec = args.hop_sec.clamp(0.05, CHUNK_DURATION_SEC);
    println!(
        "Inference hop: {:.2}s (patch {:.2}s), beams: {} (effective: {})",
        hop_sec,
        CHUNK_DURATION_SEC,
        spatial.num_beams(),
        spatial.effective_beams()
    );
    if max7219.enabled() {
        println!("MAX7219 frame output: enabled");
    }

    println!(
        "Startup summary: backend={} profile={:?} device='{}' capture={}ch@{}Hz spatial(requested/resolved)={}/{} strict_startup={} input_gain={:.2} queue_cap={} pool_cap={} fallback_threshold={}",
        model.backend_name(),
        runtime_profile,
        device_name,
        channels,
        device_rate,
        args.spatial_channels,
        spatial_channels,
        strict_startup,
        input_gain,
        capture_queue_capacity,
        capture_pool_capacity,
        args.backend_fallback_threshold
    );
    if !startup_fallbacks.is_empty() {
        println!("Startup fallbacks: {}", startup_fallbacks.join(", "));
    }
    if let Some(path) = args.latency_log_file.as_deref() {
        println!("Latency CSV logging: {}", path);
    }

    let startup_rms = run_startup_silence_check(
        &capture,
        &mut audio_ring,
        spatial_ring.as_mut(),
        args.startup_silence_sec,
        args.startup_silence_rms,
        strict_startup,
    )?;
    if let Some(rms) = startup_rms {
        println!("Startup audio RMS: {:.6}", rms);
    }

    let chunk_duration = Duration::from_secs_f32(hop_sec);
    let mut next_process = Instant::now() + chunk_duration;
    let mut frame_counter = 0u64;
    let mut last_audio_rx = Instant::now();
    let mut last_no_audio_warn = Instant::now();
    let mut low_rms_streak = 0u32;
    let mut last_low_rms_warn = Instant::now();
    let mut last_runtime_stats_log = Instant::now();
    let mut onnx_inference_failures = 0u64;
    #[allow(unused_mut)]
    let mut rknn_inference_failures = 0u64;
    #[allow(unused_mut)]
    let mut backend_fallbacks = 0u64;
    #[allow(unused_mut, unused_variables)]
    let mut consecutive_rknn_failures = 0u32;
    let mut last_inference_error_log = Instant::now() - Duration::from_secs(60);
    let mut last_successful_inference = Instant::now();
    let mut missing_embeddings_once = false;
    let min_rms = args.min_rms.max(0.0);
    let mut doa_smoother = DoaSmoother::new(args.doa_smooth_alpha);

    let spatial_channel_map = if spatial_enabled {
        let mut map: Vec<usize> = (0..spatial_channels).collect();
        if !args.spatial_channel_map.is_empty() {
            if args.spatial_channel_map.len() != spatial_channels {
                eprintln!(
                    "⚠ Ignoring --spatial-channel-map: expected {} entries (matches --spatial-channels), got {}",
                    spatial_channels,
                    args.spatial_channel_map.len()
                );
            } else if args
                .spatial_channel_map
                .iter()
                .any(|&idx| idx >= spatial_channels)
            {
                eprintln!(
                    "⚠ Ignoring --spatial-channel-map: indices must be in 0..{}",
                    spatial_channels.saturating_sub(1)
                );
            } else {
                map.clone_from(&args.spatial_channel_map);
                println!("Spatial channel map: {:?}", map);
            }
        }
        map
    } else {
        Vec::new()
    };

    while running.load(Ordering::Relaxed) {
        // Drain audio queue.
        let received_any = drain_capture_queues(&capture, &mut audio_ring, spatial_ring.as_mut());
        if received_any {
            last_audio_rx = Instant::now();
        }
        frame_counter += 1;

        let now = Instant::now();
        let available = audio_ring.len();

        if now.duration_since(last_runtime_stats_log) >= Duration::from_secs(5) {
            let dropped_mono = capture.take_dropped_mono_samples();
            let dropped_interleaved = capture.take_dropped_interleaved_samples();
            if dropped_mono > 0
                || dropped_interleaved > 0
                || onnx_inference_failures > 0
                || rknn_inference_failures > 0
                || backend_fallbacks > 0
            {
                eprintln!(
                    "Runtime stats: dropped_mono={} dropped_interleaved={} onnx_failures={} rknn_failures={} fallbacks={} last_success_age={:.1}s",
                    dropped_mono,
                    dropped_interleaved,
                    onnx_inference_failures,
                    rknn_inference_failures,
                    backend_fallbacks,
                    now.duration_since(last_successful_inference).as_secs_f32(),
                );
            }
            if dropped_mono >= (device_chunk as u64).saturating_mul(4) {
                eprintln!(
                    "⚠ Mono drop spike detected (>{} samples): callback may be outrunning processing",
                    (device_chunk as u64).saturating_mul(4)
                );
            }
            if dropped_interleaved >= (device_chunk as u64).saturating_mul(4) {
                eprintln!(
                    "⚠ Interleaved drop spike detected (>{} samples): callback may be outrunning processing",
                    (device_chunk as u64).saturating_mul(4)
                );
            }
            last_runtime_stats_log = now;
        }

        if now.duration_since(last_audio_rx) > Duration::from_secs(2)
            && now.duration_since(last_no_audio_warn) > Duration::from_secs(5)
        {
            eprintln!(
                "⚠ No audio received for {:.1}s. If this persists, check microphone permissions/input device (try `--list-input-devices` and `--input-device ...`).",
                now.duration_since(last_audio_rx).as_secs_f32()
            );
            last_no_audio_warn = now;
        }

        if available >= device_chunk && now >= next_process {
            let frame_start = now;
            audio_ring.latest_into(device_chunk, &mut latest_device_audio);
            let device_audio = latest_device_audio.as_slice();
            let rms = compute_rms(device_audio);

            // Validate RMS is finite before processing
            if !rms.is_finite() {
                eprintln!("Warning: Invalid RMS value detected, skipping frame");
                continue;
            }

            if rms >= min_rms {
                low_rms_streak = 0;
                fused_scores.clear();
                fused_custom_probs.fill(None);
                let mut ok_beams = 0usize;
                let mut doa_deg: Option<f32> = None;
                #[allow(unused_mut)]
                let mut fallback_requested = false;

                let mut total_fft_time = Duration::default();
                let mut total_inference_time = Duration::default();

                {
                    let mut infer_on_16k = |beam_samples_16k: &[f32]| {
                        let spec = if latency_enabled {
                            let t_fft_start = Instant::now();
                            let spec =
                                feature_extractor.compute_log_mel_spectrogram(beam_samples_16k);
                            total_fft_time += t_fft_start.elapsed();
                            spec
                        } else {
                            feature_extractor.compute_log_mel_spectrogram(beam_samples_16k)
                        };

                        let t_inf_start = if latency_enabled {
                            Some(Instant::now())
                        } else {
                            None
                        };

                        match &mut model {
                            ModelRuntime::Onnx(onnx_model) => {
                                match onnx_model.predict_with_embeddings(spec) {
                                    Ok(pred_view) => {
                                        last_successful_inference = Instant::now();
                                        if fused_scores.len() != pred_view.scores.len() {
                                            fused_scores.clear();
                                            fused_scores.resize(pred_view.scores.len(), 0.0);
                                        }

                                        for (dst, src) in
                                            fused_scores.iter_mut().zip(pred_view.scores.iter())
                                        {
                                            if *src > *dst {
                                                *dst = *src;
                                            }
                                        }

                                        if !custom_heads.is_empty() {
                                            match pred_view.embeddings {
                                                Some(embeddings) => {
                                                    for (idx, runtime) in
                                                        custom_heads.iter_mut().enumerate()
                                                    {
                                                        if !runtime.enabled {
                                                            continue;
                                                        }
                                                        match runtime.head.score_prob(embeddings) {
                                                            Ok(mut prob) => {
                                                                // Optionally OR-in specific base YAMNet class scores (e.g., stomach rumble)
                                                                // into the head probability. This lets a head be "embedding-trained" while
                                                                // still hard-linking to a few canonical YAMNet classes.
                                                                if !runtime
                                                                    .head
                                                                    .extra_yamnet_class_ids()
                                                                    .is_empty()
                                                                {
                                                                    let mut extra = 0.0f32;
                                                                    for &class_id in runtime
                                                                        .head
                                                                        .extra_yamnet_class_ids()
                                                                    {
                                                                        if let Some(&score) =
                                                                            pred_view
                                                                                .scores
                                                                                .get(class_id)
                                                                        {
                                                                            extra =
                                                                                extra.max(score);
                                                                        }
                                                                    }
                                                                    prob = prob.max(extra);
                                                                }
                                                                fused_custom_probs[idx] =
                                                                    Some(match fused_custom_probs
                                                                        [idx]
                                                                    {
                                                                        Some(prev) => {
                                                                            prev.max(prob)
                                                                        }
                                                                        None => prob,
                                                                    });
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
                                    Err(err) => {
                                        onnx_inference_failures =
                                            onnx_inference_failures.saturating_add(1);
                                        if Instant::now().duration_since(last_inference_error_log)
                                            >= Duration::from_secs(5)
                                        {
                                            eprintln!("ONNX inference error: {}", err);
                                            last_inference_error_log = Instant::now();
                                        }
                                    }
                                }
                            }
                            #[cfg(feature = "rknn")]
                            ModelRuntime::Rknn(rknn_model) => {
                                match rknn_model.predict(spec) {
                                    Ok(scores) => {
                                        last_successful_inference = Instant::now();
                                        consecutive_rknn_failures = 0;
                                        if fused_scores.len() != scores.len() {
                                            fused_scores.clear();
                                            fused_scores.resize(scores.len(), 0.0);
                                        }

                                        for (dst, src) in fused_scores.iter_mut().zip(scores.iter())
                                        {
                                            if *src > *dst {
                                                *dst = *src;
                                            }
                                        }
                                        ok_beams += 1;
                                    }
                                    Err(err) => {
                                        rknn_inference_failures =
                                            rknn_inference_failures.saturating_add(1);
                                        consecutive_rknn_failures =
                                            consecutive_rknn_failures.saturating_add(1);
                                        if Instant::now().duration_since(last_inference_error_log)
                                            >= Duration::from_secs(5)
                                        {
                                            eprintln!("RKNN inference error: {}", err);
                                            last_inference_error_log = Instant::now();
                                        }
                                        if backend_auto
                                            && consecutive_rknn_failures
                                                >= args.backend_fallback_threshold
                                        {
                                            fallback_requested = true;
                                        }
                                    }
                                }
                            }
                        }

                        if let Some(t0) = t_inf_start {
                            total_inference_time += t0.elapsed();
                        }
                    };

                    let spatial_ready = spatial_enabled
                        && spatial_ring
                            .as_ref()
                            .is_some_and(|r| r.len_frames() >= device_chunk);

                    if spatial_ready {
                        let ring = spatial_ring.as_ref().expect("spatial_ring must exist");
                        ring.latest_into_frames(device_chunk, &mut latest_interleaved);

                        // Convert to planar [ch][t] for the spatial scaffold.
                        planar_channels.resize(device_chunk * spatial_channels, 0.0);
                        for t in 0..device_chunk {
                            let base = t * spatial_channels;
                            for ch in 0..spatial_channels {
                                planar_channels[ch * device_chunk + t] =
                                    latest_interleaved[base + ch];
                            }
                        }

                        let mut channel_views: SmallVec<[&[f32]; 16]> = SmallVec::new();
                        for geom_ch in 0..spatial_channels {
                            let audio_ch = spatial_channel_map
                                .get(geom_ch)
                                .copied()
                                .unwrap_or(geom_ch)
                                .min(spatial_channels.saturating_sub(1));
                            channel_views.push(
                                &planar_channels
                                    [audio_ch * device_chunk..(audio_ch + 1) * device_chunk],
                            );
                        }

                        doa_deg = spatial.process_multichannel(
                            &channel_views,
                            |_beam_id, _steer_deg, beam_device| {
                                let beam_16k = resampler.process(beam_device, &mut resampled_buf);
                                infer_on_16k(beam_16k);
                            },
                        );
                        if let Some(raw) = doa_deg {
                            let smoothed = doa_smoother.update_deg(raw);
                            doa_deg = Some(normalize_angle_deg(smoothed + args.doa_offset_deg));
                        }
                    } else {
                        // Fallback: single mono inference (no duplicate work across beams).
                        let audio_16k = resampler.process(device_audio, &mut resampled_buf);
                        infer_on_16k(audio_16k);
                    }
                }

                if fallback_requested {
                    #[cfg(feature = "rknn")]
                    {
                        eprintln!(
                            "RKNN unhealthy ({} consecutive failures). Attempting fallback to ONNX...",
                            consecutive_rknn_failures
                        );
                        match YamnetModel::new(&args.model, ort_threads) {
                            Ok(onnx_model) => {
                                model = ModelRuntime::Onnx(onnx_model);
                                backend_fallbacks = backend_fallbacks.saturating_add(1);
                                consecutive_rknn_failures = 0;
                                eprintln!("Backend fallback complete: using ONNX.");
                            }
                            Err(err) => {
                                eprintln!("Backend fallback failed: could not initialize ONNX ({err})");
                            }
                        }
                    }
                }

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

                    classifier.check_targets_from_state_into(smoothed, states, &mut targets);
                    classifier.get_top_k_into(smoothed, 5, &mut top_k_raw);
                    top_k.clear();
                    top_k.extend(top_k_raw.iter().copied().filter(|(class_id, score)| {
                        let active = states.get(*class_id).copied().unwrap_or(false);
                        *score >= args.threshold || active
                    }));
                    // Ensure we always print at least one label so the runtime doesn't look "stuck".
                    if top_k.is_empty() && !top_k_raw.is_empty() {
                        top_k.push(top_k_raw[0]);
                    }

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
                        display.update(&classifier, &targets, &top_k, rms, &custom_views, doa_deg)
                    {
                        eprintln!("Display error: {}", err);
                    }
                    if let Err(err) = max7219.update_direction(doa_deg) {
                        eprintln!("MAX7219 frame write error: {}", err);
                    }
                } else {
                    eprintln!("Inference warning: no beam produced a valid prediction");
                }

                if let Some(debug) = latency_debug.as_mut() {
                    debug.record(LatencyRecordInput {
                        frame_start,
                        frame_done: Instant::now(),
                        backend: model.backend_name(),
                        ok_beams,
                        rms,
                        total_fft: total_fft_time,
                        total_inference: total_inference_time,
                    });
                }
            } else {
                low_rms_streak = low_rms_streak.saturating_add(1);
                if low_rms_streak >= 25
                    && Instant::now().duration_since(last_low_rms_warn) > Duration::from_secs(5)
                {
                    eprintln!(
                        "⚠ Persistent low RMS ({:.5} < {:.5}) for {} consecutive checks. Verify microphone/input gain (--input-gain).",
                        rms, min_rms, low_rms_streak
                    );
                    last_low_rms_warn = Instant::now();
                }
            }

            if rms < min_rms && frame_counter.is_multiple_of(20) {
                // Throttle: print roughly once every ~20 loops when skipping inference.
                eprintln!(
                    "Audio RMS {:.5} below --min-rms {:.5}; skipping inference",
                    rms, min_rms
                );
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

#[cfg(test)]
mod tests {
    use super::resolve_spatial_channels;

    #[test]
    fn strict_spatial_resolution_fails_on_mismatch() {
        let err = resolve_spatial_channels(8, 4, true).expect_err("strict mode should fail");
        assert!(err
            .to_string()
            .contains("Requested --spatial-channels 8 but selected device can only provide 4"));
    }

    #[test]
    fn lenient_spatial_resolution_falls_back() {
        let resolved =
            resolve_spatial_channels(8, 4, false).expect("lenient mode should fall back");
        assert_eq!(resolved, 4);
    }
}
