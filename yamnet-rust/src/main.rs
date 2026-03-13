//! YAMNet real-time audio classifier - Orange Pi 5 Pro optimized
//! Supports UMA-16 (16ch @ 48kHz) and other audio devices.

use clap::{ArgAction, Parser, ValueEnum};
use smallvec::SmallVec;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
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
    fusion::{finalize_fused_scores, fuse_scores_one_beam, BeamFusionArg},
    inference::YamnetModel,
    latency::{LatencyDebug, LatencyRecordInput},
    max7219::{Max7219Config, Max7219Scaffold},
    pipeline::Pipeline,
    resampler::Resampler,
    ring_buffer::{compute_rms, AudioRingBuffer, InterleavedRingBuffer},
    spatial::{
        normalize_angle_deg, DoaEstimate, DoaSector, MicPreset, SpatialFilterScaffold,
        LINEAR2_DEFAULT_SPACING_M,
    },
    temporal::{Hysteresis, MovingAverage},
    CHUNK_DURATION_SEC, CHUNK_SAMPLES, MEL_BANDS, PATCH_FRAMES, SAMPLE_RATE,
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

    /// Source of custom-head thresholds.
    ///
    /// `global`: always use `--custom-head-on/off`.
    /// `artifact`: use artifact recommended thresholds when present, otherwise fall back to global.
    #[arg(long, value_enum, default_value_t = CustomHeadThresholdSourceArg::Artifact)]
    custom_head_threshold_source: CustomHeadThresholdSourceArg,

    /// Artifact calibration application for custom heads.
    ///
    /// `off`: disable artifact calibration even if present.
    /// `artifact`: apply artifact calibration when present.
    #[arg(long, value_enum, default_value_t = CustomHeadCalibrationArg::Artifact)]
    custom_head_calibration: CustomHeadCalibrationArg,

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

    /// Multi-beam score fusion strategy.
    #[arg(long, value_enum, default_value_t = BeamFusionArg::Max)]
    beam_fusion: BeamFusionArg,

    /// Enable ONNX batch inference across beams (when spatial beams > 1).
    ///
    /// Automatically falls back to per-beam inference if the model/backend does not support
    /// batched input shape.
    #[arg(long, value_enum, default_value_t = ToggleArg::On)]
    beam_batch: ToggleArg,

    /// Enable asynchronous mono pipeline (FFT worker + inference worker).
    ///
    /// This mode is currently applied only for mono/non-spatial ONNX execution.
    #[arg(long, default_value_t = false)]
    pipeline: bool,

    /// Queue depth used for each stage when --pipeline is enabled.
    #[arg(long, default_value_t = 2)]
    pipeline_queue_depth: usize,

    /// ONNX Runtime intra-op thread count (defaults to min(available, 4))
    #[arg(long)]
    ort_threads: Option<usize>,

    /// Runtime profile for target hardware tuning.
    #[arg(long, value_enum, default_value_t = RuntimeProfileArg::Auto)]
    runtime_profile: RuntimeProfileArg,

    /// Enable performance profiling output
    #[arg(long, default_value_t = false)]
    profile: bool,

    /// Artificial delay added after FFT feature extraction per inference path.
    ///
    /// Useful for simulating slower hardware when validating deadline behavior.
    #[arg(long, default_value_t = 0.0)]
    simulate_fft_delay_ms: f32,

    /// Artificial delay added after each inference call.
    ///
    /// Useful for simulating weaker CPU/NPU throughput.
    #[arg(long, default_value_t = 0.0)]
    simulate_inference_delay_ms: f32,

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

    /// Keep the last accepted DoA visible for this many rejected frames.
    ///
    /// Higher values reduce direction dropouts at the cost of stale angles lingering longer.
    #[arg(long, default_value_t = 3)]
    doa_hold_frames: usize,

    /// Restrict DoA search to the full circle or front hemisphere.
    #[arg(long, value_enum, default_value_t = DoaSectorArg::Full)]
    doa_sector: DoaSectorArg,

    /// Minimum RMS required before accepting a new DoA estimate.
    ///
    /// Defaults to max(--min-rms, 0.01) whenever spatial processing is enabled.
    #[arg(long)]
    doa_min_rms: Option<f32>,

    /// Minimum confidence required before accepting a new DoA estimate.
    #[arg(long, default_value_t = 0.15)]
    doa_min_confidence: f32,

    /// Optional CSV file path for per-frame DoA diagnostics.
    #[arg(long)]
    doa_log_file: Option<String>,

    /// Optional output file for MAX7219 2x2 frame scaffold (writes on direction bucket change).
    #[arg(long)]
    max7219_frame_file: Option<String>,

    /// Optional bridge file/FIFO for MAX7219 writer integration.
    #[arg(long)]
    max7219_bridge_file: Option<String>,

    /// Physical MAX7219 chain order used for bridge payload remap.
    ///
    /// Provide daisy order from controller `DIN` side to downstream modules (`DOUT -> DIN`).
    #[arg(long, default_value = "TL,TR,BL,BR")]
    max7219_bridge_physical_order: String,

    /// Optional health status output file for MAX7219 runtime path.
    #[arg(long)]
    max7219_health_file: Option<String>,

    /// Consecutive RKNN inference failure threshold before auto-fallback to ONNX in --backend auto mode.
    #[arg(long, default_value_t = 5)]
    backend_fallback_threshold: u32,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum ChannelArg {
    First,
    Average,
    Auto,
}

#[derive(Clone, Copy, Debug, ValueEnum, PartialEq, Eq)]
enum CustomHeadThresholdSourceArg {
    Global,
    Artifact,
}

#[derive(Clone, Copy, Debug, ValueEnum, PartialEq, Eq)]
enum CustomHeadCalibrationArg {
    Off,
    Artifact,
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
enum DoaSectorArg {
    Full,
    Front,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum RuntimeProfileArg {
    Auto,
    Orangepi,
    M4,
}

#[derive(Clone, Copy, Debug, ValueEnum, PartialEq, Eq)]
enum ToggleArg {
    On,
    Off,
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

const YAMNET_CLASS_COUNT: usize = 521;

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

#[inline]
fn compute_spec_with_optional_delay<'a>(
    extractor: &'a mut FeatureExtractor,
    waveform_16k: &[f32],
    latency_enabled: bool,
    total_fft_time: &mut Duration,
    delay: Option<Duration>,
) -> &'a [f32] {
    if latency_enabled {
        let t_fft_start = Instant::now();
        let spec = extractor.compute_log_mel_spectrogram(waveform_16k);
        maybe_simulate_delay(delay);
        *total_fft_time += t_fft_start.elapsed();
        spec
    } else {
        let spec = extractor.compute_log_mel_spectrogram(waveform_16k);
        maybe_simulate_delay(delay);
        spec
    }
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

struct DoaSmoother {
    alpha: f32,
    state_xy: Option<(f32, f32)>,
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
                let nx = a.mul_add(sx - x, x);
                let ny = a.mul_add(sy - y, y);
                let norm = nx.mul_add(nx, ny * ny).sqrt().max(1e-9);
                (nx / norm, ny / norm)
            }
        };
        self.state_xy = Some((sx, sy));
        sy.atan2(sx).to_degrees()
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct DoaFrameDecision {
    raw_deg: Option<f32>,
    output_deg: Option<f32>,
    confidence: f32,
    best_err: Option<f32>,
    second_err: Option<f32>,
    valid_pairs: usize,
}

struct DoaTracker {
    smoother: DoaSmoother,
    last_output_deg: Option<f32>,
    rejected_frames: usize,
    hold_frames: usize,
}

impl DoaTracker {
    fn new(alpha: f32, hold_frames: usize) -> Self {
        Self {
            smoother: DoaSmoother::new(alpha),
            last_output_deg: None,
            rejected_frames: 0,
            hold_frames,
        }
    }

    fn update(
        &mut self,
        estimate: Option<DoaEstimate>,
        rms: f32,
        min_rms: f32,
        min_confidence: f32,
        min_valid_pairs: usize,
        offset_deg: f32,
    ) -> DoaFrameDecision {
        let mut decision = DoaFrameDecision {
            raw_deg: estimate.map(|est| est.raw_deg),
            output_deg: None,
            confidence: estimate.map(|est| est.confidence).unwrap_or(0.0),
            best_err: estimate
                .and_then(|est| est.best_err.is_finite().then_some(est.best_err)),
            second_err: estimate
                .and_then(|est| est.second_err.is_finite().then_some(est.second_err)),
            valid_pairs: estimate.map(|est| est.valid_pairs).unwrap_or(0),
        };

        let accepted = estimate.is_some_and(|est| {
            rms >= min_rms
                && est.confidence >= min_confidence
                && est.valid_pairs >= min_valid_pairs
                && est.raw_deg.is_finite()
        });

        if accepted {
            let raw = estimate.expect("accepted estimate must exist").raw_deg;
            let smoothed = self.smoother.update_deg(raw);
            let output = normalize_angle_deg(smoothed + offset_deg);
            self.last_output_deg = Some(output);
            self.rejected_frames = 0;
            decision.output_deg = Some(output);
            return decision;
        }

        if let Some(prev) = self.last_output_deg {
            if self.rejected_frames < self.hold_frames {
                self.rejected_frames += 1;
                decision.output_deg = Some(prev);
                return decision;
            }
        }

        self.last_output_deg = None;
        self.rejected_frames = self.hold_frames;
        decision
    }
}

struct DoaLogWriter {
    writer: BufWriter<File>,
    preset: String,
    sector: String,
}

impl DoaLogWriter {
    fn new(path: &str, preset: MicPreset, sector: DoaSector) -> anyhow::Result<Self> {
        if let Some(parent) = Path::new(path).parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let file = File::create(path)?;
        let mut writer = BufWriter::new(file);
        writeln!(
            writer,
            "timestamp_ms,rms,raw_doa_deg,smoothed_doa_deg,confidence,best_err,second_err,valid_pairs,preset,sector"
        )?;
        writer.flush()?;

        Ok(Self {
            writer,
            preset: preset.cli_name().to_string(),
            sector: sector.cli_name().to_string(),
        })
    }

    fn write_frame(
        &mut self,
        timestamp_ms: u128,
        rms: f32,
        decision: DoaFrameDecision,
    ) -> anyhow::Result<()> {
        writeln!(
            self.writer,
            "{timestamp_ms},{:.6},{},{},{:.6},{},{},{},{},{}",
            rms,
            csv_opt_f32(decision.raw_deg),
            csv_opt_f32(decision.output_deg),
            decision.confidence,
            csv_opt_f32(decision.best_err),
            csv_opt_f32(decision.second_err),
            decision.valid_pairs,
            self.preset,
            self.sector
        )?;
        self.writer.flush()?;
        Ok(())
    }
}

fn csv_opt_f32(value: Option<f32>) -> String {
    match value {
        Some(v) if v.is_finite() => format!("{v:.6}"),
        _ => String::new(),
    }
}

fn resolve_doa_min_rms(
    spatial_enabled: bool,
    min_rms: f32,
    user_override: Option<f32>,
) -> anyhow::Result<f32> {
    let resolved = user_override.unwrap_or_else(|| {
        if spatial_enabled {
            min_rms.max(0.01)
        } else {
            min_rms.max(0.0)
        }
    });
    if !resolved.is_finite() || resolved < 0.0 {
        anyhow::bail!("--doa-min-rms must be finite and >= 0.0, got {resolved}");
    }
    Ok(resolved)
}

fn min_required_doa_pairs(spatial_channels: usize) -> usize {
    let total_pairs = spatial_channels.saturating_sub(1) * spatial_channels / 2;
    if total_pairs == 0 {
        return 0;
    }

    let floor = if spatial_channels >= 8 {
        6
    } else if spatial_channels >= 4 {
        3
    } else {
        1
    };

    floor.min(total_pairs)
}

fn resolve_custom_head_thresholds(
    source: CustomHeadThresholdSourceArg,
    global_on: f32,
    global_off: f32,
    artifact: Option<(f32, f32)>,
) -> (f32, f32, bool) {
    match source {
        CustomHeadThresholdSourceArg::Global => (global_on, global_off, false),
        CustomHeadThresholdSourceArg::Artifact => {
            if let Some((on, off)) = artifact {
                (on, off, true)
            } else {
                (global_on, global_off, false)
            }
        }
    }
}

struct CustomHeadRuntime {
    head: CustomHead,
    smoother: MovingAverage,
    hysteresis: Hysteresis,
    off_threshold: f32,
    enabled: bool,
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
    if !args.custom_head_on.is_finite() || !args.custom_head_off.is_finite() {
        anyhow::bail!(
            "--custom-head-on/off must be finite values, got on={} off={}",
            args.custom_head_on,
            args.custom_head_off
        );
    }
    if !(0.0..=1.0).contains(&args.custom_head_on) || !(0.0..=1.0).contains(&args.custom_head_off) {
        anyhow::bail!(
            "--custom-head-on/off must be within [0, 1], got on={} off={}",
            args.custom_head_on,
            args.custom_head_off
        );
    }
    if args.custom_head_on < args.custom_head_off {
        anyhow::bail!(
            "--custom-head-on ({}) must be >= --custom-head-off ({})",
            args.custom_head_on,
            args.custom_head_off
        );
    }
    if !args.hysteresis_on.is_finite() || !args.hysteresis_off.is_finite() {
        anyhow::bail!(
            "--hysteresis-on/off must be finite values, got on={} off={}",
            args.hysteresis_on,
            args.hysteresis_off
        );
    }
    if !(0.0..=1.0).contains(&args.hysteresis_on) || !(0.0..=1.0).contains(&args.hysteresis_off) {
        anyhow::bail!(
            "--hysteresis-on/off must be within [0, 1], got on={} off={}",
            args.hysteresis_on,
            args.hysteresis_off
        );
    }
    if args.hysteresis_on < args.hysteresis_off {
        anyhow::bail!(
            "--hysteresis-on ({}) must be >= --hysteresis-off ({})",
            args.hysteresis_on,
            args.hysteresis_off
        );
    }
    let use_artifact_calibration = matches!(
        args.custom_head_calibration,
        CustomHeadCalibrationArg::Artifact
    );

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
            #[cfg(all(feature = "rknn", target_arch = "aarch64"))]
            {
                if std::path::Path::new(&args.rknn_model).exists() {
                    println!(
                        "Backend auto-select (aarch64): using RKNN NPU backend — {}",
                        args.rknn_model
                    );
                    ModelRuntime::Rknn(RKNNRuntime::new(&args.rknn_model)?)
                } else {
                    println!("Backend auto-select (aarch64): RKNN model not found at '{}', falling back to ONNX", args.rknn_model);
                    ModelRuntime::Onnx(YamnetModel::new(&args.model, ort_threads)?)
                }
            }
            #[cfg(all(feature = "rknn", not(target_arch = "aarch64")))]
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

    let mut display = Display::new();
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
                    let artifact_thresholds = head.recommended_thresholds();
                    let (on_threshold, off_threshold, using_artifact_thresholds) =
                        resolve_custom_head_thresholds(
                            args.custom_head_threshold_source,
                            args.custom_head_on,
                            args.custom_head_off,
                            artifact_thresholds.map(|(on, off, _)| (on, off)),
                        );
                    let threshold_source_desc = match args.custom_head_threshold_source {
                        CustomHeadThresholdSourceArg::Global => "global".to_string(),
                        CustomHeadThresholdSourceArg::Artifact => {
                            if using_artifact_thresholds {
                                let objective = artifact_thresholds
                                    .map(|(_, _, objective)| objective)
                                    .unwrap_or("balanced_f1");
                                format!("artifact (objective={objective})")
                            } else {
                                "artifact missing; fallback=global".to_string()
                            }
                        }
                    };
                    let label = head.positive_label().to_string();
                    let model_type = head.model_type().to_string();
                    let calibration_desc = if head.has_artifact_calibration() {
                        if use_artifact_calibration {
                            "artifact"
                        } else {
                            "available-but-disabled"
                        }
                    } else {
                        "none"
                    };
                    println!(
                        "✓ Custom head loaded: {} (feature dim: {}, model: {}, calibration: {}, thresholds: on={:.3} off={:.3}, source: {}) from {}",
                        label,
                        head.feature_dim(),
                        model_type,
                        calibration_desc,
                        on_threshold,
                        off_threshold,
                        threshold_source_desc,
                        path
                    );
                    custom_heads.push(CustomHeadRuntime {
                        head,
                        smoother: MovingAverage::new(args.smooth_window),
                        hysteresis: Hysteresis::new(on_threshold, off_threshold),
                        off_threshold,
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
    let need_embeddings = !custom_heads.is_empty();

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
    if !args.doa_min_confidence.is_finite() || args.doa_min_confidence < 0.0 {
        anyhow::bail!(
            "--doa-min-confidence must be finite and >= 0.0, got {}",
            args.doa_min_confidence
        );
    }
    let simulate_fft_delay =
        parse_optional_delay_ms(args.simulate_fft_delay_ms, "--simulate-fft-delay-ms")?;
    let simulate_inference_delay = parse_optional_delay_ms(
        args.simulate_inference_delay_ms,
        "--simulate-inference-delay-ms",
    )?;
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
    let resolved_doa_sector = match args.doa_sector {
        DoaSectorArg::Full => DoaSector::Full,
        DoaSectorArg::Front => DoaSector::Front,
    };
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
    let resolved_mic_preset = if spatial_enabled {
        match args.mic_preset {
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
        }
    } else {
        MicPreset::Default
    };
    let mut spatial = if spatial_enabled {
        println!("Mic preset: {:?} (device: {})", resolved_mic_preset, device_name);
        println!("DoA sector: {}", resolved_doa_sector.cli_name());
        SpatialFilterScaffold::from_preset_with_options(
            args.num_beams,
            device_rate,
            spatial_channels,
            resolved_mic_preset,
            LINEAR2_DEFAULT_SPACING_M,
            resolved_doa_sector,
        )
    } else {
        if args.doa_log_file.is_some() {
            eprintln!("⚠ --doa-log-file ignored because spatial processing is disabled.");
        }
        SpatialFilterScaffold::new(args.num_beams)
    };
    let bridge_remap_on_orangepi = matches!(runtime_profile, RuntimeProfile::OrangePi);
    let min_rms = args.min_rms.max(0.0);
    let doa_min_rms = resolve_doa_min_rms(spatial_enabled, min_rms, args.doa_min_rms)?;
    let doa_min_valid_pairs = if spatial_enabled {
        min_required_doa_pairs(spatial_channels)
    } else {
        0
    };
    let mut doa_log = if spatial_enabled {
        match args.doa_log_file.as_deref() {
            Some(path) => Some(DoaLogWriter::new(
                path,
                resolved_mic_preset,
                resolved_doa_sector,
            )?),
            None => None,
        }
    } else {
        None
    };
    let mut max7219 = Max7219Scaffold::new(Max7219Config {
        frame_path: args.max7219_frame_file.clone(),
        bridge_path: args.max7219_bridge_file.clone(),
        health_path: args.max7219_health_file.clone(),
        bridge_physical_order: Some(args.max7219_bridge_physical_order.clone()),
        enable_bridge_remap: bridge_remap_on_orangepi,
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
    let mut fused_scores: Vec<f32> = Vec::with_capacity(YAMNET_CLASS_COUNT);
    let mut fused_scores_second: Vec<f32> = Vec::with_capacity(YAMNET_CLASS_COUNT);
    let mut fused_custom_probs: Vec<Option<f32>> = vec![None; custom_heads.len()];
    let mut fused_custom_primary: Vec<f32> = vec![0.0; custom_heads.len()];
    let mut fused_custom_secondary: Vec<f32> = vec![f32::NEG_INFINITY; custom_heads.len()];
    let mut fused_custom_counts: Vec<u32> = vec![0; custom_heads.len()];
    let mut targets: Vec<(usize, f32)> = Vec::with_capacity(4);
    let mut top_k_raw: Vec<(usize, f32)> = Vec::with_capacity(5);
    let mut top_k: Vec<(usize, f32)> = Vec::with_capacity(5);
    let spectrogram_len = PATCH_FRAMES * MEL_BANDS;
    let mut beam_specs_flat: Vec<f32> =
        Vec::with_capacity(spectrogram_len * spatial.effective_beams().max(1));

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
        if args.max7219_bridge_file.is_some() {
            let mode = if bridge_remap_on_orangepi {
                "enabled (OrangePi runtime)"
            } else {
                "disabled (non-OrangePi runtime)"
            };
            println!(
                "MAX7219 bridge remap: {} | physical_order={}",
                mode, args.max7219_bridge_physical_order
            );
        }
    }

    println!(
        "Startup summary: backend={} profile={:?} device='{}' capture={}ch@{}Hz spatial(requested/resolved)={}/{} strict_startup={} input_gain={:.2} queue_cap={} pool_cap={} fallback_threshold={} beam_fusion={:?} beam_batch={:?} pipeline={} custom_head_threshold_source={:?} custom_head_calibration={:?} doa_sector={} doa_min_rms={:.4} doa_min_confidence={:.2} doa_hold_frames={} doa_min_pairs={} sim_fft_delay_ms={:.2} sim_inference_delay_ms={:.2}",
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
        args.backend_fallback_threshold,
        args.beam_fusion,
        args.beam_batch,
        args.pipeline,
        args.custom_head_threshold_source,
        args.custom_head_calibration,
        resolved_doa_sector.cli_name(),
        doa_min_rms,
        args.doa_min_confidence,
        args.doa_hold_frames,
        doa_min_valid_pairs,
        args.simulate_fft_delay_ms,
        args.simulate_inference_delay_ms,
    );
    if !startup_fallbacks.is_empty() {
        println!("Startup fallbacks: {}", startup_fallbacks.join(", "));
    }
    if let Some(path) = args.latency_log_file.as_deref() {
        println!("Latency CSV logging: {}", path);
    }
    if spatial_enabled {
        if let Some(path) = args.doa_log_file.as_deref() {
        println!("DoA CSV logging: {}", path);
        }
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

    let mut beam_batch_enabled = matches!(args.beam_batch, ToggleArg::On);
    if beam_batch_enabled && !matches!(&model, ModelRuntime::Onnx(_)) {
        eprintln!("⚠ Beam batching requested but backend is not ONNX; disabling beam batching.");
        beam_batch_enabled = false;
    }

    let mut mono_pipeline: Option<Pipeline> = None;
    if args.pipeline {
        if spatial_enabled {
            eprintln!(
                "⚠ --pipeline currently supports mono/non-spatial mode only; spatial path keeps synchronous inference."
            );
        } else if !matches!(&model, ModelRuntime::Onnx(_)) {
            eprintln!("⚠ --pipeline requires ONNX backend; keeping synchronous mode.");
        } else {
            let queue_depth = args.pipeline_queue_depth.max(1);
            match YamnetModel::new(&args.model, ort_threads) {
                Ok(mut pipeline_model) => {
                    let mut last_pipeline_error_log = Instant::now() - Duration::from_secs(60);
                    let pipeline_need_embeddings = need_embeddings;
                    let pipeline_inference_delay = simulate_inference_delay;
                    let pipeline = Pipeline::new_with_capacity(
                        queue_depth,
                        queue_depth,
                        queue_depth,
                        move |spec: &[f32], scores_out: &mut Vec<f32>, emb_out: &mut Vec<f32>| {
                            scores_out.clear();
                            emb_out.clear();
                            let mut has_embeddings = false;
                            if pipeline_need_embeddings {
                                match pipeline_model.predict_with_embeddings(spec) {
                                    Ok(pred) => {
                                        scores_out.extend_from_slice(pred.scores);
                                        if let Some(emb) = pred.embeddings {
                                            emb_out.extend_from_slice(emb);
                                            has_embeddings = true;
                                        }
                                    }
                                    Err(err) => {
                                        if Instant::now().duration_since(last_pipeline_error_log)
                                            >= Duration::from_secs(5)
                                        {
                                            eprintln!("Pipeline inference error: {}", err);
                                            last_pipeline_error_log = Instant::now();
                                        }
                                    }
                                }
                            } else {
                                match pipeline_model.predict(spec) {
                                    Ok(scores) => {
                                        scores_out.extend_from_slice(scores);
                                    }
                                    Err(err) => {
                                        if Instant::now().duration_since(last_pipeline_error_log)
                                            >= Duration::from_secs(5)
                                        {
                                            eprintln!("Pipeline inference error: {}", err);
                                            last_pipeline_error_log = Instant::now();
                                        }
                                    }
                                }
                            }
                            maybe_simulate_delay(pipeline_inference_delay);
                            has_embeddings
                        },
                    );
                    println!(
                        "Pipeline mode: enabled (queue depth {}, backend=onnx, mono path)",
                        queue_depth
                    );
                    mono_pipeline = Some(pipeline);
                }
                Err(err) => {
                    eprintln!(
                        "⚠ Failed to initialize pipeline ONNX model; keeping synchronous mode: {}",
                        err
                    );
                }
            }
        }
    }
    println!(
        "Runtime modes: beam_batch_active={} mono_pipeline_active={} sim_fft_delay_ms={:.2} sim_inference_delay_ms={:.2}",
        beam_batch_enabled,
        mono_pipeline.is_some(),
        args.simulate_fft_delay_ms,
        args.simulate_inference_delay_ms
    );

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
    let mut mono_pipeline_submit_drops = 0u64;
    let mut mono_pipeline_invalid_results = 0u64;
    let mut beam_batch_disable_logged = false;
    #[allow(unused_mut, unused_variables)]
    let mut consecutive_rknn_failures = 0u32;
    let mut last_inference_error_log = Instant::now() - Duration::from_secs(60);
    let mut last_successful_inference = Instant::now();
    let mut missing_embeddings_once = false;
    let mut doa_tracker = DoaTracker::new(args.doa_smooth_alpha, args.doa_hold_frames);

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
    let run_start = Instant::now();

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
                || mono_pipeline_submit_drops > 0
                || mono_pipeline_invalid_results > 0
            {
                eprintln!(
                    "Runtime stats: dropped_mono={} dropped_interleaved={} onnx_failures={} rknn_failures={} fallbacks={} pipeline_submit_drops={} pipeline_invalid_results={} last_success_age={:.1}s",
                    dropped_mono,
                    dropped_interleaved,
                    onnx_inference_failures,
                    rknn_inference_failures,
                    backend_fallbacks,
                    mono_pipeline_submit_drops,
                    mono_pipeline_invalid_results,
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
            // Zero-copy path: borrow directly from ring buffer when contiguous.
            let (slice_a, slice_b) = audio_ring.latest_slices(device_chunk);
            let device_audio: &[f32] = if slice_b.is_empty() {
                slice_a
            } else {
                latest_device_audio.clear();
                latest_device_audio.extend_from_slice(slice_a);
                latest_device_audio.extend_from_slice(slice_b);
                latest_device_audio.as_slice()
            };
            let rms = compute_rms(device_audio);

            // Validate RMS is finite before processing
            if !rms.is_finite() {
                eprintln!("Warning: Invalid RMS value detected, skipping frame");
                continue;
            }

            if rms >= min_rms {
                low_rms_streak = 0;
                fused_scores.clear();
                fused_scores_second.clear();
                fused_custom_probs.fill(None);
                if fused_custom_primary.len() != custom_heads.len() {
                    fused_custom_primary.resize(custom_heads.len(), 0.0);
                }
                if fused_custom_secondary.len() != custom_heads.len() {
                    fused_custom_secondary.resize(custom_heads.len(), f32::NEG_INFINITY);
                }
                if fused_custom_counts.len() != custom_heads.len() {
                    fused_custom_counts.resize(custom_heads.len(), 0);
                }
                match args.beam_fusion {
                    BeamFusionArg::Max | BeamFusionArg::Mean => {
                        fused_custom_primary.fill(0.0);
                        fused_custom_secondary.fill(f32::NEG_INFINITY);
                    }
                    BeamFusionArg::Max2Mean => {
                        fused_custom_primary.fill(f32::NEG_INFINITY);
                        fused_custom_secondary.fill(f32::NEG_INFINITY);
                    }
                }
                fused_custom_counts.fill(0);
                let mut ok_beams = 0usize;
                let mut doa_estimate: Option<DoaEstimate> = None;
                let mut used_pipeline_mono = false;
                #[allow(unused_mut)]
                let mut fallback_requested = false;

                let mut total_fft_time = Duration::default();
                let mut total_inference_time = Duration::default();

                {
                    let mut fuse_prediction = |scores: &[f32], embeddings: Option<&[f32]>| {
                        last_successful_inference = Instant::now();
                        fuse_scores_one_beam(
                            args.beam_fusion,
                            &mut fused_scores,
                            &mut fused_scores_second,
                            scores,
                        );

                        if !custom_heads.is_empty() {
                            match embeddings {
                                Some(embeddings) => {
                                    for (idx, runtime) in custom_heads.iter_mut().enumerate() {
                                        if !runtime.enabled {
                                            continue;
                                        }
                                        match runtime.head.score_prob_with_options(
                                            embeddings,
                                            use_artifact_calibration,
                                        ) {
                                            Ok(mut prob) => {
                                                if !runtime.head.extra_yamnet_class_ids().is_empty()
                                                {
                                                    let mut extra = 0.0f32;
                                                    for &class_id in
                                                        runtime.head.extra_yamnet_class_ids()
                                                    {
                                                        if let Some(&score) = scores.get(class_id) {
                                                            extra = extra.max(score);
                                                        }
                                                    }
                                                    prob = prob.max(extra);
                                                }
                                                if !prob.is_finite() {
                                                    eprintln!(
                                                        "Disabling custom head '{}': non-finite probability",
                                                        runtime.head.positive_label()
                                                    );
                                                    runtime.enabled = false;
                                                    continue;
                                                }
                                                let p = prob.clamp(0.0, 1.0);
                                                fused_custom_counts[idx] =
                                                    fused_custom_counts[idx].saturating_add(1);
                                                match args.beam_fusion {
                                                    BeamFusionArg::Max => {
                                                        fused_custom_primary[idx] =
                                                            fused_custom_primary[idx].max(p);
                                                    }
                                                    BeamFusionArg::Mean => {
                                                        fused_custom_primary[idx] += p;
                                                    }
                                                    BeamFusionArg::Max2Mean => {
                                                        if p >= fused_custom_primary[idx] {
                                                            fused_custom_secondary[idx] =
                                                                fused_custom_primary[idx];
                                                            fused_custom_primary[idx] = p;
                                                        } else if p > fused_custom_secondary[idx] {
                                                            fused_custom_secondary[idx] = p;
                                                        }
                                                    }
                                                }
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

                        let can_batch_spatial = beam_batch_enabled
                            && matches!(&model, ModelRuntime::Onnx(_))
                            && spatial.effective_beams() > 1;
                        if can_batch_spatial {
                            beam_specs_flat.clear();
                            doa_estimate = spatial.process_multichannel(
                                &channel_views,
                                |_beam_id, _steer_deg, beam_device| {
                                    let beam_16k =
                                        resampler.process(beam_device, &mut resampled_buf);
                                    let spec = compute_spec_with_optional_delay(
                                        &mut feature_extractor,
                                        beam_16k,
                                        latency_enabled,
                                        &mut total_fft_time,
                                        simulate_fft_delay,
                                    );
                                    beam_specs_flat.extend_from_slice(spec);
                                },
                            );

                            let batch_size = beam_specs_flat.len() / spectrogram_len;
                            if batch_size > 0 {
                                let t_inf_start = if latency_enabled {
                                    Some(Instant::now())
                                } else {
                                    None
                                };
                                let mut batch_failed = false;
                                match &mut model {
                                    ModelRuntime::Onnx(onnx_model) => {
                                        if need_embeddings {
                                            match onnx_model.predict_batch_with_embeddings(
                                                &beam_specs_flat,
                                                batch_size,
                                            ) {
                                                Ok(batch_pred) => {
                                                    for beam_idx in 0..batch_pred.len() {
                                                        let scores = batch_pred.scores_at(beam_idx);
                                                        if scores.len() == YAMNET_CLASS_COUNT {
                                                            fuse_prediction(
                                                                scores,
                                                                batch_pred.embeddings_at(beam_idx),
                                                            );
                                                        } else {
                                                            onnx_inference_failures =
                                                                onnx_inference_failures
                                                                    .saturating_add(1);
                                                            if Instant::now().duration_since(
                                                                last_inference_error_log,
                                                            ) >= Duration::from_secs(5)
                                                            {
                                                                eprintln!(
                                                                    "Batched output size mismatch: expected {}, got {}",
                                                                    YAMNET_CLASS_COUNT,
                                                                    scores.len()
                                                                );
                                                                last_inference_error_log =
                                                                    Instant::now();
                                                            }
                                                        }
                                                    }
                                                }
                                                Err(err) => {
                                                    onnx_inference_failures =
                                                        onnx_inference_failures.saturating_add(1);
                                                    if Instant::now()
                                                        .duration_since(last_inference_error_log)
                                                        >= Duration::from_secs(5)
                                                    {
                                                        eprintln!(
                                                            "ONNX batch inference error: {}",
                                                            err
                                                        );
                                                        last_inference_error_log = Instant::now();
                                                    }
                                                    beam_batch_enabled = false;
                                                    if !beam_batch_disable_logged {
                                                        eprintln!(
                                                            "⚠ Disabling beam batching for this run and falling back to per-beam inference."
                                                        );
                                                        beam_batch_disable_logged = true;
                                                    }
                                                    batch_failed = true;
                                                }
                                            }
                                        } else {
                                            match onnx_model
                                                .predict_batch_scores(&beam_specs_flat, batch_size)
                                            {
                                                Ok(batch_scores) => {
                                                    for scores in batch_scores
                                                        .chunks_exact(YAMNET_CLASS_COUNT)
                                                        .take(batch_size)
                                                    {
                                                        fuse_prediction(scores, None);
                                                    }
                                                }
                                                Err(err) => {
                                                    onnx_inference_failures =
                                                        onnx_inference_failures.saturating_add(1);
                                                    if Instant::now()
                                                        .duration_since(last_inference_error_log)
                                                        >= Duration::from_secs(5)
                                                    {
                                                        eprintln!(
                                                            "ONNX batch inference error: {}",
                                                            err
                                                        );
                                                        last_inference_error_log = Instant::now();
                                                    }
                                                    beam_batch_enabled = false;
                                                    if !beam_batch_disable_logged {
                                                        eprintln!(
                                                            "⚠ Disabling beam batching for this run and falling back to per-beam inference."
                                                        );
                                                        beam_batch_disable_logged = true;
                                                    }
                                                    batch_failed = true;
                                                }
                                            }
                                        }
                                    }
                                    #[cfg(feature = "rknn")]
                                    ModelRuntime::Rknn(_) => {
                                        batch_failed = true;
                                    }
                                }
                                maybe_simulate_delay(simulate_inference_delay);
                                if let Some(t0) = t_inf_start {
                                    total_inference_time += t0.elapsed();
                                }

                                if batch_failed {
                                    for spec in beam_specs_flat
                                        .chunks_exact(spectrogram_len)
                                        .take(batch_size)
                                    {
                                        let t_inf_start = if latency_enabled {
                                            Some(Instant::now())
                                        } else {
                                            None
                                        };
                                        match &mut model {
                                            ModelRuntime::Onnx(onnx_model) => {
                                                if need_embeddings {
                                                    match onnx_model.predict_with_embeddings(spec) {
                                                        Ok(pred_view) => {
                                                            if pred_view.scores.len()
                                                                == YAMNET_CLASS_COUNT
                                                            {
                                                                fuse_prediction(
                                                                    pred_view.scores,
                                                                    pred_view.embeddings,
                                                                );
                                                            } else {
                                                                onnx_inference_failures =
                                                                    onnx_inference_failures
                                                                        .saturating_add(1);
                                                            }
                                                        }
                                                        Err(err) => {
                                                            onnx_inference_failures =
                                                                onnx_inference_failures
                                                                    .saturating_add(1);
                                                            if Instant::now().duration_since(
                                                                last_inference_error_log,
                                                            ) >= Duration::from_secs(5)
                                                            {
                                                                eprintln!(
                                                                    "ONNX fallback inference error: {}",
                                                                    err
                                                                );
                                                                last_inference_error_log =
                                                                    Instant::now();
                                                            }
                                                        }
                                                    }
                                                } else {
                                                    match onnx_model.predict(spec) {
                                                        Ok(scores) => {
                                                            if scores.len() == YAMNET_CLASS_COUNT {
                                                                fuse_prediction(scores, None);
                                                            } else {
                                                                onnx_inference_failures =
                                                                    onnx_inference_failures
                                                                        .saturating_add(1);
                                                            }
                                                        }
                                                        Err(err) => {
                                                            onnx_inference_failures =
                                                                onnx_inference_failures
                                                                    .saturating_add(1);
                                                            if Instant::now().duration_since(
                                                                last_inference_error_log,
                                                            ) >= Duration::from_secs(5)
                                                            {
                                                                eprintln!(
                                                                    "ONNX fallback inference error: {}",
                                                                    err
                                                                );
                                                                last_inference_error_log =
                                                                    Instant::now();
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                            #[cfg(feature = "rknn")]
                                            ModelRuntime::Rknn(rknn_model) => {
                                                match rknn_model.predict(spec) {
                                                    Ok(scores) => {
                                                        if scores.len() == YAMNET_CLASS_COUNT {
                                                            consecutive_rknn_failures = 0;
                                                            fuse_prediction(scores, None);
                                                        } else {
                                                            rknn_inference_failures =
                                                                rknn_inference_failures
                                                                    .saturating_add(1);
                                                        }
                                                    }
                                                    Err(err) => {
                                                        rknn_inference_failures =
                                                            rknn_inference_failures
                                                                .saturating_add(1);
                                                        consecutive_rknn_failures =
                                                            consecutive_rknn_failures
                                                                .saturating_add(1);
                                                        if Instant::now().duration_since(
                                                            last_inference_error_log,
                                                        ) >= Duration::from_secs(5)
                                                        {
                                                            eprintln!(
                                                                "RKNN inference error: {}",
                                                                err
                                                            );
                                                            last_inference_error_log =
                                                                Instant::now();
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
                                        maybe_simulate_delay(simulate_inference_delay);
                                        if let Some(t0) = t_inf_start {
                                            total_inference_time += t0.elapsed();
                                        }
                                    }
                                }
                            }
                        } else {
                            doa_estimate = spatial.process_multichannel(
                                &channel_views,
                                |_beam_id, _steer_deg, beam_device| {
                                    let beam_16k =
                                        resampler.process(beam_device, &mut resampled_buf);
                                    let spec = compute_spec_with_optional_delay(
                                        &mut feature_extractor,
                                        beam_16k,
                                        latency_enabled,
                                        &mut total_fft_time,
                                        simulate_fft_delay,
                                    );

                                    let t_inf_start = if latency_enabled {
                                        Some(Instant::now())
                                    } else {
                                        None
                                    };
                                    match &mut model {
                                        ModelRuntime::Onnx(onnx_model) => {
                                            if need_embeddings {
                                                match onnx_model.predict_with_embeddings(spec) {
                                                    Ok(pred_view) => {
                                                        if pred_view.scores.len()
                                                            == YAMNET_CLASS_COUNT
                                                        {
                                                            fuse_prediction(
                                                                pred_view.scores,
                                                                pred_view.embeddings,
                                                            );
                                                        } else {
                                                            onnx_inference_failures =
                                                                onnx_inference_failures
                                                                    .saturating_add(1);
                                                        }
                                                    }
                                                    Err(err) => {
                                                        onnx_inference_failures =
                                                            onnx_inference_failures
                                                                .saturating_add(1);
                                                        if Instant::now().duration_since(
                                                            last_inference_error_log,
                                                        ) >= Duration::from_secs(5)
                                                        {
                                                            eprintln!(
                                                                "ONNX inference error: {}",
                                                                err
                                                            );
                                                            last_inference_error_log =
                                                                Instant::now();
                                                        }
                                                    }
                                                }
                                            } else {
                                                match onnx_model.predict(spec) {
                                                    Ok(scores) => {
                                                        if scores.len() == YAMNET_CLASS_COUNT {
                                                            fuse_prediction(scores, None);
                                                        } else {
                                                            onnx_inference_failures =
                                                                onnx_inference_failures
                                                                    .saturating_add(1);
                                                        }
                                                    }
                                                    Err(err) => {
                                                        onnx_inference_failures =
                                                            onnx_inference_failures
                                                                .saturating_add(1);
                                                        if Instant::now().duration_since(
                                                            last_inference_error_log,
                                                        ) >= Duration::from_secs(5)
                                                        {
                                                            eprintln!(
                                                                "ONNX inference error: {}",
                                                                err
                                                            );
                                                            last_inference_error_log =
                                                                Instant::now();
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                        #[cfg(feature = "rknn")]
                                        ModelRuntime::Rknn(rknn_model) => {
                                            match rknn_model.predict(spec) {
                                                Ok(scores) => {
                                                    if scores.len() == YAMNET_CLASS_COUNT {
                                                        consecutive_rknn_failures = 0;
                                                        fuse_prediction(scores, None);
                                                    } else {
                                                        rknn_inference_failures =
                                                            rknn_inference_failures
                                                                .saturating_add(1);
                                                    }
                                                }
                                                Err(err) => {
                                                    rknn_inference_failures =
                                                        rknn_inference_failures.saturating_add(1);
                                                    consecutive_rknn_failures =
                                                        consecutive_rknn_failures.saturating_add(1);
                                                    if Instant::now()
                                                        .duration_since(last_inference_error_log)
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
                                    maybe_simulate_delay(simulate_inference_delay);
                                    if let Some(t0) = t_inf_start {
                                        total_inference_time += t0.elapsed();
                                    }
                                },
                            );
                        }
                    } else {
                        // Fallback: single mono inference (no duplicate work across beams).
                        let audio_16k = resampler.process(device_audio, &mut resampled_buf);
                        if let Some(pipeline) = mono_pipeline.as_ref() {
                            used_pipeline_mono = true;
                            if !pipeline.submit_slice(audio_16k, frame_counter) {
                                mono_pipeline_submit_drops =
                                    mono_pipeline_submit_drops.saturating_add(1);
                            }

                            let mut newest = None;
                            while let Some(result) = pipeline.try_recv() {
                                newest = Some(result);
                            }
                            if let Some(result) = newest {
                                total_fft_time += result.fft_time;
                                total_inference_time += result.inference_time;
                                if result.scores.len() == YAMNET_CLASS_COUNT {
                                    fuse_prediction(&result.scores, result.embeddings.as_deref());
                                } else {
                                    mono_pipeline_invalid_results =
                                        mono_pipeline_invalid_results.saturating_add(1);
                                }
                            }
                        } else {
                            let spec = compute_spec_with_optional_delay(
                                &mut feature_extractor,
                                audio_16k,
                                latency_enabled,
                                &mut total_fft_time,
                                simulate_fft_delay,
                            );

                            let t_inf_start = if latency_enabled {
                                Some(Instant::now())
                            } else {
                                None
                            };
                            match &mut model {
                                ModelRuntime::Onnx(onnx_model) => {
                                    if need_embeddings {
                                        match onnx_model.predict_with_embeddings(spec) {
                                            Ok(pred_view) => {
                                                if pred_view.scores.len() == YAMNET_CLASS_COUNT {
                                                    fuse_prediction(
                                                        pred_view.scores,
                                                        pred_view.embeddings,
                                                    );
                                                } else {
                                                    onnx_inference_failures =
                                                        onnx_inference_failures.saturating_add(1);
                                                }
                                            }
                                            Err(err) => {
                                                onnx_inference_failures =
                                                    onnx_inference_failures.saturating_add(1);
                                                if Instant::now()
                                                    .duration_since(last_inference_error_log)
                                                    >= Duration::from_secs(5)
                                                {
                                                    eprintln!("ONNX inference error: {}", err);
                                                    last_inference_error_log = Instant::now();
                                                }
                                            }
                                        }
                                    } else {
                                        match onnx_model.predict(spec) {
                                            Ok(scores) => {
                                                if scores.len() == YAMNET_CLASS_COUNT {
                                                    fuse_prediction(scores, None);
                                                } else {
                                                    onnx_inference_failures =
                                                        onnx_inference_failures.saturating_add(1);
                                                }
                                            }
                                            Err(err) => {
                                                onnx_inference_failures =
                                                    onnx_inference_failures.saturating_add(1);
                                                if Instant::now()
                                                    .duration_since(last_inference_error_log)
                                                    >= Duration::from_secs(5)
                                                {
                                                    eprintln!("ONNX inference error: {}", err);
                                                    last_inference_error_log = Instant::now();
                                                }
                                            }
                                        }
                                    }
                                }
                                #[cfg(feature = "rknn")]
                                ModelRuntime::Rknn(rknn_model) => match rknn_model.predict(spec) {
                                    Ok(scores) => {
                                        if scores.len() == YAMNET_CLASS_COUNT {
                                            consecutive_rknn_failures = 0;
                                            fuse_prediction(scores, None);
                                        } else {
                                            rknn_inference_failures =
                                                rknn_inference_failures.saturating_add(1);
                                        }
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
                                },
                            }
                            maybe_simulate_delay(simulate_inference_delay);
                            if let Some(t0) = t_inf_start {
                                total_inference_time += t0.elapsed();
                            }
                        }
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
                                eprintln!(
                                    "Backend fallback failed: could not initialize ONNX ({err})"
                                );
                            }
                        }
                    }
                }

                let doa_decision = if spatial_enabled {
                    doa_tracker.update(
                        doa_estimate,
                        rms,
                        doa_min_rms,
                        args.doa_min_confidence,
                        doa_min_valid_pairs,
                        args.doa_offset_deg,
                    )
                } else {
                    DoaFrameDecision::default()
                };
                if let Some(log) = doa_log.as_mut() {
                    if let Err(err) = log.write_frame(
                        frame_start.duration_since(run_start).as_millis(),
                        rms,
                        doa_decision,
                    ) {
                        eprintln!("DoA log write error: {}", err);
                    }
                }

                if ok_beams > 0 {
                    finalize_fused_scores(
                        args.beam_fusion,
                        &mut fused_scores,
                        &fused_scores_second,
                        ok_beams,
                    );
                    for idx in 0..custom_heads.len() {
                        let count = fused_custom_counts[idx];
                        if count == 0 {
                            fused_custom_probs[idx] = None;
                            continue;
                        }
                        let value = match args.beam_fusion {
                            BeamFusionArg::Max => fused_custom_primary[idx],
                            BeamFusionArg::Mean => fused_custom_primary[idx] / count as f32,
                            BeamFusionArg::Max2Mean => {
                                if count >= 2 && fused_custom_secondary[idx].is_finite() {
                                    0.5 * (fused_custom_primary[idx] + fused_custom_secondary[idx])
                                } else {
                                    fused_custom_primary[idx]
                                }
                            }
                        };
                        fused_custom_probs[idx] = if value.is_finite() {
                            Some(value.clamp(0.0, 1.0))
                        } else {
                            None
                        };
                    }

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
                            if active || smoothed_prob >= runtime.off_threshold {
                                custom_views.push(CustomHeadView {
                                    label: runtime.head.positive_label(),
                                    score: smoothed_prob,
                                    active,
                                });
                            }
                        }
                    }

                    if let Err(err) =
                        display.update(
                            &classifier,
                            &targets,
                            &top_k,
                            rms,
                            &custom_views,
                            doa_decision.output_deg,
                        )
                    {
                        eprintln!("Display error: {}", err);
                    }
                    if let Err(err) = max7219.update_direction(doa_decision.output_deg) {
                        eprintln!("MAX7219 frame write error: {}", err);
                    }
                } else if !used_pipeline_mono {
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
                let doa_decision = if spatial_enabled {
                    doa_tracker.update(
                        None,
                        rms,
                        doa_min_rms,
                        args.doa_min_confidence,
                        doa_min_valid_pairs,
                        args.doa_offset_deg,
                    )
                } else {
                    DoaFrameDecision::default()
                };
                if let Some(log) = doa_log.as_mut() {
                    if let Err(err) = log.write_frame(
                        frame_start.duration_since(run_start).as_millis(),
                        rms,
                        doa_decision,
                    ) {
                        eprintln!("DoA log write error: {}", err);
                    }
                }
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
    use super::{
        min_required_doa_pairs, resolve_custom_head_thresholds, resolve_doa_min_rms,
        resolve_spatial_channels, CustomHeadThresholdSourceArg, DoaFrameDecision, DoaLogWriter,
        DoaTracker,
    };
    use std::fs;
    use yamnet_rust::spatial::{DoaEstimate, DoaSector, MicPreset};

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

    #[test]
    fn threshold_source_global_ignores_artifact() {
        let (on, off, used_artifact) = resolve_custom_head_thresholds(
            CustomHeadThresholdSourceArg::Global,
            0.7,
            0.5,
            Some((0.9, 0.1)),
        );
        assert_eq!(on, 0.7);
        assert_eq!(off, 0.5);
        assert!(!used_artifact);
    }

    #[test]
    fn threshold_source_artifact_prefers_artifact_then_falls_back() {
        let (on_art, off_art, used_artifact) = resolve_custom_head_thresholds(
            CustomHeadThresholdSourceArg::Artifact,
            0.7,
            0.5,
            Some((0.66, 0.44)),
        );
        assert_eq!(on_art, 0.66);
        assert_eq!(off_art, 0.44);
        assert!(used_artifact);

        let (on_fallback, off_fallback, used_artifact) =
            resolve_custom_head_thresholds(CustomHeadThresholdSourceArg::Artifact, 0.7, 0.5, None);
        assert_eq!(on_fallback, 0.7);
        assert_eq!(off_fallback, 0.5);
        assert!(!used_artifact);
    }

    #[test]
    fn doa_min_rms_defaults_to_spatial_floor() {
        let resolved = resolve_doa_min_rms(true, 0.0, None).expect("default DoA RMS should resolve");
        assert!((resolved - 0.01).abs() < 1e-6);
        assert_eq!(min_required_doa_pairs(16), 6);
        assert_eq!(min_required_doa_pairs(4), 3);
        assert_eq!(min_required_doa_pairs(2), 1);
    }

    #[test]
    fn doa_tracker_holds_last_good_angle_for_three_frames() {
        let mut tracker = DoaTracker::new(0.0, 3);
        let accepted = tracker.update(
            Some(DoaEstimate {
                raw_deg: 12.0,
                confidence: 0.8,
                best_err: 0.1,
                second_err: 0.4,
                valid_pairs: 8,
            }),
            0.1,
            0.01,
            0.15,
            4,
            0.0,
        );
        assert_eq!(accepted.output_deg, Some(12.0));

        for _ in 0..3 {
            let held = tracker.update(None, 0.1, 0.01, 0.15, 4, 0.0);
            assert_eq!(held.output_deg, Some(12.0));
        }

        let dropped = tracker.update(None, 0.1, 0.01, 0.15, 4, 0.0);
        assert_eq!(dropped.output_deg, None);
    }

    #[test]
    fn doa_log_writer_emits_header_and_frame() {
        let path = std::env::temp_dir().join(format!(
            "yamnet_doa_log_test_{}_{}.csv",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("system clock should be after epoch")
                .as_nanos()
        ));
        let path_str = path.to_str().expect("temp path should be utf-8");
        let mut writer =
            DoaLogWriter::new(path_str, MicPreset::Uma16, DoaSector::Front).expect("logger");
        writer
            .write_frame(
                123,
                0.25,
                DoaFrameDecision {
                    raw_deg: Some(15.0),
                    output_deg: Some(12.0),
                    confidence: 0.5,
                    best_err: Some(0.1),
                    second_err: Some(0.3),
                    valid_pairs: 7,
                },
            )
            .expect("log write");
        drop(writer);

        let contents = fs::read_to_string(&path).expect("log file should exist");
        let mut lines = contents.lines();
        let header = lines.next().expect("header line");
        let row = lines.next().expect("data row");
        assert_eq!(
            header,
            "timestamp_ms,rms,raw_doa_deg,smoothed_doa_deg,confidence,best_err,second_err,valid_pairs,preset,sector"
        );
        assert!(row.contains("123,0.250000,15.000000,12.000000,0.500000,0.100000,0.300000,7,uma16,front"));

        let _ = fs::remove_file(path);
    }
}
