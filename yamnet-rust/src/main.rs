//! YAMNet real-time audio classifier - Orange Pi 5 Pro optimized
//! Supports UMA-16 (16ch @ 48kHz) and other audio devices.

use clap::{ArgAction, Parser, ValueEnum};
use serde::Serialize;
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
    capture_dump::{CaptureRecorder, IncidentCaptureManager, ReplayCapture},
    classifier::Classifier,
    custom_head::CustomHead,
    display::{CustomHeadView, Display, DoaView},
    feature_extraction::FeatureExtractor,
    fusion::{finalize_fused_scores, fuse_scores_one_beam, BeamFusionArg},
    inference::YamnetModel,
    latency::{LatencyDebug, LatencyRecordInput},
    max7219::{Max7219Config, Max7219Scaffold},
    pipeline::Pipeline,
    resampler::Resampler,
    ring_buffer::{compute_rms, AudioRingBuffer, InterleavedRingBuffer},
    spatial::{
        normalize_angle_deg, DoaEstimate, DoaSector, MicPreset, SpatialDoaConfig,
        SpatialFilterScaffold, TdoaLagMode, LINEAR2_DEFAULT_SPACING_M,
    },
    spatial_calibration::{apply_channel_calibration, SpatialCalibrationArtifact},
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

    /// Bundled speed vs responsiveness tradeoff preset.
    #[arg(long, value_enum, default_value_t = DetectionProfileArg::Balanced)]
    detection_profile: DetectionProfileArg,

    /// Bundled preprocessing preset for cleaner vs noisier environments.
    #[arg(long, value_enum, default_value_t = AudioProfileArg::Default)]
    audio_profile: AudioProfileArg,

    /// Moving-average window size over model scores (frames)
    #[arg(long)]
    smooth_window: Option<usize>,

    /// Hysteresis on-threshold (must be >= off-threshold)
    #[arg(long, default_value_t = 0.18)]
    hysteresis_on: f32,

    /// Hysteresis off-threshold
    #[arg(long, default_value_t = 0.10)]
    hysteresis_off: f32,

    /// EMA factor for adaptive noise floor (higher means slower updates)
    #[arg(long)]
    noise_alpha: Option<f32>,

    /// Spectral subtraction strength in mel domain
    #[arg(long)]
    noise_reduction: Option<f32>,

    /// RMS threshold under which frames update the noise floor
    #[arg(long)]
    noise_update_rms: Option<f32>,

    /// Inference hop (seconds). 0.48 gives YAMNet-style overlap for 0.96s patches.
    #[arg(long)]
    hop_sec: Option<f32>,

    /// When idle in mono ONNX mode, run inference only every Nth hop.
    ///
    /// `1` disables adaptive idle skipping.
    #[arg(long)]
    idle_hop_multiplier: Option<usize>,

    /// RMS rise ratio that immediately disables idle skipping for the current frame.
    #[arg(long)]
    idle_onset_rms_ratio: Option<f32>,

    /// Number of inference frames to keep full-rate processing after recent activity.
    #[arg(long)]
    idle_active_hold_frames: Option<usize>,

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

    /// Optional CSV file path for per-frame recognition diagnostics.
    #[arg(long)]
    recognition_log_file: Option<String>,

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

    /// Replay a previously captured session manifest instead of opening a live microphone.
    #[arg(long)]
    replay_capture: Option<String>,

    /// Optional output prefix for a one-shot capture session written as manifest + raw float32 files.
    #[arg(long)]
    capture_prefix: Option<String>,

    /// Seconds of live audio to record when `--capture-prefix` is set.
    #[arg(long, default_value_t = 10.0)]
    capture_sec: f32,

    /// Optional label stored in one-shot capture manifests.
    #[arg(long)]
    capture_label: Option<String>,

    /// Optional notes stored in one-shot capture manifests.
    #[arg(long)]
    capture_notes: Option<String>,

    /// Optional known source azimuth stored in one-shot capture manifests.
    #[arg(long)]
    capture_known_angle_deg: Option<f32>,

    /// Enable or disable incident-style auto-capture during live runs.
    #[arg(long, value_enum, default_value_t = ToggleArg::On)]
    incident_capture: ToggleArg,

    /// Directory used for auto-captured incident sessions.
    #[arg(long, default_value = "captures/incidents")]
    incident_capture_dir: String,

    /// Seconds of audio kept before an incident trigger.
    #[arg(long, default_value_t = 3.0)]
    incident_preroll_sec: f32,

    /// Seconds of audio kept after an incident trigger.
    #[arg(long, default_value_t = 7.0)]
    incident_postroll_sec: f32,

    /// Minimum spacing between incident captures.
    #[arg(long, default_value_t = 8.0)]
    incident_cooldown_sec: f32,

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

    /// Reflection-tuning preset for DoA behavior.
    #[arg(long, value_enum, default_value_t = DoaRoomProfileArg::Default)]
    doa_room_profile: DoaRoomProfileArg,

    /// Pairwise lag backend used for spatial DoA.
    #[arg(long, value_enum)]
    doa_lag_mode: Option<DoaLagModeArg>,

    /// Enable or disable per-band DoA voting on top of the primary lag estimator.
    #[arg(long, value_enum)]
    doa_band_voting: Option<ToggleArg>,

    /// Number of GCC-PHAT sub-bands used when per-band DoA voting is enabled.
    #[arg(long)]
    doa_band_count: Option<usize>,

    /// Lower band edge for GCC-PHAT lag estimation in Hz.
    #[arg(long)]
    doa_gcc_min_hz: Option<f32>,

    /// Upper band edge for GCC-PHAT lag estimation in Hz.
    #[arg(long)]
    doa_gcc_max_hz: Option<f32>,

    /// Minimum RMS required before accepting a new DoA estimate.
    ///
    /// Defaults to max(--min-rms, 0.01) whenever spatial processing is enabled.
    #[arg(long)]
    doa_min_rms: Option<f32>,

    /// Minimum confidence required before accepting a new DoA estimate.
    #[arg(long, default_value_t = 0.15)]
    doa_min_confidence: f32,

    /// Pair-consensus inlier threshold in samples during DoA refinement.
    #[arg(long)]
    doa_inlier_threshold_samples: Option<f32>,

    /// Robust loss scale in samples for DoA angle search.
    #[arg(long)]
    doa_robust_err_scale_samples: Option<f32>,

    /// Large one-frame DoA jumps above this many degrees are delayed unless confidence is strong.
    #[arg(long)]
    doa_jump_guard_deg: Option<f32>,

    /// Consecutive frames needed to confirm a weak large DoA jump.
    #[arg(long)]
    doa_jump_confirm_frames: Option<usize>,

    /// RMS rise ratio that allows a moderate-confidence DoA jump through on a fresh onset.
    ///
    /// Set `<= 0` to disable the onset override.
    #[arg(long)]
    doa_onset_rms_ratio: Option<f32>,

    /// Optional CSV file path for per-frame DoA diagnostics.
    #[arg(long)]
    doa_log_file: Option<String>,

    /// Expected source angle in degrees for replay scoring.
    #[arg(long)]
    replay_known_angle_deg: Option<f32>,

    /// Optional JSON output path for replay scoring summary.
    #[arg(long)]
    replay_score_file: Option<String>,

    /// Optional per-channel spatial calibration JSON applied before DoA/beamforming.
    #[arg(long)]
    spatial_calibration: Option<String>,

    /// Reserved compatibility flag; runtime profile switching is not currently enabled.
    #[arg(long, value_enum, default_value_t = ToggleArg::Off)]
    adaptive_detection_profile: ToggleArg,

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
enum DetectionProfileArg {
    Fast,
    Balanced,
    Accurate,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum AudioProfileArg {
    Clean,
    Default,
    Noisy,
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
enum DoaLagModeArg {
    XCorr,
    GccPhat,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum DoaRoomProfileArg {
    Small,
    Default,
    Open,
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

impl DoaLagModeArg {
    fn cli_name(self) -> &'static str {
        match self {
            DoaLagModeArg::XCorr => "xcorr",
            DoaLagModeArg::GccPhat => "gcc-phat",
        }
    }
}

impl DoaRoomProfileArg {
    fn cli_name(self) -> &'static str {
        match self {
            DoaRoomProfileArg::Small => "small",
            DoaRoomProfileArg::Default => "default",
            DoaRoomProfileArg::Open => "open",
        }
    }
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

#[derive(Clone, Copy, Debug)]
struct DetectionTuningConfig {
    hop_sec: f32,
    smooth_window: usize,
    idle_hop_multiplier: usize,
    idle_onset_rms_ratio: f32,
    idle_active_hold_frames: usize,
}

#[derive(Clone, Copy, Debug)]
struct AudioTuningConfig {
    noise_alpha: f32,
    noise_reduction: f32,
    noise_update_rms: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct AdaptiveIdleConfig {
    hop_multiplier: usize,
    onset_rms_ratio: f32,
    active_hold_frames: usize,
}

impl AdaptiveIdleConfig {
    fn sanitized(self) -> Self {
        Self {
            hop_multiplier: self.hop_multiplier.max(1),
            onset_rms_ratio: if self.onset_rms_ratio.is_finite() && self.onset_rms_ratio > 0.0 {
                self.onset_rms_ratio
            } else {
                1.10
            },
            active_hold_frames: self.active_hold_frames,
        }
    }
}

#[derive(Debug)]
struct AdaptiveIdleController {
    config: AdaptiveIdleConfig,
    prev_rms: Option<f32>,
    idle_phase: usize,
    active_cooldown_frames: usize,
}

impl AdaptiveIdleController {
    fn new(config: AdaptiveIdleConfig) -> Self {
        Self {
            config: config.sanitized(),
            prev_rms: None,
            idle_phase: 0,
            active_cooldown_frames: 0,
        }
    }

    fn should_skip(&mut self, rms: f32) -> bool {
        if self.prev_rms.is_none() {
            self.prev_rms = Some(rms);
            self.idle_phase = 0;
            return false;
        }
        let onset = self
            .prev_rms
            .is_some_and(|prev| prev > 1e-6 && rms / prev >= self.config.onset_rms_ratio);
        self.prev_rms = Some(rms);

        if self.config.hop_multiplier <= 1 || self.active_cooldown_frames > 0 || onset {
            self.idle_phase = 0;
            return false;
        }

        self.idle_phase += 1;
        if self.idle_phase < self.config.hop_multiplier {
            return true;
        }
        self.idle_phase = 0;
        false
    }

    fn note_inference_activity(&mut self, active: bool) {
        if active {
            self.active_cooldown_frames = self.config.active_hold_frames;
            self.idle_phase = 0;
        } else if self.active_cooldown_frames > 0 {
            self.active_cooldown_frames -= 1;
        }
    }
}

impl DetectionProfileArg {
    fn cli_name(self) -> &'static str {
        match self {
            DetectionProfileArg::Fast => "fast",
            DetectionProfileArg::Balanced => "balanced",
            DetectionProfileArg::Accurate => "accurate",
        }
    }
}

impl AudioProfileArg {
    fn cli_name(self) -> &'static str {
        match self {
            AudioProfileArg::Clean => "clean",
            AudioProfileArg::Default => "default",
            AudioProfileArg::Noisy => "noisy",
        }
    }
}

fn room_profile_defaults(profile: DoaRoomProfileArg) -> (SpatialDoaConfig, DoaTrackerConfig) {
    match profile {
        DoaRoomProfileArg::Small => (
            SpatialDoaConfig {
                lag_mode: TdoaLagMode::GccPhat,
                gcc_phat_min_hz: 350.0,
                gcc_phat_max_hz: 3200.0,
                robust_err_scale_samples: 0.65,
                pair_inlier_threshold_samples: 0.90,
                band_voting_enabled: true,
                band_count: 3,
            },
            DoaTrackerConfig {
                jump_guard_deg: 55.0,
                jump_confirm_frames: 3,
                onset_rms_ratio: 1.04,
            },
        ),
        DoaRoomProfileArg::Default => (SpatialDoaConfig::default(), DoaTrackerConfig::default()),
        DoaRoomProfileArg::Open => (
            SpatialDoaConfig {
                lag_mode: TdoaLagMode::GccPhat,
                gcc_phat_min_hz: 150.0,
                gcc_phat_max_hz: 6500.0,
                robust_err_scale_samples: 1.15,
                pair_inlier_threshold_samples: 1.60,
                band_voting_enabled: true,
                band_count: 3,
            },
            DoaTrackerConfig {
                jump_guard_deg: 100.0,
                jump_confirm_frames: 1,
                onset_rms_ratio: 0.0,
            },
        ),
    }
}

fn detection_profile_defaults(profile: DetectionProfileArg) -> DetectionTuningConfig {
    match profile {
        DetectionProfileArg::Fast => DetectionTuningConfig {
            hop_sec: 0.64,
            smooth_window: 3,
            idle_hop_multiplier: 2,
            idle_onset_rms_ratio: 1.08,
            idle_active_hold_frames: 2,
        },
        DetectionProfileArg::Balanced => DetectionTuningConfig {
            hop_sec: 0.48,
            smooth_window: 4,
            idle_hop_multiplier: 1,
            idle_onset_rms_ratio: 1.10,
            idle_active_hold_frames: 3,
        },
        DetectionProfileArg::Accurate => DetectionTuningConfig {
            hop_sec: 0.32,
            smooth_window: 6,
            idle_hop_multiplier: 1,
            idle_onset_rms_ratio: 1.04,
            idle_active_hold_frames: 4,
        },
    }
}

fn resolve_detection_tuning(
    profile: DetectionProfileArg,
    hop_sec: Option<f32>,
    smooth_window: Option<usize>,
    idle_hop_multiplier: Option<usize>,
    idle_onset_rms_ratio: Option<f32>,
    idle_active_hold_frames: Option<usize>,
) -> DetectionTuningConfig {
    let mut tuning = detection_profile_defaults(profile);
    if let Some(value) = hop_sec {
        tuning.hop_sec = value;
    }
    if let Some(value) = smooth_window {
        tuning.smooth_window = value;
    }
    if let Some(value) = idle_hop_multiplier {
        tuning.idle_hop_multiplier = value;
    }
    if let Some(value) = idle_onset_rms_ratio {
        tuning.idle_onset_rms_ratio = value;
    }
    if let Some(value) = idle_active_hold_frames {
        tuning.idle_active_hold_frames = value;
    }
    tuning
}

fn audio_profile_defaults(profile: AudioProfileArg) -> AudioTuningConfig {
    match profile {
        AudioProfileArg::Clean => AudioTuningConfig {
            noise_alpha: 0.985,
            noise_reduction: 0.05,
            noise_update_rms: 0.02,
        },
        AudioProfileArg::Default => AudioTuningConfig {
            noise_alpha: 0.97,
            noise_reduction: 0.10,
            noise_update_rms: 0.03,
        },
        AudioProfileArg::Noisy => AudioTuningConfig {
            noise_alpha: 0.94,
            noise_reduction: 0.18,
            noise_update_rms: 0.05,
        },
    }
}

fn resolve_audio_tuning(
    profile: AudioProfileArg,
    noise_alpha: Option<f32>,
    noise_reduction: Option<f32>,
    noise_update_rms: Option<f32>,
) -> AudioTuningConfig {
    let mut tuning = audio_profile_defaults(profile);
    if let Some(value) = noise_alpha {
        tuning.noise_alpha = value;
    }
    if let Some(value) = noise_reduction {
        tuning.noise_reduction = value;
    }
    if let Some(value) = noise_update_rms {
        tuning.noise_update_rms = value;
    }
    tuning
}

#[allow(clippy::too_many_arguments)]
fn resolve_spatial_doa_config(
    profile: DoaRoomProfileArg,
    lag_mode: Option<DoaLagModeArg>,
    gcc_min_hz: Option<f32>,
    gcc_max_hz: Option<f32>,
    robust_err_scale_samples: Option<f32>,
    pair_inlier_threshold_samples: Option<f32>,
    band_voting: Option<ToggleArg>,
    band_count: Option<usize>,
) -> SpatialDoaConfig {
    let (mut spatial, _) = room_profile_defaults(profile);
    if let Some(mode) = lag_mode {
        spatial.lag_mode = match mode {
            DoaLagModeArg::XCorr => TdoaLagMode::XCorr,
            DoaLagModeArg::GccPhat => TdoaLagMode::GccPhat,
        };
    }
    if let Some(value) = gcc_min_hz {
        spatial.gcc_phat_min_hz = value;
    }
    if let Some(value) = gcc_max_hz {
        spatial.gcc_phat_max_hz = value;
    }
    if let Some(value) = robust_err_scale_samples {
        spatial.robust_err_scale_samples = value;
    }
    if let Some(value) = pair_inlier_threshold_samples {
        spatial.pair_inlier_threshold_samples = value;
    }
    if let Some(value) = band_voting {
        spatial.band_voting_enabled = matches!(value, ToggleArg::On);
    }
    if let Some(value) = band_count {
        spatial.band_count = value;
    }
    spatial
}

fn resolve_doa_tracker_config(
    profile: DoaRoomProfileArg,
    jump_guard_deg: Option<f32>,
    jump_confirm_frames: Option<usize>,
    onset_rms_ratio: Option<f32>,
) -> DoaTrackerConfig {
    let (_, mut tracker) = room_profile_defaults(profile);
    if let Some(value) = jump_guard_deg {
        tracker.jump_guard_deg = value;
    }
    if let Some(value) = jump_confirm_frames {
        tracker.jump_confirm_frames = value;
    }
    if let Some(value) = onset_rms_ratio {
        tracker.onset_rms_ratio = value;
    }
    tracker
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

fn parse_optional_delay_ms(value_ms: f32, arg_name: &str) -> anyhow::Result<Option<Duration>> {
    yamnet_rust::parse_optional_delay_ms(value_ms, arg_name)
}

#[inline]
fn maybe_simulate_delay(delay: Option<Duration>) {
    yamnet_rust::maybe_simulate_delay(delay);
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
    geometry_deg: Option<f32>,
    secondary_deg: Option<f32>,
    output_deg: Option<f32>,
    confidence: f32,
    beam_score: f32,
    geometry_pull_deg: Option<f32>,
    secondary_gap_deg: Option<f32>,
    best_err: Option<f32>,
    second_err: Option<f32>,
    valid_pairs: usize,
    status: DoaDecisionStatus,
    reason: DoaDecisionReason,
    jump_deg: Option<f32>,
    rms_ratio: Option<f32>,
    stale_frames: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
enum DoaDecisionStatus {
    Accepted,
    Held,
    Stale,
    #[default]
    Suppressed,
}

impl DoaDecisionStatus {
    fn csv_name(self) -> &'static str {
        match self {
            DoaDecisionStatus::Accepted => "accepted",
            DoaDecisionStatus::Held => "held",
            DoaDecisionStatus::Stale => "stale",
            DoaDecisionStatus::Suppressed => "suppressed",
        }
    }

    fn display_name(self) -> &'static str {
        match self {
            DoaDecisionStatus::Accepted => "fresh",
            DoaDecisionStatus::Held => "hold",
            DoaDecisionStatus::Stale => "stale",
            DoaDecisionStatus::Suppressed => "suppressed",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
enum DoaDecisionReason {
    Accepted,
    AcceptedStrongJump,
    AcceptedOnsetJump,
    #[default]
    NoEstimate,
    LowRms,
    LowConfidence,
    LowPairs,
    InvalidAngle,
    JumpGuardPending,
}

impl DoaDecisionReason {
    fn csv_name(self) -> &'static str {
        match self {
            DoaDecisionReason::Accepted => "accepted",
            DoaDecisionReason::AcceptedStrongJump => "accepted_strong_jump",
            DoaDecisionReason::AcceptedOnsetJump => "accepted_onset_jump",
            DoaDecisionReason::NoEstimate => "no_estimate",
            DoaDecisionReason::LowRms => "low_rms",
            DoaDecisionReason::LowConfidence => "low_confidence",
            DoaDecisionReason::LowPairs => "low_pairs",
            DoaDecisionReason::InvalidAngle => "invalid_angle",
            DoaDecisionReason::JumpGuardPending => "jump_guard_pending",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DoaJumpAction {
    AcceptNormal,
    AcceptStrongJump,
    AcceptOnsetJump,
    Delay,
}

#[derive(Clone, Copy, Debug)]
struct BeamDirectionEvidence {
    steer_deg: f32,
    priority_score: f32,
}

struct DoaTracker {
    smoother: DoaSmoother,
    last_output_deg: Option<f32>,
    rejected_frames: usize,
    hold_frames: usize,
    prev_rms: Option<f32>,
    pending_jump_deg: Option<f32>,
    pending_jump_streak: usize,
    config: DoaTrackerConfig,
}

impl DoaTracker {
    #[cfg(test)]
    fn new(alpha: f32, hold_frames: usize) -> Self {
        Self::with_config(alpha, hold_frames, DoaTrackerConfig::default())
    }

    fn with_config(alpha: f32, hold_frames: usize, config: DoaTrackerConfig) -> Self {
        Self {
            smoother: DoaSmoother::new(alpha),
            last_output_deg: None,
            rejected_frames: 0,
            hold_frames,
            prev_rms: None,
            pending_jump_deg: None,
            pending_jump_streak: 0,
            config: config.sanitized(),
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
        let rms_ratio = compute_rms_ratio(self.prev_rms, rms);
        let jump_deg = estimate.and_then(|est| {
            self.last_output_deg.map(|prev| {
                let candidate_output = normalize_angle_deg(est.raw_deg + offset_deg);
                angle_distance_deg(candidate_output, prev)
            })
        });
        let mut decision = DoaFrameDecision {
            raw_deg: estimate.map(|est| est.raw_deg),
            geometry_deg: estimate.map(|est| est.geometry_deg),
            secondary_deg: estimate.and_then(|est| est.secondary_deg),
            output_deg: None,
            confidence: estimate.map(|est| est.confidence).unwrap_or(0.0),
            beam_score: estimate.map(|est| est.beam_score).unwrap_or(0.0),
            geometry_pull_deg: estimate.map(|est| angle_distance_deg(est.raw_deg, est.geometry_deg)),
            secondary_gap_deg: estimate.and_then(|est| {
                est.secondary_deg
                    .map(|secondary| angle_distance_deg(est.geometry_deg, secondary))
            }),
            best_err: estimate.and_then(|est| est.best_err.is_finite().then_some(est.best_err)),
            second_err: estimate
                .and_then(|est| est.second_err.is_finite().then_some(est.second_err)),
            valid_pairs: estimate.map(|est| est.valid_pairs).unwrap_or(0),
            status: DoaDecisionStatus::Suppressed,
            reason: DoaDecisionReason::NoEstimate,
            jump_deg,
            rms_ratio,
            stale_frames: self.rejected_frames,
        };

        let accepted = match estimate {
            None => {
                decision.reason = DoaDecisionReason::NoEstimate;
                false
            }
            Some(_) if rms < min_rms => {
                decision.reason = DoaDecisionReason::LowRms;
                false
            }
            Some(est) if est.confidence < min_confidence => {
                decision.reason = DoaDecisionReason::LowConfidence;
                false
            }
            Some(est) if est.valid_pairs < min_valid_pairs => {
                decision.reason = DoaDecisionReason::LowPairs;
                false
            }
            Some(est) if !est.raw_deg.is_finite() => {
                decision.reason = DoaDecisionReason::InvalidAngle;
                false
            }
            Some(_) => true,
        };

        if accepted {
            let est = estimate.expect("accepted estimate must exist");
            let raw = est.raw_deg;
            let candidate_output = normalize_angle_deg(raw + offset_deg);
            match self.jump_action(candidate_output, est.confidence, min_confidence, rms) {
                DoaJumpAction::Delay => {
                    decision.reason = DoaDecisionReason::JumpGuardPending;
                    let delayed = self.reject(decision);
                    self.prev_rms = Some(rms);
                    return delayed;
                }
                DoaJumpAction::AcceptNormal => {
                    decision.reason = DoaDecisionReason::Accepted;
                }
                DoaJumpAction::AcceptStrongJump => {
                    decision.reason = DoaDecisionReason::AcceptedStrongJump;
                }
                DoaJumpAction::AcceptOnsetJump => {
                    decision.reason = DoaDecisionReason::AcceptedOnsetJump;
                }
            }

            self.clear_pending_jump();
            let smoothed = self.smoother.update_deg(raw);
            let output = normalize_angle_deg(smoothed + offset_deg);
            self.last_output_deg = Some(output);
            self.rejected_frames = 0;
            decision.stale_frames = 0;
            decision.output_deg = Some(output);
            decision.status = DoaDecisionStatus::Accepted;
            self.prev_rms = Some(rms);
            return decision;
        }

        self.clear_pending_jump();
        let rejected = self.reject(decision);
        self.prev_rms = Some(rms);
        rejected
    }

    fn jump_action(
        &mut self,
        candidate_output: f32,
        confidence: f32,
        min_confidence: f32,
        rms: f32,
    ) -> DoaJumpAction {
        const DOA_JUMP_CONFIDENCE_MARGIN: f32 = 0.20;
        const DOA_JUMP_CONFIDENCE_FLOOR: f32 = 0.45;

        let Some(prev) = self.last_output_deg else {
            return DoaJumpAction::AcceptNormal;
        };
        let jump_deg = angle_distance_deg(candidate_output, prev);
        if jump_deg <= self.config.jump_guard_deg {
            return DoaJumpAction::AcceptNormal;
        }

        let strong_jump = confidence
            >= (min_confidence + DOA_JUMP_CONFIDENCE_MARGIN).max(DOA_JUMP_CONFIDENCE_FLOOR);
        if strong_jump {
            return DoaJumpAction::AcceptStrongJump;
        }
        if self.has_fresh_onset(rms) {
            return DoaJumpAction::AcceptOnsetJump;
        }

        let pending_match_deg = (self.config.jump_guard_deg * 0.4).clamp(10.0, 30.0);

        match self.pending_jump_deg {
            Some(pending) if angle_distance_deg(candidate_output, pending) <= pending_match_deg => {
                self.pending_jump_streak = self.pending_jump_streak.saturating_add(1);
            }
            _ => {
                self.pending_jump_deg = Some(candidate_output);
                self.pending_jump_streak = 1;
            }
        }

        if self.pending_jump_streak < self.config.jump_confirm_frames {
            DoaJumpAction::Delay
        } else {
            DoaJumpAction::AcceptNormal
        }
    }

    fn clear_pending_jump(&mut self) {
        self.pending_jump_deg = None;
        self.pending_jump_streak = 0;
    }

    fn has_fresh_onset(&self, rms: f32) -> bool {
        if self.config.onset_rms_ratio <= 0.0 {
            return false;
        }

        let Some(prev_rms) = self.prev_rms else {
            return false;
        };
        if prev_rms <= 1e-6 {
            return rms >= 1e-4;
        }
        rms >= prev_rms * self.config.onset_rms_ratio
    }

    fn reject(&mut self, mut decision: DoaFrameDecision) -> DoaFrameDecision {
        if let Some(prev) = self.last_output_deg {
            self.rejected_frames = self.rejected_frames.saturating_add(1);
            decision.output_deg = Some(prev);
            decision.stale_frames = self.rejected_frames;
            decision.status = if self.rejected_frames <= self.hold_frames {
                DoaDecisionStatus::Held
            } else {
                DoaDecisionStatus::Stale
            };
            return decision;
        }

        self.last_output_deg = None;
        self.rejected_frames = 0;
        decision.stale_frames = 0;
        decision.status = DoaDecisionStatus::Suppressed;
        decision
    }
}

#[derive(Clone, Copy, Debug)]
struct DoaTrackerConfig {
    jump_guard_deg: f32,
    jump_confirm_frames: usize,
    onset_rms_ratio: f32,
}

impl Default for DoaTrackerConfig {
    fn default() -> Self {
        Self {
            jump_guard_deg: 75.0,
            jump_confirm_frames: 2,
            onset_rms_ratio: 1.08,
        }
    }
}

impl DoaTrackerConfig {
    fn sanitized(self) -> Self {
        Self {
            jump_guard_deg: if self.jump_guard_deg.is_finite() {
                self.jump_guard_deg.max(5.0)
            } else {
                75.0
            },
            jump_confirm_frames: self.jump_confirm_frames.max(1),
            onset_rms_ratio: if self.onset_rms_ratio.is_finite() {
                self.onset_rms_ratio
            } else {
                1.08
            },
        }
    }
}

struct DoaLogWriter {
    writer: BufWriter<File>,
    room_profile: String,
    lag_mode: String,
    preset: String,
    sector: String,
    rows_since_flush: usize,
}

const FRAME_LOG_FLUSH_INTERVAL: usize = 16;

impl DoaLogWriter {
    fn new(
        path: &str,
        room_profile: DoaRoomProfileArg,
        lag_mode: DoaLagModeArg,
        preset: MicPreset,
        sector: DoaSector,
    ) -> anyhow::Result<Self> {
        if let Some(parent) = Path::new(path).parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let file = File::create(path)?;
        let mut writer = BufWriter::new(file);
        writeln!(
            writer,
            "timestamp_ms,rms,raw_doa_deg,geometry_doa_deg,secondary_doa_deg,smoothed_doa_deg,confidence,beam_score,geometry_pull_deg,secondary_gap_deg,best_err,second_err,valid_pairs,status,reason,jump_deg,rms_ratio,stale_frames,room_profile,lag_mode,preset,sector"
        )?;
        writer.flush()?;

        Ok(Self {
            writer,
            room_profile: room_profile.cli_name().to_string(),
            lag_mode: lag_mode.cli_name().to_string(),
            preset: preset.cli_name().to_string(),
            sector: sector.cli_name().to_string(),
            rows_since_flush: 0,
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
            "{timestamp_ms},{:.6},{},{},{},{},{:.6},{:.6},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
            rms,
            csv_opt_f32(decision.raw_deg),
            csv_opt_f32(decision.geometry_deg),
            csv_opt_f32(decision.secondary_deg),
            csv_opt_f32(decision.output_deg),
            decision.confidence,
            decision.beam_score,
            csv_opt_f32(decision.geometry_pull_deg),
            csv_opt_f32(decision.secondary_gap_deg),
            csv_opt_f32(decision.best_err),
            csv_opt_f32(decision.second_err),
            decision.valid_pairs,
            decision.status.csv_name(),
            decision.reason.csv_name(),
            csv_opt_f32(decision.jump_deg),
            csv_opt_f32(decision.rms_ratio),
            decision.stale_frames,
            self.room_profile,
            self.lag_mode,
            self.preset,
            self.sector
        )?;
        self.rows_since_flush += 1;
        if self.rows_since_flush >= FRAME_LOG_FLUSH_INTERVAL {
            self.writer.flush()?;
            self.rows_since_flush = 0;
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RecognitionFrameStatus {
    Active,
    Monitoring,
    SkippedLowRms,
    SkippedIdle,
    NoPrediction,
}

impl RecognitionFrameStatus {
    fn csv_name(self) -> &'static str {
        match self {
            RecognitionFrameStatus::Active => "active",
            RecognitionFrameStatus::Monitoring => "monitoring",
            RecognitionFrameStatus::SkippedLowRms => "skipped_low_rms",
            RecognitionFrameStatus::SkippedIdle => "skipped_idle",
            RecognitionFrameStatus::NoPrediction => "no_prediction",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RecognitionFrameReason {
    TargetsLatched,
    CustomHeadLatched,
    MonitoringOnly,
    MinRms,
    AdaptiveIdle,
    NoValidBeam,
}


impl RecognitionFrameReason {
    fn csv_name(self) -> &'static str {
        match self {
            RecognitionFrameReason::TargetsLatched => "targets_latched",
            RecognitionFrameReason::CustomHeadLatched => "custom_head_latched",
            RecognitionFrameReason::MonitoringOnly => "monitoring_only",
            RecognitionFrameReason::MinRms => "min_rms",
            RecognitionFrameReason::AdaptiveIdle => "adaptive_idle",
            RecognitionFrameReason::NoValidBeam => "no_valid_beam",
        }
    }
}

struct RecognitionLogWriter {
    writer: BufWriter<File>,
    rows_since_flush: usize,
}

impl RecognitionLogWriter {
    fn new(path: &str) -> anyhow::Result<Self> {
        if let Some(parent) = Path::new(path).parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let file = File::create(path)?;
        let mut writer = BufWriter::new(file);
        writeln!(
            writer,
            "timestamp_ms,rms,status,reason,detection_profile,top1_label,top1_score,shown_labels,suppressed_labels,targets,custom_heads"
        )?;
        writer.flush()?;
        Ok(Self {
            writer,
            rows_since_flush: 0,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn write_frame(
        &mut self,
        timestamp_ms: u128,
        rms: f32,
        status: RecognitionFrameStatus,
        reason: RecognitionFrameReason,
        detection_profile: DetectionProfileArg,
        top1_label: Option<&str>,
        top1_score: Option<f32>,
        shown_labels: &str,
        suppressed_labels: &str,
        targets: &str,
        custom_heads: &str,
    ) -> anyhow::Result<()> {
        writeln!(
            self.writer,
            "{timestamp_ms},{:.6},{},{},{},{},{},{},{},{},{}",
            rms,
            status.csv_name(),
            reason.csv_name(),
            detection_profile.cli_name(),
            csv_opt_text(top1_label),
            csv_opt_f32(top1_score),
            csv_text(shown_labels),
            csv_text(suppressed_labels),
            csv_text(targets),
            csv_text(custom_heads),
        )?;
        self.rows_since_flush += 1;
        if self.rows_since_flush >= FRAME_LOG_FLUSH_INTERVAL {
            self.writer.flush()?;
            self.rows_since_flush = 0;
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn write_recognition_log_if_enabled(
    log: Option<&mut RecognitionLogWriter>,
    timestamp_ms: u128,
    rms: f32,
    status: RecognitionFrameStatus,
    reason: RecognitionFrameReason,
    detection_profile: DetectionProfileArg,
    top1_label: Option<&str>,
    top1_score: Option<f32>,
    shown_labels: &str,
    suppressed_labels: &str,
    targets: &str,
    custom_heads: &str,
) {
    if let Some(log) = log {
        if let Err(err) = log.write_frame(
            timestamp_ms,
            rms,
            status,
            reason,
            detection_profile,
            top1_label,
            top1_score,
            shown_labels,
            suppressed_labels,
            targets,
            custom_heads,
        ) {
            eprintln!("Recognition log write error: {}", err);
        }
    }
}

fn csv_opt_f32(value: Option<f32>) -> String {
    match value {
        Some(v) if v.is_finite() => format!("{v:.6}"),
        _ => String::new(),
    }
}

fn csv_opt_text(value: Option<&str>) -> String {
    value.map(csv_text).unwrap_or_default()
}

fn csv_text(value: &str) -> String {
    if value.is_empty() {
        return String::new();
    }
    let sanitized = value.replace('"', "'").replace(['\n', '\r'], " ");
    format!("\"{sanitized}\"")
}

fn angle_distance_deg(a: f32, b: f32) -> f32 {
    normalize_angle_deg(a - b).abs()
}

fn compute_rms_ratio(prev_rms: Option<f32>, rms: f32) -> Option<f32> {
    let prev = prev_rms?;
    if prev <= 1e-9 {
        if rms <= 1e-9 {
            Some(1.0)
        } else {
            None
        }
    } else {
        Some(rms / prev)
    }
}

fn custom_head_direction_weight(label: &str) -> f32 {
    let normalized = label.to_ascii_lowercase();
    if normalized.contains("speech")
        || normalized.contains("voice")
        || normalized.contains("vocal")
        || normalized.contains("scream")
        || normalized.contains("shout")
        || normalized.contains("cry")
        || normalized.contains("whisper")
        || normalized.contains("human")
        || normalized.contains("breath")
        || normalized.contains("cough")
    {
        1.0
    } else {
        0.45
    }
}

fn beam_direction_priority(
    scores: &[f32],
    speech_custom_score: f32,
    any_custom_score: f32,
) -> f32 {
    let speech_score = scores.first().copied().unwrap_or(0.0).clamp(0.0, 1.0);
    let scream_score = scores.get(418).copied().unwrap_or(0.0).clamp(0.0, 1.0);
    let top_score = scores
        .iter()
        .copied()
        .filter(|score| score.is_finite())
        .fold(0.0f32, f32::max)
        .clamp(0.0, 1.0);
    let speech_focus = speech_score.max(0.85 * scream_score).max(speech_custom_score);
    speech_focus
        .max(0.45 * any_custom_score)
        .max(0.35 * top_score)
        .clamp(0.0, 1.0)
}

fn candidate_beam_support(
    center_deg: f32,
    evidence: &[BeamDirectionEvidence],
) -> (f32, Option<f32>) {
    const SUPPORT_RADIUS_DEG: f32 = 28.0;

    if evidence.is_empty() {
        return (0.0, None);
    }

    let mut x = 0.0f32;
    let mut y = 0.0f32;
    let mut weight_sum = 0.0f32;
    for beam in evidence {
        let proximity = (1.0 - angle_distance_deg(beam.steer_deg, center_deg) / SUPPORT_RADIUS_DEG)
            .clamp(0.0, 1.0);
        if proximity <= 0.0 {
            continue;
        }
        let weight = beam.priority_score * (0.35 + 0.65 * proximity);
        if weight <= 0.0 || !weight.is_finite() {
            continue;
        }
        x += weight * beam.steer_deg.to_radians().cos();
        y += weight * beam.steer_deg.to_radians().sin();
        weight_sum += weight;
    }

    let mean_deg = if weight_sum > 0.0 {
        Some(normalize_angle_deg(y.atan2(x).to_degrees()))
    } else {
        None
    };
    let support = (weight_sum / evidence.len().max(1) as f32).clamp(0.0, 1.0);
    (support, mean_deg)
}

fn blend_direction_angles(center_deg: f32, mean_deg: Option<f32>, center_weight: f32) -> f32 {
    let Some(mean_deg) = mean_deg else {
        return center_deg;
    };
    let center_weight = center_weight.clamp(0.05, 2.0);
    let mut x = center_weight * center_deg.to_radians().cos();
    let mut y = center_weight * center_deg.to_radians().sin();
    x += mean_deg.to_radians().cos();
    y += mean_deg.to_radians().sin();
    normalize_angle_deg(y.atan2(x).to_degrees())
}

fn refine_doa_with_beam_evidence(
    mut estimate: DoaEstimate,
    evidence: &[BeamDirectionEvidence],
) -> DoaEstimate {
    if evidence.is_empty() || !estimate.raw_deg.is_finite() {
        return estimate;
    }

    let (primary_support, primary_mean) = candidate_beam_support(estimate.geometry_deg, evidence);
    let mut chosen_center = estimate.geometry_deg;
    let mut chosen_support = primary_support;
    let mut chosen_mean = primary_mean;

    if let Some(secondary_deg) = estimate.secondary_deg {
        let (secondary_support, secondary_mean) = candidate_beam_support(secondary_deg, evidence);
        let strong_secondary = secondary_support > (primary_support * 1.15).max(0.12);
        let recovering_secondary =
            primary_support < 0.08 && secondary_support > primary_support + 0.04;
        if strong_secondary || recovering_secondary {
            chosen_center = secondary_deg;
            chosen_support = secondary_support;
            chosen_mean = secondary_mean;
        }
    }

    if chosen_support > 0.02 {
        let center_weight = estimate.confidence.max(0.08) * (0.9 - 0.5 * chosen_support);
        estimate.raw_deg = blend_direction_angles(chosen_center, chosen_mean, center_weight);
        estimate.confidence =
            (estimate.confidence * (0.88 + 0.22 * chosen_support)).clamp(0.0, 1.0);
    }
    estimate.beam_score = chosen_support;
    estimate
}

fn speech_priority_from_frame(
    scores: &[f32],
    custom_views: &[CustomHeadView<'_>],
) -> f32 {
    let speech_score = scores.first().copied().unwrap_or(0.0).clamp(0.0, 1.0);
    let scream_score = scores.get(418).copied().unwrap_or(0.0).clamp(0.0, 1.0);
    let mut custom_score = 0.0f32;
    for view in custom_views {
        let weight = custom_head_direction_weight(view.label);
        custom_score = custom_score.max(view.score.clamp(0.0, 1.0) * weight);
    }
    speech_score.max(0.85 * scream_score).max(custom_score)
}

fn join_label_scores(
    classifier: &Classifier,
    labels: &[(usize, f32)],
) -> String {
    let mut out = String::new();
    for (idx, (class_id, score)) in labels.iter().enumerate() {
        if idx > 0 {
            out.push('|');
        }
        out.push_str(classifier.class_name(*class_id));
        out.push(':');
        out.push_str(&format!("{score:.3}"));
    }
    out
}

fn join_suppressed_label_scores(
    classifier: &Classifier,
    raw_labels: &[(usize, f32)],
    shown_labels: &[(usize, f32)],
) -> String {
    let mut out = String::new();
    for (idx, (class_id, score)) in raw_labels
        .iter()
        .filter(|(class_id, _)| {
            !shown_labels
                .iter()
                .any(|(shown_id, _)| shown_id == class_id)
        })
        .enumerate()
    {
        if idx > 0 {
            out.push('|');
        }
        out.push_str(classifier.class_name(*class_id));
        out.push(':');
        out.push_str(&format!("{score:.3}"));
    }
    out
}

fn join_target_scores(classifier: &Classifier, targets: &[(usize, f32)]) -> String {
    let mut out = String::new();
    for (idx, (class_id, score)) in targets.iter().enumerate() {
        if idx > 0 {
            out.push('|');
        }
        out.push_str(classifier.target_label(*class_id));
        out.push(':');
        out.push_str(&format!("{score:.3}"));
    }
    out
}

fn join_custom_views(custom_views: &[CustomHeadView<'_>]) -> String {
    let mut out = String::new();
    for (idx, view) in custom_views.iter().enumerate() {
        if idx > 0 {
            out.push('|');
        }
        out.push_str(view.label);
        out.push(':');
        out.push_str(&format!("{:.3}", view.score));
        if view.active {
            out.push_str(":active");
        }
    }
    out
}

fn should_trigger_incident(
    decision: DoaFrameDecision,
    prev_status: Option<DoaDecisionStatus>,
    speech_priority: f32,
    prev_speech_priority: f32,
) -> Option<(&'static str, &'static str)> {
    let speech_onset = speech_priority >= 0.55 && prev_speech_priority < 0.35;
    let strong_disagreement = decision
        .geometry_pull_deg
        .is_some_and(|pull| pull >= 18.0 && decision.beam_score >= 0.14);
    let stale_transition =
        !matches!(prev_status, Some(DoaDecisionStatus::Stale)) && decision.status == DoaDecisionStatus::Stale;

    if speech_onset {
        return Some(("speech_onset", "speech_like_onset"));
    }
    if strong_disagreement {
        return Some(("doa_disagreement", "geometry_vs_beam_disagreement"));
    }
    if stale_transition {
        return Some(("doa_stale", "fresh_to_stale_transition"));
    }
    None
}

#[derive(Clone, Debug, Serialize)]
struct DoaReplayScoreSummary {
    total_frames: usize,
    output_frames: usize,
    accepted_frames: usize,
    held_frames: usize,
    stale_frames: usize,
    suppressed_frames: usize,
    speech_like_frames: usize,
    speech_like_onsets: usize,
    speech_onset_resolved: usize,
    mean_abs_error_deg: Option<f32>,
    p50_abs_error_deg: Option<f32>,
    p90_abs_error_deg: Option<f32>,
    speech_weighted_mean_abs_error_deg: Option<f32>,
    mean_geometry_pull_deg: Option<f32>,
    mean_jitter_deg: Option<f32>,
    mean_onset_resolution_frames: Option<f32>,
    known_angle_deg: Option<f32>,
}

struct DoaReplayScorer {
    known_angle_deg: Option<f32>,
    total_frames: usize,
    output_frames: usize,
    accepted_frames: usize,
    held_frames: usize,
    stale_frames: usize,
    suppressed_frames: usize,
    speech_like_frames: usize,
    speech_like_onsets: usize,
    speech_onset_resolved: usize,
    errors_deg: Vec<f32>,
    weighted_error_sum: f32,
    weighted_error_weight: f32,
    geometry_pull_sum: f32,
    geometry_pull_count: usize,
    jitter_sum: f32,
    jitter_count: usize,
    onset_resolution_sum: usize,
    prev_output_deg: Option<f32>,
    prev_speech_priority: f32,
    pending_speech_onset_age: Option<usize>,
}

impl DoaReplayScorer {
    fn new(known_angle_deg: Option<f32>) -> Self {
        Self {
            known_angle_deg,
            total_frames: 0,
            output_frames: 0,
            accepted_frames: 0,
            held_frames: 0,
            stale_frames: 0,
            suppressed_frames: 0,
            speech_like_frames: 0,
            speech_like_onsets: 0,
            speech_onset_resolved: 0,
            errors_deg: Vec::new(),
            weighted_error_sum: 0.0,
            weighted_error_weight: 0.0,
            geometry_pull_sum: 0.0,
            geometry_pull_count: 0,
            jitter_sum: 0.0,
            jitter_count: 0,
            onset_resolution_sum: 0,
            prev_output_deg: None,
            prev_speech_priority: 0.0,
            pending_speech_onset_age: None,
        }
    }

    fn update(&mut self, decision: DoaFrameDecision, speech_priority: f32) {
        self.total_frames = self.total_frames.saturating_add(1);
        match decision.status {
            DoaDecisionStatus::Accepted => self.accepted_frames += 1,
            DoaDecisionStatus::Held => self.held_frames += 1,
            DoaDecisionStatus::Stale => self.stale_frames += 1,
            DoaDecisionStatus::Suppressed => self.suppressed_frames += 1,
        }

        if speech_priority >= 0.55 {
            self.speech_like_frames += 1;
        }
        if speech_priority >= 0.55 && self.prev_speech_priority < 0.35 {
            self.speech_like_onsets += 1;
            self.pending_speech_onset_age = Some(0);
        }
        if let Some(age) = self.pending_speech_onset_age.as_mut() {
            if decision.status == DoaDecisionStatus::Accepted && decision.output_deg.is_some() {
                self.speech_onset_resolved += 1;
                self.onset_resolution_sum += *age;
                self.pending_speech_onset_age = None;
            } else {
                *age += 1;
                if *age > 24 {
                    self.pending_speech_onset_age = None;
                }
            }
        }

        if let Some(output_deg) = decision.output_deg {
            self.output_frames += 1;
            if let Some(prev) = self.prev_output_deg {
                self.jitter_sum += angle_distance_deg(output_deg, prev);
                self.jitter_count += 1;
            }
            self.prev_output_deg = Some(output_deg);
            if let Some(known_angle_deg) = self.known_angle_deg {
                let abs_err = angle_distance_deg(output_deg, known_angle_deg);
                self.errors_deg.push(abs_err);
                let weight = 0.25 + 0.75 * speech_priority.clamp(0.0, 1.0);
                self.weighted_error_sum += abs_err * weight;
                self.weighted_error_weight += weight;
            }
        }

        if let Some(pull) = decision.geometry_pull_deg {
            self.geometry_pull_sum += pull;
            self.geometry_pull_count += 1;
        }

        self.prev_speech_priority = speech_priority;
    }

    fn finalize(&self) -> DoaReplayScoreSummary {
        let mut errors = self.errors_deg.clone();
        errors.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        DoaReplayScoreSummary {
            total_frames: self.total_frames,
            output_frames: self.output_frames,
            accepted_frames: self.accepted_frames,
            held_frames: self.held_frames,
            stale_frames: self.stale_frames,
            suppressed_frames: self.suppressed_frames,
            speech_like_frames: self.speech_like_frames,
            speech_like_onsets: self.speech_like_onsets,
            speech_onset_resolved: self.speech_onset_resolved,
            mean_abs_error_deg: mean_of(&errors),
            p50_abs_error_deg: percentile_sorted(&errors, 0.50),
            p90_abs_error_deg: percentile_sorted(&errors, 0.90),
            speech_weighted_mean_abs_error_deg: if self.weighted_error_weight > 0.0 {
                Some(self.weighted_error_sum / self.weighted_error_weight)
            } else {
                None
            },
            mean_geometry_pull_deg: ratio(self.geometry_pull_sum, self.geometry_pull_count),
            mean_jitter_deg: ratio(self.jitter_sum, self.jitter_count),
            mean_onset_resolution_frames: ratio(
                self.onset_resolution_sum as f32,
                self.speech_onset_resolved,
            ),
            known_angle_deg: self.known_angle_deg,
        }
    }
}

fn mean_of(values: &[f32]) -> Option<f32> {
    if values.is_empty() {
        None
    } else {
        Some(values.iter().copied().sum::<f32>() / values.len() as f32)
    }
}

fn ratio(sum: f32, count: usize) -> Option<f32> {
    if count == 0 {
        None
    } else {
        Some(sum / count as f32)
    }
}

fn percentile_sorted(values: &[f32], q: f32) -> Option<f32> {
    if values.is_empty() {
        return None;
    }
    let q = q.clamp(0.0, 1.0);
    let idx = ((values.len() - 1) as f32 * q).round() as usize;
    values.get(idx).copied()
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
    mut recorder: Option<&mut CaptureRecorder>,
    mut incident_manager: Option<&mut IncidentCaptureManager>,
) -> bool {
    let mut received_any = false;
    while let Some(chunk) = capture.buffer_queue.pop() {
        if let Some(recorder) = recorder.as_mut() {
            recorder.record_mono_chunk(&chunk);
        }
        if let Some(manager) = incident_manager.as_mut() {
            if let Err(err) = manager.observe_mono_chunk(&chunk) {
                eprintln!("Incident capture mono observe error: {}", err);
            }
        }
        audio_ring.push_slice(&chunk);
        capture.recycle_mono_chunk(chunk);
        received_any = true;
    }

    if let (Some(q), Some(ring)) = (capture.interleaved_queue.as_ref(), spatial_ring.as_mut()) {
        while let Some(chunk) = q.pop() {
            if let Some(recorder) = recorder.as_mut() {
                recorder.record_interleaved_chunk(&chunk);
            }
            if let Some(manager) = incident_manager.as_mut() {
                if let Err(err) = manager.observe_interleaved_chunk(&chunk) {
                    eprintln!("Incident capture spatial observe error: {}", err);
                }
            }
            ring.push_interleaved(&chunk);
            capture.recycle_interleaved_chunk(chunk);
            received_any = true;
        }
    }

    received_any
}

fn channel_mode_name(mode: ChannelMode) -> &'static str {
    match mode {
        ChannelMode::First => "first",
        ChannelMode::Average => "average",
        ChannelMode::Auto => "auto",
        ChannelMode::Select(_) => "select",
    }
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
        let got_any =
            drain_capture_queues(capture, audio_ring, spatial_ring.as_deref_mut(), None, None);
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
    if args.replay_capture.is_some() && args.capture_prefix.is_some() {
        anyhow::bail!("--replay-capture and --capture-prefix cannot be used together");
    }
    if !args.capture_sec.is_finite() || args.capture_sec <= 0.0 {
        anyhow::bail!("--capture-sec must be finite and > 0.0, got {}", args.capture_sec);
    }
    if let Some(value) = args.capture_known_angle_deg {
        if !value.is_finite() {
            anyhow::bail!("--capture-known-angle-deg must be finite, got {}", value);
        }
    }
    if !args.incident_preroll_sec.is_finite() || args.incident_preroll_sec < 0.0 {
        anyhow::bail!(
            "--incident-preroll-sec must be finite and >= 0.0, got {}",
            args.incident_preroll_sec
        );
    }
    if args.incident_preroll_sec > 30.0 {
        eprintln!(
            "⚠ --incident-preroll-sec={:.1} is large. Estimated preroll memory with 16ch@48kHz: ~{:.0}MB. Consider reducing.",
            args.incident_preroll_sec,
            args.incident_preroll_sec * 48000.0 * 16.0 * 4.0 / 1_048_576.0
        );
    }
    if !args.incident_postroll_sec.is_finite() || args.incident_postroll_sec <= 0.0 {
        anyhow::bail!(
            "--incident-postroll-sec must be finite and > 0.0, got {}",
            args.incident_postroll_sec
        );
    }
    if !args.incident_cooldown_sec.is_finite() || args.incident_cooldown_sec < 0.0 {
        anyhow::bail!(
            "--incident-cooldown-sec must be finite and >= 0.0, got {}",
            args.incident_cooldown_sec
        );
    }
    if let Some(value) = args.replay_known_angle_deg {
        if !value.is_finite() {
            anyhow::bail!("--replay-known-angle-deg must be finite, got {}", value);
        }
    }
    if matches!(args.adaptive_detection_profile, ToggleArg::On) {
        eprintln!(
            "⚠ --adaptive-detection-profile is reserved and currently ignored; use explicit --detection-profile or --hop-sec/--smooth-window tuning instead."
        );
    }
    if args.capture_prefix.is_none()
        && (args.capture_label.is_some()
            || args.capture_notes.is_some()
            || args.capture_known_angle_deg.is_some())
    {
        eprintln!(
            "⚠ --capture-label/--capture-notes/--capture-known-angle-deg currently apply only to --capture-prefix sessions."
        );
    }

    if let Some(value) = args.smooth_window {
        if value == 0 {
            anyhow::bail!("--smooth-window must be >= 1");
        }
    }
    if let Some(value) = args.idle_hop_multiplier {
        if value == 0 {
            anyhow::bail!("--idle-hop-multiplier must be >= 1");
        }
    }
    if let Some(value) = args.idle_onset_rms_ratio {
        if !value.is_finite() || value <= 0.0 {
            anyhow::bail!(
                "--idle-onset-rms-ratio must be finite and > 0.0, got {}",
                value
            );
        }
    }
    if let Some(value) = args.noise_alpha {
        if !value.is_finite() || !(0.0..1.0).contains(&value) {
            anyhow::bail!(
                "--noise-alpha must be finite and within [0, 1), got {}",
                value
            );
        }
    }
    if let Some(value) = args.noise_reduction {
        if !value.is_finite() || value < 0.0 {
            anyhow::bail!("--noise-reduction must be finite and >= 0.0, got {}", value);
        }
    }
    if let Some(value) = args.noise_update_rms {
        if !value.is_finite() || value < 0.0 {
            anyhow::bail!(
                "--noise-update-rms must be finite and >= 0.0, got {}",
                value
            );
        }
    }
    if let Some(value) = args.hop_sec {
        if !value.is_finite() || value <= 0.0 {
            anyhow::bail!("--hop-sec must be finite and > 0.0, got {}", value);
        }
    }

    let detection_tuning = resolve_detection_tuning(
        args.detection_profile,
        args.hop_sec,
        args.smooth_window,
        args.idle_hop_multiplier,
        args.idle_onset_rms_ratio,
        args.idle_active_hold_frames,
    );
    let audio_tuning = resolve_audio_tuning(
        args.audio_profile,
        args.noise_alpha,
        args.noise_reduction,
        args.noise_update_rms,
    );
    if !detection_tuning.hop_sec.is_finite() || detection_tuning.hop_sec <= 0.0 {
        anyhow::bail!(
            "Resolved hop_sec must be finite and > 0.0, got {}",
            detection_tuning.hop_sec
        );
    }
    if detection_tuning.smooth_window == 0 {
        anyhow::bail!("Resolved smooth_window must be >= 1");
    }
    if !audio_tuning.noise_alpha.is_finite() || !(0.0..1.0).contains(&audio_tuning.noise_alpha) {
        anyhow::bail!(
            "Resolved noise_alpha must be finite and within [0, 1), got {}",
            audio_tuning.noise_alpha
        );
    }
    if !audio_tuning.noise_reduction.is_finite() || audio_tuning.noise_reduction < 0.0 {
        anyhow::bail!(
            "Resolved noise_reduction must be finite and >= 0.0, got {}",
            audio_tuning.noise_reduction
        );
    }
    if !audio_tuning.noise_update_rms.is_finite() || audio_tuning.noise_update_rms < 0.0 {
        anyhow::bail!(
            "Resolved noise_update_rms must be finite and >= 0.0, got {}",
            audio_tuning.noise_update_rms
        );
    }
    let adaptive_idle_config = AdaptiveIdleConfig {
        hop_multiplier: detection_tuning.idle_hop_multiplier,
        onset_rms_ratio: detection_tuning.idle_onset_rms_ratio,
        active_hold_frames: detection_tuning.idle_active_hold_frames,
    }
    .sanitized();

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
                        smoother: MovingAverage::new(detection_tuning.smooth_window),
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
    if args.input_gain > 100.0 {
        anyhow::bail!(
            "--input-gain must be <= 100.0 to prevent NaN propagation, got {}",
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
    if let Some(value) = args.doa_gcc_min_hz {
        if !value.is_finite() || value < 0.0 {
            anyhow::bail!("--doa-gcc-min-hz must be finite and >= 0.0, got {}", value);
        }
    }
    if let Some(value) = args.doa_gcc_max_hz {
        if !value.is_finite() || value < 0.0 {
            anyhow::bail!("--doa-gcc-max-hz must be finite and >= 0.0, got {}", value);
        }
    }
    if let Some(value) = args.doa_inlier_threshold_samples {
        if !value.is_finite() || value <= 0.0 {
            anyhow::bail!(
                "--doa-inlier-threshold-samples must be finite and > 0.0, got {}",
                value
            );
        }
    }
    if let Some(value) = args.doa_robust_err_scale_samples {
        if !value.is_finite() || value <= 0.0 {
            anyhow::bail!(
                "--doa-robust-err-scale-samples must be finite and > 0.0, got {}",
                value
            );
        }
    }
    if let Some(value) = args.doa_band_count {
        if value == 0 {
            anyhow::bail!("--doa-band-count must be >= 1");
        }
    }
    if let Some(value) = args.doa_jump_guard_deg {
        if !value.is_finite() || value <= 0.0 {
            anyhow::bail!(
                "--doa-jump-guard-deg must be finite and > 0.0, got {}",
                value
            );
        }
    }
    if let Some(value) = args.doa_jump_confirm_frames {
        if value == 0 {
            anyhow::bail!("--doa-jump-confirm-frames must be >= 1");
        }
    }
    if let Some(value) = args.doa_onset_rms_ratio {
        if !value.is_finite() {
            anyhow::bail!("--doa-onset-rms-ratio must be finite, got {}", value);
        }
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
    let prefer_uma16 = args.replay_capture.is_none()
        && args.input_device.is_none()
        && (want_spatial
            || matches!(
                args.mic_preset,
                MicPresetArg::Uma16 | MicPresetArg::Uma16Mirrored
            ));

    let (capture, mut replay_capture, device_rate, channels, available_spatial_channels, device_name) =
        if let Some(path) = args.replay_capture.as_deref() {
            if args.input_device.is_some() {
                eprintln!("⚠ --input-device ignored because --replay-capture is active.");
            }
            let replay = ReplayCapture::from_manifest(path)?;
            let replay_rate = replay.sample_rate();
            let replay_spatial_channels = replay.spatial_channels();
            let replay_name = replay.device_name().to_string();
            println!("Replay capture: {}", path);
            println!(
                "Replay source: {} | sample_rate={}Hz | spatial_channels={}",
                replay_name,
                replay_rate,
                replay_spatial_channels
            );
            if replay.label().is_some() || replay.known_angle_deg().is_some() {
                println!(
                    "Replay annotation: label={} known_angle_deg={}",
                    replay.label().unwrap_or("-"),
                    replay
                        .known_angle_deg()
                        .map(|value| format!("{value:.1}"))
                        .unwrap_or_else(|| "-".to_string())
                );
            }
            (
                None,
                Some(replay),
                replay_rate,
                1u16,
                replay_spatial_channels,
                format!("replay:{}", replay_name),
            )
        } else {
            // Initialize audio. If spatial is requested, also enable interleaved capture.
            let capture = AudioCapture::with_device_and_channel_mode_and_interleaved_prefer_and_gain_with_capacities(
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
            let device_name = capture.device_name.clone();
            (
                Some(capture),
                None,
                device_rate,
                channels,
                available_spatial_channels,
                device_name,
            )
        };
    let spatial_channels = resolve_spatial_channels(
        args.spatial_channels,
        available_spatial_channels,
        strict_startup,
    )?;
    let spatial_enabled =
        want_spatial
            && spatial_channels >= 2
            && (capture
                .as_ref()
                .and_then(|c| c.interleaved_queue.as_ref())
                .is_some()
                || replay_capture
                    .as_ref()
                    .is_some_and(|replay| replay.spatial_channels() >= 2));
    let resolved_doa_sector = match args.doa_sector {
        DoaSectorArg::Full => DoaSector::Full,
        DoaSectorArg::Front => DoaSector::Front,
    };
    let spatial_doa_config = resolve_spatial_doa_config(
        args.doa_room_profile,
        args.doa_lag_mode,
        args.doa_gcc_min_hz,
        args.doa_gcc_max_hz,
        args.doa_robust_err_scale_samples,
        args.doa_inlier_threshold_samples,
        args.doa_band_voting,
        args.doa_band_count,
    );
    let doa_tracker_config = resolve_doa_tracker_config(
        args.doa_room_profile,
        args.doa_jump_guard_deg,
        args.doa_jump_confirm_frames,
        args.doa_onset_rms_ratio,
    );
    let resolved_doa_lag_mode = match spatial_doa_config.lag_mode {
        TdoaLagMode::XCorr => DoaLagModeArg::XCorr,
        TdoaLagMode::GccPhat => DoaLagModeArg::GccPhat,
    };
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
        audio_tuning.noise_alpha,
        audio_tuning.noise_reduction,
        audio_tuning.noise_update_rms,
    );
    let classifier = Classifier::new(&args.class_map)?;
    let mut smoother = MovingAverage::new(detection_tuning.smooth_window);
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
    let spatial_calibration = if spatial_enabled {
        match args.spatial_calibration.as_deref() {
            Some(path) => {
                let artifact = SpatialCalibrationArtifact::load(path)?;
                if artifact.channels != spatial_channels {
                    anyhow::bail!(
                        "Calibration {} expects {} channels, but runtime resolved {} spatial channels",
                        path,
                        artifact.channels,
                        spatial_channels
                    );
                }
                if artifact.sample_rate != device_rate {
                    anyhow::bail!(
                        "Calibration {} expects sample_rate {}Hz, but runtime source is {}Hz",
                        path,
                        artifact.sample_rate,
                        device_rate
                    );
                }
                Some(artifact)
            }
            None => None,
        }
    } else {
        None
    };
    let mut spatial = if spatial_enabled {
        println!(
            "Mic preset: {:?} (device: {})",
            resolved_mic_preset, device_name
        );
        println!("DoA sector: {}", resolved_doa_sector.cli_name());
        println!("DoA room profile: {}", args.doa_room_profile.cli_name());
        if let Some(calibration) = spatial_calibration.as_ref() {
            println!(
                "Spatial calibration: loaded (reference_ch={}, channels={})",
                calibration.reference_channel, calibration.channels
            );
        }
        println!(
            "DoA backend: {} | gcc_band={:.0}-{:.0}Hz | inlier_thr={:.2} samples | robust_scale={:.2} | band_voting={}x",
            resolved_doa_lag_mode.cli_name(),
            spatial_doa_config.gcc_phat_min_hz,
            spatial_doa_config.gcc_phat_max_hz,
            spatial_doa_config.pair_inlier_threshold_samples,
            spatial_doa_config.robust_err_scale_samples,
            if spatial_doa_config.band_voting_enabled {
                spatial_doa_config.band_count
            } else {
                1
            }
        );
        SpatialFilterScaffold::from_preset_with_doa_config(
            args.num_beams,
            device_rate,
            spatial_channels,
            resolved_mic_preset,
            LINEAR2_DEFAULT_SPACING_M,
            resolved_doa_sector,
            spatial_doa_config,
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
                args.doa_room_profile,
                resolved_doa_lag_mode,
                resolved_mic_preset,
                resolved_doa_sector,
            )?),
            None => None,
        }
    } else {
        None
    };
    let mut recognition_log = match args.recognition_log_file.as_deref() {
        Some(path) => Some(RecognitionLogWriter::new(path)?),
        None => None,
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
    let mut replay_mono_chunk: Vec<f32> = Vec::with_capacity(device_chunk.max(1));
    let mut replay_interleaved_chunk: Vec<f32> =
        Vec::with_capacity(device_chunk * spatial_channels.max(1));
    let mut planar_channels: Vec<f32> = Vec::with_capacity(device_chunk * spatial_channels.max(1));
    let mut calibrated_planar_channels: Vec<f32> =
        Vec::with_capacity(device_chunk * spatial_channels.max(1));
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
    let mut beam_steer_degs: Vec<Option<f32>> =
        Vec::with_capacity(spatial.effective_beams().max(1));
    let mut beam_direction_evidence: Vec<BeamDirectionEvidence> =
        Vec::with_capacity(spatial.effective_beams().max(1));
    let mut capture_recorder = if args.replay_capture.is_none() {
        args.capture_prefix.as_ref().map(|prefix| {
            let mut recorder = CaptureRecorder::new(
                prefix,
                args.capture_sec,
                device_rate,
                if spatial_enabled { spatial_channels } else { 0 },
                device_name.clone(),
                channel_mode_name(channel_mode),
            );
            recorder.set_metadata(
                args.capture_label.clone(),
                None,
                args.capture_notes.clone(),
                args.capture_known_angle_deg,
            );
            recorder
        })
    } else {
        None
    };
    let incident_capture_enabled =
        matches!(args.incident_capture, ToggleArg::On) && args.replay_capture.is_none();
    if matches!(args.incident_capture, ToggleArg::On) && args.replay_capture.is_some() {
        eprintln!("⚠ Incident capture is ignored during replay runs.");
    }
    let mut incident_capture = if incident_capture_enabled {
        Some(IncidentCaptureManager::new(
            &args.incident_capture_dir,
            args.incident_preroll_sec,
            args.incident_postroll_sec,
            args.incident_cooldown_sec,
            device_rate,
            if spatial_enabled { spatial_channels } else { 0 },
            device_name.clone(),
            channel_mode_name(channel_mode),
        ))
    } else {
        None
    };
    let replay_known_angle_deg = args.replay_known_angle_deg.or_else(|| {
        replay_capture
            .as_ref()
            .and_then(ReplayCapture::known_angle_deg)
    });
    let mut replay_scorer = if replay_known_angle_deg.is_some() || args.replay_score_file.is_some()
    {
        Some(DoaReplayScorer::new(replay_known_angle_deg))
    } else {
        None
    };
    let mut prev_incident_status: Option<DoaDecisionStatus> = None;
    let mut prev_incident_speech_priority = 0.0f32;
    let current_detection_profile = args.detection_profile;
    let current_detection_tuning = detection_tuning;

    let hop_sec = current_detection_tuning.hop_sec.clamp(0.05, CHUNK_DURATION_SEC);
    println!(
        "Inference hop: {:.2}s (patch {:.2}s), beams: {} (effective: {})",
        hop_sec,
        CHUNK_DURATION_SEC,
        spatial.num_beams(),
        spatial.effective_beams()
    );
    println!(
        "Detection profile: {} | smooth_window={} | idle_hop_multiplier={} | idle_onset_rms_ratio={:.2} | idle_hold_frames={}",
        current_detection_profile.cli_name(),
        current_detection_tuning.smooth_window,
        adaptive_idle_config.hop_multiplier,
        adaptive_idle_config.onset_rms_ratio,
        adaptive_idle_config.active_hold_frames
    );
    println!(
        "Audio profile: {} | noise_alpha={:.3} | noise_reduction={:.3} | noise_update_rms={:.3}",
        args.audio_profile.cli_name(),
        audio_tuning.noise_alpha,
        audio_tuning.noise_reduction,
        audio_tuning.noise_update_rms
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
        "Startup summary: backend={} profile={:?} device='{}' capture={}ch@{}Hz spatial(requested/resolved)={}/{} strict_startup={} input_gain={:.2} queue_cap={} pool_cap={} fallback_threshold={} beam_fusion={:?} beam_batch={:?} pipeline={} detection_profile={} audio_profile={} hop_sec={:.2} smooth_window={} idle_hop_multiplier={} custom_head_threshold_source={:?} custom_head_calibration={:?} doa_sector={} doa_room_profile={} doa_lag_mode={} doa_min_rms={:.4} doa_min_confidence={:.2} doa_hold_frames={} doa_min_pairs={} sim_fft_delay_ms={:.2} sim_inference_delay_ms={:.2}",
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
        args.detection_profile.cli_name(),
        args.audio_profile.cli_name(),
        hop_sec,
        detection_tuning.smooth_window,
        adaptive_idle_config.hop_multiplier,
        args.custom_head_threshold_source,
        args.custom_head_calibration,
        resolved_doa_sector.cli_name(),
        args.doa_room_profile.cli_name(),
        resolved_doa_lag_mode.cli_name(),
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
    if let Some(path) = args.recognition_log_file.as_deref() {
        println!("Recognition CSV logging: {}", path);
    }
    if spatial_enabled {
        if let Some(path) = args.doa_log_file.as_deref() {
            println!("DoA CSV logging: {}", path);
        }
        println!(
            "DoA temporal guard: jump_guard={:.1}deg confirm_frames={} onset_rms_ratio={:.2}",
            doa_tracker_config.jump_guard_deg,
            doa_tracker_config.jump_confirm_frames,
            doa_tracker_config.onset_rms_ratio
        );
    }
    if let Some(recorder) = capture_recorder.as_ref() {
        println!(
            "Capture recorder: armed for {:.2}s -> target_frames={} prefix={}",
            args.capture_sec,
            recorder.target_frames(),
            args.capture_prefix.as_deref().unwrap_or_default()
        );
        if args.capture_label.is_some()
            || args.capture_notes.is_some()
            || args.capture_known_angle_deg.is_some()
        {
            println!(
                "Capture annotation: label={} known_angle_deg={} notes={}",
                args.capture_label.as_deref().unwrap_or("-"),
                args.capture_known_angle_deg
                    .map(|value| format!("{value:.1}"))
                    .unwrap_or_else(|| "-".to_string()),
                args.capture_notes.as_deref().unwrap_or("-")
            );
        }
    }
    if incident_capture_enabled {
        println!(
            "Incident capture: dir={} preroll={:.1}s postroll={:.1}s cooldown={:.1}s",
            args.incident_capture_dir,
            args.incident_preroll_sec,
            args.incident_postroll_sec,
            args.incident_cooldown_sec
        );
    }
    if replay_scorer.is_some() {
        println!(
            "Replay scoring: known_angle={} output={}",
            replay_known_angle_deg
                .map(|v| format!("{v:.1}deg"))
                .unwrap_or_else(|| "none".to_string()),
            args.replay_score_file
                .as_deref()
                .unwrap_or("(print summary only)")
        );
    }

    if let Some(capture) = capture.as_ref() {
        let startup_rms = run_startup_silence_check(
            capture,
            &mut audio_ring,
            spatial_ring.as_mut(),
            args.startup_silence_sec,
            args.startup_silence_rms,
            strict_startup,
        )?;
        if let Some(rms) = startup_rms {
            println!("Startup audio RMS: {:.6}", rms);
        }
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
    let adaptive_idle_enabled = !spatial_enabled
        && matches!(&model, ModelRuntime::Onnx(_))
        && adaptive_idle_config.hop_multiplier > 1;
    println!(
        "Runtime modes: beam_batch_active={} mono_pipeline_active={} adaptive_idle_active={} sim_fft_delay_ms={:.2} sim_inference_delay_ms={:.2}",
        beam_batch_enabled,
        mono_pipeline.is_some(),
        adaptive_idle_enabled,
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
    let mut mono_pipeline_stale_results = 0u64;
    let mut adaptive_idle_skips = 0u64;
    let mut beam_batch_disable_logged = false;
    #[allow(unused_mut, unused_variables)]
    let mut consecutive_rknn_failures = 0u32;
    let mut last_inference_error_log = Instant::now() - Duration::from_secs(60);
    let mut last_pipeline_stale_log = Instant::now() - Duration::from_secs(60);
    let mut last_successful_inference = Instant::now();
    let mut last_pipeline_result_frame_id: Option<u64> = None;
    let mut missing_embeddings_once = false;
    let mut doa_tracker = DoaTracker::with_config(
        args.doa_smooth_alpha,
        args.doa_hold_frames,
        doa_tracker_config,
    );
    let mut adaptive_idle = AdaptiveIdleController::new(adaptive_idle_config);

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
        let received_any = if let Some(capture) = capture.as_ref() {
            drain_capture_queues(
                capture,
                &mut audio_ring,
                spatial_ring.as_mut(),
                capture_recorder.as_mut(),
                incident_capture.as_mut(),
            )
        } else if let Some(replay) = replay_capture.as_mut() {
            let fed = replay.feed_next(
                device_chunk,
                &mut replay_mono_chunk,
                &mut replay_interleaved_chunk,
            );
            if fed {
                audio_ring.push_slice(&replay_mono_chunk);
                if let Some(ring) = spatial_ring.as_mut() {
                    if !replay_interleaved_chunk.is_empty() {
                        ring.push_interleaved(&replay_interleaved_chunk);
                    }
                }
            }
            fed
        } else {
            false
        };
        if received_any {
            last_audio_rx = Instant::now();
        }
        if capture_recorder.as_ref().is_some_and(CaptureRecorder::is_complete) {
            if let Some(recorder) = capture_recorder.as_mut() {
                let manifest = recorder.finalize()?;
                println!("Capture saved: {}", manifest.display());
            }
            capture_recorder = None;
        }
        if let Some(manager) = incident_capture.as_mut() {
            for manifest in manager.take_completed_manifests() {
                println!("Incident capture saved: {}", manifest.display());
            }
        }
        let now = Instant::now();
        let available = audio_ring.len();
        if replay_capture
            .as_ref()
            .is_some_and(ReplayCapture::is_exhausted)
            && available < device_chunk
        {
            break;
        }

        if now.duration_since(last_runtime_stats_log) >= Duration::from_secs(5) {
            let (dropped_mono, dropped_interleaved) = if let Some(capture) = capture.as_ref() {
                (
                    capture.take_dropped_mono_samples(),
                    capture.take_dropped_interleaved_samples(),
                )
            } else {
                (0, 0)
            };
            if dropped_mono > 0
                || dropped_interleaved > 0
                || onnx_inference_failures > 0
                || rknn_inference_failures > 0
                || backend_fallbacks > 0
                || mono_pipeline_submit_drops > 0
                || mono_pipeline_invalid_results > 0
                || mono_pipeline_stale_results > 0
                || adaptive_idle_skips > 0
            {
                eprintln!(
                    "Runtime stats: dropped_mono={} dropped_interleaved={} onnx_failures={} rknn_failures={} fallbacks={} pipeline_submit_drops={} pipeline_invalid_results={} pipeline_stale_results={} adaptive_idle_skips={} last_success_age={:.1}s",
                    dropped_mono,
                    dropped_interleaved,
                    onnx_inference_failures,
                    rknn_inference_failures,
                    backend_fallbacks,
                    mono_pipeline_submit_drops,
                    mono_pipeline_invalid_results,
                    mono_pipeline_stale_results,
                    adaptive_idle_skips,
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
            frame_counter = frame_counter.saturating_add(1);
            let frame_start = now;
            let frame_timestamp_ms = frame_start.duration_since(run_start).as_millis();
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
                next_process += chunk_duration;
                while next_process <= now {
                    next_process += chunk_duration;
                }
                continue;
            }

            if rms >= min_rms {
                if adaptive_idle_enabled && adaptive_idle.should_skip(rms) {
                    adaptive_idle_skips = adaptive_idle_skips.saturating_add(1);
                    write_recognition_log_if_enabled(
                        recognition_log.as_mut(),
                        frame_timestamp_ms,
                        rms,
                        RecognitionFrameStatus::SkippedIdle,
                        RecognitionFrameReason::AdaptiveIdle,
                        current_detection_profile,
                        None,
                        None,
                        "",
                        "",
                        "",
                        "",
                    );
                    // Keep DoA tracker's RMS history current even during idle skips,
                    // so the onset-jump detector doesn't see a stale ratio on resume.
                    doa_tracker.prev_rms = Some(rms);
                    next_process += chunk_duration;
                    while next_process <= now {
                        next_process += chunk_duration;
                    }
                    continue;
                }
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
                beam_direction_evidence.clear();
                beam_steer_degs.clear();
                let mut ok_beams = 0usize;
                let mut doa_estimate: Option<DoaEstimate> = None;
                let mut used_pipeline_mono = false;
                #[allow(unused_mut)]
                let mut fallback_requested = false;
                let mut inference_activity = false;
                let mut frame_speech_priority = 0.0f32;

                let mut total_fft_time = Duration::default();
                let mut total_inference_time = Duration::default();

                {
                    let mut fuse_prediction =
                        |steer_deg: Option<f32>, scores: &[f32], embeddings: Option<&[f32]>| {
                        last_successful_inference = Instant::now();
                        fuse_scores_one_beam(
                            args.beam_fusion,
                            &mut fused_scores,
                            &mut fused_scores_second,
                            scores,
                        );

                        let mut beam_speech_custom = 0.0f32;
                        let mut beam_any_custom = 0.0f32;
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
                                                beam_any_custom = beam_any_custom.max(p);
                                                beam_speech_custom = beam_speech_custom.max(
                                                    p * custom_head_direction_weight(
                                                        runtime.head.positive_label(),
                                                    ),
                                                );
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

                        if let Some(steer_deg) = steer_deg {
                            let priority_score =
                                beam_direction_priority(scores, beam_speech_custom, beam_any_custom);
                            if priority_score > 0.0 && priority_score.is_finite() {
                                beam_direction_evidence.push(BeamDirectionEvidence {
                                    steer_deg,
                                    priority_score,
                                });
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
                        let planar_source: &[f32] = if let Some(calibration) = spatial_calibration.as_ref() {
                            calibrated_planar_channels.resize(planar_channels.len(), 0.0);
                            for ch in 0..spatial_channels {
                                let start = ch * device_chunk;
                                let end = start + device_chunk;
                                let gain = calibration
                                    .gain_multipliers
                                    .get(ch)
                                    .copied()
                                    .unwrap_or(1.0);
                                let advance = calibration
                                    .advance_samples
                                    .get(ch)
                                    .copied()
                                    .unwrap_or(0.0);
                                apply_channel_calibration(
                                    &planar_channels[start..end],
                                    &mut calibrated_planar_channels[start..end],
                                    gain,
                                    advance,
                                );
                            }
                            calibrated_planar_channels.as_slice()
                        } else {
                            planar_channels.as_slice()
                        };

                        let mut channel_views: SmallVec<[&[f32]; 16]> = SmallVec::new();
                        for geom_ch in 0..spatial_channels {
                            let audio_ch = spatial_channel_map
                                .get(geom_ch)
                                .copied()
                                .unwrap_or(geom_ch)
                                .min(spatial_channels.saturating_sub(1));
                            channel_views.push(
                                &planar_source
                                    [audio_ch * device_chunk..(audio_ch + 1) * device_chunk],
                            );
                        }

                        let can_batch_spatial = beam_batch_enabled
                            && matches!(&model, ModelRuntime::Onnx(_))
                            && spatial.effective_beams() > 1;
                        if can_batch_spatial {
                            beam_specs_flat.clear();
                            beam_steer_degs.clear();
                            doa_estimate = spatial.process_multichannel(
                                &channel_views,
                                |_beam_id, steer_deg, beam_device| {
                                    beam_steer_degs.push(steer_deg);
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
                                                            let steer_deg = beam_steer_degs
                                                                .get(beam_idx)
                                                                .copied()
                                                                .flatten();
                                                            fuse_prediction(
                                                                steer_deg,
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
                                                    for (beam_idx, scores) in batch_scores
                                                        .chunks_exact(YAMNET_CLASS_COUNT)
                                                        .take(batch_size)
                                                        .enumerate()
                                                    {
                                                        let steer_deg = beam_steer_degs
                                                            .get(beam_idx)
                                                            .copied()
                                                            .flatten();
                                                        fuse_prediction(steer_deg, scores, None);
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
                                    for (beam_idx, spec) in beam_specs_flat
                                        .chunks_exact(spectrogram_len)
                                        .take(batch_size)
                                        .enumerate()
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
                                                                let steer_deg = beam_steer_degs
                                                                    .get(beam_idx)
                                                                    .copied()
                                                                    .flatten();
                                                                fuse_prediction(
                                                                    steer_deg,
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
                                                                let steer_deg = beam_steer_degs
                                                                    .get(beam_idx)
                                                                    .copied()
                                                                    .flatten();
                                                                fuse_prediction(
                                                                    steer_deg,
                                                                    scores,
                                                                    None,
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
                                                }
                                            }
                                            #[cfg(feature = "rknn")]
                                            ModelRuntime::Rknn(rknn_model) => {
                                                match rknn_model.predict(spec) {
                                                    Ok(scores) => {
                                                        if scores.len() == YAMNET_CLASS_COUNT {
                                                            consecutive_rknn_failures = 0;
                                                            let steer_deg = beam_steer_degs
                                                                .get(beam_idx)
                                                                .copied()
                                                                .flatten();
                                                            fuse_prediction(
                                                                steer_deg,
                                                                scores,
                                                                None,
                                                            );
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
                                |_beam_id, steer_deg, beam_device| {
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
                                                                steer_deg,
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
                                                            fuse_prediction(
                                                                steer_deg,
                                                                scores,
                                                                None,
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
                                            }
                                        }
                                        #[cfg(feature = "rknn")]
                                        ModelRuntime::Rknn(rknn_model) => {
                                            match rknn_model.predict(spec) {
                                                Ok(scores) => {
                                                    if scores.len() == YAMNET_CLASS_COUNT {
                                                        consecutive_rknn_failures = 0;
                                                        fuse_prediction(steer_deg, scores, None);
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
                                let stale_pipeline_result = last_pipeline_result_frame_id
                                    .is_some_and(|last| result.frame_id <= last)
                                    || frame_counter.saturating_sub(result.frame_id) > 1;
                                if stale_pipeline_result {
                                    mono_pipeline_stale_results =
                                        mono_pipeline_stale_results.saturating_add(1);
                                    if Instant::now().duration_since(last_pipeline_stale_log)
                                        >= Duration::from_secs(5)
                                    {
                                        eprintln!(
                                            "Pipeline lag warning: dropping stale result frame_id={} current_frame_id={}",
                                            result.frame_id, frame_counter
                                        );
                                        last_pipeline_stale_log = Instant::now();
                                    }
                                } else {
                                    last_pipeline_result_frame_id = Some(result.frame_id);
                                    total_fft_time += result.fft_time;
                                    total_inference_time += result.inference_time;
                                    if result.scores.len() == YAMNET_CLASS_COUNT {
                                        fuse_prediction(
                                            None,
                                            &result.scores,
                                            result.embeddings.as_deref(),
                                        );
                                    } else {
                                        mono_pipeline_invalid_results =
                                            mono_pipeline_invalid_results.saturating_add(1);
                                    }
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
                                                        None,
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
                                                    fuse_prediction(None, scores, None);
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
                                            fuse_prediction(None, scores, None);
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
                                    "Backend fallback failed: could not initialize ONNX ({err}). \
                                     Resetting failure counter and continuing with RKNN."
                                );
                                // Reset counter to avoid re-triggering fallback every single frame.
                                consecutive_rknn_failures = 0;
                            }
                        }
                    }
                }

                if let Some(estimate) = doa_estimate {
                    doa_estimate = Some(refine_doa_with_beam_evidence(
                        estimate,
                        &beam_direction_evidence,
                    ));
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
                        frame_timestamp_ms,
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
                    frame_speech_priority = speech_priority_from_frame(&fused_scores, &custom_views);
                    let has_active_custom = custom_views.iter().any(|view| view.active);
                    let (recognition_status, recognition_reason) = if !targets.is_empty() {
                        (
                            RecognitionFrameStatus::Active,
                            RecognitionFrameReason::TargetsLatched,
                        )
                    } else if has_active_custom {
                        (
                            RecognitionFrameStatus::Active,
                            RecognitionFrameReason::CustomHeadLatched,
                        )
                    } else {
                        (
                            RecognitionFrameStatus::Monitoring,
                            RecognitionFrameReason::MonitoringOnly,
                        )
                    };
                    let shown_labels = join_label_scores(&classifier, &top_k);
                    let suppressed_labels =
                        join_suppressed_label_scores(&classifier, &top_k_raw, &top_k);
                    let target_labels = join_target_scores(&classifier, &targets);
                    let custom_head_labels = join_custom_views(&custom_views);
                    let top1 = top_k_raw.first().map(|(class_id, score)| {
                        (classifier.class_name(*class_id), *score)
                    });
                    write_recognition_log_if_enabled(
                        recognition_log.as_mut(),
                        frame_timestamp_ms,
                        rms,
                        recognition_status,
                        recognition_reason,
                        current_detection_profile,
                        top1.map(|(label, _)| label),
                        top1.map(|(_, score)| score),
                        &shown_labels,
                        &suppressed_labels,
                        &target_labels,
                        &custom_head_labels,
                    );
                    inference_activity =
                        states.iter().copied().any(|active| active) || !custom_views.is_empty();
                    let doa_view = doa_decision.output_deg.map(|output_deg| DoaView {
                        output_deg,
                        status: doa_decision.status.display_name(),
                        confidence: doa_decision.confidence,
                        secondary_deg: doa_decision.secondary_deg,
                        beam_score: (doa_decision.beam_score > 0.0)
                            .then_some(doa_decision.beam_score),
                    });

                    if let Err(err) = display.update(
                        &classifier,
                        &targets,
                        &top_k,
                        rms,
                        &custom_views,
                        doa_view,
                    ) {
                        eprintln!("Display error: {}", err);
                    }
                    if let Err(err) = max7219.update_direction(doa_decision.output_deg) {
                        eprintln!("MAX7219 frame write error: {}", err);
                    }
                } else {
                    if !used_pipeline_mono {
                        eprintln!("Inference warning: no beam produced a valid prediction");
                    }
                    write_recognition_log_if_enabled(
                        recognition_log.as_mut(),
                        frame_timestamp_ms,
                        rms,
                        RecognitionFrameStatus::NoPrediction,
                        RecognitionFrameReason::NoValidBeam,
                        current_detection_profile,
                        None,
                        None,
                        "",
                        "",
                        "",
                        "",
                    );
                }
                if adaptive_idle_enabled && ok_beams > 0 {
                    adaptive_idle.note_inference_activity(inference_activity);
                }
                if let Some(scorer) = replay_scorer.as_mut() {
                    scorer.update(doa_decision, frame_speech_priority);
                }
                if let Some(manager) = incident_capture.as_mut() {
                    if let Some((label, reason)) = should_trigger_incident(
                        doa_decision,
                        prev_incident_status,
                        frame_speech_priority,
                        prev_incident_speech_priority,
                    ) {
                        if let Err(err) = manager.trigger(label, reason, frame_timestamp_ms) {
                            eprintln!("Incident capture trigger error: {}", err);
                        }
                    }
                }
                prev_incident_status = Some(doa_decision.status);
                prev_incident_speech_priority = frame_speech_priority;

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
                        frame_timestamp_ms,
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
                write_recognition_log_if_enabled(
                    recognition_log.as_mut(),
                    frame_timestamp_ms,
                    rms,
                    RecognitionFrameStatus::SkippedLowRms,
                    RecognitionFrameReason::MinRms,
                    current_detection_profile,
                    None,
                    None,
                    "",
                    "",
                    "",
                    "",
                );
                if let Some(scorer) = replay_scorer.as_mut() {
                    scorer.update(doa_decision, 0.0);
                }
                if let Some(manager) = incident_capture.as_mut() {
                    if let Some((label, reason)) = should_trigger_incident(
                        doa_decision,
                        prev_incident_status,
                        0.0,
                        prev_incident_speech_priority,
                    ) {
                        if let Err(err) = manager.trigger(label, reason, frame_timestamp_ms) {
                            eprintln!("Incident capture trigger error: {}", err);
                        }
                    }
                }
                prev_incident_status = Some(doa_decision.status);
                prev_incident_speech_priority = 0.0;
                if adaptive_idle_enabled {
                    adaptive_idle.prev_rms = Some(rms);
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

    if let Some(recorder) = capture_recorder.as_mut() {
        let manifest = recorder.finalize()?;
        println!("Capture saved: {}", manifest.display());
    }
    if let Some(manager) = incident_capture.as_mut() {
        if let Some(manifest) = manager.finalize_active()? {
            println!("Incident capture saved: {}", manifest.display());
        }
        for manifest in manager.take_completed_manifests() {
            println!("Incident capture saved: {}", manifest.display());
        }
    }
    if let Some(scorer) = replay_scorer.as_ref() {
        let summary = scorer.finalize();
        println!(
            "Replay score: total_frames={} outputs={} accepted={} held={} stale={} suppressed={} mean_abs_error_deg={} speech_weighted_mean_abs_error_deg={} mean_geometry_pull_deg={} mean_jitter_deg={}",
            summary.total_frames,
            summary.output_frames,
            summary.accepted_frames,
            summary.held_frames,
            summary.stale_frames,
            summary.suppressed_frames,
            summary
                .mean_abs_error_deg
                .map(|v| format!("{v:.2}"))
                .unwrap_or_else(|| "n/a".to_string()),
            summary
                .speech_weighted_mean_abs_error_deg
                .map(|v| format!("{v:.2}"))
                .unwrap_or_else(|| "n/a".to_string()),
            summary
                .mean_geometry_pull_deg
                .map(|v| format!("{v:.2}"))
                .unwrap_or_else(|| "n/a".to_string()),
            summary
                .mean_jitter_deg
                .map(|v| format!("{v:.2}"))
                .unwrap_or_else(|| "n/a".to_string()),
        );
        if let Some(path) = args.replay_score_file.as_deref() {
            if let Some(parent) = Path::new(path).parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent)?;
                }
            }
            let file = File::create(path)?;
            serde_json::to_writer_pretty(BufWriter::new(file), &summary)?;
            println!("Replay score JSON: {}", path);
        }
    }

    println!("\nStopped.");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{
        angle_distance_deg, min_required_doa_pairs, refine_doa_with_beam_evidence,
        resolve_audio_tuning, resolve_custom_head_thresholds, resolve_detection_tuning,
        resolve_doa_min_rms, resolve_doa_tracker_config, resolve_spatial_channels,
        resolve_spatial_doa_config, AdaptiveIdleConfig, AdaptiveIdleController,
        AudioProfileArg, BeamDirectionEvidence, CustomHeadThresholdSourceArg,
        DetectionProfileArg, DoaDecisionReason, DoaDecisionStatus, DoaFrameDecision,
        DoaLagModeArg, DoaLogWriter, DoaRoomProfileArg, DoaTracker, DoaTrackerConfig,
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
    fn accurate_detection_profile_prefers_more_frequent_updates() {
        let fast =
            resolve_detection_tuning(DetectionProfileArg::Fast, None, None, None, None, None);
        let accurate =
            resolve_detection_tuning(DetectionProfileArg::Accurate, None, None, None, None, None);
        assert!(accurate.hop_sec < fast.hop_sec);
        assert!(accurate.smooth_window > fast.smooth_window);
        assert_eq!(fast.idle_hop_multiplier, 2);
        assert_eq!(accurate.idle_hop_multiplier, 1);
    }

    #[test]
    fn explicit_detection_overrides_beat_profile_defaults() {
        let tuning = resolve_detection_tuning(
            DetectionProfileArg::Fast,
            Some(0.22),
            Some(7),
            Some(3),
            Some(1.03),
            Some(5),
        );
        assert!((tuning.hop_sec - 0.22).abs() < 1e-6);
        assert_eq!(tuning.smooth_window, 7);
        assert_eq!(tuning.idle_hop_multiplier, 3);
        assert!((tuning.idle_onset_rms_ratio - 1.03).abs() < 1e-6);
        assert_eq!(tuning.idle_active_hold_frames, 5);
    }

    #[test]
    fn noisy_audio_profile_prefers_stronger_noise_suppression() {
        let clean = resolve_audio_tuning(AudioProfileArg::Clean, None, None, None);
        let noisy = resolve_audio_tuning(AudioProfileArg::Noisy, None, None, None);
        assert!(noisy.noise_reduction > clean.noise_reduction);
        assert!(noisy.noise_update_rms >= clean.noise_update_rms);
        assert!(noisy.noise_alpha < clean.noise_alpha);
    }

    #[test]
    fn explicit_audio_overrides_beat_profile_defaults() {
        let tuning =
            resolve_audio_tuning(AudioProfileArg::Noisy, Some(0.91), Some(0.12), Some(0.08));
        assert!((tuning.noise_alpha - 0.91).abs() < 1e-6);
        assert!((tuning.noise_reduction - 0.12).abs() < 1e-6);
        assert!((tuning.noise_update_rms - 0.08).abs() < 1e-6);
    }

    #[test]
    fn adaptive_idle_skips_only_after_inactive_frame() {
        let mut idle = AdaptiveIdleController::new(AdaptiveIdleConfig {
            hop_multiplier: 2,
            onset_rms_ratio: 1.08,
            active_hold_frames: 2,
        });
        assert!(!idle.should_skip(0.02));
        idle.note_inference_activity(false);
        assert!(idle.should_skip(0.021));
        assert!(!idle.should_skip(0.021));
        idle.note_inference_activity(true);
        assert!(!idle.should_skip(0.021));
    }

    #[test]
    fn adaptive_idle_backs_off_on_onset() {
        let mut idle = AdaptiveIdleController::new(AdaptiveIdleConfig {
            hop_multiplier: 3,
            onset_rms_ratio: 1.05,
            active_hold_frames: 0,
        });
        assert!(!idle.should_skip(0.02));
        idle.note_inference_activity(false);
        assert!(idle.should_skip(0.0205));
        assert!(!idle.should_skip(0.023));
    }

    #[test]
    fn doa_min_rms_defaults_to_spatial_floor() {
        let resolved =
            resolve_doa_min_rms(true, 0.0, None).expect("default DoA RMS should resolve");
        assert!((resolved - 0.01).abs() < 1e-6);
        assert_eq!(min_required_doa_pairs(16), 6);
        assert_eq!(min_required_doa_pairs(4), 3);
        assert_eq!(min_required_doa_pairs(2), 1);
    }

    #[test]
    fn small_room_profile_prefers_tighter_reflection_guards() {
        let spatial = resolve_spatial_doa_config(
            DoaRoomProfileArg::Small,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        );
        let tracker = resolve_doa_tracker_config(DoaRoomProfileArg::Small, None, None, None);
        assert_eq!(spatial.lag_mode, yamnet_rust::spatial::TdoaLagMode::GccPhat);
        assert!(spatial.gcc_phat_min_hz >= 300.0);
        assert!(spatial.gcc_phat_max_hz <= 4000.0);
        assert!(spatial.pair_inlier_threshold_samples < 1.0);
        assert!(tracker.jump_guard_deg < 60.0);
        assert_eq!(tracker.jump_confirm_frames, 3);
    }

    #[test]
    fn explicit_doa_overrides_beat_room_profile_defaults() {
        let spatial = resolve_spatial_doa_config(
            DoaRoomProfileArg::Small,
            Some(DoaLagModeArg::XCorr),
            Some(123.0),
            Some(4567.0),
            Some(1.4),
            Some(2.2),
            None,
            None,
        );
        let tracker =
            resolve_doa_tracker_config(DoaRoomProfileArg::Small, Some(88.0), Some(4), Some(1.5));
        assert_eq!(spatial.lag_mode, yamnet_rust::spatial::TdoaLagMode::XCorr);
        assert_eq!(spatial.gcc_phat_min_hz, 123.0);
        assert_eq!(spatial.gcc_phat_max_hz, 4567.0);
        assert_eq!(spatial.robust_err_scale_samples, 1.4);
        assert_eq!(spatial.pair_inlier_threshold_samples, 2.2);
        assert_eq!(tracker.jump_guard_deg, 88.0);
        assert_eq!(tracker.jump_confirm_frames, 4);
        assert_eq!(tracker.onset_rms_ratio, 1.5);
    }

    #[test]
    fn doa_tracker_holds_last_good_angle_for_three_frames() {
        let mut tracker = DoaTracker::new(0.0, 3);
        let accepted = tracker.update(
            Some(DoaEstimate {
                raw_deg: 12.0,
                geometry_deg: 12.0,
                secondary_deg: Some(58.0),
                confidence: 0.8,
                beam_score: 0.0,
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
        assert_eq!(accepted.status, DoaDecisionStatus::Accepted);
        assert_eq!(accepted.reason, DoaDecisionReason::Accepted);

        for _ in 0..3 {
            let held = tracker.update(None, 0.1, 0.01, 0.15, 4, 0.0);
            assert_eq!(held.output_deg, Some(12.0));
            assert_eq!(held.status, DoaDecisionStatus::Held);
            assert_eq!(held.reason, DoaDecisionReason::NoEstimate);
        }

        let stale = tracker.update(None, 0.1, 0.01, 0.15, 4, 0.0);
        assert_eq!(stale.output_deg, Some(12.0));
        assert_eq!(stale.status, DoaDecisionStatus::Stale);
        assert_eq!(stale.reason, DoaDecisionReason::NoEstimate);
        assert_eq!(stale.stale_frames, 4);
    }

    #[test]
    fn doa_tracker_delays_weak_large_jumps_until_confirmed() {
        let mut tracker = DoaTracker::new(0.0, 3);
        let accepted = tracker.update(
            Some(DoaEstimate {
                raw_deg: 12.0,
                geometry_deg: 12.0,
                secondary_deg: None,
                confidence: 0.8,
                beam_score: 0.0,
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

        let first_jump = tracker.update(
            Some(DoaEstimate {
                raw_deg: 150.0,
                geometry_deg: 150.0,
                secondary_deg: Some(-40.0),
                confidence: 0.28,
                beam_score: 0.0,
                best_err: 0.1,
                second_err: 0.5,
                valid_pairs: 8,
            }),
            0.1,
            0.01,
            0.15,
            4,
            0.0,
        );
        assert_eq!(first_jump.output_deg, Some(12.0));
        assert_eq!(first_jump.status, DoaDecisionStatus::Held);
        assert_eq!(first_jump.reason, DoaDecisionReason::JumpGuardPending);

        let confirmed_jump = tracker.update(
            Some(DoaEstimate {
                raw_deg: 148.0,
                geometry_deg: 148.0,
                secondary_deg: Some(-44.0),
                confidence: 0.28,
                beam_score: 0.0,
                best_err: 0.1,
                second_err: 0.5,
                valid_pairs: 8,
            }),
            0.1,
            0.01,
            0.15,
            4,
            0.0,
        );
        assert_eq!(confirmed_jump.output_deg, Some(148.0));
        assert_eq!(confirmed_jump.status, DoaDecisionStatus::Accepted);
        assert_eq!(confirmed_jump.reason, DoaDecisionReason::Accepted);
    }

    #[test]
    fn doa_tracker_allows_large_jump_on_fresh_onset() {
        let mut tracker = DoaTracker::with_config(
            0.0,
            3,
            DoaTrackerConfig {
                jump_guard_deg: 75.0,
                jump_confirm_frames: 2,
                onset_rms_ratio: 1.05,
            },
        );
        let accepted = tracker.update(
            Some(DoaEstimate {
                raw_deg: 12.0,
                geometry_deg: 12.0,
                secondary_deg: None,
                confidence: 0.8,
                beam_score: 0.0,
                best_err: 0.1,
                second_err: 0.4,
                valid_pairs: 8,
            }),
            0.10,
            0.01,
            0.15,
            4,
            0.0,
        );
        assert_eq!(accepted.output_deg, Some(12.0));

        let onset_jump = tracker.update(
            Some(DoaEstimate {
                raw_deg: 150.0,
                geometry_deg: 150.0,
                secondary_deg: Some(-42.0),
                confidence: 0.28,
                beam_score: 0.0,
                best_err: 0.1,
                second_err: 0.5,
                valid_pairs: 8,
            }),
            0.115,
            0.01,
            0.15,
            4,
            0.0,
        );
        assert_eq!(onset_jump.output_deg, Some(150.0));
        assert_eq!(onset_jump.status, DoaDecisionStatus::Accepted);
        assert_eq!(onset_jump.reason, DoaDecisionReason::AcceptedOnsetJump);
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
        let mut writer = DoaLogWriter::new(
            path_str,
            DoaRoomProfileArg::Small,
            DoaLagModeArg::GccPhat,
            MicPreset::Uma16,
            DoaSector::Front,
        )
        .expect("logger");
        writer
            .write_frame(
                123,
                0.25,
                DoaFrameDecision {
                    raw_deg: Some(15.0),
                    geometry_deg: Some(14.0),
                    secondary_deg: Some(-32.0),
                    output_deg: Some(12.0),
                    confidence: 0.5,
                    beam_score: 0.33,
                    geometry_pull_deg: Some(1.0),
                    secondary_gap_deg: Some(44.0),
                    best_err: Some(0.1),
                    second_err: Some(0.3),
                    valid_pairs: 7,
                    status: DoaDecisionStatus::Accepted,
                    reason: DoaDecisionReason::AcceptedOnsetJump,
                    jump_deg: Some(38.0),
                    rms_ratio: Some(1.2),
                    stale_frames: 0,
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
            "timestamp_ms,rms,raw_doa_deg,geometry_doa_deg,secondary_doa_deg,smoothed_doa_deg,confidence,beam_score,geometry_pull_deg,secondary_gap_deg,best_err,second_err,valid_pairs,status,reason,jump_deg,rms_ratio,stale_frames,room_profile,lag_mode,preset,sector"
        );
        assert!(row.contains("123,0.250000,15.000000,14.000000,-32.000000,12.000000,0.500000,0.330000,1.000000,44.000000,0.100000,0.300000,7,accepted,accepted_onset_jump,38.000000,1.200000,0,small,gcc-phat,uma16,front"));

        let _ = fs::remove_file(path);
    }

    #[test]
    fn beam_refinement_can_prefer_secondary_speech_candidate() {
        let estimate = DoaEstimate {
            raw_deg: 18.0,
            geometry_deg: 18.0,
            secondary_deg: Some(72.0),
            confidence: 0.42,
            beam_score: 0.0,
            best_err: 0.16,
            second_err: 0.19,
            valid_pairs: 10,
        };
        let evidence = [
            BeamDirectionEvidence {
                steer_deg: 68.0,
                priority_score: 0.82,
            },
            BeamDirectionEvidence {
                steer_deg: 74.0,
                priority_score: 0.88,
            },
            BeamDirectionEvidence {
                steer_deg: 24.0,
                priority_score: 0.18,
            },
        ];
        let refined = refine_doa_with_beam_evidence(estimate, &evidence);
        assert!(
            angle_distance_deg(refined.raw_deg, 72.0) < angle_distance_deg(refined.raw_deg, 18.0),
            "expected beam evidence to pull direction toward the stronger secondary candidate"
        );
        assert!(refined.beam_score > 0.2);
    }
}
