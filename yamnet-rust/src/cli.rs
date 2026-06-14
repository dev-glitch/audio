use clap::{ArgAction, Parser, ValueEnum};

#[derive(Parser)]
#[command(author, version, about = "YAMNet real-time audio classifier")]
pub(crate) struct Args {
    /// Inference backend (RKNN requires build with --features rknn)
    #[arg(long, value_enum, default_value_t = BackendArg::Auto)]
    pub(crate) backend: BackendArg,

    /// Path to ONNX model
    #[arg(short, long, default_value = "../yamnet.onnx")]
    pub(crate) model: String,

    /// Path to RKNN model (used for --backend rknn/auto when available)
    #[arg(long, default_value = "../yamnet.rknn")]
    pub(crate) rknn_model: String,

    /// Path to class map CSV
    #[arg(short, long, default_value = "../yamnet_class_map.csv")]
    pub(crate) class_map: String,

    /// Optional custom head JSON(s), repeat flag or comma-separate paths
    #[arg(long = "custom-head", action = ArgAction::Append, value_delimiter = ',')]
    pub(crate) custom_heads: Vec<String>,

    /// Custom-head hysteresis on-threshold
    #[arg(long, default_value_t = 0.60)]
    pub(crate) custom_head_on: f32,

    /// Custom-head hysteresis off-threshold
    #[arg(long, default_value_t = 0.45)]
    pub(crate) custom_head_off: f32,

    /// Source of custom-head thresholds.
    ///
    /// `global`: always use `--custom-head-on/off`.
    /// `artifact`: use artifact recommended thresholds when present, otherwise fall back to global.
    #[arg(long, value_enum, default_value_t = CustomHeadThresholdSourceArg::Artifact)]
    pub(crate) custom_head_threshold_source: CustomHeadThresholdSourceArg,

    /// Artifact calibration application for custom heads.
    ///
    /// `off`: disable artifact calibration even if present.
    /// `artifact`: apply artifact calibration when present.
    #[arg(long, value_enum, default_value_t = CustomHeadCalibrationArg::Artifact)]
    pub(crate) custom_head_calibration: CustomHeadCalibrationArg,

    /// Print model I/O (including whether embeddings are present) and exit
    #[arg(long, default_value_t = false)]
    pub(crate) inspect_model: bool,

    /// Display threshold
    #[arg(short, long, default_value_t = 0.15)]
    pub(crate) threshold: f32,

    /// Bundled speed vs responsiveness tradeoff preset.
    #[arg(long, value_enum, default_value_t = DetectionProfileArg::Balanced)]
    pub(crate) detection_profile: DetectionProfileArg,

    /// Bundled preprocessing preset for cleaner vs noisier environments.
    #[arg(long, value_enum, default_value_t = AudioProfileArg::Default)]
    pub(crate) audio_profile: AudioProfileArg,

    /// Moving-average window size over model scores (frames)
    #[arg(long)]
    pub(crate) smooth_window: Option<usize>,

    /// Hysteresis on-threshold (must be >= off-threshold)
    #[arg(long, default_value_t = 0.18)]
    pub(crate) hysteresis_on: f32,

    /// Hysteresis off-threshold
    #[arg(long, default_value_t = 0.10)]
    pub(crate) hysteresis_off: f32,

    /// EMA factor for adaptive noise floor (higher means slower updates)
    #[arg(long)]
    pub(crate) noise_alpha: Option<f32>,

    /// Spectral subtraction strength in mel domain
    #[arg(long)]
    pub(crate) noise_reduction: Option<f32>,

    /// RMS threshold under which frames update the noise floor
    #[arg(long)]
    pub(crate) noise_update_rms: Option<f32>,

    /// Inference hop (seconds). 0.48 gives YAMNet-style overlap for 0.96s patches.
    #[arg(long)]
    pub(crate) hop_sec: Option<f32>,

    /// When idle in mono ONNX mode, run inference only every Nth hop.
    ///
    /// `1` disables adaptive idle skipping.
    #[arg(long)]
    pub(crate) idle_hop_multiplier: Option<usize>,

    /// RMS rise ratio that immediately disables idle skipping for the current frame.
    #[arg(long)]
    pub(crate) idle_onset_rms_ratio: Option<f32>,

    /// Number of inference frames to keep full-rate processing after recent activity.
    #[arg(long)]
    pub(crate) idle_active_hold_frames: Option<usize>,

    /// Number of beams to run in the multi-beam scaffold.
    #[arg(long, default_value_t = 1)]
    pub(crate) num_beams: usize,

    /// Multi-beam score fusion strategy.
    #[arg(long, value_enum, default_value_t = yamnet_rust::fusion::BeamFusionArg::Max)]
    pub(crate) beam_fusion: yamnet_rust::fusion::BeamFusionArg,

    /// Enable ONNX batch inference across beams (when spatial beams > 1).
    ///
    /// Automatically falls back to per-beam inference if the model/backend does not support
    /// batched input shape.
    #[arg(long, value_enum, default_value_t = ToggleArg::On)]
    pub(crate) beam_batch: ToggleArg,

    /// Enable asynchronous ONNX pipeline.
    ///
    /// Mono mode uses FFT + inference workers; spatial mode stages prepared beam
    /// spectrogram batches on a background inference worker.
    #[arg(long, default_value_t = false)]
    pub(crate) pipeline: bool,

    /// Queue depth used for each stage when --pipeline is enabled.
    #[arg(long, default_value_t = 2)]
    pub(crate) pipeline_queue_depth: usize,

    /// ONNX Runtime intra-op thread count (defaults to min(available, 4))
    #[arg(long)]
    pub(crate) ort_threads: Option<usize>,

    /// Runtime profile for target hardware tuning.
    #[arg(long, value_enum, default_value_t = RuntimeProfileArg::Auto)]
    pub(crate) runtime_profile: RuntimeProfileArg,

    /// Enable performance profiling output
    #[arg(long, default_value_t = false)]
    pub(crate) profile: bool,

    /// Artificial delay added after FFT feature extraction per inference path.
    ///
    /// Useful for simulating slower hardware when validating deadline behavior.
    #[arg(long, default_value_t = 0.0)]
    pub(crate) simulate_fft_delay_ms: f32,

    /// Artificial delay added after each inference call.
    ///
    /// Useful for simulating weaker CPU/NPU throughput.
    #[arg(long, default_value_t = 0.0)]
    pub(crate) simulate_inference_delay_ms: f32,

    /// Optional CSV file path for per-frame latency debug logs.
    ///
    /// If set, timing capture is enabled even when `--profile` is off.
    #[arg(long)]
    pub(crate) latency_log_file: Option<String>,

    /// Optional CSV file path for per-frame recognition diagnostics.
    #[arg(long)]
    pub(crate) recognition_log_file: Option<String>,

    /// Seconds between aggregated latency summary prints.
    #[arg(long, default_value_t = 5.0)]
    pub(crate) latency_report_sec: f32,

    /// Number of recent frames used for latency summary statistics.
    #[arg(long, default_value_t = 256)]
    pub(crate) latency_report_window: usize,

    /// Channel processing mode for multi-channel capture
    #[arg(long, value_enum, default_value_t = ChannelArg::First)]
    pub(crate) channel_mode: ChannelArg,

    /// Select a specific input channel (0-indexed), overrides --channel-mode
    #[arg(long)]
    pub(crate) channel_index: Option<usize>,

    /// List available input devices and exit
    #[arg(long, default_value_t = false)]
    pub(crate) list_input_devices: bool,

    /// Select input device by substring match (case-insensitive), or numeric index from --list-input-devices
    #[arg(long)]
    pub(crate) input_device: Option<String>,

    /// Replay a previously captured session manifest instead of opening a live microphone.
    #[arg(long)]
    pub(crate) replay_capture: Option<String>,

    /// Optional output prefix for a one-shot capture session written as manifest + raw float32 files.
    #[arg(long)]
    pub(crate) capture_prefix: Option<String>,

    /// Seconds of live audio to record when `--capture-prefix` is set.
    #[arg(long, default_value_t = 10.0)]
    pub(crate) capture_sec: f32,

    /// Optional label stored in one-shot capture manifests.
    #[arg(long)]
    pub(crate) capture_label: Option<String>,

    /// Optional notes stored in one-shot capture manifests.
    #[arg(long)]
    pub(crate) capture_notes: Option<String>,

    /// Optional known source azimuth stored in one-shot capture manifests.
    #[arg(long)]
    pub(crate) capture_known_angle_deg: Option<f32>,

    /// Enable or disable incident-style auto-capture during live runs.
    #[arg(long, value_enum, default_value_t = ToggleArg::On)]
    pub(crate) incident_capture: ToggleArg,

    /// Directory used for auto-captured incident sessions.
    #[arg(long, default_value = "captures/incidents")]
    pub(crate) incident_capture_dir: String,

    /// Seconds of audio kept before an incident trigger.
    #[arg(long, default_value_t = 3.0)]
    pub(crate) incident_preroll_sec: f32,

    /// Seconds of audio kept after an incident trigger.
    #[arg(long, default_value_t = 7.0)]
    pub(crate) incident_postroll_sec: f32,

    /// Minimum spacing between incident captures.
    #[arg(long, default_value_t = 8.0)]
    pub(crate) incident_cooldown_sec: f32,

    /// Apply gain to captured audio before inference/spatial processing.
    #[arg(long, default_value_t = 1.0)]
    pub(crate) input_gain: f32,

    /// Capture queue capacity (mono and interleaved queues). Overrides profile defaults.
    #[arg(long)]
    pub(crate) capture_queue_capacity: Option<usize>,

    /// Capture pool capacity (mono and interleaved pools). Overrides profile defaults.
    #[arg(long)]
    pub(crate) capture_pool_capacity: Option<usize>,

    /// Allow startup fallbacks (instead of failing fast on channel/silence checks).
    #[arg(long, default_value_t = false)]
    pub(crate) lenient_startup: bool,

    /// Startup silence check window in seconds (`0` disables startup silence validation).
    #[arg(long, default_value_t = 1.0)]
    pub(crate) startup_silence_sec: f32,

    /// Minimum RMS required during startup silence validation.
    #[arg(long, default_value_t = 0.0015)]
    pub(crate) startup_silence_rms: f32,

    /// Minimum RMS required to run inference (set 0 to always run inference)
    #[arg(long, default_value_t = 0.0)]
    pub(crate) min_rms: f32,

    /// Number of channels to use for spatial processing (DoA/beamforming). Set 1 to disable.
    #[arg(long, default_value_t = 1)]
    pub(crate) spatial_channels: usize,

    /// Optional mapping to reorder captured spatial channels before DoA/beamforming.
    ///
    /// Provide a comma-separated list of indices of length `--spatial-channels`, where each entry
    /// maps `geometry_channel_index -> captured_audio_channel_index`.
    ///
    /// Example (swap first two channels): `--spatial-channel-map 1,0,2,3`
    #[arg(long, value_delimiter = ',')]
    pub(crate) spatial_channel_map: Vec<usize>,

    /// Microphone geometry preset for spatial processing.
    ///
    /// `auto` selects UMA-16 geometry when the selected input device name looks like UMA-16,
    /// otherwise uses a generic default geometry (square for 4ch, circle for Nch).
    #[arg(long, value_enum, default_value_t = MicPresetArg::Auto)]
    pub(crate) mic_preset: MicPresetArg,

    /// Rotate (offset) DoA angle by this many degrees before display/output.
    ///
    /// Useful to align "0 deg" with your physical forward direction.
    #[arg(long, default_value_t = 0.0)]
    pub(crate) doa_offset_deg: f32,

    /// Coordinate frame used for reported DoA angles.
    ///
    /// `internal` keeps the solver math frame. `uma16-board` reports the
    /// physical UMA-16 board frame where 0=bottom, 90=right, 180=top, 270=left.
    #[arg(long, value_enum, default_value_t = DoaOutputFrameArg::Internal)]
    pub(crate) doa_output_frame: DoaOutputFrameArg,

    /// Smooth DoA on the unit circle with exponential moving average.
    ///
    /// 0 disables smoothing, 0.8 is fairly stable, 0.95 is very stable (but slower to react).
    #[arg(long, default_value_t = 0.0)]
    pub(crate) doa_smooth_alpha: f32,

    /// Keep the last accepted DoA visible for this many rejected frames.
    ///
    /// Higher values reduce direction dropouts at the cost of stale angles lingering longer.
    #[arg(long, default_value_t = 3)]
    pub(crate) doa_hold_frames: usize,

    /// Restrict DoA search to the full circle or front hemisphere.
    #[arg(long, value_enum, default_value_t = DoaSectorArg::Full)]
    pub(crate) doa_sector: DoaSectorArg,

    /// Reflection-tuning preset for DoA behavior.
    ///
    /// Defaults to the small-room profile that has been the best UMA-16 live path; use
    /// `--doa-room-profile default` or `open` to opt out for other rooms.
    #[arg(long, value_enum, default_value_t = DoaRoomProfileArg::Small)]
    pub(crate) doa_room_profile: DoaRoomProfileArg,

    /// Pairwise lag backend used for spatial DoA.
    #[arg(long, value_enum, default_value_t = DoaLagModeArg::GccPhat)]
    pub(crate) doa_lag_mode: DoaLagModeArg,

    /// Enable or disable per-band DoA voting on top of the primary lag estimator.
    #[arg(long, value_enum, default_value_t = ToggleArg::On)]
    pub(crate) doa_band_voting: ToggleArg,

    /// Number of GCC-PHAT sub-bands used when per-band DoA voting is enabled.
    #[arg(long, default_value_t = 3)]
    pub(crate) doa_band_count: usize,

    /// Enable or disable delay-and-sum angular power scan refinement.
    ///
    /// Defaults on for the DoA-improving path; use `--doa-beam-scan off` to opt out.
    #[arg(long, value_enum, default_value_t = ToggleArg::On)]
    pub(crate) doa_beam_scan: ToggleArg,

    /// Angular step in degrees for --doa-beam-scan.
    #[arg(long, default_value_t = 5.0)]
    pub(crate) doa_beam_scan_step_deg: f32,

    /// Lower band edge for GCC-PHAT lag estimation in Hz.
    #[arg(long)]
    pub(crate) doa_gcc_min_hz: Option<f32>,

    /// Upper band edge for GCC-PHAT lag estimation in Hz.
    #[arg(long)]
    pub(crate) doa_gcc_max_hz: Option<f32>,

    /// Minimum RMS required before accepting a new DoA estimate.
    ///
    /// Defaults to max(--min-rms, 0.01) whenever spatial processing is enabled.
    #[arg(long)]
    pub(crate) doa_min_rms: Option<f32>,

    /// Minimum confidence required before accepting a new DoA estimate.
    #[arg(long, default_value_t = 0.15)]
    pub(crate) doa_min_confidence: f32,

    /// Minimum pair support required before accepting a new DoA estimate.
    ///
    /// Defaults to a geometry-derived floor (6 for 16-channel UMA). Lower this only for
    /// beam-scan/known-angle diagnostics when logs show `reason=low_pairs`.
    #[arg(long)]
    pub(crate) doa_min_valid_pairs: Option<usize>,

    /// Pair-consensus inlier threshold in samples during DoA refinement.
    #[arg(long)]
    pub(crate) doa_inlier_threshold_samples: Option<f32>,

    /// Robust loss scale in samples for DoA angle search.
    #[arg(long)]
    pub(crate) doa_robust_err_scale_samples: Option<f32>,

    /// Large one-frame DoA jumps above this many degrees are delayed unless confidence is strong.
    #[arg(long)]
    pub(crate) doa_jump_guard_deg: Option<f32>,

    /// Consecutive frames needed to confirm a weak large DoA jump.
    #[arg(long)]
    pub(crate) doa_jump_confirm_frames: Option<usize>,

    /// RMS rise ratio that allows a moderate-confidence DoA jump through on a fresh onset.
    ///
    /// Set `<= 0` to disable the onset override.
    #[arg(long)]
    pub(crate) doa_onset_rms_ratio: Option<f32>,

    /// Optional CSV file path for per-frame DoA diagnostics.
    #[arg(long)]
    pub(crate) doa_log_file: Option<String>,

    /// Enable or disable multi-source direction output.
    #[arg(long, value_enum, default_value_t = ToggleArg::On)]
    pub(crate) multi_source: ToggleArg,

    /// Maximum number of simultaneous direction candidates retained per frame.
    #[arg(long, default_value_t = 3)]
    pub(crate) max_sources: usize,

    /// Optional JSONL file path for per-frame multi-source diagnostics.
    #[arg(long)]
    pub(crate) multi_source_log_file: Option<String>,

    /// Expected source angle in degrees for replay scoring.
    #[arg(long)]
    pub(crate) replay_known_angle_deg: Option<f32>,

    /// Optional JSON output path for replay scoring summary.
    #[arg(long)]
    pub(crate) replay_score_file: Option<String>,

    /// Optional per-channel spatial calibration JSON applied before DoA/beamforming.
    #[arg(long)]
    pub(crate) spatial_calibration: Option<String>,

    /// Reserved compatibility flag; runtime profile switching is not currently enabled.
    #[arg(long, value_enum, default_value_t = ToggleArg::Off)]
    pub(crate) adaptive_detection_profile: ToggleArg,

    /// Optional output file for MAX7219 2x2 frame scaffold (writes on direction bucket change).
    #[arg(long)]
    pub(crate) max7219_frame_file: Option<String>,

    /// Optional bridge file/FIFO for MAX7219 writer integration.
    #[arg(long)]
    pub(crate) max7219_bridge_file: Option<String>,

    /// Physical MAX7219 chain order used for bridge payload remap.
    ///
    /// Provide daisy order from controller `DIN` side to downstream modules (`DOUT -> DIN`).
    #[arg(long, default_value = "TL,TR,BL,BR")]
    pub(crate) max7219_bridge_physical_order: String,

    /// Optional health status output file for MAX7219 runtime path.
    #[arg(long)]
    pub(crate) max7219_health_file: Option<String>,

    /// Consecutive RKNN inference failure threshold before auto-fallback to ONNX in --backend auto mode.
    #[arg(long, default_value_t = 5)]
    pub(crate) backend_fallback_threshold: u32,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
pub(crate) enum ChannelArg {
    First,
    Average,
    Auto,
}

#[derive(Clone, Copy, Debug, ValueEnum, PartialEq, Eq)]
pub(crate) enum DetectionProfileArg {
    Fast,
    Balanced,
    Accurate,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
pub(crate) enum AudioProfileArg {
    Clean,
    Default,
    Noisy,
}

#[derive(Clone, Copy, Debug, ValueEnum, PartialEq, Eq)]
pub(crate) enum CustomHeadThresholdSourceArg {
    Global,
    Artifact,
}

#[derive(Clone, Copy, Debug, ValueEnum, PartialEq, Eq)]
pub(crate) enum CustomHeadCalibrationArg {
    Off,
    Artifact,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
pub(crate) enum BackendArg {
    Auto,
    Onnx,
    Rknn,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
pub(crate) enum MicPresetArg {
    Auto,
    Default,
    Uma16,
    Uma16Mirrored,
    Square4,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
pub(crate) enum DoaSectorArg {
    Full,
    Front,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
pub(crate) enum DoaLagModeArg {
    #[value(name = "xcorr", alias("x-corr"))]
    XCorr,
    GccPhat,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
pub(crate) enum DoaRoomProfileArg {
    Small,
    Default,
    Open,
}

#[derive(Clone, Copy, Debug, ValueEnum, PartialEq, Eq)]
pub(crate) enum DoaOutputFrameArg {
    Internal,
    Uma16Board,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
pub(crate) enum RuntimeProfileArg {
    Auto,
    Orangepi,
    M4,
}

#[derive(Clone, Copy, Debug, ValueEnum, PartialEq, Eq)]
pub(crate) enum ToggleArg {
    On,
    Off,
}

impl DoaLagModeArg {
    pub(crate) fn cli_name(self) -> &'static str {
        match self {
            DoaLagModeArg::XCorr => "xcorr",
            DoaLagModeArg::GccPhat => "gcc-phat",
        }
    }
}

impl DoaRoomProfileArg {
    pub(crate) fn cli_name(self) -> &'static str {
        match self {
            DoaRoomProfileArg::Small => "small",
            DoaRoomProfileArg::Default => "default",
            DoaRoomProfileArg::Open => "open",
        }
    }
}

impl DetectionProfileArg {
    pub(crate) fn cli_name(self) -> &'static str {
        match self {
            DetectionProfileArg::Fast => "fast",
            DetectionProfileArg::Balanced => "balanced",
            DetectionProfileArg::Accurate => "accurate",
        }
    }
}

impl AudioProfileArg {
    pub(crate) fn cli_name(self) -> &'static str {
        match self {
            AudioProfileArg::Clean => "clean",
            AudioProfileArg::Default => "default",
            AudioProfileArg::Noisy => "noisy",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Args, DoaLagModeArg};
    use clap::Parser;

    #[test]
    fn doa_lag_mode_accepts_documented_xcorr_spelling() {
        let args = Args::parse_from(["yamnet-rust", "--doa-lag-mode", "xcorr"]);
        assert!(matches!(args.doa_lag_mode, DoaLagModeArg::XCorr));

        let args = Args::parse_from(["yamnet-rust", "--doa-lag-mode", "x-corr"]);
        assert!(matches!(args.doa_lag_mode, DoaLagModeArg::XCorr));
    }
}
