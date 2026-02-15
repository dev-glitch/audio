//! YAMNet real-time audio classifier - Orange Pi 5 Pro optimized
//! Supports UMA-16 (16ch @ 48kHz) and other audio devices.

// Newbie note: Import a name so this file can refer to it directly.
use clap::{ArgAction, Parser, ValueEnum};
// Newbie note: Import a name so this file can refer to it directly.
use smallvec::SmallVec;
// Newbie note: Import a name so this file can refer to it directly.
use std::collections::VecDeque;
// Newbie note: Import a name so this file can refer to it directly.
use std::fs::File;
// Newbie note: Import a name so this file can refer to it directly.
use std::io::{BufWriter, Write};
// Newbie note: Import a name so this file can refer to it directly.
use std::sync::{
    // Newbie note: Execute this statement: atomic::{AtomicBool, Ordering},
    atomic::{AtomicBool, Ordering},
    // Newbie note: Execute this statement: Arc,
    Arc,
// Newbie note: End the current block and complete this statement.
};
// Newbie note: Import a name so this file can refer to it directly.
use std::time::{Duration, Instant};
// Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
#[cfg(feature = "rknn")]
// Newbie note: Import a name so this file can refer to it directly.
use yamnet_rust::rknn_runtime::RKNNRuntime;
// Newbie note: Import a name so this file can refer to it directly.
use yamnet_rust::{
    // Newbie note: Execute this statement: audio_capture::{AudioCapture, ChannelMode},
    audio_capture::{AudioCapture, ChannelMode},
    // Newbie note: Execute this statement: classifier::Classifier,
    classifier::Classifier,
    // Newbie note: Execute this statement: custom_head::CustomHead,
    custom_head::CustomHead,
    // Newbie note: Execute this statement: display::{CustomHeadView, Display},
    display::{CustomHeadView, Display},
    // Newbie note: Execute this statement: feature_extraction::FeatureExtractor,
    feature_extraction::FeatureExtractor,
    // Newbie note: Execute this statement: inference::YamnetModel,
    inference::YamnetModel,
    // Newbie note: Execute this statement: max7219::{Max7219Config, Max7219Scaffold},
    max7219::{Max7219Config, Max7219Scaffold},
    // Newbie note: Execute this statement: spatial::{normalize_angle_deg, MicPreset, SpatialFilterScaffold},
    spatial::{normalize_angle_deg, MicPreset, SpatialFilterScaffold},
    // Newbie note: Execute this statement: temporal::{Hysteresis, MovingAverage},
    temporal::{Hysteresis, MovingAverage},
    // Newbie note: Execute this statement: CHUNK_DURATION_SEC, CHUNK_SAMPLES, SAMPLE_RATE,
    CHUNK_DURATION_SEC, CHUNK_SAMPLES, SAMPLE_RATE,
// Newbie note: End the current block and complete this statement.
};

// Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
#[derive(Parser)]
// Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
#[command(author, version, about = "YAMNet real-time audio classifier")]
// Newbie note: Declare a struct (a custom data type with named fields).
struct Args {
    /// Inference backend (RKNN requires build with --features rknn)
    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[arg(long, value_enum, default_value_t = BackendArg::Auto)]
    // Newbie note: Execute this statement: backend: BackendArg,
    backend: BackendArg,

    /// Path to ONNX model
    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[arg(short, long, default_value = "../yamnet.onnx")]
    // Newbie note: Execute this statement: model: String,
    model: String,

    /// Path to RKNN model (used for --backend rknn/auto when available)
    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[arg(long, default_value = "../yamnet.rknn")]
    // Newbie note: Execute this statement: rknn_model: String,
    rknn_model: String,

    /// Path to class map CSV  
    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[arg(short, long, default_value = "../yamnet_class_map.csv")]
    // Newbie note: Execute this statement: class_map: String,
    class_map: String,

    /// Optional custom head JSON(s), repeat flag or comma-separate paths
    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[arg(long = "custom-head", action = ArgAction::Append, value_delimiter = ',')]
    // Newbie note: Execute this statement: custom_heads: Vec<String>,
    custom_heads: Vec<String>,

    /// Custom-head hysteresis on-threshold
    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[arg(long, default_value_t = 0.60)]
    // Newbie note: Execute this statement: custom_head_on: f32,
    custom_head_on: f32,

    /// Custom-head hysteresis off-threshold
    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[arg(long, default_value_t = 0.45)]
    // Newbie note: Execute this statement: custom_head_off: f32,
    custom_head_off: f32,

    /// Source of custom-head thresholds.
    ///
    /// `global`: always use `--custom-head-on/off`.
    /// `artifact`: use artifact recommended thresholds when present, otherwise fall back to global.
    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[arg(long, value_enum, default_value_t = CustomHeadThresholdSourceArg::Artifact)]
    // Newbie note: Execute this statement: custom_head_threshold_source: CustomHeadThresholdSourceArg,
    custom_head_threshold_source: CustomHeadThresholdSourceArg,

    /// Artifact calibration application for custom heads.
    ///
    /// `off`: disable artifact calibration even if present.
    /// `artifact`: apply artifact calibration when present.
    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[arg(long, value_enum, default_value_t = CustomHeadCalibrationArg::Artifact)]
    // Newbie note: Execute this statement: custom_head_calibration: CustomHeadCalibrationArg,
    custom_head_calibration: CustomHeadCalibrationArg,

    /// Print model I/O (including whether embeddings are present) and exit
    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[arg(long, default_value_t = false)]
    // Newbie note: Execute this statement: inspect_model: bool,
    inspect_model: bool,

    /// Display threshold
    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[arg(short, long, default_value_t = 0.15)]
    // Newbie note: Execute this statement: threshold: f32,
    threshold: f32,

    /// Moving-average window size over model scores (frames)
    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[arg(long, default_value_t = 4)]
    // Newbie note: Execute this statement: smooth_window: usize,
    smooth_window: usize,

    /// Hysteresis on-threshold (must be >= off-threshold)
    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[arg(long, default_value_t = 0.18)]
    // Newbie note: Execute this statement: hysteresis_on: f32,
    hysteresis_on: f32,

    /// Hysteresis off-threshold
    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[arg(long, default_value_t = 0.10)]
    // Newbie note: Execute this statement: hysteresis_off: f32,
    hysteresis_off: f32,

    /// EMA factor for adaptive noise floor (higher means slower updates)
    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[arg(long, default_value_t = 0.97)]
    // Newbie note: Execute this statement: noise_alpha: f32,
    noise_alpha: f32,

    /// Spectral subtraction strength in mel domain
    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[arg(long, default_value_t = 0.10)]
    // Newbie note: Execute this statement: noise_reduction: f32,
    noise_reduction: f32,

    /// RMS threshold under which frames update the noise floor
    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[arg(long, default_value_t = 0.03)]
    // Newbie note: Execute this statement: noise_update_rms: f32,
    noise_update_rms: f32,

    /// Inference hop (seconds). 0.48 gives YAMNet-style overlap for 0.96s patches.
    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[arg(long, default_value_t = 0.48)]
    // Newbie note: Execute this statement: hop_sec: f32,
    hop_sec: f32,

    /// Number of beams to run in the multi-beam scaffold.
    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[arg(long, default_value_t = 1)]
    // Newbie note: Execute this statement: num_beams: usize,
    num_beams: usize,

    /// Multi-beam score fusion strategy.
    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[arg(long, value_enum, default_value_t = BeamFusionArg::Max)]
    // Newbie note: Execute this statement: beam_fusion: BeamFusionArg,
    beam_fusion: BeamFusionArg,

    /// ONNX Runtime intra-op thread count (defaults to min(available, 4))
    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[arg(long)]
    // Newbie note: Execute this statement: ort_threads: Option<usize>,
    ort_threads: Option<usize>,

    /// Runtime profile for target hardware tuning.
    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[arg(long, value_enum, default_value_t = RuntimeProfileArg::Auto)]
    // Newbie note: Execute this statement: runtime_profile: RuntimeProfileArg,
    runtime_profile: RuntimeProfileArg,

    /// Enable performance profiling output
    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[arg(long, default_value_t = false)]
    // Newbie note: Execute this statement: profile: bool,
    profile: bool,

    /// Optional CSV file path for per-frame latency debug logs.
    ///
    /// If set, timing capture is enabled even when `--profile` is off.
    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[arg(long)]
    // Newbie note: Execute this statement: latency_log_file: Option<String>,
    latency_log_file: Option<String>,

    /// Seconds between aggregated latency summary prints.
    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[arg(long, default_value_t = 5.0)]
    // Newbie note: Execute this statement: latency_report_sec: f32,
    latency_report_sec: f32,

    /// Number of recent frames used for latency summary statistics.
    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[arg(long, default_value_t = 256)]
    // Newbie note: Execute this statement: latency_report_window: usize,
    latency_report_window: usize,

    /// Channel processing mode for multi-channel capture
    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[arg(long, value_enum, default_value_t = ChannelArg::First)]
    // Newbie note: Execute this statement: channel_mode: ChannelArg,
    channel_mode: ChannelArg,

    /// Select a specific input channel (0-indexed), overrides --channel-mode
    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[arg(long)]
    // Newbie note: Execute this statement: channel_index: Option<usize>,
    channel_index: Option<usize>,

    /// List available input devices and exit
    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[arg(long, default_value_t = false)]
    // Newbie note: Execute this statement: list_input_devices: bool,
    list_input_devices: bool,

    /// Select input device by substring match (case-insensitive), or numeric index from --list-input-devices
    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[arg(long)]
    // Newbie note: Execute this statement: input_device: Option<String>,
    input_device: Option<String>,

    /// Apply gain to captured audio before inference/spatial processing.
    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[arg(long, default_value_t = 1.0)]
    // Newbie note: Execute this statement: input_gain: f32,
    input_gain: f32,

    /// Capture queue capacity (mono and interleaved queues). Overrides profile defaults.
    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[arg(long)]
    // Newbie note: Execute this statement: capture_queue_capacity: Option<usize>,
    capture_queue_capacity: Option<usize>,

    /// Capture pool capacity (mono and interleaved pools). Overrides profile defaults.
    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[arg(long)]
    // Newbie note: Execute this statement: capture_pool_capacity: Option<usize>,
    capture_pool_capacity: Option<usize>,

    /// Allow startup fallbacks (instead of failing fast on channel/silence checks).
    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[arg(long, default_value_t = false)]
    // Newbie note: Execute this statement: lenient_startup: bool,
    lenient_startup: bool,

    /// Startup silence check window in seconds (`0` disables startup silence validation).
    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[arg(long, default_value_t = 1.0)]
    // Newbie note: Execute this statement: startup_silence_sec: f32,
    startup_silence_sec: f32,

    /// Minimum RMS required during startup silence validation.
    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[arg(long, default_value_t = 0.0015)]
    // Newbie note: Execute this statement: startup_silence_rms: f32,
    startup_silence_rms: f32,

    /// Minimum RMS required to run inference (set 0 to always run inference)
    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[arg(long, default_value_t = 0.0)]
    // Newbie note: Execute this statement: min_rms: f32,
    min_rms: f32,

    /// Number of channels to use for spatial processing (DoA/beamforming). Set 1 to disable.
    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[arg(long, default_value_t = 1)]
    // Newbie note: Execute this statement: spatial_channels: usize,
    spatial_channels: usize,

    /// Optional mapping to reorder captured spatial channels before DoA/beamforming.
    ///
    /// Provide a comma-separated list of indices of length `--spatial-channels`, where each entry
    /// maps `geometry_channel_index -> captured_audio_channel_index`.
    ///
    /// Example (swap first two channels): `--spatial-channel-map 1,0,2,3`
    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[arg(long, value_delimiter = ',')]
    // Newbie note: Execute this statement: spatial_channel_map: Vec<usize>,
    spatial_channel_map: Vec<usize>,

    /// Microphone geometry preset for spatial processing.
    ///
    /// `auto` selects UMA-16 geometry when the selected input device name looks like UMA-16,
    /// otherwise uses a generic default geometry (square for 4ch, circle for Nch).
    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[arg(long, value_enum, default_value_t = MicPresetArg::Auto)]
    // Newbie note: Execute this statement: mic_preset: MicPresetArg,
    mic_preset: MicPresetArg,

    /// Rotate (offset) DoA angle by this many degrees before display/output.
    ///
    /// Useful to align "0 deg" with your physical forward direction.
    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[arg(long, default_value_t = 0.0)]
    // Newbie note: Execute this statement: doa_offset_deg: f32,
    doa_offset_deg: f32,

    /// Smooth DoA on the unit circle with exponential moving average.
    ///
    /// 0 disables smoothing, 0.8 is fairly stable, 0.95 is very stable (but slower to react).
    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[arg(long, default_value_t = 0.0)]
    // Newbie note: Execute this statement: doa_smooth_alpha: f32,
    doa_smooth_alpha: f32,

    /// Optional output file for MAX7219 2x2 frame scaffold (writes on direction bucket change).
    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[arg(long)]
    // Newbie note: Execute this statement: max7219_frame_file: Option<String>,
    max7219_frame_file: Option<String>,

    /// Optional bridge file/FIFO for MAX7219 writer integration.
    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[arg(long)]
    // Newbie note: Execute this statement: max7219_bridge_file: Option<String>,
    max7219_bridge_file: Option<String>,

    /// Optional health status output file for MAX7219 runtime path.
    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[arg(long)]
    // Newbie note: Execute this statement: max7219_health_file: Option<String>,
    max7219_health_file: Option<String>,

    /// Consecutive RKNN inference failure threshold before auto-fallback to ONNX in --backend auto mode.
    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[arg(long, default_value_t = 5)]
    // Newbie note: Execute this statement: backend_fallback_threshold: u32,
    backend_fallback_threshold: u32,
// Newbie note: End the current block of code.
}

/// Fast linear interpolation resampling (e.g., 48kHz -> 16kHz)
// Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
#[inline]
// Newbie note: Declare a function/method that performs a specific task.
fn resample_linear(input: &[f32], ratio: f32, output: &mut Vec<f32>) {
    // Newbie note: Create a local variable for temporary data.
    let out_len = (input.len() as f32 / ratio) as usize;
    // Newbie note: Execute this statement: output.resize(out_len, 0.0);
    output.resize(out_len, 0.0);

    // Newbie note: Loop over values and run this code for each one.
    for (i, sample) in output.iter_mut().enumerate().take(out_len) {
        // Newbie note: Create a local variable for temporary data.
        let pos = i as f32 * ratio;
        // Newbie note: Create a local variable for temporary data.
        let idx = pos as usize;
        // Newbie note: Create a local variable for temporary data.
        let frac = pos - idx as f32;
        // Newbie note: Create a local variable for temporary data.
        let next_idx = (idx + 1).min(input.len() - 1);
        // Newbie note: Execute this statement: *sample = input[idx] * (1.0 - frac) + input[next_idx] * frac;
        *sample = input[idx] * (1.0 - frac) + input[next_idx] * frac;
    // Newbie note: End the current block of code.
    }
// Newbie note: End the current block of code.
}

// Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
#[derive(Clone, Copy, Debug, ValueEnum)]
// Newbie note: Declare an enum so code can choose from named variants.
enum ChannelArg {
    // Newbie note: Execute this statement: First,
    First,
    // Newbie note: Execute this statement: Average,
    Average,
    // Newbie note: Execute this statement: Auto,
    Auto,
// Newbie note: End the current block of code.
}

// Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
#[derive(Clone, Copy, Debug, ValueEnum, PartialEq, Eq)]
// Newbie note: Declare an enum so code can choose from named variants.
enum CustomHeadThresholdSourceArg {
    // Newbie note: Execute this statement: Global,
    Global,
    // Newbie note: Execute this statement: Artifact,
    Artifact,
// Newbie note: End the current block of code.
}

// Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
#[derive(Clone, Copy, Debug, ValueEnum, PartialEq, Eq)]
// Newbie note: Declare an enum so code can choose from named variants.
enum CustomHeadCalibrationArg {
    // Newbie note: Execute this statement: Off,
    Off,
    // Newbie note: Execute this statement: Artifact,
    Artifact,
// Newbie note: End the current block of code.
}

// Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
#[derive(Clone, Copy, Debug, ValueEnum, PartialEq, Eq)]
// Newbie note: Declare an enum so code can choose from named variants.
enum BeamFusionArg {
    // Newbie note: Execute this statement: Max,
    Max,
    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[value(name = "max2mean")]
    // Newbie note: Execute this statement: Max2Mean,
    Max2Mean,
    // Newbie note: Execute this statement: Mean,
    Mean,
// Newbie note: End the current block of code.
}

// Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
#[derive(Clone, Copy, Debug, ValueEnum)]
// Newbie note: Declare an enum so code can choose from named variants.
enum BackendArg {
    // Newbie note: Execute this statement: Auto,
    Auto,
    // Newbie note: Execute this statement: Onnx,
    Onnx,
    // Newbie note: Execute this statement: Rknn,
    Rknn,
// Newbie note: End the current block of code.
}

// Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
#[derive(Clone, Copy, Debug, ValueEnum)]
// Newbie note: Declare an enum so code can choose from named variants.
enum MicPresetArg {
    // Newbie note: Execute this statement: Auto,
    Auto,
    // Newbie note: Execute this statement: Default,
    Default,
    // Newbie note: Execute this statement: Uma16,
    Uma16,
    // Newbie note: Execute this statement: Uma16Mirrored,
    Uma16Mirrored,
    // Newbie note: Execute this statement: Square4,
    Square4,
// Newbie note: End the current block of code.
}

// Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
#[derive(Clone, Copy, Debug, ValueEnum)]
// Newbie note: Declare an enum so code can choose from named variants.
enum RuntimeProfileArg {
    // Newbie note: Execute this statement: Auto,
    Auto,
    // Newbie note: Execute this statement: Orangepi,
    Orangepi,
    // Newbie note: Execute this statement: M4,
    M4,
// Newbie note: End the current block of code.
}

// Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
#[derive(Clone, Copy, Debug)]
// Newbie note: Declare an enum so code can choose from named variants.
enum RuntimeProfile {
    // Newbie note: Execute this statement: OrangePi,
    OrangePi,
    // Newbie note: Execute this statement: M4,
    M4,
    // Newbie note: Execute this statement: Generic,
    Generic,
// Newbie note: End the current block of code.
}

// Newbie note: Declare an enum so code can choose from named variants.
enum ModelRuntime {
    // Newbie note: Execute this statement: Onnx(YamnetModel),
    Onnx(YamnetModel),
    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[cfg(feature = "rknn")]
    // Newbie note: Execute this statement: Rknn(RKNNRuntime),
    Rknn(RKNNRuntime),
// Newbie note: End the current block of code.
}

// Newbie note: Declare a function/method that performs a specific task.
fn detect_runtime_profile(requested: RuntimeProfileArg) -> RuntimeProfile {
    // Newbie note: Branch on pattern matches to handle different cases cleanly.
    match requested {
        // Newbie note: Define trait requirements for this generic type parameter.
        RuntimeProfileArg::Orangepi => RuntimeProfile::OrangePi,
        // Newbie note: Define trait requirements for this generic type parameter.
        RuntimeProfileArg::M4 => RuntimeProfile::M4,
        // Newbie note: Define trait requirements for this generic type parameter.
        RuntimeProfileArg::Auto => {
            // Newbie note: Check a condition and run this block only when it is true.
            if cfg!(target_os = "linux") && std::env::consts::ARCH == "aarch64" {
                // Newbie note: Create a local variable for temporary data.
                let candidates = [
                    // Newbie note: Execute this statement: "/proc/device-tree/model",
                    "/proc/device-tree/model",
                    // Newbie note: Execute this statement: "/sys/firmware/devicetree/base/model",
                    "/sys/firmware/devicetree/base/model",
                // Newbie note: Execute this statement: ];
                ];
                // Newbie note: Loop over values and run this code for each one.
                for path in candidates {
                    // Newbie note: Check a condition and run this block only when it is true.
                    if let Ok(model) = std::fs::read_to_string(path) {
                        // Newbie note: Create a local variable for temporary data.
                        let lower = model.to_lowercase();
                        // Newbie note: Check a condition and run this block only when it is true.
                        if lower.contains("orange pi")
                            // Newbie note: Execute this statement: || lower.contains("rk3588")
                            || lower.contains("rk3588")
                            // Newbie note: Execute this statement: || lower.contains("rockchip")
                            || lower.contains("rockchip")
                        // Newbie note: Start a new block of code.
                        {
                            // Newbie note: Return a value early from this function.
                            return RuntimeProfile::OrangePi;
                        // Newbie note: End the current block of code.
                        }
                    // Newbie note: End the current block of code.
                    }
                // Newbie note: End the current block of code.
                }
            // Newbie note: End the current block of code.
            }
            // Newbie note: Check a condition and run this block only when it is true.
            if cfg!(target_os = "macos") && std::env::consts::ARCH == "aarch64" {
                // Newbie note: Return a value early from this function.
                return RuntimeProfile::M4;
            // Newbie note: End the current block of code.
            }
            // Newbie note: Define trait requirements for this generic type parameter.
            RuntimeProfile::Generic
        // Newbie note: End the current block of code.
        }
    // Newbie note: End the current block of code.
    }
// Newbie note: End the current block of code.
}

// Newbie note: Declare a function/method that performs a specific task.
fn default_ort_threads(profile: RuntimeProfile, user_override: Option<usize>) -> usize {
    // Newbie note: Check a condition and run this block only when it is true.
    if let Some(v) = user_override {
        // Newbie note: Return a value early from this function.
        return v.max(1);
    // Newbie note: End the current block of code.
    }
    // Newbie note: Create a local variable for temporary data.
    let avail = std::thread::available_parallelism()
        // Newbie note: Execute this statement: .map(|n| n.get())
        .map(|n| n.get())
        // Newbie note: Execute this statement: .unwrap_or(1);
        .unwrap_or(1);
    // Newbie note: Branch on pattern matches to handle different cases cleanly.
    match profile {
        // Newbie note: Define trait requirements for this generic type parameter.
        RuntimeProfile::OrangePi => 2usize.min(avail).max(1),
        // Newbie note: Define trait requirements for this generic type parameter.
        RuntimeProfile::M4 => 6usize.min(avail).max(1),
        // Newbie note: Define trait requirements for this generic type parameter.
        RuntimeProfile::Generic => 4usize.min(avail).max(1),
    // Newbie note: End the current block of code.
    }
// Newbie note: End the current block of code.
}

// Newbie note: Declare a function/method that performs a specific task.
fn default_capture_capacities(
    // Newbie note: Execute this statement: profile: RuntimeProfile,
    profile: RuntimeProfile,
    // Newbie note: Execute this statement: queue_override: Option<usize>,
    queue_override: Option<usize>,
    // Newbie note: Execute this statement: pool_override: Option<usize>,
    pool_override: Option<usize>,
// Newbie note: Start a new block for: ) -> (usize, usize).
) -> (usize, usize) {
    // Newbie note: Create a local variable for temporary data.
    let default_queue = match profile {
        // Newbie note: Define trait requirements for this generic type parameter.
        RuntimeProfile::OrangePi => 128,
        // Newbie note: Define trait requirements for this generic type parameter.
        RuntimeProfile::M4 => 64,
        // Newbie note: Define trait requirements for this generic type parameter.
        RuntimeProfile::Generic => 64,
    // Newbie note: End the current block and complete this statement.
    };
    // Newbie note: Create a local variable for temporary data.
    let queue = queue_override.unwrap_or(default_queue).max(4);
    // Newbie note: Create a local variable for temporary data.
    let default_pool = match profile {
        // Newbie note: Define trait requirements for this generic type parameter.
        RuntimeProfile::OrangePi => queue.saturating_mul(3),
        // Newbie note: Define trait requirements for this generic type parameter.
        RuntimeProfile::M4 => queue.saturating_mul(2),
        // Newbie note: Define trait requirements for this generic type parameter.
        RuntimeProfile::Generic => queue.saturating_mul(2),
    // Newbie note: End the current block of code.
    }
    // Newbie note: Execute this statement: .max(8);
    .max(8);
    // Newbie note: Create a local variable for temporary data.
    let pool = pool_override.unwrap_or(default_pool).max(queue);
    // Newbie note: Execute this statement: (queue, pool)
    (queue, pool)
// Newbie note: End the current block of code.
}

// Newbie note: Start an implementation block that adds methods to a type.
impl ModelRuntime {
    // Newbie note: Declare a function/method that performs a specific task.
    fn backend_name(&self) -> &'static str {
        // Newbie note: Branch on pattern matches to handle different cases cleanly.
        match self {
            // Newbie note: Define trait requirements for this generic type parameter.
            ModelRuntime::Onnx(_) => "onnx",
            // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
            #[cfg(feature = "rknn")]
            // Newbie note: Define trait requirements for this generic type parameter.
            ModelRuntime::Rknn(_) => "rknn",
        // Newbie note: End the current block of code.
        }
    // Newbie note: End the current block of code.
    }

    // Newbie note: Declare a function/method that performs a specific task.
    fn has_embeddings(&self) -> bool {
        // Newbie note: Branch on pattern matches to handle different cases cleanly.
        match self {
            // Newbie note: Define trait requirements for this generic type parameter.
            ModelRuntime::Onnx(model) => model.has_embeddings(),
            // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
            #[cfg(feature = "rknn")]
            // Newbie note: Define trait requirements for this generic type parameter.
            ModelRuntime::Rknn(_) => false,
        // Newbie note: End the current block of code.
        }
    // Newbie note: End the current block of code.
    }

    // Newbie note: Declare a function/method that performs a specific task.
    fn describe_io(&self) -> String {
        // Newbie note: Branch on pattern matches to handle different cases cleanly.
        match self {
            // Newbie note: Define trait requirements for this generic type parameter.
            ModelRuntime::Onnx(model) => model.describe_io(),
            // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
            #[cfg(feature = "rknn")]
            // Newbie note: Define trait requirements for this generic type parameter.
            ModelRuntime::Rknn(_) => {
                // Newbie note: Execute this statement: "RKNN backend: spectrogram input [1,96,64], scores output [1,521]".to_string()
                "RKNN backend: spectrogram input [1,96,64], scores output [1,521]".to_string()
            // Newbie note: End the current block of code.
            }
        // Newbie note: End the current block of code.
        }
    // Newbie note: End the current block of code.
    }
// Newbie note: End the current block of code.
}

// Newbie note: Declare an enum so code can choose from named variants.
enum ResamplerMode {
    // Newbie note: Execute this statement: Identity,
    Identity,
    // Newbie note: Execute this statement: Decimate { ratio: usize, taps: Vec<f32> },
    Decimate { ratio: usize, taps: Vec<f32> },
    // Newbie note: Execute this statement: Linear { ratio: f32 },
    Linear { ratio: f32 },
// Newbie note: End the current block of code.
}

// Newbie note: Declare a struct (a custom data type with named fields).
struct Resampler {
    // Newbie note: Execute this statement: mode: ResamplerMode,
    mode: ResamplerMode,
// Newbie note: End the current block of code.
}

// Newbie note: Declare a struct (a custom data type with named fields).
struct AudioRingBuffer {
    // Newbie note: Execute this statement: buffer: Vec<f32>,
    buffer: Vec<f32>,
    // Newbie note: Execute this statement: write_idx: usize,
    write_idx: usize,
    // Newbie note: Execute this statement: len: usize,
    len: usize,
// Newbie note: End the current block of code.
}

// Newbie note: Declare a struct (a custom data type with named fields).
struct InterleavedRingBuffer {
    // Newbie note: Execute this statement: buffer: Vec<f32>,
    buffer: Vec<f32>,
    // Newbie note: Execute this statement: write_frame: usize,
    write_frame: usize,
    // Newbie note: Execute this statement: len_frames: usize,
    len_frames: usize,
    // Newbie note: Execute this statement: channels: usize,
    channels: usize,
// Newbie note: End the current block of code.
}

// Newbie note: Declare a struct (a custom data type with named fields).
struct DoaSmoother {
    // Newbie note: Execute this statement: alpha: f32,
    alpha: f32,
    // Newbie note: Execute this statement: state_xy: Option<(f32, f32)>,
    state_xy: Option<(f32, f32)>,
// Newbie note: End the current block of code.
}

// Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
#[derive(Clone, Copy)]
// Newbie note: Declare a struct (a custom data type with named fields).
struct LatencySample {
    // Newbie note: Execute this statement: fft_ms: f32,
    fft_ms: f32,
    // Newbie note: Execute this statement: inference_ms: f32,
    inference_ms: f32,
    // Newbie note: Execute this statement: stage_ms: f32,
    stage_ms: f32,
    // Newbie note: Execute this statement: loop_ms: f32,
    loop_ms: f32,
    // Newbie note: Execute this statement: frame_period_ms: f32,
    frame_period_ms: f32,
// Newbie note: End the current block of code.
}

// Newbie note: Declare a struct (a custom data type with named fields).
struct LatencyRecordInput<'a> {
    // Newbie note: Execute this statement: frame_start: Instant,
    frame_start: Instant,
    // Newbie note: Execute this statement: frame_done: Instant,
    frame_done: Instant,
    // Newbie note: Execute this statement: backend: &'a str,
    backend: &'a str,
    // Newbie note: Execute this statement: ok_beams: usize,
    ok_beams: usize,
    // Newbie note: Execute this statement: rms: f32,
    rms: f32,
    // Newbie note: Execute this statement: total_fft: Duration,
    total_fft: Duration,
    // Newbie note: Execute this statement: total_inference: Duration,
    total_inference: Duration,
// Newbie note: End the current block of code.
}

// Newbie note: Declare a struct (a custom data type with named fields).
struct LatencyDebug {
    // Newbie note: Execute this statement: samples: VecDeque<LatencySample>,
    samples: VecDeque<LatencySample>,
    // Newbie note: Execute this statement: window_cap: usize,
    window_cap: usize,
    // Newbie note: Execute this statement: report_interval: Duration,
    report_interval: Duration,
    // Newbie note: Execute this statement: last_report: Instant,
    last_report: Instant,
    // Newbie note: Execute this statement: last_frame_start: Option<Instant>,
    last_frame_start: Option<Instant>,
    // Newbie note: Execute this statement: start_time: Instant,
    start_time: Instant,
    // Newbie note: Execute this statement: writer: Option<BufWriter<File>>,
    writer: Option<BufWriter<File>>,
// Newbie note: End the current block of code.
}

// Newbie note: Start an implementation block that adds methods to a type.
impl LatencyDebug {
    // Newbie note: Declare a function/method that performs a specific task.
    fn maybe_new(
        // Newbie note: Execute this statement: enabled: bool,
        enabled: bool,
        // Newbie note: Execute this statement: log_path: Option<&str>,
        log_path: Option<&str>,
        // Newbie note: Execute this statement: report_interval_sec: f32,
        report_interval_sec: f32,
        // Newbie note: Execute this statement: window_cap: usize,
        window_cap: usize,
    // Newbie note: Start a new block for: ) -> anyhow::Result<Option<Self>>.
    ) -> anyhow::Result<Option<Self>> {
        // Newbie note: Check a condition and run this block only when it is true.
        if !enabled {
            // Newbie note: Return a value early from this function.
            return Ok(None);
        // Newbie note: End the current block of code.
        }

        // Newbie note: Create a mutable local variable that can be updated later.
        let mut writer = if let Some(path) = log_path {
            // Newbie note: Create a local variable for temporary data.
            let file = File::create(path).map_err(|err| {
                // Newbie note: Execute this statement: anyhow::anyhow!("failed to create latency log file '{}': {}", path, err)
                anyhow::anyhow!("failed to create latency log file '{}': {}", path, err)
            // Newbie note: Execute this statement: })?;
            })?;
            // Newbie note: Execute this statement: Some(BufWriter::new(file))
            Some(BufWriter::new(file))
        // Newbie note: Start a new block for: } else.
        } else {
            // Newbie note: Execute this statement: None
            None
        // Newbie note: End the current block and complete this statement.
        };

        // Newbie note: Check a condition and run this block only when it is true.
        if let Some(w) = writer.as_mut() {
            // Newbie note: Execute this statement: writeln!(
            writeln!(
                // Newbie note: Execute this statement: w,
                w,
                // Newbie note: Execute this statement: "t_sec,backend,ok_beams,rms,fft_ms,inference_ms,stage_ms,loop_ms,frame_period_ms"
                "t_sec,backend,ok_beams,rms,fft_ms,inference_ms,stage_ms,loop_ms,frame_period_ms"
            // Newbie note: Close this grouped expression or argument list.
            )
            // Newbie note: Execute this statement: .map_err(|err| anyhow::anyhow!("failed to write latency CSV header: {}", err))?;
            .map_err(|err| anyhow::anyhow!("failed to write latency CSV header: {}", err))?;
            // Newbie note: Execute this statement: w.flush()
            w.flush()
                // Newbie note: Execute this statement: .map_err(|err| anyhow::anyhow!("failed to flush latency CSV header: {}", err))?;
                .map_err(|err| anyhow::anyhow!("failed to flush latency CSV header: {}", err))?;
        // Newbie note: End the current block of code.
        }

        // Newbie note: Create a local variable for temporary data.
        let interval = Duration::from_secs_f32(report_interval_sec.clamp(0.1, 120.0));
        // Newbie note: Create a local variable for temporary data.
        let now = Instant::now();
        // Newbie note: Start a new block for: Ok(Some(Self.
        Ok(Some(Self {
            // Newbie note: Execute this statement: samples: VecDeque::with_capacity(window_cap.max(16)),
            samples: VecDeque::with_capacity(window_cap.max(16)),
            // Newbie note: Execute this statement: window_cap: window_cap.max(16),
            window_cap: window_cap.max(16),
            // Newbie note: Execute this statement: report_interval: interval,
            report_interval: interval,
            // Newbie note: Execute this statement: last_report: now,
            last_report: now,
            // Newbie note: Execute this statement: last_frame_start: None,
            last_frame_start: None,
            // Newbie note: Execute this statement: start_time: now,
            start_time: now,
            // Newbie note: Execute this statement: writer,
            writer,
        // Newbie note: Execute this statement: }))
        }))
    // Newbie note: End the current block of code.
    }

    // Newbie note: Declare a function/method that performs a specific task.
    fn record(&mut self, input: LatencyRecordInput<'_>) {
        // Newbie note: Create a local variable for temporary data.
        let fft_ms = input.total_fft.as_secs_f32() * 1000.0;
        // Newbie note: Create a local variable for temporary data.
        let inference_ms = input.total_inference.as_secs_f32() * 1000.0;
        // Newbie note: Create a local variable for temporary data.
        let stage_ms = fft_ms + inference_ms;
        // Newbie note: Create a local variable for temporary data.
        let loop_ms = input
            // Newbie note: Execute this statement: .frame_done
            .frame_done
            // Newbie note: Execute this statement: .duration_since(input.frame_start)
            .duration_since(input.frame_start)
            // Newbie note: Execute this statement: .as_secs_f32()
            .as_secs_f32()
            // Newbie note: Execute this statement: * 1000.0;
            * 1000.0;
        // Newbie note: Create a local variable for temporary data.
        let frame_period_ms = self
            // Newbie note: Execute this statement: .last_frame_start
            .last_frame_start
            // Newbie note: Execute this statement: .map(|prev| input.frame_start.duration_since(prev).as_secs_f32() * 1000.0)
            .map(|prev| input.frame_start.duration_since(prev).as_secs_f32() * 1000.0)
            // Newbie note: Execute this statement: .unwrap_or(f32::NAN);
            .unwrap_or(f32::NAN);
        // Newbie note: Execute this statement: self.last_frame_start = Some(input.frame_start);
        self.last_frame_start = Some(input.frame_start);

        // Newbie note: Check a condition and run this block only when it is true.
        if self.samples.len() == self.window_cap {
            // Newbie note: Create a local variable for temporary data.
            let _ = self.samples.pop_front();
        // Newbie note: End the current block of code.
        }
        // Newbie note: Start a new block for: self.samples.push_back(LatencySample.
        self.samples.push_back(LatencySample {
            // Newbie note: Execute this statement: fft_ms,
            fft_ms,
            // Newbie note: Execute this statement: inference_ms,
            inference_ms,
            // Newbie note: Execute this statement: stage_ms,
            stage_ms,
            // Newbie note: Execute this statement: loop_ms,
            loop_ms,
            // Newbie note: Execute this statement: frame_period_ms,
            frame_period_ms,
        // Newbie note: Execute this statement: });
        });

        // Newbie note: Check a condition and run this block only when it is true.
        if let Some(w) = self.writer.as_mut() {
            // Newbie note: Create a local variable for temporary data.
            let t_sec = input.frame_done.duration_since(self.start_time).as_secs_f32();
            // Newbie note: Check a condition and run this block only when it is true.
            if let Err(err) = writeln!(
                // Newbie note: Execute this statement: w,
                w,
                // Newbie note: Execute this statement: "{:.3},{},{},{:.6},{:.3},{:.3},{:.3},{:.3},{:.3}",
                "{:.3},{},{},{:.6},{:.3},{:.3},{:.3},{:.3},{:.3}",
                // Newbie note: Execute this statement: t_sec,
                t_sec,
                // Newbie note: Execute this statement: input.backend,
                input.backend,
                // Newbie note: Execute this statement: input.ok_beams,
                input.ok_beams,
                // Newbie note: Execute this statement: input.rms,
                input.rms,
                // Newbie note: Execute this statement: fft_ms,
                fft_ms,
                // Newbie note: Execute this statement: inference_ms,
                inference_ms,
                // Newbie note: Execute this statement: stage_ms,
                stage_ms,
                // Newbie note: Execute this statement: loop_ms,
                loop_ms,
                // Newbie note: Execute this statement: frame_period_ms
                frame_period_ms
            // Newbie note: Start a new block for: ).
            ) {
                // Newbie note: Execute this statement: eprintln!(
                eprintln!(
                    // Newbie note: Execute this statement: "Latency debug warning: disabling CSV logging after write failure: {}",
                    "Latency debug warning: disabling CSV logging after write failure: {}",
                    // Newbie note: Execute this statement: err
                    err
                // Newbie note: Execute this statement: );
                );
                // Newbie note: Execute this statement: self.writer = None;
                self.writer = None;
            // Newbie note: End the current block of code.
            }
        // Newbie note: End the current block of code.
        }

        // Newbie note: Execute this statement: self.maybe_report(input.frame_done);
        self.maybe_report(input.frame_done);
    // Newbie note: End the current block of code.
    }

    // Newbie note: Declare a function/method that performs a specific task.
    fn maybe_report(&mut self, now: Instant) {
        // Newbie note: Check a condition and run this block only when it is true.
        if now.duration_since(self.last_report) < self.report_interval {
            // Newbie note: Execute this statement: return;
            return;
        // Newbie note: End the current block of code.
        }
        // Newbie note: Execute this statement: self.last_report = now;
        self.last_report = now;

        // Newbie note: Create a local variable for temporary data.
        let (fft_mean, fft_p50, fft_p95) = match self.stats(|s| s.fft_ms) {
            // Newbie note: Execute this statement: Some(v) => v,
            Some(v) => v,
            // Newbie note: Execute this statement: None => return,
            None => return,
        // Newbie note: End the current block and complete this statement.
        };
        // Newbie note: Create a local variable for temporary data.
        let (inf_mean, inf_p50, inf_p95) = match self.stats(|s| s.inference_ms) {
            // Newbie note: Execute this statement: Some(v) => v,
            Some(v) => v,
            // Newbie note: Execute this statement: None => return,
            None => return,
        // Newbie note: End the current block and complete this statement.
        };
        // Newbie note: Create a local variable for temporary data.
        let (stage_mean, stage_p50, stage_p95) = match self.stats(|s| s.stage_ms) {
            // Newbie note: Execute this statement: Some(v) => v,
            Some(v) => v,
            // Newbie note: Execute this statement: None => return,
            None => return,
        // Newbie note: End the current block and complete this statement.
        };
        // Newbie note: Create a local variable for temporary data.
        let (loop_mean, loop_p50, loop_p95) = match self.stats(|s| s.loop_ms) {
            // Newbie note: Execute this statement: Some(v) => v,
            Some(v) => v,
            // Newbie note: Execute this statement: None => return,
            None => return,
        // Newbie note: End the current block and complete this statement.
        };
        // Newbie note: Create a local variable for temporary data.
        let (period_mean, period_p50, period_p95) = self
            // Newbie note: Execute this statement: .stats(|s| s.frame_period_ms)
            .stats(|s| s.frame_period_ms)
            // Newbie note: Execute this statement: .unwrap_or((f32::NAN, f32::NAN, f32::NAN));
            .unwrap_or((f32::NAN, f32::NAN, f32::NAN));

        // Newbie note: Execute this statement: eprintln!(
        eprintln!(
            // Newbie note: Execute this statement: "Latency stats (n={}): fft ms mean/p50/p95={:.2}/{:.2}/{:.2} | inf ms mean/p50/p95={:.2}/{:.2}/{:.2} | stage ms mean/...
            "Latency stats (n={}): fft ms mean/p50/p95={:.2}/{:.2}/{:.2} | inf ms mean/p50/p95={:.2}/{:.2}/{:.2} | stage ms mean/p50/p95={:.2}/{:.2}/{:.2} | loop ms mean/p50/p95={:.2}/{:.2}/{:.2} | frame_period ms mean/p50/p95={:.2}/{:.2}/{:.2}",
            // Newbie note: Execute this statement: self.samples.len(),
            self.samples.len(),
            // Newbie note: Execute this statement: fft_mean,
            fft_mean,
            // Newbie note: Execute this statement: fft_p50,
            fft_p50,
            // Newbie note: Execute this statement: fft_p95,
            fft_p95,
            // Newbie note: Execute this statement: inf_mean,
            inf_mean,
            // Newbie note: Execute this statement: inf_p50,
            inf_p50,
            // Newbie note: Execute this statement: inf_p95,
            inf_p95,
            // Newbie note: Execute this statement: stage_mean,
            stage_mean,
            // Newbie note: Execute this statement: stage_p50,
            stage_p50,
            // Newbie note: Execute this statement: stage_p95,
            stage_p95,
            // Newbie note: Execute this statement: loop_mean,
            loop_mean,
            // Newbie note: Execute this statement: loop_p50,
            loop_p50,
            // Newbie note: Execute this statement: loop_p95,
            loop_p95,
            // Newbie note: Execute this statement: period_mean,
            period_mean,
            // Newbie note: Execute this statement: period_p50,
            period_p50,
            // Newbie note: Execute this statement: period_p95
            period_p95
        // Newbie note: Execute this statement: );
        );

        // Newbie note: Check a condition and run this block only when it is true.
        if let Some(w) = self.writer.as_mut() {
            // Newbie note: Create a local variable for temporary data.
            let _ = w.flush();
        // Newbie note: End the current block of code.
        }
    // Newbie note: End the current block of code.
    }

    // Newbie note: Declare a function/method that performs a specific task.
    fn stats<F>(&self, map: F) -> Option<(f32, f32, f32)>
    // Newbie note: Start extra trait bounds that constrain generic types.
    where
        // Newbie note: Define trait requirements for this generic type parameter.
        F: Fn(&LatencySample) -> f32,
    // Newbie note: Start a new block of code.
    {
        // Newbie note: Create a mutable local variable that can be updated later.
        let mut values: Vec<f32> = self
            // Newbie note: Execute this statement: .samples
            .samples
            // Newbie note: Execute this statement: .iter()
            .iter()
            // Newbie note: Execute this statement: .map(map)
            .map(map)
            // Newbie note: Execute this statement: .filter(|v| v.is_finite())
            .filter(|v| v.is_finite())
            // Newbie note: Execute this statement: .collect();
            .collect();
        // Newbie note: Check a condition and run this block only when it is true.
        if values.is_empty() {
            // Newbie note: Return a value early from this function.
            return None;
        // Newbie note: End the current block of code.
        }
        // Newbie note: Execute this statement: values.sort_by(f32::total_cmp);
        values.sort_by(f32::total_cmp);
        // Newbie note: Create a local variable for temporary data.
        let len = values.len();
        // Newbie note: Create a local variable for temporary data.
        let mean = values.iter().sum::<f32>() / len as f32;
        // Newbie note: Create a local variable for temporary data.
        let p50 = values[len / 2];
        // Newbie note: Create a local variable for temporary data.
        let p95_idx = ((len as f32 * 0.95).ceil() as usize)
            // Newbie note: Execute this statement: .saturating_sub(1)
            .saturating_sub(1)
            // Newbie note: Execute this statement: .min(len.saturating_sub(1));
            .min(len.saturating_sub(1));
        // Newbie note: Create a local variable for temporary data.
        let p95 = values[p95_idx];
        // Newbie note: Execute this statement: Some((mean, p50, p95))
        Some((mean, p50, p95))
    // Newbie note: End the current block of code.
    }
// Newbie note: End the current block of code.
}

// Newbie note: Start an implementation block that adds methods to a type.
impl DoaSmoother {
    // Newbie note: Declare a function/method that performs a specific task.
    fn new(alpha: f32) -> Self {
        // Newbie note: Start a new block for: Self.
        Self {
            // Newbie note: Execute this statement: alpha: alpha.clamp(0.0, 0.9999),
            alpha: alpha.clamp(0.0, 0.9999),
            // Newbie note: Execute this statement: state_xy: None,
            state_xy: None,
        // Newbie note: End the current block of code.
        }
    // Newbie note: End the current block of code.
    }

    // Newbie note: Declare a function/method that performs a specific task.
    fn update_deg(&mut self, doa_deg: f32) -> f32 {
        // Newbie note: Check a condition and run this block only when it is true.
        if self.alpha <= 0.0 {
            // Newbie note: Return a value early from this function.
            return doa_deg;
        // Newbie note: End the current block of code.
        }
        // Newbie note: Create a local variable for temporary data.
        let rad = doa_deg.to_radians();
        // Newbie note: Create a local variable for temporary data.
        let x = rad.cos();
        // Newbie note: Create a local variable for temporary data.
        let y = rad.sin();
        // Newbie note: Create a local variable for temporary data.
        let (sx, sy) = match self.state_xy {
            // Newbie note: Execute this statement: None => (x, y),
            None => (x, y),
            // Newbie note: Start a new block for: Some((sx, sy)) =>.
            Some((sx, sy)) => {
                // Newbie note: Create a local variable for temporary data.
                let a = self.alpha;
                // Newbie note: Create a local variable for temporary data.
                let nx = a * sx + (1.0 - a) * x;
                // Newbie note: Create a local variable for temporary data.
                let ny = a * sy + (1.0 - a) * y;
                // Re-normalize to keep a stable direction vector.
                // Newbie note: Create a local variable for temporary data.
                let norm = (nx * nx + ny * ny).sqrt().max(1e-9);
                // Newbie note: Execute this statement: (nx / norm, ny / norm)
                (nx / norm, ny / norm)
            // Newbie note: End the current block of code.
            }
        // Newbie note: End the current block and complete this statement.
        };
        // Newbie note: Execute this statement: self.state_xy = Some((sx, sy));
        self.state_xy = Some((sx, sy));
        // Newbie note: Execute this statement: sy.atan2(sx).to_degrees()
        sy.atan2(sx).to_degrees()
    // Newbie note: End the current block of code.
    }
// Newbie note: End the current block of code.
}



// Newbie note: Declare a function/method that performs a specific task.
fn init_fused_scores(
    // Newbie note: Execute this statement: strategy: BeamFusionArg,
    strategy: BeamFusionArg,
    // Newbie note: Execute this statement: len: usize,
    len: usize,
    // Newbie note: Execute this statement: primary: &mut Vec<f32>,
    primary: &mut Vec<f32>,
    // Newbie note: Execute this statement: secondary: &mut Vec<f32>,
    secondary: &mut Vec<f32>,
// Newbie note: Start a new block for: ).
) {
    // Newbie note: Check a condition and run this block only when it is true.
    if primary.len() != len {
        // Newbie note: Execute this statement: primary.clear();
        primary.clear();
        // Newbie note: Execute this statement: primary.resize(len, 0.0);
        primary.resize(len, 0.0);
    // Newbie note: End the current block of code.
    }
    // Newbie note: Branch on pattern matches to handle different cases cleanly.
    match strategy {
        // Newbie note: Define trait requirements for this generic type parameter.
        BeamFusionArg::Max | BeamFusionArg::Mean => {
            // Newbie note: Execute this statement: primary.fill(0.0);
            primary.fill(0.0);
            // Newbie note: Execute this statement: secondary.clear();
            secondary.clear();
        // Newbie note: End the current block of code.
        }
        // Newbie note: Define trait requirements for this generic type parameter.
        BeamFusionArg::Max2Mean => {
            // Newbie note: Execute this statement: primary.fill(f32::NEG_INFINITY);
            primary.fill(f32::NEG_INFINITY);
            // Newbie note: Check a condition and run this block only when it is true.
            if secondary.len() != len {
                // Newbie note: Execute this statement: secondary.clear();
                secondary.clear();
                // Newbie note: Execute this statement: secondary.resize(len, f32::NEG_INFINITY);
                secondary.resize(len, f32::NEG_INFINITY);
            // Newbie note: Start a new block for: } else.
            } else {
                // Newbie note: Execute this statement: secondary.fill(f32::NEG_INFINITY);
                secondary.fill(f32::NEG_INFINITY);
            // Newbie note: End the current block of code.
            }
        // Newbie note: End the current block of code.
        }
    // Newbie note: End the current block of code.
    }
// Newbie note: End the current block of code.
}

// Newbie note: Declare a function/method that performs a specific task.
fn fuse_scores_one_beam(
    // Newbie note: Execute this statement: strategy: BeamFusionArg,
    strategy: BeamFusionArg,
    // Newbie note: Execute this statement: primary: &mut Vec<f32>,
    primary: &mut Vec<f32>,
    // Newbie note: Execute this statement: secondary: &mut Vec<f32>,
    secondary: &mut Vec<f32>,
    // Newbie note: Execute this statement: beam_scores: &[f32],
    beam_scores: &[f32],
// Newbie note: Start a new block for: ).
) {
    // Newbie note: Check a condition and run this block only when it is true.
    if primary.len() != beam_scores.len() {
        // Newbie note: Execute this statement: init_fused_scores(strategy, beam_scores.len(), primary, secondary);
        init_fused_scores(strategy, beam_scores.len(), primary, secondary);
    // Newbie note: End the current block of code.
    }
    // Newbie note: Branch on pattern matches to handle different cases cleanly.
    match strategy {
        // Newbie note: Define trait requirements for this generic type parameter.
        BeamFusionArg::Max => {
            // Newbie note: Loop over values and run this code for each one.
            for (dst, src) in primary.iter_mut().zip(beam_scores.iter()) {
                // Newbie note: Create a local variable for temporary data.
                let v = if src.is_finite() { *src } else { 0.0 };
                // Newbie note: Check a condition and run this block only when it is true.
                if v > *dst {
                    // Newbie note: Execute this statement: *dst = v;
                    *dst = v;
                // Newbie note: End the current block of code.
                }
            // Newbie note: End the current block of code.
            }
        // Newbie note: End the current block of code.
        }
        // Newbie note: Define trait requirements for this generic type parameter.
        BeamFusionArg::Mean => {
            // Newbie note: Loop over values and run this code for each one.
            for (dst, src) in primary.iter_mut().zip(beam_scores.iter()) {
                // Newbie note: Create a local variable for temporary data.
                let v = if src.is_finite() { *src } else { 0.0 };
                // Newbie note: Execute this statement: *dst += v;
                *dst += v;
            // Newbie note: End the current block of code.
            }
        // Newbie note: End the current block of code.
        }
        // Newbie note: Define trait requirements for this generic type parameter.
        BeamFusionArg::Max2Mean => {
            // Newbie note: Loop over values and run this code for each one.
            for ((best, second), src) in primary
                // Newbie note: Execute this statement: .iter_mut()
                .iter_mut()
                // Newbie note: Execute this statement: .zip(secondary.iter_mut())
                .zip(secondary.iter_mut())
                // Newbie note: Execute this statement: .zip(beam_scores.iter())
                .zip(beam_scores.iter())
            // Newbie note: Start a new block of code.
            {
                // Newbie note: Create a local variable for temporary data.
                let v = if src.is_finite() { *src } else { 0.0 };
                // Newbie note: Check a condition and run this block only when it is true.
                if v >= *best {
                    // Newbie note: Execute this statement: *second = *best;
                    *second = *best;
                    // Newbie note: Execute this statement: *best = v;
                    *best = v;
                // Newbie note: Start a new block for: } else if v > *second.
                } else if v > *second {
                    // Newbie note: Execute this statement: *second = v;
                    *second = v;
                // Newbie note: End the current block of code.
                }
            // Newbie note: End the current block of code.
            }
        // Newbie note: End the current block of code.
        }
    // Newbie note: End the current block of code.
    }
// Newbie note: End the current block of code.
}

// Newbie note: Declare a function/method that performs a specific task.
fn finalize_fused_scores(
    // Newbie note: Execute this statement: strategy: BeamFusionArg,
    strategy: BeamFusionArg,
    // Newbie note: Execute this statement: primary: &mut Vec<f32>,
    primary: &mut Vec<f32>,
    // Newbie note: Execute this statement: secondary: &[f32],
    secondary: &[f32],
    // Newbie note: Execute this statement: contributors: usize,
    contributors: usize,
// Newbie note: Start a new block for: ).
) {
    // Newbie note: Check a condition and run this block only when it is true.
    if contributors == 0 {
        // Newbie note: Execute this statement: primary.clear();
        primary.clear();
        // Newbie note: Execute this statement: return;
        return;
    // Newbie note: End the current block of code.
    }

    // Newbie note: Branch on pattern matches to handle different cases cleanly.
    match strategy {
        // Newbie note: Define trait requirements for this generic type parameter.
        BeamFusionArg::Max => {}
        // Newbie note: Define trait requirements for this generic type parameter.
        BeamFusionArg::Mean => {
            // Newbie note: Create a local variable for temporary data.
            let inv = 1.0f32 / contributors as f32;
            // Newbie note: Loop over values and run this code for each one.
            for score in primary.iter_mut() {
                // Newbie note: Execute this statement: *score = (*score * inv).clamp(0.0, 1.0);
                *score = (*score * inv).clamp(0.0, 1.0);
            // Newbie note: End the current block of code.
            }
        // Newbie note: End the current block of code.
        }
        // Newbie note: Define trait requirements for this generic type parameter.
        BeamFusionArg::Max2Mean => {
            // Newbie note: Check a condition and run this block only when it is true.
            if contributors >= 2 {
                // Newbie note: Loop over values and run this code for each one.
                for (best, second) in primary.iter_mut().zip(secondary.iter()) {
                    // Newbie note: Check a condition and run this block only when it is true.
                    if second.is_finite() {
                        // Newbie note: Execute this statement: *best = 0.5 * (*best + *second);
                        *best = 0.5 * (*best + *second);
                    // Newbie note: End the current block of code.
                    }
                // Newbie note: End the current block of code.
                }
            // Newbie note: End the current block of code.
            }
            // Newbie note: Loop over values and run this code for each one.
            for score in primary.iter_mut() {
                // Newbie note: Check a condition and run this block only when it is true.
                if !score.is_finite() {
                    // Newbie note: Execute this statement: *score = 0.0;
                    *score = 0.0;
                // Newbie note: Start a new block for: } else.
                } else {
                    // Newbie note: Execute this statement: *score = (*score).clamp(0.0, 1.0);
                    *score = (*score).clamp(0.0, 1.0);
                // Newbie note: End the current block of code.
                }
            // Newbie note: End the current block of code.
            }
        // Newbie note: End the current block of code.
        }
    // Newbie note: End the current block of code.
    }
// Newbie note: End the current block of code.
}

// Newbie note: Declare a function/method that performs a specific task.
fn resolve_custom_head_thresholds(
    // Newbie note: Execute this statement: source: CustomHeadThresholdSourceArg,
    source: CustomHeadThresholdSourceArg,
    // Newbie note: Execute this statement: global_on: f32,
    global_on: f32,
    // Newbie note: Execute this statement: global_off: f32,
    global_off: f32,
    // Newbie note: Execute this statement: artifact: Option<(f32, f32)>,
    artifact: Option<(f32, f32)>,
// Newbie note: Start a new block for: ) -> (f32, f32, bool).
) -> (f32, f32, bool) {
    // Newbie note: Branch on pattern matches to handle different cases cleanly.
    match source {
        // Newbie note: Define trait requirements for this generic type parameter.
        CustomHeadThresholdSourceArg::Global => (global_on, global_off, false),
        // Newbie note: Define trait requirements for this generic type parameter.
        CustomHeadThresholdSourceArg::Artifact => {
            // Newbie note: Check a condition and run this block only when it is true.
            if let Some((on, off)) = artifact {
                // Newbie note: Execute this statement: (on, off, true)
                (on, off, true)
            // Newbie note: Start a new block for: } else.
            } else {
                // Newbie note: Execute this statement: (global_on, global_off, false)
                (global_on, global_off, false)
            // Newbie note: End the current block of code.
            }
        // Newbie note: End the current block of code.
        }
    // Newbie note: End the current block of code.
    }
// Newbie note: End the current block of code.
}

// Newbie note: Declare a struct (a custom data type with named fields).
struct CustomHeadRuntime {
    // Newbie note: Execute this statement: head: CustomHead,
    head: CustomHead,
    // Newbie note: Execute this statement: smoother: MovingAverage,
    smoother: MovingAverage,
    // Newbie note: Execute this statement: hysteresis: Hysteresis,
    hysteresis: Hysteresis,
    // Newbie note: Execute this statement: off_threshold: f32,
    off_threshold: f32,
    // Newbie note: Execute this statement: enabled: bool,
    enabled: bool,
// Newbie note: End the current block of code.
}

// Newbie note: Start an implementation block that adds methods to a type.
impl AudioRingBuffer {
    // Newbie note: Declare a function/method that performs a specific task.
    fn new(capacity: usize) -> Self {
        // Newbie note: Create a local variable for temporary data.
        let cap = capacity.max(1);
        // Newbie note: Start a new block for: Self.
        Self {
            // Newbie note: Execute this statement: buffer: vec![0.0; cap],
            buffer: vec![0.0; cap],
            // Newbie note: Execute this statement: write_idx: 0,
            write_idx: 0,
            // Newbie note: Execute this statement: len: 0,
            len: 0,
        // Newbie note: End the current block of code.
        }
    // Newbie note: End the current block of code.
    }

    // Newbie note: Declare a function/method that performs a specific task.
    fn len(&self) -> usize {
        // Newbie note: Execute this statement: self.len
        self.len
    // Newbie note: End the current block of code.
    }

    // Newbie note: Declare a function/method that performs a specific task.
    fn push_slice(&mut self, samples: &[f32]) {
        // Newbie note: Create a local variable for temporary data.
        let cap = self.buffer.len();
        // Newbie note: Loop over values and run this code for each one.
        for &sample in samples {
            // Newbie note: Execute this statement: self.buffer[self.write_idx] = sample;
            self.buffer[self.write_idx] = sample;
            // Newbie note: Execute this statement: self.write_idx += 1;
            self.write_idx += 1;
            // Newbie note: Check a condition and run this block only when it is true.
            if self.write_idx == cap {
                // Newbie note: Execute this statement: self.write_idx = 0;
                self.write_idx = 0;
            // Newbie note: End the current block of code.
            }
            // Newbie note: Check a condition and run this block only when it is true.
            if self.len < cap {
                // Newbie note: Execute this statement: self.len += 1;
                self.len += 1;
            // Newbie note: End the current block of code.
            }
        // Newbie note: End the current block of code.
        }
    // Newbie note: End the current block of code.
    }

    // Newbie note: Declare a function/method that performs a specific task.
    fn latest_into(&self, count: usize, out: &mut Vec<f32>) {
        // Newbie note: Create a local variable for temporary data.
        let n = count.min(self.len);
        // Newbie note: Execute this statement: out.clear();
        out.clear();
        // Newbie note: Execute this statement: out.resize(n, 0.0);
        out.resize(n, 0.0);
        // Newbie note: Check a condition and run this block only when it is true.
        if n == 0 {
            // Newbie note: Execute this statement: return;
            return;
        // Newbie note: End the current block of code.
        }

        // Newbie note: Create a local variable for temporary data.
        let cap = self.buffer.len();
        // Newbie note: Create a local variable for temporary data.
        let end = self.write_idx;
        // Newbie note: Create a local variable for temporary data.
        let start = (end + cap - n) % cap;
        // Newbie note: Check a condition and run this block only when it is true.
        if start + n <= cap {
            // Newbie note: Execute this statement: out.copy_from_slice(&self.buffer[start..start + n]);
            out.copy_from_slice(&self.buffer[start..start + n]);
        // Newbie note: Start a new block for: } else.
        } else {
            // Newbie note: Create a local variable for temporary data.
            let first = cap - start;
            // Newbie note: Execute this statement: out[..first].copy_from_slice(&self.buffer[start..]);
            out[..first].copy_from_slice(&self.buffer[start..]);
            // Newbie note: Execute this statement: out[first..].copy_from_slice(&self.buffer[..(n - first)]);
            out[first..].copy_from_slice(&self.buffer[..(n - first)]);
        // Newbie note: End the current block of code.
        }
    // Newbie note: End the current block of code.
    }
// Newbie note: End the current block of code.
}

// Newbie note: Start an implementation block that adds methods to a type.
impl Resampler {
    // Newbie note: Declare a function/method that performs a specific task.
    fn new(device_rate: u32) -> Self {
        // Newbie note: Check a condition and run this block only when it is true.
        if device_rate == SAMPLE_RATE {
            // Newbie note: Return a value early from this function.
            return Self {
                // Newbie note: Execute this statement: mode: ResamplerMode::Identity,
                mode: ResamplerMode::Identity,
            // Newbie note: End the current block and complete this statement.
            };
        // Newbie note: End the current block of code.
        }

        // Newbie note: Create a local variable for temporary data.
        let ratio = device_rate as f32 / SAMPLE_RATE as f32;
        // Newbie note: Create a local variable for temporary data.
        let rounded_ratio = ratio.round();
        // Newbie note: Check a condition and run this block only when it is true.
        if (ratio - rounded_ratio).abs() < 0.01 && rounded_ratio >= 2.0 {
            // Newbie note: Create a local variable for temporary data.
            let int_ratio = rounded_ratio as usize;
            // Slightly conservative cutoff to suppress aliasing.
            // Newbie note: Create a local variable for temporary data.
            let cutoff = 0.45 / int_ratio as f32;
            // Newbie note: Create a local variable for temporary data.
            let taps = design_lowpass_fir(31, cutoff);
            // Newbie note: Return a value early from this function.
            return Self {
                // Newbie note: Start a new block for: mode: ResamplerMode::Decimate.
                mode: ResamplerMode::Decimate {
                    // Newbie note: Execute this statement: ratio: int_ratio,
                    ratio: int_ratio,
                    // Newbie note: Execute this statement: taps,
                    taps,
                // Newbie note: Execute this statement: },
                },
            // Newbie note: End the current block and complete this statement.
            };
        // Newbie note: End the current block of code.
        }

        // Newbie note: Start a new block for: Self.
        Self {
            // Newbie note: Execute this statement: mode: ResamplerMode::Linear { ratio },
            mode: ResamplerMode::Linear { ratio },
        // Newbie note: End the current block of code.
        }
    // Newbie note: End the current block of code.
    }

    // Newbie note: Declare a function/method that performs a specific task.
    fn process<'a>(&self, input: &'a [f32], output: &'a mut Vec<f32>) -> &'a [f32] {
        // Newbie note: Branch on pattern matches to handle different cases cleanly.
        match &self.mode {
            // Newbie note: Define trait requirements for this generic type parameter.
            ResamplerMode::Identity => input,
            // Newbie note: Define trait requirements for this generic type parameter.
            ResamplerMode::Decimate { ratio, taps } => {
                // Newbie note: Execute this statement: decimate_fir(input, *ratio, taps, output);
                decimate_fir(input, *ratio, taps, output);
                // Newbie note: Execute this statement: clamp_to_chunk(output);
                clamp_to_chunk(output);
                // Newbie note: Execute this statement: output.as_slice()
                output.as_slice()
            // Newbie note: End the current block of code.
            }
            // Newbie note: Define trait requirements for this generic type parameter.
            ResamplerMode::Linear { ratio } => {
                // Newbie note: Execute this statement: resample_linear(input, *ratio, output);
                resample_linear(input, *ratio, output);
                // Newbie note: Execute this statement: clamp_to_chunk(output);
                clamp_to_chunk(output);
                // Newbie note: Execute this statement: output.as_slice()
                output.as_slice()
            // Newbie note: End the current block of code.
            }
        // Newbie note: End the current block of code.
        }
    // Newbie note: End the current block of code.
    }
// Newbie note: End the current block of code.
}

// Newbie note: Declare a function/method that performs a specific task.
fn clamp_to_chunk(samples: &mut Vec<f32>) {
    // Newbie note: Check a condition and run this block only when it is true.
    if samples.len() < CHUNK_SAMPLES {
        // Newbie note: Execute this statement: samples.resize(CHUNK_SAMPLES, 0.0);
        samples.resize(CHUNK_SAMPLES, 0.0);
    // Newbie note: Start a new block for: } else if samples.len() > CHUNK_SAMPLES.
    } else if samples.len() > CHUNK_SAMPLES {
        // Newbie note: Execute this statement: samples.truncate(CHUNK_SAMPLES);
        samples.truncate(CHUNK_SAMPLES);
    // Newbie note: End the current block of code.
    }
// Newbie note: End the current block of code.
}

// Newbie note: Declare a function/method that performs a specific task.
fn decimate_fir(input: &[f32], ratio: usize, taps: &[f32], output: &mut Vec<f32>) {
    // Newbie note: Execute this statement: output.clear();
    output.clear();
    // Newbie note: Check a condition and run this block only when it is true.
    if ratio == 0 || input.is_empty() {
        // Newbie note: Execute this statement: return;
        return;
    // Newbie note: End the current block of code.
    }

    // Newbie note: Create a local variable for temporary data.
    let out_len = input.len() / ratio;
    // Newbie note: Create a local variable for temporary data.
    let half = taps.len() / 2;
    // Newbie note: Execute this statement: output.resize(out_len, 0.0);
    output.resize(out_len, 0.0);

    // Newbie note: Loop over values and run this code for each one.
    for (out_idx, dst) in output.iter_mut().enumerate() {
        // Newbie note: Create a local variable for temporary data.
        let center = out_idx * ratio;
        // Newbie note: Create a mutable local variable that can be updated later.
        let mut acc = 0.0f32;

        // Newbie note: Loop over values and run this code for each one.
        for (tap_idx, &coef) in taps.iter().enumerate() {
            // Newbie note: Create a local variable for temporary data.
            let src = center as isize + tap_idx as isize - half as isize;
            // Newbie note: Create a local variable for temporary data.
            let src = src.clamp(0, (input.len() - 1) as isize) as usize;
            // Newbie note: Execute this statement: acc += input[src] * coef;
            acc += input[src] * coef;
        // Newbie note: End the current block of code.
        }

        // Newbie note: Execute this statement: *dst = acc;
        *dst = acc;
    // Newbie note: End the current block of code.
    }
// Newbie note: End the current block of code.
}

// Newbie note: Declare a function/method that performs a specific task.
fn design_lowpass_fir(num_taps: usize, cutoff: f32) -> Vec<f32> {
    // Newbie note: Create a mutable local variable that can be updated later.
    let mut taps = vec![0.0; num_taps];
    // Newbie note: Create a local variable for temporary data.
    let center = (num_taps - 1) as f32 * 0.5;

    // Newbie note: Loop over values and run this code for each one.
    for (i, tap) in taps.iter_mut().enumerate() {
        // Newbie note: Create a local variable for temporary data.
        let n = i as f32 - center;
        // Newbie note: Create a local variable for temporary data.
        let sinc = if n == 0.0 {
            // Newbie note: Execute this statement: 2.0 * cutoff
            2.0 * cutoff
        // Newbie note: Start a new block for: } else.
        } else {
            // Newbie note: Execute this statement: (2.0 * std::f32::consts::PI * cutoff * n).sin() / (std::f32::consts::PI * n)
            (2.0 * std::f32::consts::PI * cutoff * n).sin() / (std::f32::consts::PI * n)
        // Newbie note: End the current block and complete this statement.
        };
        // Newbie note: Create a local variable for temporary data.
        let window =
            // Newbie note: Execute this statement: 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / (num_taps as f32 - 1.0)).cos();
            0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / (num_taps as f32 - 1.0)).cos();
        // Newbie note: Execute this statement: *tap = sinc * window;
        *tap = sinc * window;
    // Newbie note: End the current block of code.
    }

    // Newbie note: Create a local variable for temporary data.
    let norm: f32 = taps.iter().sum();
    // Newbie note: Check a condition and run this block only when it is true.
    if norm != 0.0 {
        // Newbie note: Loop over values and run this code for each one.
        for tap in &mut taps {
            // Newbie note: Execute this statement: *tap /= norm;
            *tap /= norm;
        // Newbie note: End the current block of code.
        }
    // Newbie note: End the current block of code.
    }

    // Newbie note: Execute this statement: taps
    taps
// Newbie note: End the current block of code.
}

// Newbie note: Start an implementation block that adds methods to a type.
impl InterleavedRingBuffer {
    // Newbie note: Declare a function/method that performs a specific task.
    fn new(capacity_frames: usize, channels: usize) -> Self {
        // Newbie note: Create a local variable for temporary data.
        let ch = channels.max(1);
        // Newbie note: Create a local variable for temporary data.
        let cap_frames = capacity_frames.max(1);
        // Newbie note: Start a new block for: Self.
        Self {
            // Newbie note: Execute this statement: buffer: vec![0.0; cap_frames * ch],
            buffer: vec![0.0; cap_frames * ch],
            // Newbie note: Execute this statement: write_frame: 0,
            write_frame: 0,
            // Newbie note: Execute this statement: len_frames: 0,
            len_frames: 0,
            // Newbie note: Execute this statement: channels: ch,
            channels: ch,
        // Newbie note: End the current block of code.
        }
    // Newbie note: End the current block of code.
    }

    // Newbie note: Declare a function/method that performs a specific task.
    fn len_frames(&self) -> usize {
        // Newbie note: Execute this statement: self.len_frames
        self.len_frames
    // Newbie note: End the current block of code.
    }

    // Newbie note: Declare a function/method that performs a specific task.
    fn push_interleaved(&mut self, interleaved: &[f32]) {
        // Newbie note: Create a local variable for temporary data.
        let ch = self.channels;
        // Newbie note: Check a condition and run this block only when it is true.
        if ch == 0 {
            // Newbie note: Execute this statement: return;
            return;
        // Newbie note: End the current block of code.
        }
        // Newbie note: Create a local variable for temporary data.
        let frame_count = interleaved.len() / ch;
        // Newbie note: Check a condition and run this block only when it is true.
        if frame_count == 0 {
            // Newbie note: Execute this statement: return;
            return;
        // Newbie note: End the current block of code.
        }

        // Newbie note: Create a local variable for temporary data.
        let cap_frames = self.buffer.len() / ch;
        // Newbie note: Create a mutable local variable that can be updated later.
        let mut frames_remaining = frame_count.min(cap_frames);

        // If input block is larger than capacity, keep only the tail.
        // Newbie note: Create a local variable for temporary data.
        let start_sample = (frame_count - frames_remaining) * ch;
        // Newbie note: Create a local variable for temporary data.
        let src = &interleaved[start_sample..start_sample + frames_remaining * ch];

        // Newbie note: Create a local variable for temporary data.
        let first_frames = frames_remaining.min(cap_frames - self.write_frame);
        // Newbie note: Create a local variable for temporary data.
        let first_samples = first_frames * ch;
        // Newbie note: Create a local variable for temporary data.
        let dst_start = self.write_frame * ch;
        // Newbie note: Execute this statement: self.buffer[dst_start..dst_start + first_samples].copy_from_slice(&src[..first_samples]);
        self.buffer[dst_start..dst_start + first_samples].copy_from_slice(&src[..first_samples]);
        // Newbie note: Execute this statement: self.write_frame = (self.write_frame + first_frames) % cap_frames;
        self.write_frame = (self.write_frame + first_frames) % cap_frames;
        // Newbie note: Execute this statement: frames_remaining -= first_frames;
        frames_remaining -= first_frames;

        // Newbie note: Check a condition and run this block only when it is true.
        if frames_remaining > 0 {
            // Newbie note: Create a local variable for temporary data.
            let remaining_samples = frames_remaining * ch;
            // Newbie note: Execute this statement: self.buffer[..remaining_samples]
            self.buffer[..remaining_samples]
                // Newbie note: Execute this statement: .copy_from_slice(&src[first_samples..first_samples + remaining_samples]);
                .copy_from_slice(&src[first_samples..first_samples + remaining_samples]);
            // Newbie note: Execute this statement: self.write_frame = frames_remaining % cap_frames;
            self.write_frame = frames_remaining % cap_frames;
        // Newbie note: End the current block of code.
        }

        // Newbie note: Execute this statement: self.len_frames = (self.len_frames + frame_count).min(cap_frames);
        self.len_frames = (self.len_frames + frame_count).min(cap_frames);
    // Newbie note: End the current block of code.
    }

    // Newbie note: Declare a function/method that performs a specific task.
    fn latest_into_frames(&self, frames: usize, out: &mut Vec<f32>) {
        // Newbie note: Create a local variable for temporary data.
        let ch = self.channels;
        // Newbie note: Create a local variable for temporary data.
        let n = frames.min(self.len_frames);
        // Newbie note: Execute this statement: out.clear();
        out.clear();
        // Newbie note: Execute this statement: out.resize(n * ch, 0.0);
        out.resize(n * ch, 0.0);
        // Newbie note: Check a condition and run this block only when it is true.
        if n == 0 {
            // Newbie note: Execute this statement: return;
            return;
        // Newbie note: End the current block of code.
        }

        // Newbie note: Create a local variable for temporary data.
        let cap_frames = self.buffer.len() / ch;
        // Newbie note: Create a local variable for temporary data.
        let end = self.write_frame;
        // Newbie note: Create a local variable for temporary data.
        let start = (end + cap_frames - n) % cap_frames;
        // Newbie note: Check a condition and run this block only when it is true.
        if start + n <= cap_frames {
            // Newbie note: Execute this statement: out.copy_from_slice(&self.buffer[start * ch..(start + n) * ch]);
            out.copy_from_slice(&self.buffer[start * ch..(start + n) * ch]);
        // Newbie note: Start a new block for: } else.
        } else {
            // Newbie note: Create a local variable for temporary data.
            let first = cap_frames - start;
            // Newbie note: Execute this statement: out[..first * ch].copy_from_slice(&self.buffer[start * ch..]);
            out[..first * ch].copy_from_slice(&self.buffer[start * ch..]);
            // Newbie note: Execute this statement: out[first * ch..].copy_from_slice(&self.buffer[..(n - first) * ch]);
            out[first * ch..].copy_from_slice(&self.buffer[..(n - first) * ch]);
        // Newbie note: End the current block of code.
        }
    // Newbie note: End the current block of code.
    }
// Newbie note: End the current block of code.
}

// Newbie note: Declare a function/method that performs a specific task.
fn compute_rms(samples: &[f32]) -> f32 {
    // Newbie note: Check a condition and run this block only when it is true.
    if samples.is_empty() {
        // Newbie note: Return a value early from this function.
        return 0.0;
    // Newbie note: End the current block of code.
    }
    // Newbie note: Execute this statement: (samples.iter().map(|x| x * x).sum::<f32>() / samples.len() as f32).sqrt()
    (samples.iter().map(|x| x * x).sum::<f32>() / samples.len() as f32).sqrt()
// Newbie note: End the current block of code.
}

// Newbie note: Declare a function/method that performs a specific task.
fn drain_capture_queues(
    // Newbie note: Execute this statement: capture: &AudioCapture,
    capture: &AudioCapture,
    // Newbie note: Execute this statement: audio_ring: &mut AudioRingBuffer,
    audio_ring: &mut AudioRingBuffer,
    // Newbie note: Execute this statement: mut spatial_ring: Option<&mut InterleavedRingBuffer>,
    mut spatial_ring: Option<&mut InterleavedRingBuffer>,
// Newbie note: Start a new block for: ) -> bool.
) -> bool {
    // Newbie note: Create a mutable local variable that can be updated later.
    let mut received_any = false;
    // Newbie note: Repeat this block while the condition stays true.
    while let Some(chunk) = capture.buffer_queue.pop() {
        // Newbie note: Execute this statement: audio_ring.push_slice(&chunk);
        audio_ring.push_slice(&chunk);
        // Newbie note: Execute this statement: capture.recycle_mono_chunk(chunk);
        capture.recycle_mono_chunk(chunk);
        // Newbie note: Execute this statement: received_any = true;
        received_any = true;
    // Newbie note: End the current block of code.
    }

    // Newbie note: Check a condition and run this block only when it is true.
    if let (Some(q), Some(ring)) = (capture.interleaved_queue.as_ref(), spatial_ring.as_mut()) {
        // Newbie note: Repeat this block while the condition stays true.
        while let Some(chunk) = q.pop() {
            // Newbie note: Execute this statement: ring.push_interleaved(&chunk);
            ring.push_interleaved(&chunk);
            // Newbie note: Execute this statement: capture.recycle_interleaved_chunk(chunk);
            capture.recycle_interleaved_chunk(chunk);
            // Newbie note: Execute this statement: received_any = true;
            received_any = true;
        // Newbie note: End the current block of code.
        }
    // Newbie note: End the current block of code.
    }

    // Newbie note: Execute this statement: received_any
    received_any
// Newbie note: End the current block of code.
}

// Newbie note: Declare a function/method that performs a specific task.
fn resolve_spatial_channels(
    // Newbie note: Execute this statement: requested_channels: usize,
    requested_channels: usize,
    // Newbie note: Execute this statement: available_channels: usize,
    available_channels: usize,
    // Newbie note: Execute this statement: strict_startup: bool,
    strict_startup: bool,
// Newbie note: Start a new block for: ) -> anyhow::Result<usize>.
) -> anyhow::Result<usize> {
    // Newbie note: Check a condition and run this block only when it is true.
    if requested_channels <= 1 {
        // Newbie note: Return a value early from this function.
        return Ok(1);
    // Newbie note: End the current block of code.
    }
    // Newbie note: Check a condition and run this block only when it is true.
    if available_channels >= requested_channels {
        // Newbie note: Return a value early from this function.
        return Ok(requested_channels);
    // Newbie note: End the current block of code.
    }
    // Newbie note: Check a condition and run this block only when it is true.
    if strict_startup {
        // Newbie note: Execute this statement: anyhow::bail!(
        anyhow::bail!(
            // Newbie note: Execute this statement: "Requested --spatial-channels {} but selected device can only provide {} spatial channel(s).",
            "Requested --spatial-channels {} but selected device can only provide {} spatial channel(s).",
            // Newbie note: Execute this statement: requested_channels,
            requested_channels,
            // Newbie note: Execute this statement: available_channels
            available_channels
        // Newbie note: Execute this statement: );
        );
    // Newbie note: End the current block of code.
    }
    // Newbie note: Execute this statement: Ok(available_channels)
    Ok(available_channels)
// Newbie note: End the current block of code.
}

// Newbie note: Declare a function/method that performs a specific task.
fn run_startup_silence_check(
    // Newbie note: Execute this statement: capture: &AudioCapture,
    capture: &AudioCapture,
    // Newbie note: Execute this statement: audio_ring: &mut AudioRingBuffer,
    audio_ring: &mut AudioRingBuffer,
    // Newbie note: Execute this statement: spatial_ring: Option<&mut InterleavedRingBuffer>,
    spatial_ring: Option<&mut InterleavedRingBuffer>,
    // Newbie note: Execute this statement: window_sec: f32,
    window_sec: f32,
    // Newbie note: Execute this statement: min_rms: f32,
    min_rms: f32,
    // Newbie note: Execute this statement: strict_startup: bool,
    strict_startup: bool,
// Newbie note: Start a new block for: ) -> anyhow::Result<Option<f32>>.
) -> anyhow::Result<Option<f32>> {
    // Newbie note: Check a condition and run this block only when it is true.
    if window_sec <= 0.0 || min_rms <= 0.0 {
        // Newbie note: Return a value early from this function.
        return Ok(None);
    // Newbie note: End the current block of code.
    }

    // Newbie note: Create a local variable for temporary data.
    let target_samples = ((capture.actual_sample_rate as f32 * window_sec).ceil() as usize).max(1);
    // Newbie note: Create a local variable for temporary data.
    let startup_deadline =
        // Newbie note: Define trait requirements for this generic type parameter.
        Instant::now() + Duration::from_secs_f32(window_sec.clamp(0.1, 10.0) + 2.0);
    // Newbie note: Create a mutable local variable that can be updated later.
    let mut window = Vec::with_capacity(target_samples);
    // Newbie note: Create a mutable local variable that can be updated later.
    let mut spatial_ring = spatial_ring;

    // Newbie note: Repeat this block while the condition stays true.
    while Instant::now() < startup_deadline {
        // Newbie note: Create a local variable for temporary data.
        let got_any = drain_capture_queues(capture, audio_ring, spatial_ring.as_deref_mut());
        // Newbie note: Check a condition and run this block only when it is true.
        if audio_ring.len() >= target_samples {
            // Newbie note: Exit the current loop right away.
            break;
        // Newbie note: End the current block of code.
        }
        // Newbie note: Check a condition and run this block only when it is true.
        if !got_any {
            // Newbie note: Execute this statement: std::thread::sleep(Duration::from_millis(10));
            std::thread::sleep(Duration::from_millis(10));
        // Newbie note: End the current block of code.
        }
    // Newbie note: End the current block of code.
    }

    // Newbie note: Check a condition and run this block only when it is true.
    if audio_ring.len() < target_samples {
        // Newbie note: Create a local variable for temporary data.
        let msg = format!(
            // Newbie note: Execute this statement: "Startup audio validation timed out before collecting {} samples (received {}).",
            "Startup audio validation timed out before collecting {} samples (received {}).",
            // Newbie note: Execute this statement: target_samples,
            target_samples,
            // Newbie note: Execute this statement: audio_ring.len()
            audio_ring.len()
        // Newbie note: Execute this statement: );
        );
        // Newbie note: Check a condition and run this block only when it is true.
        if strict_startup {
            // Newbie note: Execute this statement: anyhow::bail!(msg);
            anyhow::bail!(msg);
        // Newbie note: End the current block of code.
        }
        // Newbie note: Execute this statement: eprintln!("⚠ {msg}");
        eprintln!("⚠ {msg}");
        // Newbie note: Return a value early from this function.
        return Ok(None);
    // Newbie note: End the current block of code.
    }

    // Newbie note: Execute this statement: audio_ring.latest_into(target_samples, &mut window);
    audio_ring.latest_into(target_samples, &mut window);
    // Newbie note: Create a local variable for temporary data.
    let rms = compute_rms(&window);
    // Newbie note: Check a condition and run this block only when it is true.
    if !rms.is_finite() || rms < min_rms {
        // Newbie note: Create a local variable for temporary data.
        let msg = format!(
            // Newbie note: Execute this statement: "Startup audio validation failed: RMS {:.6} below threshold {:.6} over {:.2}s window.",
            "Startup audio validation failed: RMS {:.6} below threshold {:.6} over {:.2}s window.",
            // Newbie note: Execute this statement: rms, min_rms, window_sec
            rms, min_rms, window_sec
        // Newbie note: Execute this statement: );
        );
        // Newbie note: Check a condition and run this block only when it is true.
        if strict_startup {
            // Newbie note: Execute this statement: anyhow::bail!(msg);
            anyhow::bail!(msg);
        // Newbie note: End the current block of code.
        }
        // Newbie note: Execute this statement: eprintln!("⚠ {msg}");
        eprintln!("⚠ {msg}");
        // Newbie note: Return a value early from this function.
        return Ok(Some(rms));
    // Newbie note: End the current block of code.
    }

    // Newbie note: Execute this statement: Ok(Some(rms))
    Ok(Some(rms))
// Newbie note: End the current block of code.
}

// Newbie note: Declare a function/method that performs a specific task.
fn main() -> anyhow::Result<()> {
    // Newbie note: Create a local variable for temporary data.
    let args = Args::parse();
    // Newbie note: Check a condition and run this block only when it is true.
    if !args.custom_head_on.is_finite() || !args.custom_head_off.is_finite() {
        // Newbie note: Execute this statement: anyhow::bail!(
        anyhow::bail!(
            // Newbie note: Execute this statement: "--custom-head-on/off must be finite values, got on={} off={}",
            "--custom-head-on/off must be finite values, got on={} off={}",
            // Newbie note: Execute this statement: args.custom_head_on,
            args.custom_head_on,
            // Newbie note: Execute this statement: args.custom_head_off
            args.custom_head_off
        // Newbie note: Execute this statement: );
        );
    // Newbie note: End the current block of code.
    }
    // Newbie note: Check a condition and run this block only when it is true.
    if !(0.0..=1.0).contains(&args.custom_head_on) || !(0.0..=1.0).contains(&args.custom_head_off)
    // Newbie note: Start a new block of code.
    {
        // Newbie note: Execute this statement: anyhow::bail!(
        anyhow::bail!(
            // Newbie note: Execute this statement: "--custom-head-on/off must be within [0, 1], got on={} off={}",
            "--custom-head-on/off must be within [0, 1], got on={} off={}",
            // Newbie note: Execute this statement: args.custom_head_on,
            args.custom_head_on,
            // Newbie note: Execute this statement: args.custom_head_off
            args.custom_head_off
        // Newbie note: Execute this statement: );
        );
    // Newbie note: End the current block of code.
    }
    // Newbie note: Check a condition and run this block only when it is true.
    if args.custom_head_on < args.custom_head_off {
        // Newbie note: Execute this statement: anyhow::bail!(
        anyhow::bail!(
            // Newbie note: Execute this statement: "--custom-head-on ({}) must be >= --custom-head-off ({})",
            "--custom-head-on ({}) must be >= --custom-head-off ({})",
            // Newbie note: Execute this statement: args.custom_head_on,
            args.custom_head_on,
            // Newbie note: Execute this statement: args.custom_head_off
            args.custom_head_off
        // Newbie note: Execute this statement: );
        );
    // Newbie note: End the current block of code.
    }
    // Newbie note: Check a condition and run this block only when it is true.
    if !args.hysteresis_on.is_finite() || !args.hysteresis_off.is_finite() {
        // Newbie note: Execute this statement: anyhow::bail!(
        anyhow::bail!(
            // Newbie note: Execute this statement: "--hysteresis-on/off must be finite values, got on={} off={}",
            "--hysteresis-on/off must be finite values, got on={} off={}",
            // Newbie note: Execute this statement: args.hysteresis_on,
            args.hysteresis_on,
            // Newbie note: Execute this statement: args.hysteresis_off
            args.hysteresis_off
        // Newbie note: Execute this statement: );
        );
    // Newbie note: End the current block of code.
    }
    // Newbie note: Check a condition and run this block only when it is true.
    if !(0.0..=1.0).contains(&args.hysteresis_on) || !(0.0..=1.0).contains(&args.hysteresis_off) {
        // Newbie note: Execute this statement: anyhow::bail!(
        anyhow::bail!(
            // Newbie note: Execute this statement: "--hysteresis-on/off must be within [0, 1], got on={} off={}",
            "--hysteresis-on/off must be within [0, 1], got on={} off={}",
            // Newbie note: Execute this statement: args.hysteresis_on,
            args.hysteresis_on,
            // Newbie note: Execute this statement: args.hysteresis_off
            args.hysteresis_off
        // Newbie note: Execute this statement: );
        );
    // Newbie note: End the current block of code.
    }
    // Newbie note: Check a condition and run this block only when it is true.
    if args.hysteresis_on < args.hysteresis_off {
        // Newbie note: Execute this statement: anyhow::bail!(
        anyhow::bail!(
            // Newbie note: Execute this statement: "--hysteresis-on ({}) must be >= --hysteresis-off ({})",
            "--hysteresis-on ({}) must be >= --hysteresis-off ({})",
            // Newbie note: Execute this statement: args.hysteresis_on,
            args.hysteresis_on,
            // Newbie note: Execute this statement: args.hysteresis_off
            args.hysteresis_off
        // Newbie note: Execute this statement: );
        );
    // Newbie note: End the current block of code.
    }
    // Newbie note: Create a local variable for temporary data.
    let use_artifact_calibration =
        // Newbie note: Execute this statement: matches!(args.custom_head_calibration, CustomHeadCalibrationArg::Artifact);
        matches!(args.custom_head_calibration, CustomHeadCalibrationArg::Artifact);

    // Newbie note: Check a condition and run this block only when it is true.
    if args.list_input_devices {
        // Newbie note: Define trait requirements for this generic type parameter.
        AudioCapture::list_input_devices()?;
        // Newbie note: Return a value early from this function.
        return Ok(());
    // Newbie note: End the current block of code.
    }

    // Ctrl+C handler
    // Newbie note: Create a local variable for temporary data.
    let running = Arc::new(AtomicBool::new(true));
    // Newbie note: Create a local variable for temporary data.
    let r = running.clone();
    // Newbie note: Execute this statement: ctrlc::set_handler(move || r.store(false, Ordering::SeqCst))?;
    ctrlc::set_handler(move || r.store(false, Ordering::SeqCst))?;

    // Newbie note: Create a local variable for temporary data.
    let runtime_profile = detect_runtime_profile(args.runtime_profile);
    // Newbie note: Create a local variable for temporary data.
    let ort_threads = default_ort_threads(runtime_profile, args.ort_threads);
    // Newbie note: Create a local variable for temporary data.
    let (capture_queue_capacity, capture_pool_capacity) = default_capture_capacities(
        // Newbie note: Execute this statement: runtime_profile,
        runtime_profile,
        // Newbie note: Execute this statement: args.capture_queue_capacity,
        args.capture_queue_capacity,
        // Newbie note: Execute this statement: args.capture_pool_capacity,
        args.capture_pool_capacity,
    // Newbie note: Execute this statement: );
    );

    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[allow(unused_variables)]
    // Newbie note: Create a local variable for temporary data.
    let backend_auto = matches!(args.backend, BackendArg::Auto);
    // Newbie note: Create a mutable local variable that can be updated later.
    let mut model = match args.backend {
        // Newbie note: Define trait requirements for this generic type parameter.
        BackendArg::Onnx => ModelRuntime::Onnx(YamnetModel::new(&args.model, ort_threads)?),
        // Newbie note: Define trait requirements for this generic type parameter.
        BackendArg::Auto => {
            // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
            #[cfg(feature = "rknn")]
            // Newbie note: Start a new block of code.
            {
                // Newbie note: Check a condition and run this block only when it is true.
                if std::path::Path::new(&args.rknn_model).exists() {
                    // Newbie note: Execute this statement: println!("Backend auto-select: using RKNN model {}", args.rknn_model);
                    println!("Backend auto-select: using RKNN model {}", args.rknn_model);
                    // Newbie note: Define trait requirements for this generic type parameter.
                    ModelRuntime::Rknn(RKNNRuntime::new(&args.rknn_model)?)
                // Newbie note: Start a new block for: } else.
                } else {
                    // Newbie note: Define trait requirements for this generic type parameter.
                    ModelRuntime::Onnx(YamnetModel::new(&args.model, ort_threads)?)
                // Newbie note: End the current block of code.
                }
            // Newbie note: End the current block of code.
            }
            // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
            #[cfg(not(feature = "rknn"))]
            // Newbie note: Start a new block of code.
            {
                // Newbie note: Define trait requirements for this generic type parameter.
                ModelRuntime::Onnx(YamnetModel::new(&args.model, ort_threads)?)
            // Newbie note: End the current block of code.
            }
        // Newbie note: End the current block of code.
        }
        // Newbie note: Define trait requirements for this generic type parameter.
        BackendArg::Rknn => {
            // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
            #[cfg(feature = "rknn")]
            // Newbie note: Start a new block of code.
            {
                // Newbie note: Define trait requirements for this generic type parameter.
                ModelRuntime::Rknn(RKNNRuntime::new(&args.rknn_model)?)
            // Newbie note: End the current block of code.
            }
            // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
            #[cfg(not(feature = "rknn"))]
            // Newbie note: Start a new block of code.
            {
                // Newbie note: Execute this statement: anyhow::bail!(
                anyhow::bail!(
                    // Newbie note: Execute this statement: "RKNN backend requested, but this binary was built without RKNN support. \
                    "RKNN backend requested, but this binary was built without RKNN support. \
Rebuild with: cargo build --release --features rknn"
                // Newbie note: Execute this statement: );
                );
            // Newbie note: End the current block of code.
            }
        // Newbie note: End the current block of code.
        }
    // Newbie note: End the current block and complete this statement.
    };

    // Newbie note: Check a condition and run this block only when it is true.
    if args.inspect_model {
        // Newbie note: Execute this statement: println!("{}", model.describe_io());
        println!("{}", model.describe_io());
        // Newbie note: Return a value early from this function.
        return Ok(());
    // Newbie note: End the current block of code.
    }

    // Newbie note: Create a local variable for temporary data.
    let display = Display::new();
    // Newbie note: Execute this statement: display.print_welcome()?;
    display.print_welcome()?;
    // Newbie note: Execute this statement: println!("Backend: {}", model.backend_name());
    println!("Backend: {}", model.backend_name());
    // Newbie note: Check a condition and run this block only when it is true.
    if matches!(&model, ModelRuntime::Onnx(_)) {
        // Newbie note: Execute this statement: println!("ONNX Runtime threads: {}", ort_threads);
        println!("ONNX Runtime threads: {}", ort_threads);
    // Newbie note: End the current block of code.
    }

    // Newbie note: Check a condition and run this block only when it is true.
    if model.has_embeddings() {
        // Newbie note: Execute this statement: println!("Embeddings output detected: enabled for custom-head training/pipelines.");
        println!("Embeddings output detected: enabled for custom-head training/pipelines.");
    // Newbie note: Start a new block for: } else.
    } else {
        // Newbie note: Execute this statement: println!("Embeddings output missing: using class-score output only.");
        println!("Embeddings output missing: using class-score output only.");
    // Newbie note: End the current block of code.
    }

    // Newbie note: Create a mutable local variable that can be updated later.
    let mut custom_heads: Vec<CustomHeadRuntime> = Vec::new();
    // Newbie note: Check a condition and run this block only when it is true.
    if !args.custom_heads.is_empty() {
        // Newbie note: Check a condition and run this block only when it is true.
        if !model.has_embeddings() {
            // Newbie note: Execute this statement: anyhow::bail!(
            anyhow::bail!(
                // Newbie note: Execute this statement: "Custom head requested via --custom-head, but model has no embeddings output. \
                "Custom head requested via --custom-head, but model has no embeddings output. \
Use a model with embeddings such as yamnet_with_embeddings.onnx."
            // Newbie note: Execute this statement: );
            );
        // Newbie note: End the current block of code.
        }

        // Newbie note: Loop over values and run this code for each one.
        for path in &args.custom_heads {
            // Newbie note: Branch on pattern matches to handle different cases cleanly.
            match CustomHead::from_json(path) {
                // Newbie note: Start a new block for: Ok(head) =>.
                Ok(head) => {
                    // Newbie note: Create a local variable for temporary data.
                    let artifact_thresholds = head.recommended_thresholds();
                    // Newbie note: Create a local variable for temporary data.
                    let (on_threshold, off_threshold, using_artifact_thresholds) =
                        // Newbie note: Execute this statement: resolve_custom_head_thresholds(
                        resolve_custom_head_thresholds(
                            // Newbie note: Execute this statement: args.custom_head_threshold_source,
                            args.custom_head_threshold_source,
                            // Newbie note: Execute this statement: args.custom_head_on,
                            args.custom_head_on,
                            // Newbie note: Execute this statement: args.custom_head_off,
                            args.custom_head_off,
                            // Newbie note: Execute this statement: artifact_thresholds.map(|(on, off, _)| (on, off)),
                            artifact_thresholds.map(|(on, off, _)| (on, off)),
                        // Newbie note: Execute this statement: );
                        );
                    // Newbie note: Create a local variable for temporary data.
                    let threshold_source_desc = match args.custom_head_threshold_source {
                        // Newbie note: Define trait requirements for this generic type parameter.
                        CustomHeadThresholdSourceArg::Global => "global".to_string(),
                        // Newbie note: Define trait requirements for this generic type parameter.
                        CustomHeadThresholdSourceArg::Artifact => {
                            // Newbie note: Check a condition and run this block only when it is true.
                            if using_artifact_thresholds {
                                // Newbie note: Create a local variable for temporary data.
                                let objective = artifact_thresholds
                                    // Newbie note: Execute this statement: .map(|(_, _, objective)| objective)
                                    .map(|(_, _, objective)| objective)
                                    // Newbie note: Execute this statement: .unwrap_or("balanced_f1");
                                    .unwrap_or("balanced_f1");
                                // Newbie note: Execute this statement: format!("artifact (objective={objective})")
                                format!("artifact (objective={objective})")
                            // Newbie note: Start a new block for: } else.
                            } else {
                                // Newbie note: Execute this statement: "artifact missing; fallback=global".to_string()
                                "artifact missing; fallback=global".to_string()
                            // Newbie note: End the current block of code.
                            }
                        // Newbie note: End the current block of code.
                        }
                    // Newbie note: End the current block and complete this statement.
                    };
                    // Newbie note: Create a local variable for temporary data.
                    let label = head.positive_label().to_string();
                    // Newbie note: Create a local variable for temporary data.
                    let model_type = head.model_type().to_string();
                    // Newbie note: Create a local variable for temporary data.
                    let calibration_desc = if head.has_artifact_calibration() {
                        // Newbie note: Check a condition and run this block only when it is true.
                        if use_artifact_calibration {
                            // Newbie note: Execute this statement: "artifact"
                            "artifact"
                        // Newbie note: Start a new block for: } else.
                        } else {
                            // Newbie note: Execute this statement: "available-but-disabled"
                            "available-but-disabled"
                        // Newbie note: End the current block of code.
                        }
                    // Newbie note: Start a new block for: } else.
                    } else {
                        // Newbie note: Execute this statement: "none"
                        "none"
                    // Newbie note: End the current block and complete this statement.
                    };
                    // Newbie note: Execute this statement: println!(
                    println!(
                        // Newbie note: Execute this statement: "✓ Custom head loaded: {} (feature dim: {}, model: {}, calibration: {}, thresholds: on={:.3} off={:.3}, source: {}) f...
                        "✓ Custom head loaded: {} (feature dim: {}, model: {}, calibration: {}, thresholds: on={:.3} off={:.3}, source: {}) from {}",
                        // Newbie note: Execute this statement: label,
                        label,
                        // Newbie note: Execute this statement: head.feature_dim(),
                        head.feature_dim(),
                        // Newbie note: Execute this statement: model_type,
                        model_type,
                        // Newbie note: Execute this statement: calibration_desc,
                        calibration_desc,
                        // Newbie note: Execute this statement: on_threshold,
                        on_threshold,
                        // Newbie note: Execute this statement: off_threshold,
                        off_threshold,
                        // Newbie note: Execute this statement: threshold_source_desc,
                        threshold_source_desc,
                        // Newbie note: Execute this statement: path
                        path
                    // Newbie note: Execute this statement: );
                    );
                    // Newbie note: Start a new block for: custom_heads.push(CustomHeadRuntime.
                    custom_heads.push(CustomHeadRuntime {
                        // Newbie note: Execute this statement: head,
                        head,
                        // Newbie note: Execute this statement: smoother: MovingAverage::new(args.smooth_window),
                        smoother: MovingAverage::new(args.smooth_window),
                        // Newbie note: Execute this statement: hysteresis: Hysteresis::new(on_threshold, off_threshold),
                        hysteresis: Hysteresis::new(on_threshold, off_threshold),
                        // Newbie note: Execute this statement: off_threshold,
                        off_threshold,
                        // Newbie note: Execute this statement: enabled: true,
                        enabled: true,
                    // Newbie note: Execute this statement: });
                    });
                // Newbie note: End the current block of code.
                }
                // Newbie note: Start a new block for: Err(e) =>.
                Err(e) => {
                    // Newbie note: Execute this statement: eprintln!("⚠ Warning: Failed to load custom head from {}: {}", path, e);
                    eprintln!("⚠ Warning: Failed to load custom head from {}: {}", path, e);
                    // Newbie note: Execute this statement: eprintln!("   Continuing without this head...");
                    eprintln!("   Continuing without this head...");
                // Newbie note: End the current block of code.
                }
            // Newbie note: End the current block of code.
            }
        // Newbie note: End the current block of code.
        }
    // Newbie note: End the current block of code.
    }

    // Newbie note: Create a local variable for temporary data.
    let channel_mode = if let Some(idx) = args.channel_index {
        // Newbie note: Define trait requirements for this generic type parameter.
        ChannelMode::Select(idx)
    // Newbie note: Start a new block for: } else.
    } else {
        // Newbie note: Branch on pattern matches to handle different cases cleanly.
        match args.channel_mode {
            // Newbie note: Define trait requirements for this generic type parameter.
            ChannelArg::First => ChannelMode::First,
            // Newbie note: Define trait requirements for this generic type parameter.
            ChannelArg::Average => ChannelMode::Average,
            // Newbie note: Define trait requirements for this generic type parameter.
            ChannelArg::Auto => ChannelMode::Auto,
        // Newbie note: End the current block of code.
        }
    // Newbie note: End the current block and complete this statement.
    };

    // Newbie note: Create a local variable for temporary data.
    let want_spatial = args.spatial_channels > 1;
    // Newbie note: Create a local variable for temporary data.
    let strict_startup = !args.lenient_startup;

    // Newbie note: Check a condition and run this block only when it is true.
    if !args.input_gain.is_finite() || args.input_gain <= 0.0 {
        // Newbie note: Execute this statement: anyhow::bail!(
        anyhow::bail!(
            // Newbie note: Execute this statement: "--input-gain must be finite and > 0.0, got {}",
            "--input-gain must be finite and > 0.0, got {}",
            // Newbie note: Execute this statement: args.input_gain
            args.input_gain
        // Newbie note: Execute this statement: );
        );
    // Newbie note: End the current block of code.
    }
    // Newbie note: Check a condition and run this block only when it is true.
    if args.backend_fallback_threshold == 0 {
        // Newbie note: Execute this statement: anyhow::bail!("--backend-fallback-threshold must be >= 1");
        anyhow::bail!("--backend-fallback-threshold must be >= 1");
    // Newbie note: End the current block of code.
    }
    // Newbie note: Check a condition and run this block only when it is true.
    if args.latency_report_sec <= 0.0 {
        // Newbie note: Execute this statement: anyhow::bail!("--latency-report-sec must be > 0.0");
        anyhow::bail!("--latency-report-sec must be > 0.0");
    // Newbie note: End the current block of code.
    }
    // Newbie note: Check a condition and run this block only when it is true.
    if args.latency_report_window == 0 {
        // Newbie note: Execute this statement: anyhow::bail!("--latency-report-window must be >= 1");
        anyhow::bail!("--latency-report-window must be >= 1");
    // Newbie note: End the current block of code.
    }
    // Newbie note: Create a local variable for temporary data.
    let input_gain = args.input_gain;
    // Newbie note: Create a local variable for temporary data.
    let latency_enabled = args.profile || args.latency_log_file.is_some();
    // Newbie note: Create a mutable local variable that can be updated later.
    let mut latency_debug = LatencyDebug::maybe_new(
        // Newbie note: Execute this statement: latency_enabled,
        latency_enabled,
        // Newbie note: Execute this statement: args.latency_log_file.as_deref(),
        args.latency_log_file.as_deref(),
        // Newbie note: Execute this statement: args.latency_report_sec,
        args.latency_report_sec,
        // Newbie note: Execute this statement: args.latency_report_window,
        args.latency_report_window,
    // Newbie note: Execute this statement: )?;
    )?;

    // If we're doing spatial processing (multi-channel) and the user didn't pin an input device,
    // prefer UMA-16 by name when present (common deployment target), otherwise fall back to default.
    // Newbie note: Create a local variable for temporary data.
    let prefer_uma16 = args.input_device.is_none()
        // Newbie note: Execute this statement: && (want_spatial
        && (want_spatial
            // Newbie note: Execute this statement: || matches!(
            || matches!(
                // Newbie note: Execute this statement: args.mic_preset,
                args.mic_preset,
                // Newbie note: Define trait requirements for this generic type parameter.
                MicPresetArg::Uma16 | MicPresetArg::Uma16Mirrored
            // Newbie note: Execute this statement: ));
            ));

    // Initialize audio. If spatial is requested, also enable interleaved capture.
    // Newbie note: Create a local variable for temporary data.
    let capture =
        // Newbie note: Define trait requirements for this generic type parameter.
        AudioCapture::with_device_and_channel_mode_and_interleaved_prefer_and_gain_with_capacities(
        // Newbie note: Execute this statement: capture_queue_capacity,
        capture_queue_capacity,
        // Newbie note: Execute this statement: channel_mode,
        channel_mode,
        // Newbie note: Execute this statement: args.input_device.as_deref(),
        args.input_device.as_deref(),
        // Newbie note: Check a condition and run this block only when it is true.
        if want_spatial { Some(args.spatial_channels) } else { None },
        // Newbie note: Execute this statement: prefer_uma16,
        prefer_uma16,
        // Newbie note: Execute this statement: input_gain,
        input_gain,
        // Newbie note: Check a condition and run this block only when it is true.
        if want_spatial { Some(args.spatial_channels) } else { None },
        // Newbie note: Execute this statement: Some(capture_queue_capacity),
        Some(capture_queue_capacity),
        // Newbie note: Execute this statement: Some(capture_pool_capacity),
        Some(capture_pool_capacity),
    // Newbie note: Close this grouped expression or argument list.
    )
    // Newbie note: Start a new block for: .map_err(|err|.
    .map_err(|err| {
        // Provide a more actionable error on macOS where CoreAudio errors can be vague.
        // Newbie note: Execute this statement: anyhow::anyhow!(
        anyhow::anyhow!(
            // Newbie note: Execute this statement: "{}\n\nAudio capture failed. If you're on macOS, ensure your terminal/IDE has Microphone permission:\n  System Settin...
            "{}\n\nAudio capture failed. If you're on macOS, ensure your terminal/IDE has Microphone permission:\n  System Settings -> Privacy & Security -> Microphone\nand verify an input device is available (try `--list-input-devices`).",
            // Newbie note: Execute this statement: err
            err
        // Newbie note: Close this grouped expression or argument list.
        )
    // Newbie note: Execute this statement: })?;
    })?;
    // Newbie note: Create a local variable for temporary data.
    let device_rate = capture.actual_sample_rate;
    // Newbie note: Create a local variable for temporary data.
    let channels = capture.actual_channels;
    // Newbie note: Create a local variable for temporary data.
    let available_spatial_channels = capture.interleaved_channels as usize;
    // Newbie note: Create a local variable for temporary data.
    let spatial_channels = resolve_spatial_channels(
        // Newbie note: Execute this statement: args.spatial_channels,
        args.spatial_channels,
        // Newbie note: Execute this statement: available_spatial_channels,
        available_spatial_channels,
        // Newbie note: Execute this statement: strict_startup,
        strict_startup,
    // Newbie note: Execute this statement: )?;
    )?;
    // Newbie note: Create a local variable for temporary data.
    let spatial_enabled =
        // Newbie note: Execute this statement: want_spatial && spatial_channels >= 2 && capture.interleaved_queue.is_some();
        want_spatial && spatial_channels >= 2 && capture.interleaved_queue.is_some();
    // Newbie note: Create a local variable for temporary data.
    let device_name = capture.device_name.clone();
    // Newbie note: Create a mutable local variable that can be updated later.
    let mut startup_fallbacks: Vec<String> = Vec::new();

    // Newbie note: Execute this statement: println!("Capture: {channels}ch @ {device_rate}Hz");
    println!("Capture: {channels}ch @ {device_rate}Hz");
    // Newbie note: Check a condition and run this block only when it is true.
    if want_spatial && spatial_channels < args.spatial_channels {
        // Newbie note: Execute this statement: startup_fallbacks.push(format!(
        startup_fallbacks.push(format!(
            // Newbie note: Execute this statement: "spatial channels reduced from {} to {}",
            "spatial channels reduced from {} to {}",
            // Newbie note: Execute this statement: args.spatial_channels, spatial_channels
            args.spatial_channels, spatial_channels
        // Newbie note: Execute this statement: ));
        ));
    // Newbie note: End the current block of code.
    }
    // Newbie note: Check a condition and run this block only when it is true.
    if want_spatial && !spatial_enabled {
        // Newbie note: Create a local variable for temporary data.
        let msg = format!(
            // Newbie note: Execute this statement: "Spatial requested (--spatial-channels {}), but resolved spatial channels = {}.",
            "Spatial requested (--spatial-channels {}), but resolved spatial channels = {}.",
            // Newbie note: Execute this statement: args.spatial_channels, spatial_channels
            args.spatial_channels, spatial_channels
        // Newbie note: Execute this statement: );
        );
        // Newbie note: Check a condition and run this block only when it is true.
        if strict_startup {
            // Newbie note: Execute this statement: anyhow::bail!(msg);
            anyhow::bail!(msg);
        // Newbie note: End the current block of code.
        }
        // Newbie note: Execute this statement: startup_fallbacks.push("spatial processing disabled".to_string());
        startup_fallbacks.push("spatial processing disabled".to_string());
        // Newbie note: Execute this statement: eprintln!("⚠ {msg} Running mono fallback (lenient startup mode).");
        eprintln!("⚠ {msg} Running mono fallback (lenient startup mode).");
    // Newbie note: End the current block of code.
    }
    // Newbie note: Check a condition and run this block only when it is true.
    if spatial_enabled {
        // Newbie note: Execute this statement: println!(
        println!(
            // Newbie note: Execute this statement: "Spatial processing channels: {} (from input channels 0..{})",
            "Spatial processing channels: {} (from input channels 0..{})",
            // Newbie note: Execute this statement: spatial_channels,
            spatial_channels,
            // Newbie note: Execute this statement: spatial_channels.saturating_sub(1)
            spatial_channels.saturating_sub(1)
        // Newbie note: Execute this statement: );
        );
    // Newbie note: End the current block of code.
    }
    // Newbie note: Create a local variable for temporary data.
    let resampler = Resampler::new(device_rate);

    // Components
    // Newbie note: Create a mutable local variable that can be updated later.
    let mut feature_extractor = FeatureExtractor::with_preprocessing(
        // Newbie note: Execute this statement: args.noise_alpha,
        args.noise_alpha,
        // Newbie note: Execute this statement: args.noise_reduction,
        args.noise_reduction,
        // Newbie note: Execute this statement: args.noise_update_rms,
        args.noise_update_rms,
    // Newbie note: Execute this statement: );
    );
    // Newbie note: Create a local variable for temporary data.
    let classifier = Classifier::new(&args.class_map)?;
    // Newbie note: Create a mutable local variable that can be updated later.
    let mut smoother = MovingAverage::new(args.smooth_window);
    // Newbie note: Create a mutable local variable that can be updated later.
    let mut hysteresis = Hysteresis::new(args.hysteresis_on, args.hysteresis_off);
    // Newbie note: Create a mutable local variable that can be updated later.
    let mut spatial = if spatial_enabled {
        // Newbie note: Create a local variable for temporary data.
        let preset = match args.mic_preset {
            // Newbie note: Define trait requirements for this generic type parameter.
            MicPresetArg::Auto => {
                // Heuristic: UMA-16 device names typically include UMA-16/minidsp.
                // Newbie note: Create a local variable for temporary data.
                let lower = device_name.to_lowercase();
                // Newbie note: Check a condition and run this block only when it is true.
                if lower.contains("uma-16") || lower.contains("uma16") || lower.contains("minidsp")
                // Newbie note: Start a new block of code.
                {
                    // Newbie note: Define trait requirements for this generic type parameter.
                    MicPreset::Uma16
                // Newbie note: Start a new block for: } else if spatial_channels == 4.
                } else if spatial_channels == 4 {
                    // Newbie note: Define trait requirements for this generic type parameter.
                    MicPreset::Square4
                // Newbie note: Start a new block for: } else.
                } else {
                    // Newbie note: Define trait requirements for this generic type parameter.
                    MicPreset::Default
                // Newbie note: End the current block of code.
                }
            // Newbie note: End the current block of code.
            }
            // Newbie note: Define trait requirements for this generic type parameter.
            MicPresetArg::Default => MicPreset::Default,
            // Newbie note: Define trait requirements for this generic type parameter.
            MicPresetArg::Uma16 => MicPreset::Uma16,
            // Newbie note: Define trait requirements for this generic type parameter.
            MicPresetArg::Uma16Mirrored => MicPreset::Uma16Mirrored,
            // Newbie note: Define trait requirements for this generic type parameter.
            MicPresetArg::Square4 => MicPreset::Square4,
        // Newbie note: End the current block and complete this statement.
        };
        // Newbie note: Execute this statement: println!("Mic preset: {:?} (device: {})", preset, device_name);
        println!("Mic preset: {:?} (device: {})", preset, device_name);
        // Newbie note: Define trait requirements for this generic type parameter.
        SpatialFilterScaffold::from_preset(args.num_beams, device_rate, spatial_channels, preset)
    // Newbie note: Start a new block for: } else.
    } else {
        // Newbie note: Define trait requirements for this generic type parameter.
        SpatialFilterScaffold::new(args.num_beams)
    // Newbie note: End the current block and complete this statement.
    };
    // Newbie note: Create a mutable local variable that can be updated later.
    let mut max7219 = Max7219Scaffold::new(Max7219Config {
        // Newbie note: Execute this statement: frame_path: args.max7219_frame_file.clone(),
        frame_path: args.max7219_frame_file.clone(),
        // Newbie note: Execute this statement: bridge_path: args.max7219_bridge_file.clone(),
        bridge_path: args.max7219_bridge_file.clone(),
        // Newbie note: Execute this statement: health_path: args.max7219_health_file.clone(),
        health_path: args.max7219_health_file.clone(),
    // Newbie note: Execute this statement: })?;
    })?;

    // Pre-sized buffers.
    // Newbie note: Create a local variable for temporary data.
    let resample_ratio = device_rate as f32 / SAMPLE_RATE as f32;
    // Newbie note: Create a local variable for temporary data.
    let device_chunk = ((CHUNK_SAMPLES as f32) * resample_ratio).ceil() as usize;
    // Newbie note: Create a mutable local variable that can be updated later.
    let mut audio_ring = AudioRingBuffer::new(device_chunk * 8);
    // Newbie note: Create a mutable local variable that can be updated later.
    let mut spatial_ring = if spatial_enabled {
        // Newbie note: Execute this statement: Some(InterleavedRingBuffer::new(
        Some(InterleavedRingBuffer::new(
            // Newbie note: Execute this statement: device_chunk * 8,
            device_chunk * 8,
            // Newbie note: Execute this statement: spatial_channels,
            spatial_channels,
        // Newbie note: Execute this statement: ))
        ))
    // Newbie note: Start a new block for: } else.
    } else {
        // Newbie note: Execute this statement: None
        None
    // Newbie note: End the current block and complete this statement.
    };
    // Newbie note: Create a mutable local variable that can be updated later.
    let mut latest_device_audio: Vec<f32> = Vec::with_capacity(device_chunk);
    // Newbie note: Create a mutable local variable that can be updated later.
    let mut latest_interleaved: Vec<f32> =
        // Newbie note: Define trait requirements for this generic type parameter.
        Vec::with_capacity(device_chunk * spatial_channels.max(1));
    // Newbie note: Create a mutable local variable that can be updated later.
    let mut planar_channels: Vec<f32> = Vec::with_capacity(device_chunk * spatial_channels.max(1));
    // Newbie note: Create a mutable local variable that can be updated later.
    let mut resampled_buf: Vec<f32> = Vec::with_capacity(CHUNK_SAMPLES);
    // Newbie note: Create a mutable local variable that can be updated later.
    let mut fused_scores: Vec<f32> = Vec::with_capacity(521); // Pre-allocate max YAMNet classes
    // Newbie note: Create a mutable local variable that can be updated later.
    let mut fused_scores_second: Vec<f32> = Vec::with_capacity(521);
    // Newbie note: Create a mutable local variable that can be updated later.
    let mut fused_custom_probs: Vec<Option<f32>> = vec![None; custom_heads.len()];
    // Newbie note: Create a mutable local variable that can be updated later.
    let mut fused_custom_primary: Vec<f32> = vec![0.0; custom_heads.len()];
    // Newbie note: Create a mutable local variable that can be updated later.
    let mut fused_custom_secondary: Vec<f32> = vec![f32::NEG_INFINITY; custom_heads.len()];
    // Newbie note: Create a mutable local variable that can be updated later.
    let mut fused_custom_counts: Vec<u32> = vec![0; custom_heads.len()];
    // Newbie note: Create a mutable local variable that can be updated later.
    let mut targets: Vec<(usize, f32)> = Vec::with_capacity(4);
    // Newbie note: Create a mutable local variable that can be updated later.
    let mut top_k_raw: Vec<(usize, f32)> = Vec::with_capacity(5);
    // Newbie note: Create a mutable local variable that can be updated later.
    let mut top_k: Vec<(usize, f32)> = Vec::with_capacity(5);

    // Newbie note: Create a local variable for temporary data.
    let hop_sec = args.hop_sec.clamp(0.05, CHUNK_DURATION_SEC);
    // Newbie note: Execute this statement: println!(
    println!(
        // Newbie note: Execute this statement: "Inference hop: {:.2}s (patch {:.2}s), beams: {} (effective: {})",
        "Inference hop: {:.2}s (patch {:.2}s), beams: {} (effective: {})",
        // Newbie note: Execute this statement: hop_sec,
        hop_sec,
        // Newbie note: Execute this statement: CHUNK_DURATION_SEC,
        CHUNK_DURATION_SEC,
        // Newbie note: Execute this statement: spatial.num_beams(),
        spatial.num_beams(),
        // Newbie note: Execute this statement: spatial.effective_beams()
        spatial.effective_beams()
    // Newbie note: Execute this statement: );
    );
    // Newbie note: Check a condition and run this block only when it is true.
    if max7219.enabled() {
        // Newbie note: Execute this statement: println!("MAX7219 frame output: enabled");
        println!("MAX7219 frame output: enabled");
    // Newbie note: End the current block of code.
    }

    // Newbie note: Execute this statement: println!(
    println!(
        // Newbie note: Execute this statement: "Startup summary: backend={} profile={:?} device='{}' capture={}ch@{}Hz spatial(requested/resolved)={}/{} strict_star...
        "Startup summary: backend={} profile={:?} device='{}' capture={}ch@{}Hz spatial(requested/resolved)={}/{} strict_startup={} input_gain={:.2} queue_cap={} pool_cap={} fallback_threshold={} beam_fusion={:?} custom_head_threshold_source={:?} custom_head_calibration={:?}",
        // Newbie note: Execute this statement: model.backend_name(),
        model.backend_name(),
        // Newbie note: Execute this statement: runtime_profile,
        runtime_profile,
        // Newbie note: Execute this statement: device_name,
        device_name,
        // Newbie note: Execute this statement: channels,
        channels,
        // Newbie note: Execute this statement: device_rate,
        device_rate,
        // Newbie note: Execute this statement: args.spatial_channels,
        args.spatial_channels,
        // Newbie note: Execute this statement: spatial_channels,
        spatial_channels,
        // Newbie note: Execute this statement: strict_startup,
        strict_startup,
        // Newbie note: Execute this statement: input_gain,
        input_gain,
        // Newbie note: Execute this statement: capture_queue_capacity,
        capture_queue_capacity,
        // Newbie note: Execute this statement: capture_pool_capacity,
        capture_pool_capacity,
        // Newbie note: Execute this statement: args.backend_fallback_threshold,
        args.backend_fallback_threshold,
        // Newbie note: Execute this statement: args.beam_fusion,
        args.beam_fusion,
        // Newbie note: Execute this statement: args.custom_head_threshold_source,
        args.custom_head_threshold_source,
        // Newbie note: Execute this statement: args.custom_head_calibration,
        args.custom_head_calibration,
    // Newbie note: Execute this statement: );
    );
    // Newbie note: Check a condition and run this block only when it is true.
    if !startup_fallbacks.is_empty() {
        // Newbie note: Execute this statement: println!("Startup fallbacks: {}", startup_fallbacks.join(", "));
        println!("Startup fallbacks: {}", startup_fallbacks.join(", "));
    // Newbie note: End the current block of code.
    }
    // Newbie note: Check a condition and run this block only when it is true.
    if let Some(path) = args.latency_log_file.as_deref() {
        // Newbie note: Execute this statement: println!("Latency CSV logging: {}", path);
        println!("Latency CSV logging: {}", path);
    // Newbie note: End the current block of code.
    }

    // Newbie note: Create a local variable for temporary data.
    let startup_rms = run_startup_silence_check(
        // Newbie note: Execute this statement: &capture,
        &capture,
        // Newbie note: Execute this statement: &mut audio_ring,
        &mut audio_ring,
        // Newbie note: Execute this statement: spatial_ring.as_mut(),
        spatial_ring.as_mut(),
        // Newbie note: Execute this statement: args.startup_silence_sec,
        args.startup_silence_sec,
        // Newbie note: Execute this statement: args.startup_silence_rms,
        args.startup_silence_rms,
        // Newbie note: Execute this statement: strict_startup,
        strict_startup,
    // Newbie note: Execute this statement: )?;
    )?;
    // Newbie note: Check a condition and run this block only when it is true.
    if let Some(rms) = startup_rms {
        // Newbie note: Execute this statement: println!("Startup audio RMS: {:.6}", rms);
        println!("Startup audio RMS: {:.6}", rms);
    // Newbie note: End the current block of code.
    }

    // Newbie note: Create a local variable for temporary data.
    let chunk_duration = Duration::from_secs_f32(hop_sec);
    // Newbie note: Create a mutable local variable that can be updated later.
    let mut next_process = Instant::now() + chunk_duration;
    // Newbie note: Create a mutable local variable that can be updated later.
    let mut frame_counter = 0u64;
    // Newbie note: Create a mutable local variable that can be updated later.
    let mut last_audio_rx = Instant::now();
    // Newbie note: Create a mutable local variable that can be updated later.
    let mut last_no_audio_warn = Instant::now();
    // Newbie note: Create a mutable local variable that can be updated later.
    let mut low_rms_streak = 0u32;
    // Newbie note: Create a mutable local variable that can be updated later.
    let mut last_low_rms_warn = Instant::now();
    // Newbie note: Create a mutable local variable that can be updated later.
    let mut last_runtime_stats_log = Instant::now();
    // Newbie note: Create a mutable local variable that can be updated later.
    let mut onnx_inference_failures = 0u64;
    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[allow(unused_mut)]
    // Newbie note: Create a mutable local variable that can be updated later.
    let mut rknn_inference_failures = 0u64;
    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[allow(unused_mut)]
    // Newbie note: Create a mutable local variable that can be updated later.
    let mut backend_fallbacks = 0u64;
    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[allow(unused_mut, unused_variables)]
    // Newbie note: Create a mutable local variable that can be updated later.
    let mut consecutive_rknn_failures = 0u32;
    // Newbie note: Create a mutable local variable that can be updated later.
    let mut last_inference_error_log = Instant::now() - Duration::from_secs(60);
    // Newbie note: Create a mutable local variable that can be updated later.
    let mut last_successful_inference = Instant::now();
    // Newbie note: Create a mutable local variable that can be updated later.
    let mut missing_embeddings_once = false;
    // Newbie note: Create a local variable for temporary data.
    let min_rms = args.min_rms.max(0.0);
    // Newbie note: Create a mutable local variable that can be updated later.
    let mut doa_smoother = DoaSmoother::new(args.doa_smooth_alpha);

    // Newbie note: Create a local variable for temporary data.
    let spatial_channel_map = if spatial_enabled {
        // Newbie note: Create a mutable local variable that can be updated later.
        let mut map: Vec<usize> = (0..spatial_channels).collect();
        // Newbie note: Check a condition and run this block only when it is true.
        if !args.spatial_channel_map.is_empty() {
            // Newbie note: Check a condition and run this block only when it is true.
            if args.spatial_channel_map.len() != spatial_channels {
                // Newbie note: Execute this statement: eprintln!(
                eprintln!(
                    // Newbie note: Execute this statement: "⚠ Ignoring --spatial-channel-map: expected {} entries (matches --spatial-channels), got {}",
                    "⚠ Ignoring --spatial-channel-map: expected {} entries (matches --spatial-channels), got {}",
                    // Newbie note: Execute this statement: spatial_channels,
                    spatial_channels,
                    // Newbie note: Execute this statement: args.spatial_channel_map.len()
                    args.spatial_channel_map.len()
                // Newbie note: Execute this statement: );
                );
            // Newbie note: Execute this statement: } else if args
            } else if args
                // Newbie note: Execute this statement: .spatial_channel_map
                .spatial_channel_map
                // Newbie note: Execute this statement: .iter()
                .iter()
                // Newbie note: Execute this statement: .any(|&idx| idx >= spatial_channels)
                .any(|&idx| idx >= spatial_channels)
            // Newbie note: Start a new block of code.
            {
                // Newbie note: Execute this statement: eprintln!(
                eprintln!(
                    // Newbie note: Execute this statement: "⚠ Ignoring --spatial-channel-map: indices must be in 0..{}",
                    "⚠ Ignoring --spatial-channel-map: indices must be in 0..{}",
                    // Newbie note: Execute this statement: spatial_channels.saturating_sub(1)
                    spatial_channels.saturating_sub(1)
                // Newbie note: Execute this statement: );
                );
            // Newbie note: Start a new block for: } else.
            } else {
                // Newbie note: Execute this statement: map.clone_from(&args.spatial_channel_map);
                map.clone_from(&args.spatial_channel_map);
                // Newbie note: Execute this statement: println!("Spatial channel map: {:?}", map);
                println!("Spatial channel map: {:?}", map);
            // Newbie note: End the current block of code.
            }
        // Newbie note: End the current block of code.
        }
        // Newbie note: Execute this statement: map
        map
    // Newbie note: Start a new block for: } else.
    } else {
        // Newbie note: Define trait requirements for this generic type parameter.
        Vec::new()
    // Newbie note: End the current block and complete this statement.
    };

    // Newbie note: Repeat this block while the condition stays true.
    while running.load(Ordering::Relaxed) {
        // Drain audio queue.
        // Newbie note: Create a local variable for temporary data.
        let received_any = drain_capture_queues(&capture, &mut audio_ring, spatial_ring.as_mut());
        // Newbie note: Check a condition and run this block only when it is true.
        if received_any {
            // Newbie note: Execute this statement: last_audio_rx = Instant::now();
            last_audio_rx = Instant::now();
        // Newbie note: End the current block of code.
        }
        // Newbie note: Execute this statement: frame_counter += 1;
        frame_counter += 1;

        // Newbie note: Create a local variable for temporary data.
        let now = Instant::now();
        // Newbie note: Create a local variable for temporary data.
        let available = audio_ring.len();

        // Newbie note: Check a condition and run this block only when it is true.
        if now.duration_since(last_runtime_stats_log) >= Duration::from_secs(5) {
            // Newbie note: Create a local variable for temporary data.
            let dropped_mono = capture.take_dropped_mono_samples();
            // Newbie note: Create a local variable for temporary data.
            let dropped_interleaved = capture.take_dropped_interleaved_samples();
            // Newbie note: Check a condition and run this block only when it is true.
            if dropped_mono > 0
                // Newbie note: Execute this statement: || dropped_interleaved > 0
                || dropped_interleaved > 0
                // Newbie note: Execute this statement: || onnx_inference_failures > 0
                || onnx_inference_failures > 0
                // Newbie note: Execute this statement: || rknn_inference_failures > 0
                || rknn_inference_failures > 0
                // Newbie note: Execute this statement: || backend_fallbacks > 0
                || backend_fallbacks > 0
            // Newbie note: Start a new block of code.
            {
                // Newbie note: Execute this statement: eprintln!(
                eprintln!(
                    // Newbie note: Execute this statement: "Runtime stats: dropped_mono={} dropped_interleaved={} onnx_failures={} rknn_failures={} fallbacks={} last_success_ag...
                    "Runtime stats: dropped_mono={} dropped_interleaved={} onnx_failures={} rknn_failures={} fallbacks={} last_success_age={:.1}s",
                    // Newbie note: Execute this statement: dropped_mono,
                    dropped_mono,
                    // Newbie note: Execute this statement: dropped_interleaved,
                    dropped_interleaved,
                    // Newbie note: Execute this statement: onnx_inference_failures,
                    onnx_inference_failures,
                    // Newbie note: Execute this statement: rknn_inference_failures,
                    rknn_inference_failures,
                    // Newbie note: Execute this statement: backend_fallbacks,
                    backend_fallbacks,
                    // Newbie note: Execute this statement: now.duration_since(last_successful_inference).as_secs_f32(),
                    now.duration_since(last_successful_inference).as_secs_f32(),
                // Newbie note: Execute this statement: );
                );
            // Newbie note: End the current block of code.
            }
            // Newbie note: Check a condition and run this block only when it is true.
            if dropped_mono >= (device_chunk as u64).saturating_mul(4) {
                // Newbie note: Execute this statement: eprintln!(
                eprintln!(
                    // Newbie note: Execute this statement: "⚠ Mono drop spike detected (>{} samples): callback may be outrunning processing",
                    "⚠ Mono drop spike detected (>{} samples): callback may be outrunning processing",
                    // Newbie note: Execute this statement: (device_chunk as u64).saturating_mul(4)
                    (device_chunk as u64).saturating_mul(4)
                // Newbie note: Execute this statement: );
                );
            // Newbie note: End the current block of code.
            }
            // Newbie note: Check a condition and run this block only when it is true.
            if dropped_interleaved >= (device_chunk as u64).saturating_mul(4) {
                // Newbie note: Execute this statement: eprintln!(
                eprintln!(
                    // Newbie note: Execute this statement: "⚠ Interleaved drop spike detected (>{} samples): callback may be outrunning processing",
                    "⚠ Interleaved drop spike detected (>{} samples): callback may be outrunning processing",
                    // Newbie note: Execute this statement: (device_chunk as u64).saturating_mul(4)
                    (device_chunk as u64).saturating_mul(4)
                // Newbie note: Execute this statement: );
                );
            // Newbie note: End the current block of code.
            }
            // Newbie note: Execute this statement: last_runtime_stats_log = now;
            last_runtime_stats_log = now;
        // Newbie note: End the current block of code.
        }

        // Newbie note: Check a condition and run this block only when it is true.
        if now.duration_since(last_audio_rx) > Duration::from_secs(2)
            // Newbie note: Execute this statement: && now.duration_since(last_no_audio_warn) > Duration::from_secs(5)
            && now.duration_since(last_no_audio_warn) > Duration::from_secs(5)
        // Newbie note: Start a new block of code.
        {
            // Newbie note: Execute this statement: eprintln!(
            eprintln!(
                // Newbie note: Execute this statement: "⚠ No audio received for {:.1}s. If this persists, check microphone permissions/input device (try `--list-input-devic...
                "⚠ No audio received for {:.1}s. If this persists, check microphone permissions/input device (try `--list-input-devices` and `--input-device ...`).",
                // Newbie note: Execute this statement: now.duration_since(last_audio_rx).as_secs_f32()
                now.duration_since(last_audio_rx).as_secs_f32()
            // Newbie note: Execute this statement: );
            );
            // Newbie note: Execute this statement: last_no_audio_warn = now;
            last_no_audio_warn = now;
        // Newbie note: End the current block of code.
        }

        // Newbie note: Check a condition and run this block only when it is true.
        if available >= device_chunk && now >= next_process {
            // Newbie note: Create a local variable for temporary data.
            let frame_start = now;
            // Newbie note: Execute this statement: audio_ring.latest_into(device_chunk, &mut latest_device_audio);
            audio_ring.latest_into(device_chunk, &mut latest_device_audio);
            // Newbie note: Create a local variable for temporary data.
            let device_audio = latest_device_audio.as_slice();
            // Newbie note: Create a local variable for temporary data.
            let rms = compute_rms(device_audio);

            // Validate RMS is finite before processing
            // Newbie note: Check a condition and run this block only when it is true.
            if !rms.is_finite() {
                // Newbie note: Execute this statement: eprintln!("Warning: Invalid RMS value detected, skipping frame");
                eprintln!("Warning: Invalid RMS value detected, skipping frame");
                // Newbie note: Skip the rest of this loop iteration and move to the next one.
                continue;
            // Newbie note: End the current block of code.
            }

            // Newbie note: Check a condition and run this block only when it is true.
            if rms >= min_rms {
                // Newbie note: Execute this statement: low_rms_streak = 0;
                low_rms_streak = 0;
                // Newbie note: Execute this statement: fused_scores.clear();
                fused_scores.clear();
                // Newbie note: Execute this statement: fused_scores_second.clear();
                fused_scores_second.clear();
                // Newbie note: Execute this statement: fused_custom_probs.fill(None);
                fused_custom_probs.fill(None);
                // Newbie note: Check a condition and run this block only when it is true.
                if fused_custom_primary.len() != custom_heads.len() {
                    // Newbie note: Execute this statement: fused_custom_primary.resize(custom_heads.len(), 0.0);
                    fused_custom_primary.resize(custom_heads.len(), 0.0);
                // Newbie note: End the current block of code.
                }
                // Newbie note: Check a condition and run this block only when it is true.
                if fused_custom_secondary.len() != custom_heads.len() {
                    // Newbie note: Execute this statement: fused_custom_secondary.resize(custom_heads.len(), f32::NEG_INFINITY);
                    fused_custom_secondary.resize(custom_heads.len(), f32::NEG_INFINITY);
                // Newbie note: End the current block of code.
                }
                // Newbie note: Check a condition and run this block only when it is true.
                if fused_custom_counts.len() != custom_heads.len() {
                    // Newbie note: Execute this statement: fused_custom_counts.resize(custom_heads.len(), 0);
                    fused_custom_counts.resize(custom_heads.len(), 0);
                // Newbie note: End the current block of code.
                }
                // Newbie note: Branch on pattern matches to handle different cases cleanly.
                match args.beam_fusion {
                    // Newbie note: Define trait requirements for this generic type parameter.
                    BeamFusionArg::Max | BeamFusionArg::Mean => {
                        // Newbie note: Execute this statement: fused_custom_primary.fill(0.0);
                        fused_custom_primary.fill(0.0);
                        // Newbie note: Execute this statement: fused_custom_secondary.fill(f32::NEG_INFINITY);
                        fused_custom_secondary.fill(f32::NEG_INFINITY);
                    // Newbie note: End the current block of code.
                    }
                    // Newbie note: Define trait requirements for this generic type parameter.
                    BeamFusionArg::Max2Mean => {
                        // Newbie note: Execute this statement: fused_custom_primary.fill(f32::NEG_INFINITY);
                        fused_custom_primary.fill(f32::NEG_INFINITY);
                        // Newbie note: Execute this statement: fused_custom_secondary.fill(f32::NEG_INFINITY);
                        fused_custom_secondary.fill(f32::NEG_INFINITY);
                    // Newbie note: End the current block of code.
                    }
                // Newbie note: End the current block of code.
                }
                // Newbie note: Execute this statement: fused_custom_counts.fill(0);
                fused_custom_counts.fill(0);
                // Newbie note: Create a mutable local variable that can be updated later.
                let mut ok_beams = 0usize;
                // Newbie note: Create a mutable local variable that can be updated later.
                let mut doa_deg: Option<f32> = None;
                // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
                #[allow(unused_mut)]
                // Newbie note: Create a mutable local variable that can be updated later.
                let mut fallback_requested = false;

                // Newbie note: Create a mutable local variable that can be updated later.
                let mut total_fft_time = Duration::default();
                // Newbie note: Create a mutable local variable that can be updated later.
                let mut total_inference_time = Duration::default();

                // Newbie note: Start a new block of code.
                {
                    // Newbie note: Create a mutable local variable that can be updated later.
                    let mut infer_on_16k = |beam_samples_16k: &[f32]| {
                        // Newbie note: Create a local variable for temporary data.
                        let spec = if latency_enabled {
                            // Newbie note: Create a local variable for temporary data.
                            let t_fft_start = Instant::now();
                            // Newbie note: Create a local variable for temporary data.
                            let spec =
                                // Newbie note: Execute this statement: feature_extractor.compute_log_mel_spectrogram(beam_samples_16k);
                                feature_extractor.compute_log_mel_spectrogram(beam_samples_16k);
                            // Newbie note: Execute this statement: total_fft_time += t_fft_start.elapsed();
                            total_fft_time += t_fft_start.elapsed();
                            // Newbie note: Execute this statement: spec
                            spec
                        // Newbie note: Start a new block for: } else.
                        } else {
                            // Newbie note: Execute this statement: feature_extractor.compute_log_mel_spectrogram(beam_samples_16k)
                            feature_extractor.compute_log_mel_spectrogram(beam_samples_16k)
                        // Newbie note: End the current block and complete this statement.
                        };

                        // Newbie note: Create a local variable for temporary data.
                        let t_inf_start = if latency_enabled {
                            // Newbie note: Execute this statement: Some(Instant::now())
                            Some(Instant::now())
                        // Newbie note: Start a new block for: } else.
                        } else {
                            // Newbie note: Execute this statement: None
                            None
                        // Newbie note: End the current block and complete this statement.
                        };

                        // Newbie note: Branch on pattern matches to handle different cases cleanly.
                        match &mut model {
                            // Newbie note: Define trait requirements for this generic type parameter.
                            ModelRuntime::Onnx(onnx_model) => {
                                // Newbie note: Branch on pattern matches to handle different cases cleanly.
                                match onnx_model.predict_with_embeddings(spec) {
                                    // Newbie note: Start a new block for: Ok(pred_view) =>.
                                    Ok(pred_view) => {
                                        // Newbie note: Execute this statement: last_successful_inference = Instant::now();
                                        last_successful_inference = Instant::now();
                                        // Newbie note: Execute this statement: fuse_scores_one_beam(
                                        fuse_scores_one_beam(
                                            // Newbie note: Execute this statement: args.beam_fusion,
                                            args.beam_fusion,
                                            // Newbie note: Execute this statement: &mut fused_scores,
                                            &mut fused_scores,
                                            // Newbie note: Execute this statement: &mut fused_scores_second,
                                            &mut fused_scores_second,
                                            // Newbie note: Execute this statement: pred_view.scores,
                                            pred_view.scores,
                                        // Newbie note: Execute this statement: );
                                        );

                                        // Newbie note: Check a condition and run this block only when it is true.
                                        if !custom_heads.is_empty() {
                                            // Newbie note: Branch on pattern matches to handle different cases cleanly.
                                            match pred_view.embeddings {
                                                // Newbie note: Start a new block for: Some(embeddings) =>.
                                                Some(embeddings) => {
                                                    // Newbie note: Loop over values and run this code for each one.
                                                    for (idx, runtime) in
                                                        // Newbie note: Execute this statement: custom_heads.iter_mut().enumerate()
                                                        custom_heads.iter_mut().enumerate()
                                                    // Newbie note: Start a new block of code.
                                                    {
                                                        // Newbie note: Check a condition and run this block only when it is true.
                                                        if !runtime.enabled {
                                                            // Newbie note: Skip the rest of this loop iteration and move to the next one.
                                                            continue;
                                                        // Newbie note: End the current block of code.
                                                        }
                                                        // Newbie note: Branch on pattern matches to handle different cases cleanly.
                                                        match runtime
                                                            // Newbie note: Execute this statement: .head
                                                            .head
                                                            // Newbie note: Execute this statement: .score_prob_with_options(
                                                            .score_prob_with_options(
                                                                // Newbie note: Execute this statement: embeddings,
                                                                embeddings,
                                                                // Newbie note: Execute this statement: use_artifact_calibration,
                                                                use_artifact_calibration,
                                                            // Newbie note: Close this grouped expression or argument list.
                                                            )
                                                        // Newbie note: Start a new block of code.
                                                        {
                                                            // Newbie note: Start a new block for: Ok(mut prob) =>.
                                                            Ok(mut prob) => {
                                                                // Optionally OR-in specific base YAMNet class scores (e.g., stomach rumble)
                                                                // into the head probability. This lets a head be "embedding-trained" while
                                                                // still hard-linking to a few canonical YAMNet classes.
                                                                // Newbie note: Check a condition and run this block only when it is true.
                                                                if !runtime
                                                                    // Newbie note: Execute this statement: .head
                                                                    .head
                                                                    // Newbie note: Execute this statement: .extra_yamnet_class_ids()
                                                                    .extra_yamnet_class_ids()
                                                                    // Newbie note: Execute this statement: .is_empty()
                                                                    .is_empty()
                                                                // Newbie note: Start a new block of code.
                                                                {
                                                                    // Newbie note: Create a mutable local variable that can be updated later.
                                                                    let mut extra = 0.0f32;
                                                                    // Newbie note: Loop over values and run this code for each one.
                                                                    for &class_id in runtime
                                                                        // Newbie note: Execute this statement: .head
                                                                        .head
                                                                        // Newbie note: Execute this statement: .extra_yamnet_class_ids()
                                                                        .extra_yamnet_class_ids()
                                                                    // Newbie note: Start a new block of code.
                                                                    {
                                                                        // Newbie note: Check a condition and run this block only when it is true.
                                                                        if let Some(&score) =
                                                                            // Newbie note: Execute this statement: pred_view
                                                                            pred_view
                                                                                // Newbie note: Execute this statement: .scores
                                                                                .scores
                                                                                // Newbie note: Execute this statement: .get(class_id)
                                                                                .get(class_id)
                                                                        // Newbie note: Start a new block of code.
                                                                        {
                                                                            // Newbie note: Execute this statement: extra =
                                                                            extra =
                                                                                // Newbie note: Execute this statement: extra.max(score);
                                                                                extra.max(score);
                                                                        // Newbie note: End the current block of code.
                                                                        }
                                                                    // Newbie note: End the current block of code.
                                                                    }
                                                                    // Newbie note: Execute this statement: prob = prob.max(extra);
                                                                    prob = prob.max(extra);
                                                                // Newbie note: End the current block of code.
                                                                }
                                                                // Newbie note: Check a condition and run this block only when it is true.
                                                                if !prob.is_finite() {
                                                                    // Newbie note: Execute this statement: eprintln!(
                                                                    eprintln!(
                                                                        // Newbie note: Execute this statement: "Disabling custom head '{}': non-finite probability",
                                                                        "Disabling custom head '{}': non-finite probability",
                                                                        // Newbie note: Execute this statement: runtime.head.positive_label()
                                                                        runtime.head.positive_label()
                                                                    // Newbie note: Execute this statement: );
                                                                    );
                                                                    // Newbie note: Execute this statement: runtime.enabled = false;
                                                                    runtime.enabled = false;
                                                                    // Newbie note: Skip the rest of this loop iteration and move to the next one.
                                                                    continue;
                                                                // Newbie note: End the current block of code.
                                                                }
                                                                // Newbie note: Create a local variable for temporary data.
                                                                let p = prob.clamp(0.0, 1.0);
                                                                // Newbie note: Execute this statement: fused_custom_counts[idx] =
                                                                fused_custom_counts[idx] =
                                                                    // Newbie note: Execute this statement: fused_custom_counts[idx]
                                                                    fused_custom_counts[idx]
                                                                        // Newbie note: Execute this statement: .saturating_add(1);
                                                                        .saturating_add(1);
                                                                // Newbie note: Branch on pattern matches to handle different cases cleanly.
                                                                match args.beam_fusion {
                                                                    // Newbie note: Define trait requirements for this generic type parameter.
                                                                    BeamFusionArg::Max => {
                                                                        // Newbie note: Execute this statement: fused_custom_primary[idx] =
                                                                        fused_custom_primary[idx] =
                                                                            // Newbie note: Execute this statement: fused_custom_primary
                                                                            fused_custom_primary
                                                                                // Newbie note: Execute this statement: [idx]
                                                                                [idx]
                                                                                // Newbie note: Execute this statement: .max(p);
                                                                                .max(p);
                                                                    // Newbie note: End the current block of code.
                                                                    }
                                                                    // Newbie note: Define trait requirements for this generic type parameter.
                                                                    BeamFusionArg::Mean => {
                                                                        // Newbie note: Execute this statement: fused_custom_primary[idx] +=
                                                                        fused_custom_primary[idx] +=
                                                                            // Newbie note: Execute this statement: p;
                                                                            p;
                                                                    // Newbie note: End the current block of code.
                                                                    }
                                                                    // Newbie note: Define trait requirements for this generic type parameter.
                                                                    BeamFusionArg::Max2Mean => {
                                                                        // Newbie note: Check a condition and run this block only when it is true.
                                                                        if p >= fused_custom_primary
                                                                            // Newbie note: Execute this statement: [idx]
                                                                            [idx]
                                                                        // Newbie note: Start a new block of code.
                                                                        {
                                                                            // Newbie note: Execute this statement: fused_custom_secondary
                                                                            fused_custom_secondary
                                                                                // Newbie note: Execute this statement: [idx] =
                                                                                [idx] =
                                                                                // Newbie note: Execute this statement: fused_custom_primary
                                                                                fused_custom_primary
                                                                                    // Newbie note: Execute this statement: [idx];
                                                                                    [idx];
                                                                            // Newbie note: Execute this statement: fused_custom_primary
                                                                            fused_custom_primary
                                                                                // Newbie note: Execute this statement: [idx] = p;
                                                                                [idx] = p;
                                                                        // Newbie note: Execute this statement: } else if p
                                                                        } else if p
                                                                            // Newbie note: Execute this statement: > fused_custom_secondary
                                                                            > fused_custom_secondary
                                                                                // Newbie note: Execute this statement: [idx]
                                                                                [idx]
                                                                        // Newbie note: Start a new block of code.
                                                                        {
                                                                            // Newbie note: Execute this statement: fused_custom_secondary
                                                                            fused_custom_secondary
                                                                                // Newbie note: Execute this statement: [idx] = p;
                                                                                [idx] = p;
                                                                        // Newbie note: End the current block of code.
                                                                        }
                                                                    // Newbie note: End the current block of code.
                                                                    }
                                                                // Newbie note: End the current block of code.
                                                                }
                                                            // Newbie note: End the current block of code.
                                                            }
                                                            // Newbie note: Start a new block for: Err(err) =>.
                                                            Err(err) => {
                                                                // Newbie note: Execute this statement: eprintln!(
                                                                eprintln!(
                                                                    // Newbie note: Execute this statement: "Disabling custom head '{}': {}",
                                                                    "Disabling custom head '{}': {}",
                                                                    // Newbie note: Execute this statement: runtime.head.positive_label(),
                                                                    runtime.head.positive_label(),
                                                                    // Newbie note: Execute this statement: err
                                                                    err
                                                                // Newbie note: Execute this statement: );
                                                                );
                                                                // Newbie note: Execute this statement: runtime.enabled = false;
                                                                runtime.enabled = false;
                                                            // Newbie note: End the current block of code.
                                                            }
                                                        // Newbie note: End the current block of code.
                                                        }
                                                    // Newbie note: End the current block of code.
                                                    }
                                                // Newbie note: End the current block of code.
                                                }
                                                // Newbie note: Start a new block for: None =>.
                                                None => {
                                                    // Newbie note: Check a condition and run this block only when it is true.
                                                    if !missing_embeddings_once {
                                                        // Newbie note: Execute this statement: eprintln!(
                                                        eprintln!(
                                                            // Newbie note: Execute this statement: "Disabling all custom heads: model output missing embeddings"
                                                            "Disabling all custom heads: model output missing embeddings"
                                                        // Newbie note: Execute this statement: );
                                                        );
                                                        // Newbie note: Execute this statement: missing_embeddings_once = true;
                                                        missing_embeddings_once = true;
                                                    // Newbie note: End the current block of code.
                                                    }
                                                    // Newbie note: Loop over values and run this code for each one.
                                                    for runtime in &mut custom_heads {
                                                        // Newbie note: Execute this statement: runtime.enabled = false;
                                                        runtime.enabled = false;
                                                    // Newbie note: End the current block of code.
                                                    }
                                                // Newbie note: End the current block of code.
                                                }
                                            // Newbie note: End the current block of code.
                                            }
                                        // Newbie note: End the current block of code.
                                        }

                                        // Newbie note: Execute this statement: ok_beams += 1;
                                        ok_beams += 1;
                                    // Newbie note: End the current block of code.
                                    }
                                    // Newbie note: Start a new block for: Err(err) =>.
                                    Err(err) => {
                                        // Newbie note: Execute this statement: onnx_inference_failures =
                                        onnx_inference_failures =
                                            // Newbie note: Execute this statement: onnx_inference_failures.saturating_add(1);
                                            onnx_inference_failures.saturating_add(1);
                                        // Newbie note: Check a condition and run this block only when it is true.
                                        if Instant::now().duration_since(last_inference_error_log)
                                            // Newbie note: Execute this statement: >= Duration::from_secs(5)
                                            >= Duration::from_secs(5)
                                        // Newbie note: Start a new block of code.
                                        {
                                            // Newbie note: Execute this statement: eprintln!("ONNX inference error: {}", err);
                                            eprintln!("ONNX inference error: {}", err);
                                            // Newbie note: Execute this statement: last_inference_error_log = Instant::now();
                                            last_inference_error_log = Instant::now();
                                        // Newbie note: End the current block of code.
                                        }
                                    // Newbie note: End the current block of code.
                                    }
                                // Newbie note: End the current block of code.
                                }
                            // Newbie note: End the current block of code.
                            }
                            // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
                            #[cfg(feature = "rknn")]
                            // Newbie note: Define trait requirements for this generic type parameter.
                            ModelRuntime::Rknn(rknn_model) => {
                                // Newbie note: Branch on pattern matches to handle different cases cleanly.
                                match rknn_model.predict(spec) {
                                    // Newbie note: Start a new block for: Ok(scores) =>.
                                    Ok(scores) => {
                                        // Newbie note: Execute this statement: last_successful_inference = Instant::now();
                                        last_successful_inference = Instant::now();
                                        // Newbie note: Execute this statement: consecutive_rknn_failures = 0;
                                        consecutive_rknn_failures = 0;
                                        // Newbie note: Execute this statement: fuse_scores_one_beam(
                                        fuse_scores_one_beam(
                                            // Newbie note: Execute this statement: args.beam_fusion,
                                            args.beam_fusion,
                                            // Newbie note: Execute this statement: &mut fused_scores,
                                            &mut fused_scores,
                                            // Newbie note: Execute this statement: &mut fused_scores_second,
                                            &mut fused_scores_second,
                                            // Newbie note: Execute this statement: scores,
                                            scores,
                                        // Newbie note: Execute this statement: );
                                        );
                                        // Newbie note: Execute this statement: ok_beams += 1;
                                        ok_beams += 1;
                                    // Newbie note: End the current block of code.
                                    }
                                    // Newbie note: Start a new block for: Err(err) =>.
                                    Err(err) => {
                                        // Newbie note: Execute this statement: rknn_inference_failures =
                                        rknn_inference_failures =
                                            // Newbie note: Execute this statement: rknn_inference_failures.saturating_add(1);
                                            rknn_inference_failures.saturating_add(1);
                                        // Newbie note: Execute this statement: consecutive_rknn_failures =
                                        consecutive_rknn_failures =
                                            // Newbie note: Execute this statement: consecutive_rknn_failures.saturating_add(1);
                                            consecutive_rknn_failures.saturating_add(1);
                                        // Newbie note: Check a condition and run this block only when it is true.
                                        if Instant::now().duration_since(last_inference_error_log)
                                            // Newbie note: Execute this statement: >= Duration::from_secs(5)
                                            >= Duration::from_secs(5)
                                        // Newbie note: Start a new block of code.
                                        {
                                            // Newbie note: Execute this statement: eprintln!("RKNN inference error: {}", err);
                                            eprintln!("RKNN inference error: {}", err);
                                            // Newbie note: Execute this statement: last_inference_error_log = Instant::now();
                                            last_inference_error_log = Instant::now();
                                        // Newbie note: End the current block of code.
                                        }
                                        // Newbie note: Check a condition and run this block only when it is true.
                                        if backend_auto
                                            // Newbie note: Execute this statement: && consecutive_rknn_failures
                                            && consecutive_rknn_failures
                                                // Newbie note: Execute this statement: >= args.backend_fallback_threshold
                                                >= args.backend_fallback_threshold
                                        // Newbie note: Start a new block of code.
                                        {
                                            // Newbie note: Execute this statement: fallback_requested = true;
                                            fallback_requested = true;
                                        // Newbie note: End the current block of code.
                                        }
                                    // Newbie note: End the current block of code.
                                    }
                                // Newbie note: End the current block of code.
                                }
                            // Newbie note: End the current block of code.
                            }
                        // Newbie note: End the current block of code.
                        }

                        // Newbie note: Check a condition and run this block only when it is true.
                        if let Some(t0) = t_inf_start {
                            // Newbie note: Execute this statement: total_inference_time += t0.elapsed();
                            total_inference_time += t0.elapsed();
                        // Newbie note: End the current block of code.
                        }
                    // Newbie note: End the current block and complete this statement.
                    };

                    // Newbie note: Create a local variable for temporary data.
                    let spatial_ready = spatial_enabled
                        // Newbie note: Execute this statement: && spatial_ring
                        && spatial_ring
                            // Newbie note: Execute this statement: .as_ref()
                            .as_ref()
                            // Newbie note: Execute this statement: .is_some_and(|r| r.len_frames() >= device_chunk);
                            .is_some_and(|r| r.len_frames() >= device_chunk);

                    // Newbie note: Check a condition and run this block only when it is true.
                    if spatial_ready {
                        // Newbie note: Create a local variable for temporary data.
                        let ring = spatial_ring.as_ref().expect("spatial_ring must exist");
                        // Newbie note: Execute this statement: ring.latest_into_frames(device_chunk, &mut latest_interleaved);
                        ring.latest_into_frames(device_chunk, &mut latest_interleaved);

                        // Convert to planar [ch][t] for the spatial scaffold.
                        // Newbie note: Execute this statement: planar_channels.resize(device_chunk * spatial_channels, 0.0);
                        planar_channels.resize(device_chunk * spatial_channels, 0.0);
                        // Newbie note: Loop over values and run this code for each one.
                        for t in 0..device_chunk {
                            // Newbie note: Create a local variable for temporary data.
                            let base = t * spatial_channels;
                            // Newbie note: Loop over values and run this code for each one.
                            for ch in 0..spatial_channels {
                                // Newbie note: Execute this statement: planar_channels[ch * device_chunk + t] =
                                planar_channels[ch * device_chunk + t] =
                                    // Newbie note: Execute this statement: latest_interleaved[base + ch];
                                    latest_interleaved[base + ch];
                            // Newbie note: End the current block of code.
                            }
                        // Newbie note: End the current block of code.
                        }

                        // Newbie note: Create a mutable local variable that can be updated later.
                        let mut channel_views: SmallVec<[&[f32]; 16]> = SmallVec::new();
                        // Newbie note: Loop over values and run this code for each one.
                        for geom_ch in 0..spatial_channels {
                            // Newbie note: Create a local variable for temporary data.
                            let audio_ch = spatial_channel_map
                                // Newbie note: Execute this statement: .get(geom_ch)
                                .get(geom_ch)
                                // Newbie note: Execute this statement: .copied()
                                .copied()
                                // Newbie note: Execute this statement: .unwrap_or(geom_ch)
                                .unwrap_or(geom_ch)
                                // Newbie note: Execute this statement: .min(spatial_channels.saturating_sub(1));
                                .min(spatial_channels.saturating_sub(1));
                            // Newbie note: Execute this statement: channel_views.push(
                            channel_views.push(
                                // Newbie note: Execute this statement: &planar_channels
                                &planar_channels
                                    // Newbie note: Execute this statement: [audio_ch * device_chunk..(audio_ch + 1) * device_chunk],
                                    [audio_ch * device_chunk..(audio_ch + 1) * device_chunk],
                            // Newbie note: Execute this statement: );
                            );
                        // Newbie note: End the current block of code.
                        }

                        // Newbie note: Execute this statement: doa_deg = spatial.process_multichannel(
                        doa_deg = spatial.process_multichannel(
                            // Newbie note: Execute this statement: &channel_views,
                            &channel_views,
                            // Newbie note: Start a new block for: |_beam_id, _steer_deg, beam_device|.
                            |_beam_id, _steer_deg, beam_device| {
                                // Newbie note: Create a local variable for temporary data.
                                let beam_16k = resampler.process(beam_device, &mut resampled_buf);
                                // Newbie note: Execute this statement: infer_on_16k(beam_16k);
                                infer_on_16k(beam_16k);
                            // Newbie note: Execute this statement: },
                            },
                        // Newbie note: Execute this statement: );
                        );
                        // Newbie note: Check a condition and run this block only when it is true.
                        if let Some(raw) = doa_deg {
                            // Newbie note: Create a local variable for temporary data.
                            let smoothed = doa_smoother.update_deg(raw);
                            // Newbie note: Execute this statement: doa_deg = Some(normalize_angle_deg(smoothed + args.doa_offset_deg));
                            doa_deg = Some(normalize_angle_deg(smoothed + args.doa_offset_deg));
                        // Newbie note: End the current block of code.
                        }
                    // Newbie note: Start a new block for: } else.
                    } else {
                        // Fallback: single mono inference (no duplicate work across beams).
                        // Newbie note: Create a local variable for temporary data.
                        let audio_16k = resampler.process(device_audio, &mut resampled_buf);
                        // Newbie note: Execute this statement: infer_on_16k(audio_16k);
                        infer_on_16k(audio_16k);
                    // Newbie note: End the current block of code.
                    }
                // Newbie note: End the current block of code.
                }

                // Newbie note: Check a condition and run this block only when it is true.
                if fallback_requested {
                    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
                    #[cfg(feature = "rknn")]
                    // Newbie note: Start a new block of code.
                    {
                        // Newbie note: Execute this statement: eprintln!(
                        eprintln!(
                            // Newbie note: Execute this statement: "RKNN unhealthy ({} consecutive failures). Attempting fallback to ONNX...",
                            "RKNN unhealthy ({} consecutive failures). Attempting fallback to ONNX...",
                            // Newbie note: Execute this statement: consecutive_rknn_failures
                            consecutive_rknn_failures
                        // Newbie note: Execute this statement: );
                        );
                        // Newbie note: Branch on pattern matches to handle different cases cleanly.
                        match YamnetModel::new(&args.model, ort_threads) {
                            // Newbie note: Start a new block for: Ok(onnx_model) =>.
                            Ok(onnx_model) => {
                                // Newbie note: Execute this statement: model = ModelRuntime::Onnx(onnx_model);
                                model = ModelRuntime::Onnx(onnx_model);
                                // Newbie note: Execute this statement: backend_fallbacks = backend_fallbacks.saturating_add(1);
                                backend_fallbacks = backend_fallbacks.saturating_add(1);
                                // Newbie note: Execute this statement: consecutive_rknn_failures = 0;
                                consecutive_rknn_failures = 0;
                                // Newbie note: Execute this statement: eprintln!("Backend fallback complete: using ONNX.");
                                eprintln!("Backend fallback complete: using ONNX.");
                            // Newbie note: End the current block of code.
                            }
                            // Newbie note: Start a new block for: Err(err) =>.
                            Err(err) => {
                                // Newbie note: Execute this statement: eprintln!("Backend fallback failed: could not initialize ONNX ({err})");
                                eprintln!("Backend fallback failed: could not initialize ONNX ({err})");
                            // Newbie note: End the current block of code.
                            }
                        // Newbie note: End the current block of code.
                        }
                    // Newbie note: End the current block of code.
                    }
                // Newbie note: End the current block of code.
                }

                // Newbie note: Check a condition and run this block only when it is true.
                if ok_beams > 0 {
                    // Newbie note: Execute this statement: finalize_fused_scores(
                    finalize_fused_scores(
                        // Newbie note: Execute this statement: args.beam_fusion,
                        args.beam_fusion,
                        // Newbie note: Execute this statement: &mut fused_scores,
                        &mut fused_scores,
                        // Newbie note: Execute this statement: &fused_scores_second,
                        &fused_scores_second,
                        // Newbie note: Execute this statement: ok_beams,
                        ok_beams,
                    // Newbie note: Execute this statement: );
                    );
                    // Newbie note: Loop over values and run this code for each one.
                    for idx in 0..custom_heads.len() {
                        // Newbie note: Create a local variable for temporary data.
                        let count = fused_custom_counts[idx];
                        // Newbie note: Check a condition and run this block only when it is true.
                        if count == 0 {
                            // Newbie note: Execute this statement: fused_custom_probs[idx] = None;
                            fused_custom_probs[idx] = None;
                            // Newbie note: Skip the rest of this loop iteration and move to the next one.
                            continue;
                        // Newbie note: End the current block of code.
                        }
                        // Newbie note: Create a local variable for temporary data.
                        let value = match args.beam_fusion {
                            // Newbie note: Define trait requirements for this generic type parameter.
                            BeamFusionArg::Max => fused_custom_primary[idx],
                            // Newbie note: Define trait requirements for this generic type parameter.
                            BeamFusionArg::Mean => fused_custom_primary[idx] / count as f32,
                            // Newbie note: Define trait requirements for this generic type parameter.
                            BeamFusionArg::Max2Mean => {
                                // Newbie note: Check a condition and run this block only when it is true.
                                if count >= 2 && fused_custom_secondary[idx].is_finite() {
                                    // Newbie note: Execute this statement: 0.5 * (fused_custom_primary[idx] + fused_custom_secondary[idx])
                                    0.5 * (fused_custom_primary[idx] + fused_custom_secondary[idx])
                                // Newbie note: Start a new block for: } else.
                                } else {
                                    // Newbie note: Execute this statement: fused_custom_primary[idx]
                                    fused_custom_primary[idx]
                                // Newbie note: End the current block of code.
                                }
                            // Newbie note: End the current block of code.
                            }
                        // Newbie note: End the current block and complete this statement.
                        };
                        // Newbie note: Start a new block for: fused_custom_probs[idx] = if value.is_finite().
                        fused_custom_probs[idx] = if value.is_finite() {
                            // Newbie note: Execute this statement: Some(value.clamp(0.0, 1.0))
                            Some(value.clamp(0.0, 1.0))
                        // Newbie note: Start a new block for: } else.
                        } else {
                            // Newbie note: Execute this statement: None
                            None
                        // Newbie note: End the current block and complete this statement.
                        };
                    // Newbie note: End the current block of code.
                    }

                    // Newbie note: Check a condition and run this block only when it is true.
                    if args.profile {
                        // Newbie note: Execute this statement: eprintln!(
                        eprintln!(
                            // Newbie note: Execute this statement: "FFT: {:.2}ms | Inference: {:.2}ms",
                            "FFT: {:.2}ms | Inference: {:.2}ms",
                            // Newbie note: Execute this statement: total_fft_time.as_secs_f32() * 1000.0,
                            total_fft_time.as_secs_f32() * 1000.0,
                            // Newbie note: Execute this statement: total_inference_time.as_secs_f32() * 1000.0
                            total_inference_time.as_secs_f32() * 1000.0
                        // Newbie note: Execute this statement: );
                        );
                    // Newbie note: End the current block of code.
                    }

                    // Newbie note: Create a local variable for temporary data.
                    let smoothed = smoother.update(&fused_scores);
                    // Newbie note: Create a local variable for temporary data.
                    let states = hysteresis.update(smoothed);

                    // Newbie note: Execute this statement: classifier.check_targets_from_state_into(smoothed, states, &mut targets);
                    classifier.check_targets_from_state_into(smoothed, states, &mut targets);
                    // Newbie note: Execute this statement: classifier.get_top_k_into(smoothed, 5, &mut top_k_raw);
                    classifier.get_top_k_into(smoothed, 5, &mut top_k_raw);
                    // Newbie note: Execute this statement: top_k.clear();
                    top_k.clear();
                    // Newbie note: Start a new block for: top_k.extend(top_k_raw.iter().copied().filter(|(class_id, score)|.
                    top_k.extend(top_k_raw.iter().copied().filter(|(class_id, score)| {
                        // Newbie note: Create a local variable for temporary data.
                        let active = states.get(*class_id).copied().unwrap_or(false);
                        // Newbie note: Execute this statement: *score >= args.threshold || active
                        *score >= args.threshold || active
                    // Newbie note: Execute this statement: }));
                    }));
                    // Ensure we always print at least one label so the runtime doesn't look "stuck".
                    // Newbie note: Check a condition and run this block only when it is true.
                    if top_k.is_empty() && !top_k_raw.is_empty() {
                        // Newbie note: Execute this statement: top_k.push(top_k_raw[0]);
                        top_k.push(top_k_raw[0]);
                    // Newbie note: End the current block of code.
                    }

                    // Newbie note: Create a mutable local variable that can be updated later.
                    let mut custom_views: Vec<CustomHeadView<'_>> =
                        // Newbie note: Define trait requirements for this generic type parameter.
                        Vec::with_capacity(custom_heads.len());
                    // Newbie note: Loop over values and run this code for each one.
                    for (idx, runtime) in custom_heads.iter_mut().enumerate() {
                        // Newbie note: Check a condition and run this block only when it is true.
                        if !runtime.enabled {
                            // Newbie note: Skip the rest of this loop iteration and move to the next one.
                            continue;
                        // Newbie note: End the current block of code.
                        }
                        // Newbie note: Check a condition and run this block only when it is true.
                        if let Some(raw_prob) = fused_custom_probs[idx] {
                            // Newbie note: Create a local variable for temporary data.
                            let smoothed_prob = runtime.smoother.update(&[raw_prob])[0];
                            // Newbie note: Create a local variable for temporary data.
                            let active = runtime.hysteresis.update(&[smoothed_prob])[0];
                            // Newbie note: Check a condition and run this block only when it is true.
                            if active || smoothed_prob >= runtime.off_threshold {
                                // Newbie note: Start a new block for: custom_views.push(CustomHeadView.
                                custom_views.push(CustomHeadView {
                                    // Newbie note: Execute this statement: label: runtime.head.positive_label(),
                                    label: runtime.head.positive_label(),
                                    // Newbie note: Execute this statement: score: smoothed_prob,
                                    score: smoothed_prob,
                                    // Newbie note: Execute this statement: active,
                                    active,
                                // Newbie note: Execute this statement: });
                                });
                            // Newbie note: End the current block of code.
                            }
                        // Newbie note: End the current block of code.
                        }
                    // Newbie note: End the current block of code.
                    }

                    // Newbie note: Check a condition and run this block only when it is true.
                    if let Err(err) =
                        // Newbie note: Execute this statement: display.update(&classifier, &targets, &top_k, rms, &custom_views, doa_deg)
                        display.update(&classifier, &targets, &top_k, rms, &custom_views, doa_deg)
                    // Newbie note: Start a new block of code.
                    {
                        // Newbie note: Execute this statement: eprintln!("Display error: {}", err);
                        eprintln!("Display error: {}", err);
                    // Newbie note: End the current block of code.
                    }
                    // Newbie note: Check a condition and run this block only when it is true.
                    if let Err(err) = max7219.update_direction(doa_deg) {
                        // Newbie note: Execute this statement: eprintln!("MAX7219 frame write error: {}", err);
                        eprintln!("MAX7219 frame write error: {}", err);
                    // Newbie note: End the current block of code.
                    }
                // Newbie note: Start a new block for: } else.
                } else {
                    // Newbie note: Execute this statement: eprintln!("Inference warning: no beam produced a valid prediction");
                    eprintln!("Inference warning: no beam produced a valid prediction");
                // Newbie note: End the current block of code.
                }

                // Newbie note: Check a condition and run this block only when it is true.
                if let Some(debug) = latency_debug.as_mut() {
                    // Newbie note: Start a new block for: debug.record(LatencyRecordInput.
                    debug.record(LatencyRecordInput {
                        // Newbie note: Execute this statement: frame_start,
                        frame_start,
                        // Newbie note: Execute this statement: frame_done: Instant::now(),
                        frame_done: Instant::now(),
                        // Newbie note: Execute this statement: backend: model.backend_name(),
                        backend: model.backend_name(),
                        // Newbie note: Execute this statement: ok_beams,
                        ok_beams,
                        // Newbie note: Execute this statement: rms,
                        rms,
                        // Newbie note: Execute this statement: total_fft: total_fft_time,
                        total_fft: total_fft_time,
                        // Newbie note: Execute this statement: total_inference: total_inference_time,
                        total_inference: total_inference_time,
                    // Newbie note: Execute this statement: });
                    });
                // Newbie note: End the current block of code.
                }
            // Newbie note: Start a new block for: } else.
            } else {
                // Newbie note: Execute this statement: low_rms_streak = low_rms_streak.saturating_add(1);
                low_rms_streak = low_rms_streak.saturating_add(1);
                // Newbie note: Check a condition and run this block only when it is true.
                if low_rms_streak >= 25
                    // Newbie note: Execute this statement: && Instant::now().duration_since(last_low_rms_warn) > Duration::from_secs(5)
                    && Instant::now().duration_since(last_low_rms_warn) > Duration::from_secs(5)
                // Newbie note: Start a new block of code.
                {
                    // Newbie note: Execute this statement: eprintln!(
                    eprintln!(
                        // Newbie note: Execute this statement: "⚠ Persistent low RMS ({:.5} < {:.5}) for {} consecutive checks. Verify microphone/input gain (--input-gain).",
                        "⚠ Persistent low RMS ({:.5} < {:.5}) for {} consecutive checks. Verify microphone/input gain (--input-gain).",
                        // Newbie note: Execute this statement: rms, min_rms, low_rms_streak
                        rms, min_rms, low_rms_streak
                    // Newbie note: Execute this statement: );
                    );
                    // Newbie note: Execute this statement: last_low_rms_warn = Instant::now();
                    last_low_rms_warn = Instant::now();
                // Newbie note: End the current block of code.
                }
            // Newbie note: End the current block of code.
            }

            // Newbie note: Check a condition and run this block only when it is true.
            if rms < min_rms && frame_counter.is_multiple_of(20) {
                // Throttle: print roughly once every ~20 loops when skipping inference.
                // Newbie note: Execute this statement: eprintln!(
                eprintln!(
                    // Newbie note: Execute this statement: "Audio RMS {:.5} below --min-rms {:.5}; skipping inference",
                    "Audio RMS {:.5} below --min-rms {:.5}; skipping inference",
                    // Newbie note: Execute this statement: rms, min_rms
                    rms, min_rms
                // Newbie note: Execute this statement: );
                );
            // Newbie note: End the current block of code.
            }

            // Newbie note: Execute this statement: next_process += chunk_duration;
            next_process += chunk_duration;
            // Newbie note: Repeat this block while the condition stays true.
            while next_process <= now {
                // Newbie note: Execute this statement: next_process += chunk_duration;
                next_process += chunk_duration;
            // Newbie note: End the current block of code.
            }
            // Newbie note: Skip the rest of this loop iteration and move to the next one.
            continue;
        // Newbie note: End the current block of code.
        }

        // Newbie note: Create a local variable for temporary data.
        let sleep_for = if now < next_process {
            // Newbie note: Execute this statement: (next_process - now).min(Duration::from_millis(10))
            (next_process - now).min(Duration::from_millis(10))
        // Newbie note: Start a new block for: } else.
        } else {
            // Newbie note: Define trait requirements for this generic type parameter.
            Duration::from_millis(2)
        // Newbie note: End the current block and complete this statement.
        };
        // Newbie note: Execute this statement: std::thread::sleep(sleep_for);
        std::thread::sleep(sleep_for);
    // Newbie note: End the current block of code.
    }

    // Newbie note: Execute this statement: println!("\nStopped.");
    println!("\nStopped.");
    // Newbie note: Execute this statement: Ok(())
    Ok(())
// Newbie note: End the current block of code.
}

// Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
#[cfg(test)]
// Newbie note: Declare an internal module for organizing related code.
mod tests {
    // Newbie note: Import a name so this file can refer to it directly.
    use super::{
        // Newbie note: Execute this statement: finalize_fused_scores, fuse_scores_one_beam, init_fused_scores, resolve_custom_head_thresholds,
        finalize_fused_scores, fuse_scores_one_beam, init_fused_scores, resolve_custom_head_thresholds,
        // Newbie note: Execute this statement: resolve_spatial_channels, BeamFusionArg, CustomHeadThresholdSourceArg,
        resolve_spatial_channels, BeamFusionArg, CustomHeadThresholdSourceArg,
    // Newbie note: End the current block and complete this statement.
    };

    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[test]
    // Newbie note: Declare a function/method that performs a specific task.
    fn strict_spatial_resolution_fails_on_mismatch() {
        // Newbie note: Create a local variable for temporary data.
        let err = resolve_spatial_channels(8, 4, true).expect_err("strict mode should fail");
        // Newbie note: Assert a condition in tests; execution fails if it is not true.
        assert!(err
            // Newbie note: Execute this statement: .to_string()
            .to_string()
            // Newbie note: Execute this statement: .contains("Requested --spatial-channels 8 but selected device can only provide 4"));
            .contains("Requested --spatial-channels 8 but selected device can only provide 4"));
    // Newbie note: End the current block of code.
    }

    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[test]
    // Newbie note: Declare a function/method that performs a specific task.
    fn lenient_spatial_resolution_falls_back() {
        // Newbie note: Create a local variable for temporary data.
        let resolved =
            // Newbie note: Execute this statement: resolve_spatial_channels(8, 4, false).expect("lenient mode should fall back");
            resolve_spatial_channels(8, 4, false).expect("lenient mode should fall back");
        // Newbie note: Assert a condition in tests; execution fails if it is not true.
        assert_eq!(resolved, 4);
    // Newbie note: End the current block of code.
    }

    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[test]
    // Newbie note: Declare a function/method that performs a specific task.
    fn threshold_source_global_ignores_artifact() {
        // Newbie note: Create a local variable for temporary data.
        let (on, off, used_artifact) = resolve_custom_head_thresholds(
            // Newbie note: Define trait requirements for this generic type parameter.
            CustomHeadThresholdSourceArg::Global,
            // Newbie note: Execute this statement: 0.7,
            0.7,
            // Newbie note: Execute this statement: 0.5,
            0.5,
            // Newbie note: Execute this statement: Some((0.9, 0.1)),
            Some((0.9, 0.1)),
        // Newbie note: Execute this statement: );
        );
        // Newbie note: Assert a condition in tests; execution fails if it is not true.
        assert_eq!(on, 0.7);
        // Newbie note: Assert a condition in tests; execution fails if it is not true.
        assert_eq!(off, 0.5);
        // Newbie note: Assert a condition in tests; execution fails if it is not true.
        assert!(!used_artifact);
    // Newbie note: End the current block of code.
    }

    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[test]
    // Newbie note: Declare a function/method that performs a specific task.
    fn threshold_source_artifact_prefers_artifact_then_falls_back() {
        // Newbie note: Create a local variable for temporary data.
        let (on_art, off_art, used_artifact) = resolve_custom_head_thresholds(
            // Newbie note: Define trait requirements for this generic type parameter.
            CustomHeadThresholdSourceArg::Artifact,
            // Newbie note: Execute this statement: 0.7,
            0.7,
            // Newbie note: Execute this statement: 0.5,
            0.5,
            // Newbie note: Execute this statement: Some((0.66, 0.44)),
            Some((0.66, 0.44)),
        // Newbie note: Execute this statement: );
        );
        // Newbie note: Assert a condition in tests; execution fails if it is not true.
        assert_eq!(on_art, 0.66);
        // Newbie note: Assert a condition in tests; execution fails if it is not true.
        assert_eq!(off_art, 0.44);
        // Newbie note: Assert a condition in tests; execution fails if it is not true.
        assert!(used_artifact);

        // Newbie note: Create a local variable for temporary data.
        let (on_fallback, off_fallback, used_artifact) = resolve_custom_head_thresholds(
            // Newbie note: Define trait requirements for this generic type parameter.
            CustomHeadThresholdSourceArg::Artifact,
            // Newbie note: Execute this statement: 0.7,
            0.7,
            // Newbie note: Execute this statement: 0.5,
            0.5,
            // Newbie note: Execute this statement: None,
            None,
        // Newbie note: Execute this statement: );
        );
        // Newbie note: Assert a condition in tests; execution fails if it is not true.
        assert_eq!(on_fallback, 0.7);
        // Newbie note: Assert a condition in tests; execution fails if it is not true.
        assert_eq!(off_fallback, 0.5);
        // Newbie note: Assert a condition in tests; execution fails if it is not true.
        assert!(!used_artifact);
    // Newbie note: End the current block of code.
    }

    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[test]
    // Newbie note: Declare a function/method that performs a specific task.
    fn beam_fusion_max2mean_averages_top_two_scores() {
        // Newbie note: Create a mutable local variable that can be updated later.
        let mut primary = Vec::new();
        // Newbie note: Create a mutable local variable that can be updated later.
        let mut secondary = Vec::new();
        // Newbie note: Execute this statement: init_fused_scores(BeamFusionArg::Max2Mean, 2, &mut primary, &mut secondary);
        init_fused_scores(BeamFusionArg::Max2Mean, 2, &mut primary, &mut secondary);
        // Newbie note: Execute this statement: fuse_scores_one_beam(BeamFusionArg::Max2Mean, &mut primary, &mut secondary, &[0.2, 0.9]);
        fuse_scores_one_beam(BeamFusionArg::Max2Mean, &mut primary, &mut secondary, &[0.2, 0.9]);
        // Newbie note: Execute this statement: fuse_scores_one_beam(BeamFusionArg::Max2Mean, &mut primary, &mut secondary, &[0.8, 0.1]);
        fuse_scores_one_beam(BeamFusionArg::Max2Mean, &mut primary, &mut secondary, &[0.8, 0.1]);
        // Newbie note: Execute this statement: fuse_scores_one_beam(BeamFusionArg::Max2Mean, &mut primary, &mut secondary, &[0.4, 0.5]);
        fuse_scores_one_beam(BeamFusionArg::Max2Mean, &mut primary, &mut secondary, &[0.4, 0.5]);
        // Newbie note: Execute this statement: finalize_fused_scores(BeamFusionArg::Max2Mean, &mut primary, &secondary, 3);
        finalize_fused_scores(BeamFusionArg::Max2Mean, &mut primary, &secondary, 3);
        // Newbie note: Assert a condition in tests; execution fails if it is not true.
        assert!((primary[0] - 0.6).abs() < 1e-6); // mean(top2 of 0.2,0.8,0.4)
        // Newbie note: Assert a condition in tests; execution fails if it is not true.
        assert!((primary[1] - 0.7).abs() < 1e-6); // mean(top2 of 0.9,0.1,0.5)
    // Newbie note: End the current block of code.
    }

    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[test]
    // Newbie note: Declare a function/method that performs a specific task.
    fn beam_fusion_mean_averages_all_scores() {
        // Newbie note: Create a mutable local variable that can be updated later.
        let mut primary = Vec::new();
        // Newbie note: Create a mutable local variable that can be updated later.
        let mut secondary = Vec::new();
        // Newbie note: Execute this statement: init_fused_scores(BeamFusionArg::Mean, 1, &mut primary, &mut secondary);
        init_fused_scores(BeamFusionArg::Mean, 1, &mut primary, &mut secondary);
        // Newbie note: Execute this statement: fuse_scores_one_beam(BeamFusionArg::Mean, &mut primary, &mut secondary, &[0.3]);
        fuse_scores_one_beam(BeamFusionArg::Mean, &mut primary, &mut secondary, &[0.3]);
        // Newbie note: Execute this statement: fuse_scores_one_beam(BeamFusionArg::Mean, &mut primary, &mut secondary, &[0.6]);
        fuse_scores_one_beam(BeamFusionArg::Mean, &mut primary, &mut secondary, &[0.6]);
        // Newbie note: Execute this statement: fuse_scores_one_beam(BeamFusionArg::Mean, &mut primary, &mut secondary, &[0.9]);
        fuse_scores_one_beam(BeamFusionArg::Mean, &mut primary, &mut secondary, &[0.9]);
        // Newbie note: Execute this statement: finalize_fused_scores(BeamFusionArg::Mean, &mut primary, &secondary, 3);
        finalize_fused_scores(BeamFusionArg::Mean, &mut primary, &secondary, 3);
        // Newbie note: Assert a condition in tests; execution fails if it is not true.
        assert!((primary[0] - 0.6).abs() < 1e-6);
    // Newbie note: End the current block of code.
    }
// Newbie note: End the current block of code.
}
