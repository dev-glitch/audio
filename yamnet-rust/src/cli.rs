use clap::{ArgAction, Parser, ValueEnum};

#[derive(Parser)]
#[command(author, version, about = "YAMNet real-time audio classifier")]
pub struct Args {
    /// Inference backend (RKNN requires build with --features rknn)
    #[arg(long, value_enum, default_value_t = BackendArg::Auto)]
    pub backend: BackendArg,

    /// Path to ONNX model
    #[arg(short, long, default_value = "../yamnet.onnx")]
    pub model: String,

    /// Path to RKNN model (used for --backend rknn/auto when available)
    #[arg(long, default_value = "../yamnet.rknn")]
    pub rknn_model: String,

    /// Path to class map CSV
    #[arg(short, long, default_value = "../yamnet_class_map.csv")]
    pub class_map: String,

    /// Optional custom head JSON(s), repeat flag or comma-separate paths
    #[arg(long = "custom-head", action = ArgAction::Append, value_delimiter = ',')]
    pub custom_heads: Vec<String>,

    /// Custom-head hysteresis on-threshold
    #[arg(long, default_value_t = 0.60)]
    pub custom_head_on: f32,

    /// Custom-head hysteresis off-threshold
    #[arg(long, default_value_t = 0.45)]
    pub custom_head_off: f32,

    /// Print model I/O (including whether embeddings are present) and exit
    #[arg(long, default_value_t = false)]
    pub inspect_model: bool,

    /// Display threshold
    #[arg(short, long, default_value_t = 0.15)]
    pub threshold: f32,

    /// Moving-average window size over model scores (frames)
    #[arg(long, default_value_t = 4)]
    pub smooth_window: usize,

    /// Hysteresis on-threshold (must be >= off-threshold)
    #[arg(long, default_value_t = 0.18)]
    pub hysteresis_on: f32,

    /// Hysteresis off-threshold
    #[arg(long, default_value_t = 0.10)]
    pub hysteresis_off: f32,

    /// EMA factor for adaptive noise floor (higher means slower updates)
    #[arg(long, default_value_t = 0.97)]
    pub noise_alpha: f32,

    /// Spectral subtraction strength in mel domain
    #[arg(long, default_value_t = 0.10)]
    pub noise_reduction: f32,

    /// RMS threshold under which frames update the noise floor
    #[arg(long, default_value_t = 0.03)]
    pub noise_update_rms: f32,

    /// Inference hop (seconds). 0.48 gives YAMNet-style overlap for 0.96s patches.
    #[arg(long, default_value_t = 0.48)]
    pub hop_sec: f32,

    /// Number of beams to run in the multi-beam scaffold.
    #[arg(long, default_value_t = 1)]
    pub num_beams: usize,

    /// ONNX Runtime intra-op thread count (defaults to min(available, 4))
    #[arg(long)]
    pub ort_threads: Option<usize>,

    /// Enable performance profiling output
    #[arg(long, default_value_t = false)]
    pub profile: bool,

    /// Channel processing mode for multi-channel capture
    #[arg(long, value_enum, default_value_t = ChannelArg::First)]
    pub channel_mode: ChannelArg,

    /// Select a specific input channel (0-indexed), overrides --channel-mode
    #[arg(long)]
    pub channel_index: Option<usize>,

    /// List available input devices and exit
    #[arg(long, default_value_t = false)]
    pub list_input_devices: bool,

    /// Select input device by substring match (case-insensitive), or numeric index from --list-input-devices
    #[arg(long)]
    pub input_device: Option<String>,

    /// Minimum RMS required to run inference (set 0 to always run inference)
    #[arg(long, default_value_t = 0.0)]
    pub min_rms: f32,

    /// Number of channels to use for spatial processing (DoA/beamforming). Set 1 to disable.
    #[arg(long, default_value_t = 1)]
    pub spatial_channels: usize,

    /// Optional output file for MAX7219 2x2 frame scaffold (writes on direction bucket change).
    #[arg(long)]
    pub max7219_frame_file: Option<String>,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
pub enum ChannelArg {
    First,
    Average,
    Auto,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
pub enum BackendArg {
    Auto,
    Onnx,
    Rknn,
}
