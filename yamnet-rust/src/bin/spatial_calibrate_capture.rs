use anyhow::Result;
use clap::{Parser, ValueEnum};
use yamnet_rust::{
    capture_dump::ReplayCapture,
    spatial::{mic_positions_for_preset, MicPosition, MicPreset, LINEAR2_DEFAULT_SPACING_M},
    spatial_calibration::estimate_from_interleaved,
};

#[derive(Parser)]
#[command(
    author,
    version,
    about = "Estimate per-channel gain/delay calibration from a captured session"
)]
struct Args {
    /// Replay manifest captured by the main runtime.
    #[arg(long)]
    capture: String,

    /// Output calibration JSON path.
    #[arg(long)]
    output: String,

    /// Reference channel used for relative gains/delays.
    #[arg(long, default_value_t = 0)]
    reference_channel: usize,

    /// Mic geometry preset used during capture.
    #[arg(long, value_enum, default_value_t = MicPresetArg::Default)]
    mic_preset: MicPresetArg,

    /// Expected source angle in degrees for the capture.
    ///
    /// Use `0` when the calibration source was centered in front of the array.
    #[arg(long)]
    source_angle_deg: Option<f32>,

    /// Spacing for `linear2` geometry.
    #[arg(long, default_value_t = LINEAR2_DEFAULT_SPACING_M)]
    linear2_spacing_m: f32,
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

fn main() -> Result<()> {
    let args = Args::parse();
    let replay = ReplayCapture::from_manifest(&args.capture)?;
    if replay.spatial_channels() <= 1 {
        anyhow::bail!(
            "Capture {} does not contain interleaved multi-channel audio",
            args.capture
        );
    }

    let mut replay_for_data = ReplayCapture::from_manifest(&args.capture)?;
    let mut all_spatial = Vec::new();
    let mut mono_chunk = Vec::new();
    let mut spatial_chunk = Vec::new();
    while replay_for_data.feed_next(4096, &mut mono_chunk, &mut spatial_chunk) {
        all_spatial.extend_from_slice(&spatial_chunk);
    }
    let preset = args.mic_preset.resolve();
    let predicted_pair_lags = args.source_angle_deg.map(|angle| {
        predicted_pair_lags(
            &mic_positions_for_preset(preset, replay.spatial_channels(), args.linear2_spacing_m),
            replay.sample_rate(),
            angle,
            args.reference_channel,
        )
    });
    let (artifact, summary) = estimate_from_interleaved(
        &all_spatial,
        replay.spatial_channels(),
        replay.sample_rate(),
        args.reference_channel,
        predicted_pair_lags.as_deref(),
        args.source_angle_deg,
    )?;
    artifact.save(&args.output)?;

    println!("Saved calibration artifact: {}", args.output);
    println!("Sample rate: {} Hz", artifact.sample_rate);
    println!(
        "Channels: {} (reference={})",
        artifact.channels, artifact.reference_channel
    );
    println!("Used windows: {}", summary.used_windows);
    for ch in 0..artifact.channels {
        println!(
            "ch{:02}: rms={:.6} gain={:.4} advance_samples={:.3}",
            ch,
            summary.channel_rms[ch],
            artifact.gain_multipliers[ch],
            artifact.advance_samples[ch]
        );
    }
    Ok(())
}

fn predicted_pair_lags(
    mic_positions: &[MicPosition],
    sample_rate: u32,
    angle_deg: f32,
    reference_channel: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; mic_positions.len()];
    let rad = angle_deg.to_radians();
    let dir_x = rad.cos();
    let dir_y = rad.sin();
    let fs = sample_rate as f32;
    let speed = yamnet_rust::SOUND_SPEED_MPS;
    let mut delays = vec![0.0f32; mic_positions.len()];
    for (idx, pos) in mic_positions.iter().enumerate() {
        delays[idx] = -(pos.x_m * dir_x + pos.y_m * dir_y) * fs / speed;
    }
    for ch in 0..mic_positions.len() {
        out[ch] = -(delays[ch] - delays[reference_channel]);
    }
    out
}
