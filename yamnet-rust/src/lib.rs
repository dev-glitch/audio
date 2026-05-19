pub mod audio_capture;
pub mod capture_dump;
pub mod classifier;
pub mod custom_head;
pub mod custom_head_merge;
pub mod display;
pub mod feature_extraction;
pub mod fusion;
pub mod inference;
pub mod latency;
pub mod max7219;
pub mod max7219_bridge_tool;
pub mod mel_filterbank_data;
pub mod orangepi_defaults;
pub mod orangepi_live_view;
pub mod orangepi_preflight;
pub mod pipeline;
pub mod resampler;
pub mod ring_buffer;
#[cfg(feature = "rknn")]
pub mod rknn_runtime;
pub mod runtime_log_report;
pub mod runtime_log_tools;
pub mod seed_sweep;
pub mod spatial;
pub mod spatial_calibration;
pub mod speed_pass_compare;
pub mod temporal;

// Audio Configuration
pub const SAMPLE_RATE: u32 = 16000;
pub const CHUNK_DURATION_SEC: f32 = 0.96;
pub const CHUNK_SAMPLES: usize = (SAMPLE_RATE as f32 * 0.96) as usize; // 15360 samples

// STFT Configuration
pub const STFT_WINDOW_SEC: f32 = 0.025;
pub const STFT_HOP_SEC: f32 = 0.010;
pub const N_FFT: usize = 512; // 2^ceil(log2(0.025 * 16000)) = 2^9 = 512
pub const WIN_LENGTH: usize = (STFT_WINDOW_SEC * SAMPLE_RATE as f32) as usize; // 400
pub const HOP_LENGTH: usize = (STFT_HOP_SEC * SAMPLE_RATE as f32) as usize; // 160

// Mel Spectrogram Configuration
pub const MEL_BANDS: usize = 64;
pub const MEL_MIN_HZ: f32 = 125.0;
pub const MEL_MAX_HZ: f32 = 7500.0;
pub const LOG_OFFSET: f32 = 0.001;
pub const PATCH_FRAMES: usize = 96;

pub type AudioBuffer = Vec<f32>;

/// Speed of sound in air at ~20°C, in meters per second.
/// Used for TDOA → angle conversion and spatial calibration.
pub const SOUND_SPEED_MPS: f32 = 343.0;

/// Parse an optional delay in milliseconds, returning `None` for 0.0.
/// Validates that the value is finite and non-negative.
pub fn parse_optional_delay_ms(
    value_ms: f32,
    arg_name: &str,
) -> anyhow::Result<Option<std::time::Duration>> {
    if !value_ms.is_finite() || value_ms < 0.0 {
        anyhow::bail!("{arg_name} must be finite and >= 0.0, got {value_ms}");
    }
    if value_ms == 0.0 {
        return Ok(None);
    }
    Ok(Some(std::time::Duration::from_secs_f64(
        value_ms as f64 / 1000.0,
    )))
}

/// Sleep for `delay` if it is `Some`. No-op otherwise.
#[inline]
pub fn maybe_simulate_delay(delay: Option<std::time::Duration>) {
    if let Some(d) = delay {
        std::thread::sleep(d);
    }
}

/// Linear interpolation sample at a fractional index, with boundary clamping.
///
/// Used by the spatial beamformer (`delay_and_sum`) and calibration module
/// to read audio samples at sub-sample offsets. Consolidated here to avoid
/// maintaining two identical copies.
#[inline(always)]
pub fn sample_linear(signal: &[f32], idx: f32) -> f32 {
    if signal.is_empty() {
        return 0.0;
    }
    if idx <= 0.0 {
        return signal[0];
    }
    let last = signal.len() - 1;
    if idx >= last as f32 {
        return signal[last];
    }
    let i0 = idx.floor() as usize;
    let frac = idx - i0 as f32;
    let i1 = (i0 + 1).min(last);
    frac.mul_add(signal[i1] - signal[i0], signal[i0])
}

#[cfg(test)]
mod tests {
    use crate::feature_extraction::FeatureExtractor;
    use crate::{CHUNK_SAMPLES, LOG_OFFSET, MEL_BANDS, PATCH_FRAMES};

    #[test]
    fn test_mel_spectrogram_shape() {
        let mut extractor = FeatureExtractor::new();
        let waveform = vec![0.0; CHUNK_SAMPLES];

        let spec = extractor.compute_log_mel_spectrogram(&waveform);

        assert_eq!(spec.len(), PATCH_FRAMES * MEL_BANDS);
    }

    #[test]
    fn test_silent_audio() {
        let mut extractor = FeatureExtractor::new();
        let waveform = vec![0.0; CHUNK_SAMPLES];

        let expected = LOG_OFFSET.ln();
        let spec = extractor.compute_log_mel_spectrogram(&waveform);

        for &val in spec {
            assert!(
                (val - expected).abs() < 1e-3,
                "Value {} far from {}",
                val,
                expected
            );
        }
    }
}
