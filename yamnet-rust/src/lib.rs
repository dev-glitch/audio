pub mod audio_capture;
pub mod capture_dump;
pub mod classifier;
pub mod custom_head;
pub mod display;
pub mod feature_extraction;
pub mod fusion;
pub mod inference;
pub mod latency;
pub mod max7219;
pub mod mel_filterbank_data;
pub mod pipeline;
pub mod resampler;
pub mod ring_buffer;
#[cfg(feature = "rknn")]
pub mod rknn_runtime;
pub mod spatial;
pub mod spatial_calibration;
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
