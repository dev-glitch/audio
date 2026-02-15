// Newbie note: Expose this module so other files can use its code.
pub mod audio_capture;
// Newbie note: Expose this module so other files can use its code.
pub mod classifier;
// Newbie note: Expose this module so other files can use its code.
pub mod custom_head;
// Newbie note: Expose this module so other files can use its code.
pub mod display;
// Newbie note: Expose this module so other files can use its code.
pub mod feature_extraction;
// Newbie note: Expose this module so other files can use its code.
pub mod inference;
// Newbie note: Expose this module so other files can use its code.
pub mod max7219;
// Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
#[cfg(feature = "rknn")]
// Newbie note: Expose this module so other files can use its code.
pub mod rknn_runtime;
// Newbie note: Expose this module so other files can use its code.
pub mod spatial;
// Newbie note: Expose this module so other files can use its code.
pub mod temporal;

// Audio Configuration
// Newbie note: Define a constant value that does not change at runtime.
pub const SAMPLE_RATE: u32 = 16000;
// Newbie note: Define a constant value that does not change at runtime.
pub const CHUNK_DURATION_SEC: f32 = 0.96;
// Newbie note: Define a constant value that does not change at runtime.
pub const CHUNK_SAMPLES: usize = (SAMPLE_RATE as f32 * 0.96) as usize; // 15360 samples

// STFT Configuration
// Newbie note: Define a constant value that does not change at runtime.
pub const STFT_WINDOW_SEC: f32 = 0.025;
// Newbie note: Define a constant value that does not change at runtime.
pub const STFT_HOP_SEC: f32 = 0.010;
// Newbie note: Define a constant value that does not change at runtime.
pub const N_FFT: usize = 512; // 2^ceil(log2(0.025 * 16000)) = 2^9 = 512
// Newbie note: Define a constant value that does not change at runtime.
pub const WIN_LENGTH: usize = (STFT_WINDOW_SEC * SAMPLE_RATE as f32) as usize; // 400
// Newbie note: Define a constant value that does not change at runtime.
pub const HOP_LENGTH: usize = (STFT_HOP_SEC * SAMPLE_RATE as f32) as usize; // 160

// Mel Spectrogram Configuration
// Newbie note: Define a constant value that does not change at runtime.
pub const MEL_BANDS: usize = 64;
// Newbie note: Define a constant value that does not change at runtime.
pub const MEL_MIN_HZ: f32 = 125.0;
// Newbie note: Define a constant value that does not change at runtime.
pub const MEL_MAX_HZ: f32 = 7500.0;
// Newbie note: Define a constant value that does not change at runtime.
pub const LOG_OFFSET: f32 = 0.001;
// Newbie note: Define a constant value that does not change at runtime.
pub const PATCH_FRAMES: usize = 96;

// Newbie note: Create a public type alias to make a type easier to read and reuse.
pub type AudioBuffer = Vec<f32>;

// Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
#[cfg(test)]
// Newbie note: Declare an internal module for organizing related code.
mod tests {
    // Newbie note: Import a name so this file can refer to it directly.
    use crate::feature_extraction::FeatureExtractor;
    // Newbie note: Import a name so this file can refer to it directly.
    use crate::{CHUNK_SAMPLES, LOG_OFFSET, MEL_BANDS, PATCH_FRAMES};

    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[test]
    // Newbie note: Declare a function/method that performs a specific task.
    fn test_mel_spectrogram_shape() {
        // Newbie note: Create a mutable local variable that can be updated later.
        let mut extractor = FeatureExtractor::new();
        // Newbie note: Create a local variable for temporary data.
        let waveform = vec![0.0; CHUNK_SAMPLES];

        // Newbie note: Create a local variable for temporary data.
        let spec = extractor.compute_log_mel_spectrogram(&waveform);

        // Newbie note: Execute this statement: assert_eq!(spec.len(), PATCH_FRAMES * MEL_BANDS);
        assert_eq!(spec.len(), PATCH_FRAMES * MEL_BANDS);
    // Newbie note: End the current block of code.
    }

    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[test]
    // Newbie note: Declare a function/method that performs a specific task.
    fn test_silent_audio() {
        // Newbie note: Create a mutable local variable that can be updated later.
        let mut extractor = FeatureExtractor::new();
        // Newbie note: Create a local variable for temporary data.
        let waveform = vec![0.0; CHUNK_SAMPLES];

        // Newbie note: Create a local variable for temporary data.
        let expected = LOG_OFFSET.ln();
        // Newbie note: Create a local variable for temporary data.
        let spec = extractor.compute_log_mel_spectrogram(&waveform);

        // Newbie note: Loop over values and run this code for each one.
        for &val in spec {
            // Newbie note: Assert that this condition is true; tests fail if it is not.
            assert!(
                // Newbie note: Execute this statement: (val - expected).abs() < 1e-3,
                (val - expected).abs() < 1e-3,
                // Newbie note: Execute this statement: "Value {} far from {}",
                "Value {} far from {}",
                // Newbie note: Execute this statement: val,
                val,
                // Newbie note: Execute this statement: expected
                expected
            // Newbie note: Execute this statement: );
            );
        // Newbie note: End the current block of code.
        }
    // Newbie note: End the current block of code.
    }
// Newbie note: End the current block of code.
}
