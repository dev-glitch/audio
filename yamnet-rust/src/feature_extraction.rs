//! Feature extraction: STFT + Mel spectrogram.
//! Optimized for low-allocation hot-loop execution.

// Newbie note: Import a name so this file can refer to it directly.
use realfft::{num_complex::Complex32, RealFftPlanner, RealToComplex};
// Newbie note: Import a name so this file can refer to it directly.
use std::sync::Arc;

// Newbie note: Import a name so this file can refer to it directly.
use crate::{
    // Newbie note: Execute this statement: HOP_LENGTH, LOG_OFFSET, MEL_BANDS, MEL_MAX_HZ, MEL_MIN_HZ, N_FFT, PATCH_FRAMES, SAMPLE_RATE,
    HOP_LENGTH, LOG_OFFSET, MEL_BANDS, MEL_MAX_HZ, MEL_MIN_HZ, N_FFT, PATCH_FRAMES, SAMPLE_RATE,
    // Newbie note: Execute this statement: WIN_LENGTH,
    WIN_LENGTH,
// Newbie note: End the current block and complete this statement.
};

// Newbie note: Declare a struct (a custom data type with named fields).
struct MelFilterbankFlat {
    // Newbie note: Execute this statement: row_offsets: Vec<usize>,
    row_offsets: Vec<usize>,
    // Newbie note: Execute this statement: start_bins: Vec<usize>,
    start_bins: Vec<usize>,
    // Newbie note: Execute this statement: weights: Vec<f32>,
    weights: Vec<f32>,
// Newbie note: End the current block of code.
}

// Newbie note: Declare a public struct (a custom data type with named fields).
pub struct FeatureExtractor {
    // Newbie note: Execute this statement: rfft: Arc<dyn RealToComplex<f32>>,
    rfft: Arc<dyn RealToComplex<f32>>,
    // Newbie note: Execute this statement: fft_input: Vec<f32>,
    fft_input: Vec<f32>,
    // Newbie note: Execute this statement: fft_output: Vec<Complex32>,
    fft_output: Vec<Complex32>,
    // Newbie note: Execute this statement: fft_scratch: Vec<Complex32>,
    fft_scratch: Vec<Complex32>,
    // Newbie note: Execute this statement: frame_spectrum: Vec<f32>,
    frame_spectrum: Vec<f32>,
    // Newbie note: Execute this statement: window: Vec<f32>,
    window: Vec<f32>,
    // Newbie note: Execute this statement: mel_filterbank: MelFilterbankFlat,
    mel_filterbank: MelFilterbankFlat,
    // Newbie note: Execute this statement: padded_waveform: Vec<f32>,
    padded_waveform: Vec<f32>,
    // Newbie note: Execute this statement: mel_linear: Vec<f32>,
    mel_linear: Vec<f32>,
    // Newbie note: Execute this statement: mel_band_means: Vec<f32>,
    mel_band_means: Vec<f32>,
    // Newbie note: Execute this statement: log_mel: Vec<f32>,
    log_mel: Vec<f32>,
    // Newbie note: Execute this statement: noise_floor: Vec<f32>,
    noise_floor: Vec<f32>,
    // Newbie note: Execute this statement: noise_alpha: f32,
    noise_alpha: f32,
    // Newbie note: Execute this statement: noise_reduction: f32,
    noise_reduction: f32,
    // Newbie note: Execute this statement: noise_update_rms: f32,
    noise_update_rms: f32,
// Newbie note: End the current block of code.
}

// Newbie note: Start an implementation block that adds methods to a type.
impl Default for FeatureExtractor {
    // Newbie note: Declare a function/method that performs a specific task.
    fn default() -> Self {
        // Newbie note: Define trait requirements for this generic type parameter.
        Self::new()
    // Newbie note: End the current block of code.
    }
// Newbie note: End the current block of code.
}

// Newbie note: Start an implementation block that adds methods to a type.
impl FeatureExtractor {
    // Newbie note: Declare a public function/method that other modules can call.
    pub fn new() -> Self {
        // Newbie note: Define trait requirements for this generic type parameter.
        Self::with_preprocessing(0.97, 0.10, 0.03)
    // Newbie note: End the current block of code.
    }

    // Newbie note: Declare a public function/method that other modules can call.
    pub fn with_preprocessing(
        // Newbie note: Execute this statement: noise_alpha: f32,
        noise_alpha: f32,
        // Newbie note: Execute this statement: noise_reduction: f32,
        noise_reduction: f32,
        // Newbie note: Execute this statement: noise_update_rms: f32,
        noise_update_rms: f32,
    // Newbie note: Start a new block for: ) -> Self.
    ) -> Self {
        // Newbie note: Create a mutable local variable that can be updated later.
        let mut planner = RealFftPlanner::<f32>::new();
        // Newbie note: Create a local variable for temporary data.
        let rfft = planner.plan_fft_forward(N_FFT);
        // Newbie note: Create a local variable for temporary data.
        let fft_input = rfft.make_input_vec();
        // Newbie note: Create a local variable for temporary data.
        let fft_output = rfft.make_output_vec();
        // Newbie note: Create a local variable for temporary data.
        let fft_scratch = rfft.make_scratch_vec();
        // Newbie note: Create a local variable for temporary data.
        let window = hann_window(WIN_LENGTH);
        // Newbie note: Create a local variable for temporary data.
        let mel_filterbank = create_mel_filterbank_flat();

        // Newbie note: Create a local variable for temporary data.
        let patch_waveform_len = WIN_LENGTH + HOP_LENGTH * (PATCH_FRAMES - 1);
        // Newbie note: Create a local variable for temporary data.
        let fft_bins = N_FFT / 2 + 1;

        // Newbie note: Start a new block for: FeatureExtractor.
        FeatureExtractor {
            // Newbie note: Execute this statement: rfft,
            rfft,
            // Newbie note: Execute this statement: fft_input,
            fft_input,
            // Newbie note: Execute this statement: fft_output,
            fft_output,
            // Newbie note: Execute this statement: fft_scratch,
            fft_scratch,
            // Newbie note: Execute this statement: frame_spectrum: vec![0.0; fft_bins],
            frame_spectrum: vec![0.0; fft_bins],
            // Newbie note: Execute this statement: window,
            window,
            // Newbie note: Execute this statement: mel_filterbank,
            mel_filterbank,
            // Newbie note: Execute this statement: padded_waveform: vec![0.0; patch_waveform_len],
            padded_waveform: vec![0.0; patch_waveform_len],
            // Newbie note: Execute this statement: mel_linear: vec![0.0; PATCH_FRAMES * MEL_BANDS],
            mel_linear: vec![0.0; PATCH_FRAMES * MEL_BANDS],
            // Newbie note: Execute this statement: mel_band_means: vec![0.0; MEL_BANDS],
            mel_band_means: vec![0.0; MEL_BANDS],
            // Newbie note: Execute this statement: log_mel: vec![0.0; PATCH_FRAMES * MEL_BANDS],
            log_mel: vec![0.0; PATCH_FRAMES * MEL_BANDS],
            // Newbie note: Execute this statement: noise_floor: vec![0.0; MEL_BANDS],
            noise_floor: vec![0.0; MEL_BANDS],
            // Newbie note: Execute this statement: noise_alpha: noise_alpha.clamp(0.0, 0.9999),
            noise_alpha: noise_alpha.clamp(0.0, 0.9999),
            // Newbie note: Execute this statement: noise_reduction: noise_reduction.max(0.0),
            noise_reduction: noise_reduction.max(0.0),
            // Newbie note: Execute this statement: noise_update_rms: noise_update_rms.max(0.0),
            noise_update_rms: noise_update_rms.max(0.0),
        // Newbie note: End the current block of code.
        }
    // Newbie note: End the current block of code.
    }

    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[inline]
    // Newbie note: Declare a public function/method that other modules can call.
    pub fn compute_log_mel_spectrogram(&mut self, waveform: &[f32]) -> &[f32] {
        // Newbie note: Check a condition and run this block only when it is true.
        if waveform.is_empty() {
            // Newbie note: Execute this statement: self.log_mel.fill(LOG_OFFSET.ln());
            self.log_mel.fill(LOG_OFFSET.ln());
            // Newbie note: Return a value early from this function.
            return &self.log_mel;
        // Newbie note: End the current block of code.
        }

        // Newbie note: Create a mutable local variable that can be updated later.
        let mut sum = 0.0f32;
        // Newbie note: Create a mutable local variable that can be updated later.
        let mut sum_sq = 0.0f32;
        // Newbie note: Loop over values and run this code for each one.
        for &x in waveform {
            // Newbie note: Execute this statement: sum += x;
            sum += x;
            // Newbie note: Execute this statement: sum_sq += x * x;
            sum_sq += x * x;
        // Newbie note: End the current block of code.
        }
        // Newbie note: Create a local variable for temporary data.
        let n_inv = 1.0 / waveform.len() as f32;
        // Newbie note: Create a local variable for temporary data.
        let waveform_mean = sum * n_inv;
        // Newbie note: Create a local variable for temporary data.
        let mean_sq = waveform_mean * waveform_mean;
        // Newbie note: Create a local variable for temporary data.
        let waveform_rms = (sum_sq * n_inv - mean_sq).max(0.0).sqrt();

        // Newbie note: Execute this statement: self.padded_waveform.fill(0.0);
        self.padded_waveform.fill(0.0);
        // Newbie note: Create a local variable for temporary data.
        let copy_len = waveform.len().min(self.padded_waveform.len());
        // Newbie note: Loop over values and run this code for each one.
        for (dst, src) in self.padded_waveform[..copy_len]
            // Newbie note: Execute this statement: .iter_mut()
            .iter_mut()
            // Newbie note: Execute this statement: .zip(waveform.iter().take(copy_len))
            .zip(waveform.iter().take(copy_len))
        // Newbie note: Start a new block of code.
        {
            // Newbie note: Execute this statement: *dst = *src - waveform_mean;
            *dst = *src - waveform_mean;
        // Newbie note: End the current block of code.
        }

        // Newbie note: Loop over values and run this code for each one.
        for frame_idx in 0..PATCH_FRAMES {
            // Newbie note: Create a local variable for temporary data.
            let start = frame_idx * HOP_LENGTH;
            // Newbie note: Create a local variable for temporary data.
            let end = start + WIN_LENGTH;
            // Newbie note: Check a condition and run this block only when it is true.
            if end > self.padded_waveform.len() {
                // Newbie note: Exit the current loop right away.
                break;
            // Newbie note: End the current block of code.
            }

            // Newbie note: Loop over values and run this code for each one.
            for j in 0..WIN_LENGTH {
                // Newbie note: Execute this statement: self.fft_input[j] = self.padded_waveform[start + j] * self.window[j];
                self.fft_input[j] = self.padded_waveform[start + j] * self.window[j];
            // Newbie note: End the current block of code.
            }
            // Newbie note: Execute this statement: self.fft_input[WIN_LENGTH..N_FFT].fill(0.0);
            self.fft_input[WIN_LENGTH..N_FFT].fill(0.0);

            // Newbie note: Check a condition and run this block only when it is true.
            if self
                // Newbie note: Execute this statement: .rfft
                .rfft
                // Newbie note: Execute this statement: .process_with_scratch(
                .process_with_scratch(
                    // Newbie note: Execute this statement: &mut self.fft_input,
                    &mut self.fft_input,
                    // Newbie note: Execute this statement: &mut self.fft_output,
                    &mut self.fft_output,
                    // Newbie note: Execute this statement: &mut self.fft_scratch,
                    &mut self.fft_scratch,
                // Newbie note: Close this grouped expression or argument list.
                )
                // Newbie note: Execute this statement: .is_ok()
                .is_ok()
            // Newbie note: Start a new block of code.
            {
                // Newbie note: Loop over values and run this code for each one.
                for (dst, src) in self.frame_spectrum.iter_mut().zip(self.fft_output.iter()) {
                    // Newbie note: Create a local variable for temporary data.
                    let norm = src.norm();
                    // Newbie note: Execute this statement: *dst = if norm.is_finite() { norm } else { 0.0 };
                    *dst = if norm.is_finite() { norm } else { 0.0 };
                // Newbie note: End the current block of code.
                }
            // Newbie note: Start a new block for: } else.
            } else {
                // Newbie note: Execute this statement: self.frame_spectrum.fill(0.0);
                self.frame_spectrum.fill(0.0);
            // Newbie note: End the current block of code.
            }

            // Newbie note: Create a local variable for temporary data.
            let mel_row =
                // Newbie note: Execute this statement: &mut self.mel_linear[(frame_idx * MEL_BANDS)..((frame_idx + 1) * MEL_BANDS)];
                &mut self.mel_linear[(frame_idx * MEL_BANDS)..((frame_idx + 1) * MEL_BANDS)];
            // Newbie note: Loop over values and run this code for each one.
            for (mel_idx, mel_dst) in mel_row.iter_mut().enumerate().take(MEL_BANDS) {
                // Newbie note: Create a local variable for temporary data.
                let start_bin = self.mel_filterbank.start_bins[mel_idx];
                // Newbie note: Create a local variable for temporary data.
                let w_start = self.mel_filterbank.row_offsets[mel_idx];
                // Newbie note: Create a local variable for temporary data.
                let w_end = self.mel_filterbank.row_offsets[mel_idx + 1];
                // Newbie note: Create a local variable for temporary data.
                let weights = &self.mel_filterbank.weights[w_start..w_end];
                // Newbie note: Create a local variable for temporary data.
                let spec_slice = &self.frame_spectrum[start_bin..start_bin + weights.len()];
                // Newbie note: Create a mutable local variable that can be updated later.
                let mut acc = 0.0f32;
                // Newbie note: Loop over values and run this code for each one.
                for (spec, weight) in spec_slice.iter().zip(weights.iter()) {
                    // Newbie note: Execute this statement: acc += *spec * *weight;
                    acc += *spec * *weight;
                // Newbie note: End the current block of code.
                }
                // Newbie note: Execute this statement: *mel_dst = acc;
                *mel_dst = acc;
            // Newbie note: End the current block of code.
            }
        // Newbie note: End the current block of code.
        }

        // Newbie note: Check a condition and run this block only when it is true.
        if waveform_rms <= self.noise_update_rms && waveform_rms.is_finite() {
            // Newbie note: Execute this statement: self.mel_band_means.fill(0.0);
            self.mel_band_means.fill(0.0);
            // Newbie note: Loop over values and run this code for each one.
            for frame_idx in 0..PATCH_FRAMES {
                // Newbie note: Create a local variable for temporary data.
                let mel_row =
                    // Newbie note: Execute this statement: &self.mel_linear[(frame_idx * MEL_BANDS)..((frame_idx + 1) * MEL_BANDS)];
                    &self.mel_linear[(frame_idx * MEL_BANDS)..((frame_idx + 1) * MEL_BANDS)];
                // Newbie note: Loop over values and run this code for each one.
                for (band, val) in mel_row.iter().enumerate() {
                    // Newbie note: Check a condition and run this block only when it is true.
                    if val.is_finite() {
                        // Newbie note: Execute this statement: self.mel_band_means[band] += *val;
                        self.mel_band_means[band] += *val;
                    // Newbie note: End the current block of code.
                    }
                // Newbie note: End the current block of code.
                }
            // Newbie note: End the current block of code.
            }
            // Newbie note: Create a local variable for temporary data.
            let inv_frames = 1.0 / PATCH_FRAMES as f32;
            // Newbie note: Loop over values and run this code for each one.
            for band in 0..MEL_BANDS {
                // Newbie note: Create a local variable for temporary data.
                let mean_val = self.mel_band_means[band] * inv_frames;
                // Newbie note: Check a condition and run this block only when it is true.
                if mean_val.is_finite() {
                    // Newbie note: Execute this statement: self.noise_floor[band] = self.noise_alpha * self.noise_floor[band]
                    self.noise_floor[band] = self.noise_alpha * self.noise_floor[band]
                        // Newbie note: Execute this statement: + (1.0 - self.noise_alpha) * mean_val;
                        + (1.0 - self.noise_alpha) * mean_val;
                // Newbie note: End the current block of code.
                }
            // Newbie note: End the current block of code.
            }
        // Newbie note: End the current block of code.
        }

        // Newbie note: Loop over values and run this code for each one.
        for frame_idx in 0..PATCH_FRAMES {
            // Newbie note: Create a local variable for temporary data.
            let mel_row = &self.mel_linear[(frame_idx * MEL_BANDS)..((frame_idx + 1) * MEL_BANDS)];
            // Newbie note: Create a local variable for temporary data.
            let out_row = &mut self.log_mel[(frame_idx * MEL_BANDS)..((frame_idx + 1) * MEL_BANDS)];
            // Newbie note: Loop over values and run this code for each one.
            for band in 0..MEL_BANDS {
                // Newbie note: Create a local variable for temporary data.
                let reduced =
                    // Newbie note: Execute this statement: (mel_row[band] - self.noise_reduction * self.noise_floor[band]).max(0.0);
                    (mel_row[band] - self.noise_reduction * self.noise_floor[band]).max(0.0);
                // Newbie note: Execute this statement: out_row[band] = (reduced + LOG_OFFSET).ln();
                out_row[band] = (reduced + LOG_OFFSET).ln();
            // Newbie note: End the current block of code.
            }
        // Newbie note: End the current block of code.
        }

        // Newbie note: Execute this statement: &self.log_mel
        &self.log_mel
    // Newbie note: End the current block of code.
    }
// Newbie note: End the current block of code.
}

// Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
#[inline]
// Newbie note: Declare a function/method that performs a specific task.
fn hann_window(size: usize) -> Vec<f32> {
    // Newbie note: Create a local variable for temporary data.
    let size_f = size as f32;
    // Newbie note: Execute this statement: (0..size)
    (0..size)
        // Newbie note: Execute this statement: .map(|i| 0.5 * (1.0 - (2.0 * std::f32::consts::PI * i as f32 / size_f).cos()))
        .map(|i| 0.5 * (1.0 - (2.0 * std::f32::consts::PI * i as f32 / size_f).cos()))
        // Newbie note: Execute this statement: .collect()
        .collect()
// Newbie note: End the current block of code.
}

// Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
#[inline]
// Newbie note: Declare a function/method that performs a specific task.
fn hz_to_mel(hz: f32) -> f32 {
    // Newbie note: Execute this statement: 2595.0 * (1.0 + hz / 700.0).log10()
    2595.0 * (1.0 + hz / 700.0).log10()
// Newbie note: End the current block of code.
}

// Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
#[inline]
// Newbie note: Declare a function/method that performs a specific task.
fn mel_to_hz(mel: f32) -> f32 {
    // Newbie note: Execute this statement: 700.0 * (10.0_f32.powf(mel / 2595.0) - 1.0)
    700.0 * (10.0_f32.powf(mel / 2595.0) - 1.0)
// Newbie note: End the current block of code.
}

// Newbie note: Declare a function/method that performs a specific task.
fn create_mel_filterbank_flat() -> MelFilterbankFlat {
    // Newbie note: Create a local variable for temporary data.
    let num_fft_bins = N_FFT / 2 + 1;
    // Newbie note: Create a local variable for temporary data.
    let mel_min = hz_to_mel(MEL_MIN_HZ);
    // Newbie note: Create a local variable for temporary data.
    let mel_max = hz_to_mel(MEL_MAX_HZ);
    // Newbie note: Create a local variable for temporary data.
    let mel_step = (mel_max - mel_min) / (MEL_BANDS + 1) as f32;
    // Newbie note: Create a local variable for temporary data.
    let hz_points: Vec<f32> = (0..(MEL_BANDS + 2))
        // Newbie note: Execute this statement: .map(|i| mel_to_hz(mel_min + mel_step * i as f32))
        .map(|i| mel_to_hz(mel_min + mel_step * i as f32))
        // Newbie note: Execute this statement: .collect();
        .collect();

    // Newbie note: Create a local variable for temporary data.
    let freq_step = SAMPLE_RATE as f32 / N_FFT as f32;
    // Newbie note: Create a mutable local variable that can be updated later.
    let mut row_offsets = Vec::with_capacity(MEL_BANDS + 1);
    // Newbie note: Create a mutable local variable that can be updated later.
    let mut start_bins = Vec::with_capacity(MEL_BANDS);
    // Newbie note: Create a mutable local variable that can be updated later.
    let mut weights = Vec::new();

    // Newbie note: Execute this statement: row_offsets.push(0);
    row_offsets.push(0);
    // Newbie note: Loop over values and run this code for each one.
    for mel_idx in 0..MEL_BANDS {
        // Newbie note: Create a local variable for temporary data.
        let lower = hz_points[mel_idx];
        // Newbie note: Create a local variable for temporary data.
        let center = hz_points[mel_idx + 1];
        // Newbie note: Create a local variable for temporary data.
        let upper = hz_points[mel_idx + 2];
        // Newbie note: Create a mutable local variable that can be updated later.
        let mut dense_row = vec![0.0f32; num_fft_bins];
        // Newbie note: Create a mutable local variable that can be updated later.
        let mut row_start = None;
        // Newbie note: Create a mutable local variable that can be updated later.
        let mut row_end = 0usize;

        // Newbie note: Loop over values and run this code for each one.
        for (bin, val) in dense_row.iter_mut().enumerate() {
            // Newbie note: Create a local variable for temporary data.
            let freq = bin as f32 * freq_step;
            // Newbie note: Create a local variable for temporary data.
            let weight = if (lower..=center).contains(&freq) {
                // Newbie note: Execute this statement: (freq - lower) / (center - lower)
                (freq - lower) / (center - lower)
            // Newbie note: Start a new block for: } else if freq > center && freq <= upper.
            } else if freq > center && freq <= upper {
                // Newbie note: Execute this statement: (upper - freq) / (upper - center)
                (upper - freq) / (upper - center)
            // Newbie note: Start a new block for: } else.
            } else {
                // Newbie note: Execute this statement: 0.0
                0.0
            // Newbie note: End the current block and complete this statement.
            };
            // Newbie note: Execute this statement: *val = weight;
            *val = weight;
            // Newbie note: Check a condition and run this block only when it is true.
            if weight > 0.0 {
                // Newbie note: Check a condition and run this block only when it is true.
                if row_start.is_none() {
                    // Newbie note: Execute this statement: row_start = Some(bin);
                    row_start = Some(bin);
                // Newbie note: End the current block of code.
                }
                // Newbie note: Execute this statement: row_end = bin + 1;
                row_end = bin + 1;
            // Newbie note: End the current block of code.
            }
        // Newbie note: End the current block of code.
        }

        // Newbie note: Create a local variable for temporary data.
        let (start_bin, row_weights) = match row_start {
            // Newbie note: Execute this statement: Some(start) => (start, dense_row[start..row_end].to_vec()),
            Some(start) => (start, dense_row[start..row_end].to_vec()),
            // Newbie note: Execute this statement: None => (0usize, Vec::new()),
            None => (0usize, Vec::new()),
        // Newbie note: End the current block and complete this statement.
        };
        // Newbie note: Execute this statement: start_bins.push(start_bin);
        start_bins.push(start_bin);
        // Newbie note: Execute this statement: weights.extend_from_slice(&row_weights);
        weights.extend_from_slice(&row_weights);
        // Newbie note: Execute this statement: row_offsets.push(weights.len());
        row_offsets.push(weights.len());
    // Newbie note: End the current block of code.
    }

    // Newbie note: Start a new block for: MelFilterbankFlat.
    MelFilterbankFlat {
        // Newbie note: Execute this statement: row_offsets,
        row_offsets,
        // Newbie note: Execute this statement: start_bins,
        start_bins,
        // Newbie note: Execute this statement: weights,
        weights,
    // Newbie note: End the current block of code.
    }
// Newbie note: End the current block of code.
}

// Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
#[cfg(test)]
// Newbie note: Declare an internal module for organizing related code.
mod tests {
    // Newbie note: Import a name so this file can refer to it directly.
    use super::FeatureExtractor;
    // Newbie note: Import a name so this file can refer to it directly.
    use crate::CHUNK_SAMPLES;

    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[test]
    // Newbie note: Declare a function/method that performs a specific task.
    fn extraction_is_finite_and_stable_shape() {
        // Newbie note: Create a mutable local variable that can be updated later.
        let mut extractor = FeatureExtractor::new();
        // Newbie note: Create a local variable for temporary data.
        let waveform = vec![0.0f32; CHUNK_SAMPLES];
        // Newbie note: Create a local variable for temporary data.
        let spec = extractor.compute_log_mel_spectrogram(&waveform);
        // Newbie note: Assert a condition in tests; execution fails if it is not true.
        assert_eq!(spec.len(), 96 * 64);
        // Newbie note: Assert a condition in tests; execution fails if it is not true.
        assert!(spec.iter().all(|v| v.is_finite()));
    // Newbie note: End the current block of code.
    }

    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[test]
    // Newbie note: Declare a function/method that performs a specific task.
    fn steady_state_keeps_buffer_capacities() {
        // Newbie note: Create a mutable local variable that can be updated later.
        let mut extractor = FeatureExtractor::new();
        // Newbie note: Create a local variable for temporary data.
        let waveform = vec![0.01f32; CHUNK_SAMPLES];
        // Newbie note: Create a local variable for temporary data.
        let base_cap = extractor.log_mel.capacity();
        // Newbie note: Loop over values and run this code for each one.
        for _ in 0..8 {
            // Newbie note: Create a local variable for temporary data.
            let spec = extractor.compute_log_mel_spectrogram(&waveform);
            // Newbie note: Assert a condition in tests; execution fails if it is not true.
            assert!(spec.iter().all(|v| v.is_finite()));
            // Newbie note: Assert a condition in tests; execution fails if it is not true.
            assert_eq!(extractor.log_mel.capacity(), base_cap);
        // Newbie note: End the current block of code.
        }
    // Newbie note: End the current block of code.
    }
// Newbie note: End the current block of code.
}
