//! Feature extraction: STFT + Mel spectrogram
//! Optimized for low-allocation hot-loop execution.

use rustfft::{num_complex::Complex, num_traits::Zero, FftPlanner};
use std::sync::Arc;

use crate::{
    HOP_LENGTH, LOG_OFFSET, MEL_BANDS, MEL_MAX_HZ, MEL_MIN_HZ, N_FFT, PATCH_FRAMES, SAMPLE_RATE,
    WIN_LENGTH,
};

pub struct FeatureExtractor {
    fft: Arc<dyn rustfft::Fft<f32>>,
    fft_scratch: Vec<Complex<f32>>,
    window: Vec<f32>,
    mel_filterbank: Vec<f32>,
    // Pre-allocated buffers to avoid allocation in hot path
    input_buffer: Vec<Complex<f32>>,
    output_buffer: Vec<Complex<f32>>,
    padded_waveform: Vec<f32>,
    spectrogram: Vec<f32>,
    mel_linear: Vec<f32>,
    mel_band_means: Vec<f32>,
    log_mel: Vec<f32>,
    noise_floor: Vec<f32>,
    noise_alpha: f32,
    noise_reduction: f32,
    noise_update_rms: f32,
}

impl Default for FeatureExtractor {
    fn default() -> Self {
        Self::new()
    }
}

impl FeatureExtractor {
    pub fn new() -> Self {
        Self::with_preprocessing(0.97, 0.10, 0.03)
    }

    pub fn with_preprocessing(
        noise_alpha: f32,
        noise_reduction: f32,
        noise_update_rms: f32,
    ) -> Self {
        let mut planner = FftPlanner::new();
        let fft = planner.plan_fft_forward(N_FFT);
        let fft_scratch = vec![Complex::zero(); fft.get_outofplace_scratch_len()];
        let window = hann_window(WIN_LENGTH);
        let mel_filterbank = create_mel_filterbank();

        // YAMNet patch expects 96 STFT frames with 10ms hop and 25ms window.
        let patch_waveform_len = WIN_LENGTH + HOP_LENGTH * (PATCH_FRAMES - 1);
        let fft_bins = N_FFT / 2 + 1;

        FeatureExtractor {
            fft,
            fft_scratch,
            window,
            mel_filterbank,
            input_buffer: vec![Complex::zero(); N_FFT],
            output_buffer: vec![Complex::zero(); N_FFT],
            padded_waveform: vec![0.0; patch_waveform_len],
            spectrogram: vec![0.0; PATCH_FRAMES * fft_bins],
            mel_linear: vec![0.0; PATCH_FRAMES * MEL_BANDS],
            mel_band_means: vec![0.0; MEL_BANDS],
            log_mel: vec![0.0; PATCH_FRAMES * MEL_BANDS],
            noise_floor: vec![0.0; MEL_BANDS],
            noise_alpha: noise_alpha.clamp(0.0, 0.9999),
            noise_reduction: noise_reduction.max(0.0),
            noise_update_rms: noise_update_rms.max(0.0),
        }
    }

    #[inline]
    pub fn compute_log_mel_spectrogram(&mut self, waveform: &[f32]) -> &[f32] {
        if waveform.is_empty() {
            self.log_mel.fill(LOG_OFFSET.ln());
            return &self.log_mel;
        }

        // Remove DC per chunk for improved robustness in noisy USB audio paths.
        let waveform_mean = waveform.iter().sum::<f32>() / waveform.len() as f32;
        let waveform_rms = (waveform
            .iter()
            .map(|x| {
                let y = *x - waveform_mean;
                y * y
            })
            .sum::<f32>()
            / waveform.len() as f32)
            .sqrt();

        let fft_bins = N_FFT / 2 + 1;
        let patch_waveform_len = WIN_LENGTH + HOP_LENGTH * (PATCH_FRAMES - 1);
        if self.padded_waveform.len() != patch_waveform_len {
            self.padded_waveform.resize(patch_waveform_len, 0.0);
        }
        self.padded_waveform.fill(0.0);
        let copy_len = waveform.len().min(patch_waveform_len);
        for (dst, src) in self.padded_waveform[..copy_len]
            .iter_mut()
            .zip(waveform.iter().take(copy_len))
        {
            *dst = *src - waveform_mean;
        }

        // STFT + magnitude.
        for frame_idx in 0..PATCH_FRAMES {
            let start = frame_idx * HOP_LENGTH;
            let end = start + WIN_LENGTH;
            if end > patch_waveform_len {
                break;
            }

            for j in 0..WIN_LENGTH {
                let windowed = self.padded_waveform[start + j] * self.window[j];
                self.input_buffer[j] = Complex::new(windowed, 0.0);
            }
            for j in WIN_LENGTH..N_FFT {
                self.input_buffer[j] = Complex::zero();
            }

            self.fft.process_outofplace_with_scratch(
                &mut self.input_buffer,
                &mut self.output_buffer,
                &mut self.fft_scratch,
            );

            let spec_row =
                &mut self.spectrogram[(frame_idx * fft_bins)..((frame_idx + 1) * fft_bins)];
            for (dst, src) in spec_row
                .iter_mut()
                .zip(self.output_buffer.iter().take(fft_bins))
            {
                let norm = src.norm();
                // Guard against NaN/Inf from numerical instability
                *dst = if norm.is_finite() { norm } else { 0.0 };
            }
        }

        // Mel projection.
        for frame_idx in 0..PATCH_FRAMES {
            let spec_row = &self.spectrogram[(frame_idx * fft_bins)..((frame_idx + 1) * fft_bins)];
            let mel_row =
                &mut self.mel_linear[(frame_idx * MEL_BANDS)..((frame_idx + 1) * MEL_BANDS)];

            for (mel_idx, mel_dst) in mel_row.iter_mut().enumerate().take(MEL_BANDS) {
                let filter_row =
                    &self.mel_filterbank[(mel_idx * fft_bins)..((mel_idx + 1) * fft_bins)];
                let mut acc = 0.0f32;
                for bin in 0..fft_bins {
                    acc += spec_row[bin] * filter_row[bin];
                }
                *mel_dst = acc;
            }
        }

        // Update running noise floor only on low-RMS chunks.
        if waveform_rms <= self.noise_update_rms && waveform_rms.is_finite() {
            self.mel_band_means.fill(0.0);
            for frame_idx in 0..PATCH_FRAMES {
                let mel_row =
                    &self.mel_linear[(frame_idx * MEL_BANDS)..((frame_idx + 1) * MEL_BANDS)];
                for (band, val) in mel_row.iter().enumerate() {
                    if val.is_finite() {
                        self.mel_band_means[band] += *val;
                    }
                }
            }
            let inv_frames = 1.0 / PATCH_FRAMES as f32;
            for band in 0..MEL_BANDS {
                let mean_val = self.mel_band_means[band] * inv_frames;
                if mean_val.is_finite() {
                    self.noise_floor[band] = self.noise_alpha * self.noise_floor[band]
                        + (1.0 - self.noise_alpha) * mean_val;
                }
            }
        }

        // Mild spectral subtraction + log compression.
        for frame_idx in 0..PATCH_FRAMES {
            let mel_row = &self.mel_linear[(frame_idx * MEL_BANDS)..((frame_idx + 1) * MEL_BANDS)];
            let out_row = &mut self.log_mel[(frame_idx * MEL_BANDS)..((frame_idx + 1) * MEL_BANDS)];
            for band in 0..MEL_BANDS {
                let reduced =
                    (mel_row[band] - self.noise_reduction * self.noise_floor[band]).max(0.0);
                out_row[band] = (reduced + LOG_OFFSET).ln();
            }
        }

        &self.log_mel
    }
}

#[inline]
fn hann_window(size: usize) -> Vec<f32> {
    let size_f = size as f32;
    (0..size)
        .map(|i| 0.5 * (1.0 - (2.0 * std::f32::consts::PI * i as f32 / size_f).cos()))
        .collect()
}

#[inline]
fn hz_to_mel(hz: f32) -> f32 {
    2595.0 * (1.0 + hz / 700.0).log10()
}

#[inline]
fn mel_to_hz(mel: f32) -> f32 {
    700.0 * (10.0_f32.powf(mel / 2595.0) - 1.0)
}

fn create_mel_filterbank() -> Vec<f32> {
    let num_fft_bins = N_FFT / 2 + 1;
    let mel_min = hz_to_mel(MEL_MIN_HZ);
    let mel_max = hz_to_mel(MEL_MAX_HZ);
    let mel_step = (mel_max - mel_min) / (MEL_BANDS + 1) as f32;

    let hz_points: Vec<f32> = (0..(MEL_BANDS + 2))
        .map(|i| mel_to_hz(mel_min + mel_step * i as f32))
        .collect();

    let freq_step = SAMPLE_RATE as f32 / N_FFT as f32;
    let mut filterbank = vec![0.0f32; MEL_BANDS * num_fft_bins];

    for mel_idx in 0..MEL_BANDS {
        let lower = hz_points[mel_idx];
        let center = hz_points[mel_idx + 1];
        let upper = hz_points[mel_idx + 2];
        let row = &mut filterbank[(mel_idx * num_fft_bins)..((mel_idx + 1) * num_fft_bins)];

        for (bin, val) in row.iter_mut().enumerate() {
            let freq = bin as f32 * freq_step;
            *val = if (lower..=center).contains(&freq) {
                (freq - lower) / (center - lower)
            } else if freq > center && freq <= upper {
                (upper - freq) / (upper - center)
            } else {
                0.0
            };
        }
    }

    filterbank
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_feature_extractor_default() {
        let extractor = FeatureExtractor::default();
        assert_eq!(extractor.noise_alpha, 0.97);
    }

    #[test]
    fn test_feature_extractor_new() {
        let extractor = FeatureExtractor::new();
        assert_eq!(extractor.noise_alpha, 0.97);

        let patch_waveform_len = WIN_LENGTH + HOP_LENGTH * (PATCH_FRAMES - 1);
        assert_eq!(extractor.padded_waveform.len(), patch_waveform_len);
        assert_eq!(extractor.mel_linear.len(), PATCH_FRAMES * MEL_BANDS);
    }
}
