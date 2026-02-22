//! Feature extraction: STFT + Mel spectrogram.
//! Optimized for low-allocation hot-loop execution.

use realfft::{num_complex::Complex32, RealFftPlanner, RealToComplex};
use std::sync::Arc;

use crate::{
    mel_filterbank_data::{ROW_OFFSETS, START_BINS, WEIGHTS},
    HOP_LENGTH, LOG_OFFSET, MEL_BANDS, N_FFT, PATCH_FRAMES, WIN_LENGTH,
};

pub struct FeatureExtractor {
    rfft: Arc<dyn RealToComplex<f32>>,
    fft_input: Vec<f32>,
    fft_output: Vec<Complex32>,
    fft_scratch: Vec<Complex32>,
    frame_spectrum: Vec<f32>,
    window: Vec<f32>,
    padded_waveform: Vec<f32>,
    mel_linear: Vec<f32>,
    mel_band_means: Vec<f32>,
    log_mel: Vec<f32>,
    noise_floor: Vec<f32>,
    noise_alpha: f32,
    noise_reduction: f32,
    noise_update_rms: f32,
    log_offset_ln: f32,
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
        let mut planner = RealFftPlanner::<f32>::new();
        let rfft = planner.plan_fft_forward(N_FFT);
        let fft_input = rfft.make_input_vec();
        let fft_output = rfft.make_output_vec();
        let fft_scratch = rfft.make_scratch_vec();
        let window = hann_window(WIN_LENGTH);

        let patch_waveform_len = WIN_LENGTH + HOP_LENGTH * (PATCH_FRAMES - 1);
        let fft_bins = N_FFT / 2 + 1;

        FeatureExtractor {
            rfft,
            fft_input,
            fft_output,
            fft_scratch,
            frame_spectrum: vec![0.0; fft_bins],
            window,
            padded_waveform: vec![0.0; patch_waveform_len],
            mel_linear: vec![0.0; PATCH_FRAMES * MEL_BANDS],
            mel_band_means: vec![0.0; MEL_BANDS],
            log_mel: vec![0.0; PATCH_FRAMES * MEL_BANDS],
            noise_floor: vec![0.0; MEL_BANDS],
            noise_alpha: noise_alpha.clamp(0.0, 0.9999),
            noise_reduction: noise_reduction.max(0.0),
            noise_update_rms: noise_update_rms.max(0.0),
            log_offset_ln: LOG_OFFSET.ln(),
        }
    }

    #[inline]
    pub fn compute_log_mel_spectrogram(&mut self, waveform: &[f32]) -> &[f32] {
        if waveform.is_empty() {
            self.log_mel.fill(self.log_offset_ln);
            return &self.log_mel;
        }

        let mut sum = 0.0f32;
        let mut sum_sq = 0.0f32;
        for &x in waveform {
            sum += x;
            sum_sq = x.mul_add(x, sum_sq);
        }
        let n_inv = 1.0 / waveform.len() as f32;
        let waveform_mean = sum * n_inv;
        let mean_sq = waveform_mean * waveform_mean;
        let waveform_rms = (sum_sq * n_inv - mean_sq).max(0.0).sqrt();

        let padded_len = self.padded_waveform.len();
        let copy_len = waveform.len().min(padded_len);
        for (dst, &src) in self.padded_waveform[..copy_len]
            .iter_mut()
            .zip(&waveform[..copy_len])
        {
            *dst = src - waveform_mean;
        }
        if copy_len < padded_len {
            self.padded_waveform[copy_len..padded_len].fill(0.0);
        }

        let mut frame_idx = 0usize;
        while frame_idx < PATCH_FRAMES {
            let start = frame_idx * HOP_LENGTH;
            let end = start + WIN_LENGTH;
            if end > self.padded_waveform.len() {
                break;
            }

            let src_slice = &self.padded_waveform[start..start + WIN_LENGTH];
            for (j, dst) in self.fft_input[..WIN_LENGTH].iter_mut().enumerate() {
                *dst = src_slice[j] * self.window[j];
            }
            self.fft_input[WIN_LENGTH..N_FFT].fill(0.0);

            if self
                .rfft
                .process_with_scratch(
                    &mut self.fft_input,
                    &mut self.fft_output,
                    &mut self.fft_scratch,
                )
                .is_ok()
            {
                for (dst, src) in self.frame_spectrum.iter_mut().zip(&self.fft_output) {
                    let norm = src.norm();
                    *dst = if norm.is_finite() { norm } else { 0.0 };
                }
            } else {
                self.frame_spectrum.fill(0.0);
            }

            let mel_row_base = frame_idx * MEL_BANDS;
            for mel_idx in 0..MEL_BANDS {
                let start_bin = START_BINS[mel_idx];
                let w_start = ROW_OFFSETS[mel_idx];
                let w_end = ROW_OFFSETS[mel_idx + 1];
                let w_len = w_end - w_start;

                let spec_slice = &self.frame_spectrum[start_bin..start_bin + w_len];
                let weight_slice = &WEIGHTS[w_start..w_end];

                let mut acc = 0.0f32;
                for w in 0..w_len {
                    acc = spec_slice[w].mul_add(weight_slice[w], acc);
                }
                self.mel_linear[mel_row_base + mel_idx] = acc;
            }
            frame_idx += 1;
        }

        if waveform_rms <= self.noise_update_rms && waveform_rms.is_finite() {
            self.mel_band_means.fill(0.0);
            for row in 0..PATCH_FRAMES {
                let row_slice = &self.mel_linear[row * MEL_BANDS..(row + 1) * MEL_BANDS];
                for (band, &v) in row_slice.iter().enumerate() {
                    if v.is_finite() {
                        self.mel_band_means[band] += v;
                    }
                }
            }
            let inv_frames = 1.0 / PATCH_FRAMES as f32;
            for (band, &mean_sum) in self.mel_band_means.iter().enumerate() {
                let mean_val = mean_sum * inv_frames;
                if mean_val.is_finite() {
                    self.noise_floor[band] = self
                        .noise_alpha
                        .mul_add(self.noise_floor[band] - mean_val, mean_val);
                }
            }
        }

        for row in 0..PATCH_FRAMES {
            let src_row = &self.mel_linear[row * MEL_BANDS..(row + 1) * MEL_BANDS];
            let dst_row = &mut self.log_mel[row * MEL_BANDS..(row + 1) * MEL_BANDS];
            for band in 0..MEL_BANDS {
                let reduced =
                    (src_row[band] - self.noise_reduction * self.noise_floor[band]).max(0.0);
                dst_row[band] = (reduced + LOG_OFFSET).ln();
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

#[cfg(test)]
mod tests {
    use super::FeatureExtractor;
    use crate::CHUNK_SAMPLES;

    #[test]
    fn extraction_is_finite_and_stable_shape() {
        let mut extractor = FeatureExtractor::new();
        let waveform = vec![0.0f32; CHUNK_SAMPLES];
        let spec = extractor.compute_log_mel_spectrogram(&waveform);
        assert_eq!(spec.len(), 96 * 64);
        assert!(spec.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn steady_state_keeps_buffer_capacities() {
        let mut extractor = FeatureExtractor::new();
        let waveform = vec![0.01f32; CHUNK_SAMPLES];
        let base_cap = extractor.log_mel.capacity();
        for _ in 0..8 {
            let spec = extractor.compute_log_mel_spectrogram(&waveform);
            assert!(spec.iter().all(|v| v.is_finite()));
            assert_eq!(extractor.log_mel.capacity(), base_cap);
        }
    }
}
