//! Feature extraction: STFT + Mel spectrogram.
//! Optimized for low-allocation hot-loop execution.

use realfft::{num_complex::Complex32, RealFftPlanner, RealToComplex};
use std::sync::Arc;

use crate::{
    HOP_LENGTH, LOG_OFFSET, MEL_BANDS, MEL_MAX_HZ, MEL_MIN_HZ, N_FFT, PATCH_FRAMES, SAMPLE_RATE,
    WIN_LENGTH,
};

struct MelFilterbankFlat {
    row_offsets: Vec<usize>,
    start_bins: Vec<usize>,
    weights: Vec<f32>,
}

pub struct FeatureExtractor {
    rfft: Arc<dyn RealToComplex<f32>>,
    fft_input: Vec<f32>,
    fft_output: Vec<Complex32>,
    fft_scratch: Vec<Complex32>,
    frame_spectrum: Vec<f32>,
    window: Vec<f32>,
    mel_filterbank: MelFilterbankFlat,
    padded_waveform: Vec<f32>,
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
        let mut planner = RealFftPlanner::<f32>::new();
        let rfft = planner.plan_fft_forward(N_FFT);
        let fft_input = rfft.make_input_vec();
        let fft_output = rfft.make_output_vec();
        let fft_scratch = rfft.make_scratch_vec();
        let window = hann_window(WIN_LENGTH);
        let mel_filterbank = create_mel_filterbank_flat();

        let patch_waveform_len = WIN_LENGTH + HOP_LENGTH * (PATCH_FRAMES - 1);
        let fft_bins = N_FFT / 2 + 1;

        FeatureExtractor {
            rfft,
            fft_input,
            fft_output,
            fft_scratch,
            frame_spectrum: vec![0.0; fft_bins],
            window,
            mel_filterbank,
            padded_waveform: vec![0.0; patch_waveform_len],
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

        let mut sum = 0.0f32;
        let mut sum_sq = 0.0f32;
        for &x in waveform {
            sum += x;
            sum_sq += x * x;
        }
        let n_inv = 1.0 / waveform.len() as f32;
        let waveform_mean = sum * n_inv;
        let mean_sq = waveform_mean * waveform_mean;
        let waveform_rms = (sum_sq * n_inv - mean_sq).max(0.0).sqrt();

        self.padded_waveform.fill(0.0);
        let copy_len = waveform.len().min(self.padded_waveform.len());
        for (dst, src) in self.padded_waveform[..copy_len]
            .iter_mut()
            .zip(waveform.iter().take(copy_len))
        {
            *dst = *src - waveform_mean;
        }

        for frame_idx in 0..PATCH_FRAMES {
            let start = frame_idx * HOP_LENGTH;
            let end = start + WIN_LENGTH;
            if end > self.padded_waveform.len() {
                break;
            }

            for j in 0..WIN_LENGTH {
                self.fft_input[j] = self.padded_waveform[start + j] * self.window[j];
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
                for (dst, src) in self.frame_spectrum.iter_mut().zip(self.fft_output.iter()) {
                    let norm = src.norm();
                    *dst = if norm.is_finite() { norm } else { 0.0 };
                }
            } else {
                self.frame_spectrum.fill(0.0);
            }

            let mel_row =
                &mut self.mel_linear[(frame_idx * MEL_BANDS)..((frame_idx + 1) * MEL_BANDS)];
            for (mel_idx, mel_dst) in mel_row.iter_mut().enumerate().take(MEL_BANDS) {
                let start_bin = self.mel_filterbank.start_bins[mel_idx];
                let w_start = self.mel_filterbank.row_offsets[mel_idx];
                let w_end = self.mel_filterbank.row_offsets[mel_idx + 1];
                let weights = &self.mel_filterbank.weights[w_start..w_end];
                let spec_slice = &self.frame_spectrum[start_bin..start_bin + weights.len()];
                let mut acc = 0.0f32;
                for (spec, weight) in spec_slice.iter().zip(weights.iter()) {
                    acc = spec.mul_add(*weight, acc);
                }
                *mel_dst = acc;
            }
        }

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

fn create_mel_filterbank_flat() -> MelFilterbankFlat {
    let num_fft_bins = N_FFT / 2 + 1;
    let mel_min = hz_to_mel(MEL_MIN_HZ);
    let mel_max = hz_to_mel(MEL_MAX_HZ);
    let mel_step = (mel_max - mel_min) / (MEL_BANDS + 1) as f32;
    let hz_points: Vec<f32> = (0..(MEL_BANDS + 2))
        .map(|i| mel_to_hz(mel_min + mel_step * i as f32))
        .collect();

    let freq_step = SAMPLE_RATE as f32 / N_FFT as f32;
    let mut row_offsets = Vec::with_capacity(MEL_BANDS + 1);
    let mut start_bins = Vec::with_capacity(MEL_BANDS);
    let mut weights = Vec::new();

    row_offsets.push(0);
    for mel_idx in 0..MEL_BANDS {
        let lower = hz_points[mel_idx];
        let center = hz_points[mel_idx + 1];
        let upper = hz_points[mel_idx + 2];
        let mut dense_row = vec![0.0f32; num_fft_bins];
        let mut row_start = None;
        let mut row_end = 0usize;

        for (bin, val) in dense_row.iter_mut().enumerate() {
            let freq = bin as f32 * freq_step;
            let weight = if (lower..=center).contains(&freq) {
                (freq - lower) / (center - lower)
            } else if freq > center && freq <= upper {
                (upper - freq) / (upper - center)
            } else {
                0.0
            };
            *val = weight;
            if weight > 0.0 {
                if row_start.is_none() {
                    row_start = Some(bin);
                }
                row_end = bin + 1;
            }
        }

        let (start_bin, row_weights) = match row_start {
            Some(start) => (start, dense_row[start..row_end].to_vec()),
            None => (0usize, Vec::new()),
        };
        start_bins.push(start_bin);
        weights.extend_from_slice(&row_weights);
        row_offsets.push(weights.len());
    }

    MelFilterbankFlat {
        row_offsets,
        start_bins,
        weights,
    }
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
