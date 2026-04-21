/// Audio resampling: FIR decimation and linear interpolation.
use crate::{CHUNK_SAMPLES, SAMPLE_RATE};

pub enum ResamplerMode {
    Identity,
    Decimate { ratio: usize, taps: Vec<f32> },
    Linear { ratio: f32 },
}

pub struct Resampler {
    mode: ResamplerMode,
}

impl Resampler {
    pub fn new(device_rate: u32) -> Self {
        if device_rate == SAMPLE_RATE {
            return Self {
                mode: ResamplerMode::Identity,
            };
        }

        let ratio = device_rate as f32 / SAMPLE_RATE as f32;
        let rounded_ratio = ratio.round();
        if (ratio - rounded_ratio).abs() < 0.01 && rounded_ratio >= 2.0 {
            let int_ratio = rounded_ratio as usize;
            // Slightly conservative cutoff to suppress aliasing.
            let cutoff = 0.45 / int_ratio as f32;
            let taps = design_lowpass_fir(31, cutoff);
            return Self {
                mode: ResamplerMode::Decimate {
                    ratio: int_ratio,
                    taps,
                },
            };
        }

        Self {
            mode: ResamplerMode::Linear { ratio },
        }
    }

    pub fn process<'a>(&self, input: &'a [f32], output: &'a mut Vec<f32>) -> &'a [f32] {
        match &self.mode {
            ResamplerMode::Identity => input,
            ResamplerMode::Decimate { ratio, taps } => {
                decimate_fir(input, *ratio, taps, output);
                clamp_to_chunk(output);
                output.as_slice()
            }
            ResamplerMode::Linear { ratio } => {
                resample_linear(input, *ratio, output);
                clamp_to_chunk(output);
                output.as_slice()
            }
        }
    }
}

/// Fast linear interpolation resampling (e.g., 48kHz -> 16kHz)
#[inline]
pub fn resample_linear(input: &[f32], ratio: f32, output: &mut Vec<f32>) {
    let out_len = (input.len() as f32 / ratio) as usize;
    output.resize(out_len, 0.0);
    if input.is_empty() {
        return;
    }
    let last_idx = (input.len() - 1) as f32;
    for (i, dst) in output.iter_mut().enumerate() {
        let pos = (i as f32 * ratio).min(last_idx);
        let idx = pos as usize;
        let frac = pos - idx as f32;
        let a = input[idx];
        let b = input[(idx + 1).min(input.len() - 1)];
        *dst = frac.mul_add(b - a, a);
    }
}

pub fn clamp_to_chunk(samples: &mut Vec<f32>) {
    if samples.len() < CHUNK_SAMPLES {
        samples.resize(CHUNK_SAMPLES, 0.0);
    } else if samples.len() > CHUNK_SAMPLES {
        samples.truncate(CHUNK_SAMPLES);
    }
}

#[inline]
pub fn decimate_fir(input: &[f32], ratio: usize, taps: &[f32], output: &mut Vec<f32>) {
    output.clear();
    if ratio == 0 || input.is_empty() {
        return;
    }

    let out_len = input.len() / ratio;
    let half = taps.len() / 2;
    let in_last = input.len() - 1;
    output.resize(out_len, 0.0);

    for (out_idx, dst) in output.iter_mut().enumerate() {
        let center = out_idx * ratio;
        let mut acc = 0.0f32;
        // Use isize to avoid usize underflow when center < half.
        // The previous code computed `center - half + tap_lo` in usize, which
        // panicked in debug mode for the first few output samples and prevented
        // the debug_assert from ever validating those edge cases.
        let center_i = center as isize;
        let half_i = half as isize;
        for (tap_idx, &coef) in taps.iter().enumerate() {
            let src_idx = center_i - half_i + tap_idx as isize;
            let sample = if src_idx < 0 {
                input[0]
            } else if src_idx as usize > in_last {
                input[in_last]
            } else {
                input[src_idx as usize]
            };
            acc = coef.mul_add(sample, acc);
        }
        *dst = acc;
    }
}

pub fn design_lowpass_fir(num_taps: usize, cutoff: f32) -> Vec<f32> {
    let mut taps = vec![0.0; num_taps];
    let center = (num_taps - 1) as f32 * 0.5;

    for (i, tap) in taps.iter_mut().enumerate() {
        let n = i as f32 - center;
        let sinc = if n == 0.0 {
            2.0 * cutoff
        } else {
            (2.0 * std::f32::consts::PI * cutoff * n).sin() / (std::f32::consts::PI * n)
        };
        let window =
            0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / (num_taps as f32 - 1.0)).cos();
        *tap = sinc * window;
    }

    let norm: f32 = taps.iter().sum();
    if norm != 0.0 {
        for tap in &mut taps {
            *tap /= norm;
        }
    }

    taps
}
