use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

const CALIBRATION_VERSION: u32 = 1;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SpatialCalibrationArtifact {
    pub version: u32,
    pub sample_rate: u32,
    pub channels: usize,
    pub reference_channel: usize,
    pub gain_multipliers: Vec<f32>,
    pub advance_samples: Vec<f32>,
    pub source_angle_deg: Option<f32>,
}

#[derive(Clone, Debug)]
pub struct SpatialCalibrationSummary {
    pub channel_rms: Vec<f32>,
    pub gain_multipliers: Vec<f32>,
    pub advance_samples: Vec<f32>,
    pub used_windows: usize,
}

impl SpatialCalibrationArtifact {
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let file = File::open(path)
            .with_context(|| format!("Failed to open calibration artifact {}", path.display()))?;
        let artifact: SpatialCalibrationArtifact =
            serde_json::from_reader(std::io::BufReader::new(file)).with_context(|| {
                format!("Failed to parse calibration artifact {}", path.display())
            })?;
        artifact.validate()?;
        Ok(artifact)
    }

    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        self.validate()?;
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let file = File::create(path)?;
        let mut writer = BufWriter::new(file);
        serde_json::to_writer_pretty(&mut writer, self)?;
        writer.write_all(b"\n")?;
        writer.flush()?;
        Ok(())
    }

    pub fn validate(&self) -> Result<()> {
        if self.version != CALIBRATION_VERSION {
            anyhow::bail!(
                "Unsupported calibration version {} (expected {})",
                self.version,
                CALIBRATION_VERSION
            );
        }
        if self.channels == 0 {
            anyhow::bail!("Calibration channels must be > 0");
        }
        if self.reference_channel >= self.channels {
            anyhow::bail!(
                "Calibration reference_channel {} out of range for {} channels",
                self.reference_channel,
                self.channels
            );
        }
        if self.gain_multipliers.len() != self.channels {
            anyhow::bail!(
                "Calibration gain_multipliers length mismatch: {} != {}",
                self.gain_multipliers.len(),
                self.channels
            );
        }
        if self.advance_samples.len() != self.channels {
            anyhow::bail!(
                "Calibration advance_samples length mismatch: {} != {}",
                self.advance_samples.len(),
                self.channels
            );
        }
        Ok(())
    }
}

pub fn estimate_from_interleaved(
    interleaved: &[f32],
    channels: usize,
    sample_rate: u32,
    reference_channel: usize,
    predicted_pair_lags: Option<&[f32]>,
    source_angle_deg: Option<f32>,
) -> Result<(SpatialCalibrationArtifact, SpatialCalibrationSummary)> {
    if channels == 0 {
        anyhow::bail!("channels must be > 0");
    }
    if reference_channel >= channels {
        anyhow::bail!(
            "reference_channel {} out of range for {} channels",
            reference_channel,
            channels
        );
    }
    let frames = interleaved.len() / channels;
    if frames < 512 {
        anyhow::bail!(
            "Need at least 512 interleaved frames for calibration, got {}",
            frames
        );
    }
    if interleaved.len() != frames * channels {
        anyhow::bail!("Interleaved sample count is not divisible by channel count");
    }
    if let Some(predicted) = predicted_pair_lags {
        if predicted.len() != channels {
            anyhow::bail!(
                "predicted_pair_lags length mismatch: {} != {}",
                predicted.len(),
                channels
            );
        }
    }

    let mut planar = vec![vec![0.0f32; frames]; channels];
    for (frame, samples) in interleaved.chunks_exact(channels).take(frames).enumerate() {
        for (ch, sample) in samples.iter().enumerate() {
            planar[ch][frame] = *sample;
        }
    }

    let channel_rms: Vec<f32> = planar.iter().map(|ch| rms(ch)).collect();
    let ref_rms = channel_rms[reference_channel].max(1e-6);
    let gain_multipliers: Vec<f32> = channel_rms
        .iter()
        .map(|&value| {
            if value > 1e-6 && value.is_finite() {
                (ref_rms / value).clamp(0.25, 4.0)
            } else {
                1.0
            }
        })
        .collect();

    let window_len = 2048usize.min(frames).max(512);
    let hop = (window_len / 2).max(128);
    let max_windows = 24usize;
    let max_lag = 24i32;
    let mut window_scores: Vec<(f32, usize)> = Vec::new();
    let reference = &planar[reference_channel];
    let mut start = 0usize;
    while start + window_len <= frames {
        let score = rms(&reference[start..start + window_len]);
        window_scores.push((score, start));
        start += hop;
    }
    window_scores.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    window_scores.truncate(max_windows);

    let mut advance_samples = vec![0.0f32; channels];
    for ch in 0..channels {
        if ch == reference_channel {
            continue;
        }
        let predicted = predicted_pair_lags.map(|lags| lags[ch]).unwrap_or(0.0);
        let mut weighted_sum = 0.0f32;
        let mut weight_sum = 0.0f32;
        for &(score, start) in &window_scores {
            if score <= 1e-5 || !score.is_finite() {
                continue;
            }
            let ref_win = &reference[start..start + window_len];
            let ch_win = &planar[ch][start..start + window_len];
            let (lag, corr) = estimate_lag_normalized(ref_win, ch_win, max_lag);
            if corr < 0.10 || !corr.is_finite() {
                continue;
            }
            // The estimator reports relative lag between reference and channel; runtime needs the
            // correction to apply, expressed as "how many samples to advance this channel".
            let residual = predicted - lag;
            let weight = corr * corr * score.max(1e-6);
            weighted_sum += residual * weight;
            weight_sum += weight;
        }
        if weight_sum > 0.0 {
            advance_samples[ch] = (weighted_sum / weight_sum).clamp(-8.0, 8.0);
        }
    }

    let artifact = SpatialCalibrationArtifact {
        version: CALIBRATION_VERSION,
        sample_rate: sample_rate.max(1),
        channels,
        reference_channel,
        gain_multipliers: gain_multipliers.clone(),
        advance_samples: advance_samples.clone(),
        source_angle_deg,
    };
    artifact.validate()?;
    Ok((
        artifact,
        SpatialCalibrationSummary {
            channel_rms,
            gain_multipliers,
            advance_samples,
            used_windows: window_scores.len(),
        },
    ))
}

pub fn apply_channel_calibration(
    input: &[f32],
    output: &mut [f32],
    gain_multiplier: f32,
    advance_samples: f32,
) {
    if output.len() != input.len() {
        return;
    }
    if input.is_empty() {
        return;
    }
    if !advance_samples.is_finite() {
        let val = input[0] * gain_multiplier;
        output.fill(val);
        return;
    }
    let last = input.len() - 1;
    if last == 0 {
        let val = input[0] * gain_multiplier;
        output.fill(val);
        return;
    }

    let shift_f = advance_samples.floor();
    let frac = advance_samples - shift_f;
    let shift = shift_f as isize;
    let last_i = last as isize;
    let len = output.len();

    let mid_start = (-shift).max(0) as usize;
    let mid_end = (last_i - shift).max(0) as usize;
    let mid_start = mid_start.min(len);
    let mid_end = mid_end.clamp(mid_start, len);

    if mid_start > 0 {
        let val = input[0] * gain_multiplier;
        output[0..mid_start].fill(val);
    }

    let mid_out = &mut output[mid_start..mid_end];
    for (offset, dst) in mid_out.iter_mut().enumerate() {
        let idx = mid_start + offset;
        let u0 = (idx as isize + shift) as usize;
        let val = frac.mul_add(input[u0 + 1] - input[u0], input[u0]);
        *dst = val * gain_multiplier;
    }

    if mid_end < len {
        let val = input[last] * gain_multiplier;
        output[mid_end..len].fill(val);
    }
}

// rms is shared via crate::ring_buffer::compute_rms (consolidated from duplicate).
use crate::ring_buffer::compute_rms as rms;

fn estimate_lag_normalized(a: &[f32], b: &[f32], max_lag: i32) -> (f32, f32) {
    let mut best_lag = 0i32;
    let mut best_corr = f32::NEG_INFINITY;

    for lag in -max_lag..=max_lag {
        let (a_start, b_start) = if lag >= 0 {
            (lag as usize, 0usize)
        } else {
            (0usize, (-lag) as usize)
        };
        let n = a
            .len()
            .saturating_sub(a_start)
            .min(b.len().saturating_sub(b_start));
        if n < 128 {
            continue;
        }
        let a_slice = &a[a_start..a_start + n];
        let b_slice = &b[b_start..b_start + n];
        let mut sum_ab = 0.0f32;
        let mut sum_a = 0.0f32;
        let mut sum_b = 0.0f32;
        let mut sum_a2 = 0.0f32;
        let mut sum_b2 = 0.0f32;
        for idx in 0..n {
            let av = a_slice[idx];
            let bv = b_slice[idx];
            sum_ab = av.mul_add(bv, sum_ab);
            sum_a += av;
            sum_b += bv;
            sum_a2 = av.mul_add(av, sum_a2);
            sum_b2 = bv.mul_add(bv, sum_b2);
        }
        let inv_n = 1.0 / n as f32;
        let cov = sum_ab - sum_a * sum_b * inv_n;
        let var_a = (sum_a2 - sum_a * sum_a * inv_n).max(0.0);
        let var_b = (sum_b2 - sum_b * sum_b * inv_n).max(0.0);
        let corr = cov / (var_a * var_b).sqrt().max(1e-9);
        if corr > best_corr {
            best_corr = corr;
            best_lag = lag;
        }
    }

    (best_lag as f32, best_corr)
}

#[cfg(test)]
mod tests {
    use super::{apply_channel_calibration, estimate_from_interleaved, SpatialCalibrationArtifact};
    use std::fs;

    #[test]
    fn calibration_estimator_recovers_simple_delay_and_gain() {
        let channels = 2usize;
        let frames = 4096usize;
        let mut interleaved = vec![0.0f32; frames * channels];
        for n in 0..frames {
            let base = n * channels;
            let src = if n == 512 || n == 1600 || n == 2600 {
                1.0
            } else {
                0.0
            };
            interleaved[base] = src;
            interleaved[base + 1] = if n >= 2 {
                0.5 * interleaved[(n - 2) * channels]
            } else {
                0.0
            };
        }

        let (artifact, summary) =
            estimate_from_interleaved(&interleaved, channels, 16_000, 0, None, None)
                .expect("calibration should succeed");
        assert_eq!(artifact.reference_channel, 0);
        assert!((artifact.advance_samples[1] - 2.0).abs() <= 0.6);
        assert!(artifact.gain_multipliers[1] > 1.7);
        assert!(summary.used_windows > 0);
    }

    #[test]
    fn calibration_artifact_round_trips() {
        let artifact = SpatialCalibrationArtifact {
            version: 1,
            sample_rate: 16_000,
            channels: 2,
            reference_channel: 0,
            gain_multipliers: vec![1.0, 1.25],
            advance_samples: vec![0.0, 0.5],
            source_angle_deg: Some(0.0),
        };
        let path = std::env::temp_dir().join(format!(
            "yamnet_calibration_{}_{}.json",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("system clock after epoch")
                .as_nanos()
        ));
        artifact.save(&path).expect("save should work");
        let loaded = SpatialCalibrationArtifact::load(&path).expect("load should work");
        assert_eq!(loaded.gain_multipliers[1], 1.25);
        let _ = fs::remove_file(path);
    }

    #[test]
    fn channel_calibration_advances_and_scales_signal() {
        let input = vec![0.0, 0.0, 1.0, 0.0, 0.0];
        let mut output = vec![0.0; input.len()];
        apply_channel_calibration(&input, &mut output, 2.0, 1.0);
        assert!((output[1] - 2.0).abs() < 1e-6);
    }
}
