use crate::SAMPLE_RATE;

const TDOA_CORR_MAX_SAMPLES: usize = 4096;
const TDOA_CORR_STRIDE: usize = 2;

#[derive(Clone, Copy, Debug)]
pub struct MicPosition {
    pub x_m: f32,
    pub y_m: f32,
}

#[derive(Clone, Copy, Debug)]
pub enum MicPreset {
    /// A generic fallback geometry (square for 4ch, otherwise a circle).
    Default,
    /// miniDSP UMA-16 MEMS array geometry (from Acoular `minidsp_uma-16.xml`).
    Uma16,
    /// miniDSP UMA-16 MEMS array mirrored geometry (from Acoular `minidsp_uma-16_mirrored.xml`).
    Uma16Mirrored,
    /// 4-channel square array with ~5cm spacing.
    Square4,
}

impl MicPosition {
    fn pair_distance_m(self, other: Self) -> f32 {
        let dx = self.x_m - other.x_m;
        let dy = self.y_m - other.y_m;
        (dx * dx + dy * dy).sqrt()
    }
}

pub struct SpatialFilterScaffold {
    num_beams: usize,
    sample_rate: u32,
    sound_speed_mps: f32,
    beam_span_deg: f32,
    mic_positions: Vec<MicPosition>,
    beam_buffer: Vec<f32>,
    delay_samples: Vec<f32>,
    doa_delay_samples: Vec<f32>,
    angle_grid_deg: Vec<f32>,
}

impl SpatialFilterScaffold {
    pub fn new(num_beams: usize) -> Self {
        Self::from_channels(num_beams, SAMPLE_RATE, 1)
    }

    pub fn from_channels(num_beams: usize, sample_rate: u32, channels: usize) -> Self {
        let ch = channels.max(1);
        let mic_positions = default_geometry(ch);
        Self::with_geometry(num_beams, sample_rate, mic_positions)
    }

    pub fn from_preset(num_beams: usize, sample_rate: u32, channels: usize, preset: MicPreset) -> Self {
        let ch = channels.max(1);
        let mic_positions = geometry_for_preset(preset, ch);
        Self::with_geometry(num_beams, sample_rate, mic_positions)
    }

    pub fn with_geometry(
        num_beams: usize,
        sample_rate: u32,
        mic_positions: Vec<MicPosition>,
    ) -> Self {
        let n = num_beams.max(1);
        let delay_len = mic_positions.len().max(1);
        Self {
            num_beams: n,
            sample_rate: sample_rate.max(1),
            sound_speed_mps: 343.0,
            beam_span_deg: 60.0,
            mic_positions,
            beam_buffer: Vec::new(),
            delay_samples: Vec::new(),
            doa_delay_samples: vec![0.0; delay_len],
            angle_grid_deg: build_angle_grid_deg(4.0),
        }
    }

    pub fn num_beams(&self) -> usize {
        self.num_beams
    }

    pub fn channel_count(&self) -> usize {
        self.mic_positions.len()
    }

    pub fn effective_beams(&self) -> usize {
        if self.mic_positions.len() < 2 {
            1
        } else {
            self.num_beams
        }
    }

    pub fn process_mono<F>(&mut self, mono_chunk: &[f32], mut per_beam: F)
    where
        F: FnMut(usize, Option<f32>, &[f32]),
    {
        for beam_id in 0..self.effective_beams() {
            per_beam(beam_id, None, mono_chunk);
        }
    }

    pub fn process_multichannel<F>(&mut self, channels: &[&[f32]], mut per_beam: F) -> Option<f32>
    where
        F: FnMut(usize, Option<f32>, &[f32]),
    {
        let used_channels = channels.len().min(self.mic_positions.len());
        if used_channels == 0 {
            return None;
        }
        if used_channels == 1 {
            self.process_mono(channels[0], per_beam);
            return None;
        }

        let frame_len = channels
            .iter()
            .take(used_channels)
            .map(|ch| ch.len())
            .min()
            .unwrap_or(0);
        if frame_len == 0 {
            return None;
        }

        let max_lag = self.max_tdoa_lag_samples(used_channels);
        let observed =
            estimate_pairwise_lags(channels, used_channels, max_lag, &self.mic_positions);
        let primary_doa = self.estimate_doa_from_lags(&observed);

        let beams = self.effective_beams();
        for beam_idx in 0..beams {
            let steer_deg = if beams == 1 {
                primary_doa
            } else {
                let mid = (beams - 1) as f32 * 0.5;
                let step = self.beam_span_deg / (beams - 1) as f32;
                normalize_angle_deg(primary_doa + (beam_idx as f32 - mid) * step)
            };

            self.delay_and_sum(channels, used_channels, frame_len, steer_deg);
            per_beam(beam_idx, Some(steer_deg), &self.beam_buffer);
        }

        Some(primary_doa)
    }

    fn max_tdoa_lag_samples(&self, used_channels: usize) -> i32 {
        let mut max_dist = 0.0f32;
        for i in 0..used_channels {
            for j in (i + 1)..used_channels {
                let dist = self.mic_positions[i].pair_distance_m(self.mic_positions[j]);
                if dist > max_dist {
                    max_dist = dist;
                }
            }
        }
        let lag = (max_dist * self.sample_rate as f32 / self.sound_speed_mps).ceil() as i32;
        (lag + 2).clamp(1, 96)
    }

    fn estimate_doa_from_lags(&mut self, observed: &[PairLag]) -> f32 {
        let fs = self.sample_rate as f32;
        let mut best_angle = 0.0f32;
        let mut best_err = f32::INFINITY;

        if self.doa_delay_samples.len() != self.mic_positions.len() {
            self.doa_delay_samples.resize(self.mic_positions.len(), 0.0);
        }

        for &angle_deg in &self.angle_grid_deg {
            let rad = angle_deg.to_radians();
            let dir_x = rad.cos();
            let dir_y = rad.sin();
            for (idx, pos) in self.mic_positions.iter().enumerate() {
                self.doa_delay_samples[idx] =
                    -(pos.x_m * dir_x + pos.y_m * dir_y) * fs / self.sound_speed_mps;
            }

            let mut err = 0.0f32;
            let mut weight_sum = 0.0f32;
            for lag in observed {
                // observed lag sign convention matches -(tau_j - tau_i) in samples.
                let predicted = -(self.doa_delay_samples[lag.j] - self.doa_delay_samples[lag.i]);
                let weight = lag.weight;
                let e = predicted - lag.lag_samples;
                err += weight * e * e;
                weight_sum += weight;
            }
            if weight_sum > 0.0 {
                err /= weight_sum;
            }

            if err < best_err {
                best_err = err;
                best_angle = angle_deg;
            }
        }

        best_angle
    }

    fn delay_and_sum(
        &mut self,
        channels: &[&[f32]],
        used_channels: usize,
        frame_len: usize,
        steer_deg: f32,
    ) {
        self.beam_buffer.clear();
        self.beam_buffer.resize(frame_len, 0.0);

        let rad = steer_deg.to_radians();
        let dir_x = rad.cos();
        let dir_y = rad.sin();
        let fs = self.sample_rate as f32;
        self.delay_samples.clear();
        self.delay_samples.reserve(used_channels);
        for ch_idx in 0..used_channels {
            let pos = self.mic_positions[ch_idx];
            let tau = -(pos.x_m * dir_x + pos.y_m * dir_y) / self.sound_speed_mps;
            self.delay_samples.push(tau * fs);
        }

        for n in 0..frame_len {
            let mut sum = 0.0f32;
            for (ch_idx, ch) in channels.iter().take(used_channels).enumerate() {
                // x_i(t) = s(t - tau_i), so align via x_i(t + tau_i)
                let src_idx = n as f32 + self.delay_samples[ch_idx];
                sum += sample_linear(ch, src_idx);
            }
            self.beam_buffer[n] = sum / used_channels as f32;
        }
    }
}

#[derive(Clone, Copy)]
struct PairLag {
    i: usize,
    j: usize,
    lag_samples: f32,
    weight: f32,
}

fn estimate_pairwise_lags(
    channels: &[&[f32]],
    used_channels: usize,
    max_lag: i32,
    mic_positions: &[MicPosition],
) -> Vec<PairLag> {
    let pairs = used_channels.saturating_sub(1) * used_channels / 2;
    let mut out = Vec::with_capacity(pairs);
    for i in 0..used_channels {
        for j in (i + 1)..used_channels {
            let lag = estimate_lag_normalized(channels[i], channels[j], max_lag);
            let weight = mic_positions[i].pair_distance_m(mic_positions[j]).max(0.01);
            out.push(PairLag {
                i,
                j,
                lag_samples: lag,
                weight,
            });
        }
    }
    out
}

fn estimate_lag_normalized(a: &[f32], b: &[f32], max_lag: i32) -> f32 {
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
        let n_used = n.min(TDOA_CORR_MAX_SAMPLES);
        let center_offset = (n - n_used) / 2;
        let a_base = a_start + center_offset;
        let b_base = b_start + center_offset;

        let mut sum_ab = 0.0f32;
        let mut sum_a2 = 0.0f32;
        let mut sum_b2 = 0.0f32;
        let mut sampled = 0usize;
        for k in (0..n_used).step_by(TDOA_CORR_STRIDE) {
            let av = a[a_base + k];
            let bv = b[b_base + k];
            sum_ab += av * bv;
            sum_a2 += av * av;
            sum_b2 += bv * bv;
            sampled += 1;
        }
        if sampled < 64 {
            continue;
        }

        let denom = (sum_a2 * sum_b2).sqrt().max(1e-12);
        let corr = sum_ab / denom;
        if corr > best_corr {
            best_corr = corr;
            best_lag = lag;
        }
    }

    best_lag as f32
}

fn sample_linear(signal: &[f32], idx: f32) -> f32 {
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
    signal[i0] * (1.0 - frac) + signal[i1] * frac
}

fn normalize_angle_deg(mut deg: f32) -> f32 {
    while deg <= -180.0 {
        deg += 360.0;
    }
    while deg > 180.0 {
        deg -= 360.0;
    }
    deg
}

fn build_angle_grid_deg(step_deg: f32) -> Vec<f32> {
    let step = step_deg.abs().max(0.5);
    let mut out = Vec::new();
    let mut angle = -180.0f32;
    while angle < 180.0 {
        out.push(angle);
        angle += step;
    }
    out
}

fn default_geometry(channels: usize) -> Vec<MicPosition> {
    if channels == 1 {
        return vec![MicPosition { x_m: 0.0, y_m: 0.0 }];
    }

    if channels == 4 {
        // 4-channel square array, ~5cm spacing.
        let d = 0.025f32;
        return vec![
            MicPosition { x_m: -d, y_m: d },
            MicPosition { x_m: d, y_m: d },
            MicPosition { x_m: -d, y_m: -d },
            MicPosition { x_m: d, y_m: -d },
        ];
    }

    let radius = 0.04f32;
    (0..channels)
        .map(|i| {
            let theta = (2.0 * std::f32::consts::PI * i as f32) / channels as f32;
            MicPosition {
                x_m: radius * theta.cos(),
                y_m: radius * theta.sin(),
            }
        })
        .collect()
}

fn geometry_for_preset(preset: MicPreset, channels: usize) -> Vec<MicPosition> {
    match preset {
        MicPreset::Default => default_geometry(channels),
        MicPreset::Square4 => {
            // Preserve prior semantics: if someone selects Square4 but has != 4 channels,
            // fall back to default geometry so things still run.
            if channels != 4 {
                return default_geometry(channels);
            }
            default_geometry(4)
        }
        MicPreset::Uma16 | MicPreset::Uma16Mirrored => {
            let full = if matches!(preset, MicPreset::Uma16Mirrored) {
                uma16_geometry_mirrored()
            } else {
                uma16_geometry()
            };
            if channels <= full.len() {
                full.into_iter().take(channels).collect()
            } else {
                default_geometry(channels)
            }
        }
    }
}

fn uma16_geometry() -> Vec<MicPosition> {
    // Source: Acoular mic geometry XML `minidsp_uma-16.xml` (units: meters).
    vec![
        MicPosition { x_m: 0.021, y_m: -0.063 },
        MicPosition { x_m: 0.063, y_m: -0.063 },
        MicPosition { x_m: 0.021, y_m: -0.021 },
        MicPosition { x_m: 0.063, y_m: -0.021 },
        MicPosition { x_m: 0.021, y_m: 0.021 },
        MicPosition { x_m: 0.063, y_m: 0.021 },
        MicPosition { x_m: 0.021, y_m: 0.063 },
        MicPosition { x_m: 0.063, y_m: 0.063 },
        MicPosition { x_m: -0.063, y_m: 0.063 },
        MicPosition { x_m: -0.021, y_m: 0.063 },
        MicPosition { x_m: -0.063, y_m: 0.021 },
        MicPosition { x_m: -0.021, y_m: 0.021 },
        MicPosition { x_m: -0.063, y_m: -0.021 },
        MicPosition { x_m: -0.021, y_m: -0.021 },
        MicPosition { x_m: -0.063, y_m: -0.063 },
        MicPosition { x_m: -0.021, y_m: -0.063 },
    ]
}

fn uma16_geometry_mirrored() -> Vec<MicPosition> {
    // Source: Acoular mic geometry XML `minidsp_uma-16_mirrored.xml` (units: meters).
    vec![
        MicPosition { x_m: -0.021, y_m: -0.063 },
        MicPosition { x_m: -0.063, y_m: -0.063 },
        MicPosition { x_m: -0.021, y_m: -0.021 },
        MicPosition { x_m: -0.063, y_m: -0.021 },
        MicPosition { x_m: -0.021, y_m: 0.021 },
        MicPosition { x_m: -0.063, y_m: 0.021 },
        MicPosition { x_m: -0.021, y_m: 0.063 },
        MicPosition { x_m: -0.063, y_m: 0.063 },
        MicPosition { x_m: 0.063, y_m: 0.063 },
        MicPosition { x_m: 0.021, y_m: 0.063 },
        MicPosition { x_m: 0.063, y_m: 0.021 },
        MicPosition { x_m: 0.021, y_m: 0.021 },
        MicPosition { x_m: 0.063, y_m: -0.021 },
        MicPosition { x_m: 0.021, y_m: -0.021 },
        MicPosition { x_m: 0.063, y_m: -0.063 },
        MicPosition { x_m: 0.021, y_m: -0.063 },
    ]
}

#[cfg(test)]
mod tests {
    use super::{normalize_angle_deg, sample_linear, SpatialFilterScaffold};

    #[test]
    fn angle_normalization_is_stable() {
        assert!((normalize_angle_deg(190.0) + 170.0).abs() < 1e-5);
        assert!((normalize_angle_deg(-220.0) - 140.0).abs() < 1e-5);
    }

    #[test]
    fn linear_sampler_interpolates() {
        let v = [0.0f32, 10.0];
        let mid = sample_linear(&v, 0.5);
        assert!((mid - 5.0).abs() < 1e-5);
    }

    #[test]
    fn multichannel_path_produces_beam() {
        let mut spatial = SpatialFilterScaffold::from_channels(3, 16_000, 4);
        let a = vec![0.0f32; 15360];
        let b = vec![0.0f32; 15360];
        let c = vec![0.0f32; 15360];
        let d = vec![0.0f32; 15360];
        let channels: Vec<&[f32]> = vec![&a, &b, &c, &d];

        let mut seen = 0usize;
        let doa = spatial.process_multichannel(&channels, |_beam_id, _doa, beam| {
            assert_eq!(beam.len(), 15360);
            seen += 1;
        });

        assert!(doa.is_some());
        assert_eq!(seen, 3);
    }
}
