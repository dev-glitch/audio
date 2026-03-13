use crate::SAMPLE_RATE;
use smallvec::SmallVec;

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
    /// 2-channel linear microphone pair with configurable spacing.
    Linear2,
    /// miniDSP UMA-16 MEMS array geometry (from Acoular `minidsp_uma-16.xml`).
    Uma16,
    /// miniDSP UMA-16 MEMS array mirrored geometry (from Acoular `minidsp_uma-16_mirrored.xml`).
    Uma16Mirrored,
    /// 4-channel square array with ~5cm spacing.
    Square4,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DoaSector {
    Full,
    Front,
}

pub const LINEAR2_DEFAULT_SPACING_M: f32 = 0.114;

#[derive(Clone, Copy, Debug)]
pub struct DoaEstimate {
    pub raw_deg: f32,
    pub confidence: f32,
    pub best_err: f32,
    pub second_err: f32,
    pub valid_pairs: usize,
}

impl DoaEstimate {
    fn invalid(raw_deg: f32) -> Self {
        Self {
            raw_deg: normalize_angle_deg(raw_deg),
            confidence: 0.0,
            best_err: f32::INFINITY,
            second_err: f32::INFINITY,
            valid_pairs: 0,
        }
    }
}

impl MicPreset {
    pub fn cli_name(self) -> &'static str {
        match self {
            MicPreset::Default => "default",
            MicPreset::Linear2 => "linear2",
            MicPreset::Uma16 => "uma16",
            MicPreset::Uma16Mirrored => "uma16-mirrored",
            MicPreset::Square4 => "square4",
        }
    }
}

impl DoaSector {
    pub fn cli_name(self) -> &'static str {
        match self {
            DoaSector::Full => "full",
            DoaSector::Front => "front",
        }
    }
}

impl MicPosition {
    #[inline]
    fn pair_distance_m(self, other: Self) -> f32 {
        let dx = self.x_m - other.x_m;
        let dy = self.y_m - other.y_m;
        dx.mul_add(dx, dy * dy).sqrt()
    }
}

pub struct SpatialFilterScaffold {
    num_beams: usize,
    sample_rate: u32,
    sound_speed_mps: f32,
    beam_span_deg: f32,
    doa_sector: DoaSector,
    mic_positions: Vec<MicPosition>,
    beam_buffer: Vec<f32>,
    beam_delays: Vec<f32>,
    steer_angles_deg: Vec<f32>,
    doa_delay_samples: Vec<f32>,
    pair_meta_sorted: Vec<PairMeta>,
    pair_lags: Vec<PairLag>,
    coarse_angle_grid_deg: Vec<f32>,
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

    pub fn from_preset(
        num_beams: usize,
        sample_rate: u32,
        channels: usize,
        preset: MicPreset,
    ) -> Self {
        Self::from_preset_with_options(
            num_beams,
            sample_rate,
            channels,
            preset,
            LINEAR2_DEFAULT_SPACING_M,
            DoaSector::Full,
        )
    }

    pub fn from_preset_with_options(
        num_beams: usize,
        sample_rate: u32,
        channels: usize,
        preset: MicPreset,
        linear2_spacing_m: f32,
        doa_sector: DoaSector,
    ) -> Self {
        let ch = channels.max(1);
        let mic_positions = geometry_for_preset(preset, ch, linear2_spacing_m);
        Self::with_geometry_and_sector(num_beams, sample_rate, mic_positions, doa_sector)
    }

    pub fn with_geometry(
        num_beams: usize,
        sample_rate: u32,
        mic_positions: Vec<MicPosition>,
    ) -> Self {
        Self::with_geometry_and_sector(num_beams, sample_rate, mic_positions, DoaSector::Full)
    }

    pub fn with_geometry_and_sector(
        num_beams: usize,
        sample_rate: u32,
        mic_positions: Vec<MicPosition>,
        doa_sector: DoaSector,
    ) -> Self {
        let n = num_beams.max(1);
        let delay_len = mic_positions.len().max(1);
        let pair_lag_capacity = delay_len.saturating_sub(1) * delay_len / 2;
        let beam_delay_capacity = n.saturating_mul(delay_len);
        let pair_meta_sorted = build_pair_meta_sorted(&mic_positions);
        Self {
            num_beams: n,
            sample_rate: sample_rate.max(1),
            sound_speed_mps: 343.0,
            beam_span_deg: 60.0,
            doa_sector,
            mic_positions,
            beam_buffer: Vec::new(),
            beam_delays: Vec::with_capacity(beam_delay_capacity),
            steer_angles_deg: Vec::with_capacity(n),
            doa_delay_samples: vec![0.0; delay_len],
            pair_meta_sorted,
            pair_lags: Vec::with_capacity(pair_lag_capacity),
            coarse_angle_grid_deg: build_angle_grid_deg_for_sector(8.0, doa_sector),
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

    pub fn process_multichannel<F>(
        &mut self,
        channels: &[&[f32]],
        mut per_beam: F,
    ) -> Option<DoaEstimate>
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
        estimate_pairwise_lags_into(
            &mut self.pair_lags,
            channels,
            used_channels,
            max_lag,
            &self.pair_meta_sorted,
        );
        let primary_doa = estimate_doa_two_stage(
            self.sample_rate,
            self.sound_speed_mps,
            self.doa_sector,
            &self.mic_positions,
            &mut self.doa_delay_samples,
            &self.coarse_angle_grid_deg,
            &self.pair_lags,
        );

        let beams = self.effective_beams();
        self.precompute_beam_delays(primary_doa.raw_deg, beams, used_channels);
        for beam_idx in 0..beams {
            let steer_deg = self.steer_angles_deg[beam_idx];
            self.delay_and_sum(channels, used_channels, frame_len, beam_idx);
            per_beam(beam_idx, Some(steer_deg), &self.beam_buffer);
        }

        Some(primary_doa)
    }

    fn max_tdoa_lag_samples(&self, used_channels: usize) -> i32 {
        let mut max_dist = 0.0f32;
        for meta in &self.pair_meta_sorted {
            if meta.i < used_channels && meta.j < used_channels && meta.distance_m > max_dist {
                max_dist = meta.distance_m;
            }
        }
        let lag = (max_dist * self.sample_rate as f32 / self.sound_speed_mps).ceil() as i32;
        (lag + 2).clamp(1, 96)
    }

    fn delay_and_sum(
        &mut self,
        channels: &[&[f32]],
        used_channels: usize,
        frame_len: usize,
        beam_idx: usize,
    ) {
        self.beam_buffer.clear();
        self.beam_buffer.resize(frame_len, 0.0);

        let delay_slice_start = beam_idx * used_channels;
        let delay_slice_end = delay_slice_start + used_channels;
        let delay_samples = &self.beam_delays[delay_slice_start..delay_slice_end];

        for (n, dst) in self.beam_buffer.iter_mut().enumerate() {
            let mut sum = 0.0f32;
            for (ch_idx, ch) in channels.iter().take(used_channels).enumerate() {
                // x_i(t) = s(t - tau_i), so align via x_i(t + tau_i)
                let src_idx = n as f32 + delay_samples[ch_idx];
                sum += sample_linear(ch, src_idx);
            }
            *dst = sum / used_channels as f32;
        }
    }

    fn precompute_beam_delays(&mut self, primary_doa: f32, beams: usize, used_channels: usize) {
        let required_angles = beams;
        let required_delays = beams.saturating_mul(used_channels);

        self.steer_angles_deg.clear();
        if self.steer_angles_deg.capacity() < required_angles {
            self.steer_angles_deg
                .reserve(required_angles - self.steer_angles_deg.len());
        }

        self.beam_delays.clear();
        if self.beam_delays.capacity() < required_delays {
            self.beam_delays
                .reserve(required_delays - self.beam_delays.len());
        }

        let fs = self.sample_rate as f32;
        for beam_idx in 0..beams {
            let steer_deg = if beams == 1 {
                primary_doa
            } else {
                let mid = (beams - 1) as f32 * 0.5;
                let step = self.beam_span_deg / (beams - 1) as f32;
                normalize_angle_deg(primary_doa + (beam_idx as f32 - mid) * step)
            };
            self.steer_angles_deg.push(steer_deg);

            let rad = steer_deg.to_radians();
            let dir_x = rad.cos();
            let dir_y = rad.sin();
            for ch_idx in 0..used_channels {
                let pos = self.mic_positions[ch_idx];
                let tau = -(pos.x_m * dir_x + pos.y_m * dir_y) / self.sound_speed_mps;
                self.beam_delays.push(tau * fs);
            }
        }
    }
}

#[derive(Clone, Copy)]
struct PairLag {
    i: usize,
    j: usize,
    lag_samples: f32,
    distance_weight: f32,
    weight: f32,
    best_corr: f32,
    second_corr: f32,
    peak_margin: f32,
}

#[derive(Clone, Copy)]
struct PairMeta {
    i: usize,
    j: usize,
    weight: f32,
    distance_m: f32,
}

fn build_pair_meta_sorted(mic_positions: &[MicPosition]) -> Vec<PairMeta> {
    let mut out = Vec::new();
    for i in 0..mic_positions.len() {
        for j in (i + 1)..mic_positions.len() {
            let distance_m = mic_positions[i].pair_distance_m(mic_positions[j]);
            out.push(PairMeta {
                i,
                j,
                weight: distance_m.max(0.01),
                distance_m,
            });
        }
    }
    out.sort_by(|a, b| {
        b.weight
            .partial_cmp(&a.weight)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    out
}

fn estimate_pairwise_lags_into(
    out: &mut Vec<PairLag>,
    channels: &[&[f32]],
    used_channels: usize,
    max_lag: i32,
    pair_meta_sorted: &[PairMeta],
) {
    let pairs = used_channels.saturating_sub(1) * used_channels / 2;
    out.clear();
    out.reserve(pairs.saturating_sub(out.capacity()));

    let pair_cap = if used_channels >= 8 {
        40usize
    } else {
        usize::MAX
    };
    for meta in pair_meta_sorted {
        if meta.i >= used_channels || meta.j >= used_channels {
            continue;
        }
        let lag = estimate_lag_normalized(channels[meta.i], channels[meta.j], max_lag);
        if lag.best_corr < 0.1 || lag.peak_margin <= 1e-3 {
            continue;
        }
        let quality = pair_quality_raw(lag.best_corr, lag.peak_margin);
        let weight = meta.weight * quality;
        if !weight.is_finite() || weight <= 0.0 {
            continue;
        }
        out.push(PairLag {
            i: meta.i,
            j: meta.j,
            lag_samples: lag.lag_samples,
            distance_weight: meta.weight,
            weight,
            best_corr: lag.best_corr,
            second_corr: lag.second_corr,
            peak_margin: lag.peak_margin,
        });
        if out.len() >= pair_cap {
            break;
        }
    }
}

fn estimate_doa_two_stage(
    sample_rate: u32,
    sound_speed_mps: f32,
    doa_sector: DoaSector,
    mic_positions: &[MicPosition],
    doa_delay_samples: &mut Vec<f32>,
    coarse_angle_grid_deg: &[f32],
    observed: &[PairLag],
) -> DoaEstimate {
    if observed.is_empty() {
        return DoaEstimate::invalid(0.0);
    }

    let coarse_best = estimate_doa_from_lags(
        sample_rate,
        sound_speed_mps,
        mic_positions,
        doa_delay_samples,
        coarse_angle_grid_deg,
        observed,
    );

    // Fine local search around the best coarse angle.
    let fine_step = 2.0f32;
    let fine_radius = 12.0f32;
    let mut fine_grid: SmallVec<[f32; 16]> = SmallVec::new();
    let mut angle = coarse_best.angle_deg - fine_radius;
    while angle <= coarse_best.angle_deg + fine_radius {
        let normalized = normalize_angle_deg(angle);
        if angle_in_sector(normalized, doa_sector) {
            fine_grid.push(normalized);
        }
        angle += fine_step;
    }
    if fine_grid.is_empty() {
        return DoaEstimate {
            raw_deg: coarse_best.angle_deg,
            confidence: estimate_doa_confidence(observed, coarse_best.best_err, coarse_best.second_err),
            best_err: coarse_best.best_err,
            second_err: coarse_best.second_err,
            valid_pairs: observed.len(),
        };
    }

    let refined = estimate_doa_from_lags(
        sample_rate,
        sound_speed_mps,
        mic_positions,
        doa_delay_samples,
        &fine_grid,
        observed,
    );

    DoaEstimate {
        raw_deg: refined.angle_deg,
        confidence: estimate_doa_confidence(observed, refined.best_err, refined.second_err),
        best_err: refined.best_err,
        second_err: refined.second_err,
        valid_pairs: observed.len(),
    }
}

#[derive(Clone, Copy, Debug)]
struct DoaSearchResult {
    angle_deg: f32,
    best_err: f32,
    second_err: f32,
}

fn estimate_doa_from_lags(
    sample_rate: u32,
    sound_speed_mps: f32,
    mic_positions: &[MicPosition],
    doa_delay_samples: &mut Vec<f32>,
    angle_grid_deg: &[f32],
    observed: &[PairLag],
) -> DoaSearchResult {
    if observed.is_empty() || angle_grid_deg.is_empty() {
        return DoaSearchResult {
            angle_deg: 0.0,
            best_err: f32::INFINITY,
            second_err: f32::INFINITY,
        };
    }

    let fs = sample_rate as f32;
    let mut best_angle = 0.0f32;
    let mut best_err = f32::INFINITY;
    let mut second_err = f32::INFINITY;

    if doa_delay_samples.len() != mic_positions.len() {
        doa_delay_samples.resize(mic_positions.len(), 0.0);
    }

    for &angle_deg in angle_grid_deg {
        let rad = angle_deg.to_radians();
        let dir_x = rad.cos();
        let dir_y = rad.sin();
        for (idx, pos) in mic_positions.iter().enumerate() {
            doa_delay_samples[idx] = -(pos.x_m * dir_x + pos.y_m * dir_y) * fs / sound_speed_mps;
        }

        let mut err = 0.0f32;
        let mut weight_sum = 0.0f32;
        for lag in observed {
            // observed lag sign convention matches -(tau_j - tau_i) in samples.
            let predicted = -(doa_delay_samples[lag.j] - doa_delay_samples[lag.i]);
            let weight = lag.weight;
            let e = predicted - lag.lag_samples;
            err = (weight * e).mul_add(e, err);
            weight_sum += weight;
        }
        if weight_sum > 0.0 {
            err /= weight_sum;
        }

        if err < best_err {
            second_err = best_err;
            best_err = err;
            best_angle = angle_deg;
        } else if err < second_err {
            second_err = err;
        }
    }

    DoaSearchResult {
        angle_deg: best_angle,
        best_err,
        second_err,
    }
}

#[derive(Clone, Copy, Debug)]
struct LagEstimate {
    lag_samples: f32,
    best_corr: f32,
    second_corr: f32,
    peak_margin: f32,
}

#[inline]
fn pair_quality_raw(best_corr: f32, peak_margin: f32) -> f32 {
    let corr = best_corr.max(0.0);
    let margin = peak_margin.max(0.0);
    corr * corr * margin
}

fn estimate_doa_confidence(observed: &[PairLag], best_err: f32, second_err: f32) -> f32 {
    if observed.is_empty() {
        return 0.0;
    }

    let mut quality_sum = 0.0f32;
    let mut distance_sum = 0.0f32;
    for lag in observed {
        let ambiguity = (lag.best_corr - lag.second_corr)
            .max(lag.peak_margin)
            .clamp(0.0, 1.0);
        let quality = pair_quality_raw(lag.best_corr, ambiguity).clamp(0.0, 1.0);
        quality_sum += quality * lag.distance_weight;
        distance_sum += lag.distance_weight;
    }
    let quality_term = if distance_sum > 0.0 {
        (quality_sum / distance_sum).clamp(0.0, 1.0)
    } else {
        0.0
    };

    let contrast_term = if best_err.is_finite() && second_err.is_finite() {
        let denom = second_err.abs().max(1e-6);
        ((second_err - best_err) / denom).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let count_term = (observed.len() as f32 / 8.0).clamp(0.0, 1.0);

    (quality_term * (0.5 + 0.5 * contrast_term) * (0.5 + 0.5 * count_term)).clamp(0.0, 1.0)
}

#[inline]
fn estimate_lag_normalized(a: &[f32], b: &[f32], max_lag: i32) -> LagEstimate {
    let mut best_lag = 0i32;
    let mut best_corr = f32::NEG_INFINITY;
    let mut second_corr = f32::NEG_INFINITY;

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

        let a_slice = &a[a_base..a_base + n_used];
        let b_slice = &b[b_base..b_base + n_used];

        let mut sum_ab = 0.0f32;
        let mut sum_a2 = 0.0f32;
        let mut sum_b2 = 0.0f32;
        let mut sampled = 0usize;
        for k in (0..n_used).step_by(TDOA_CORR_STRIDE) {
            let av = a_slice[k];
            let bv = b_slice[k];
            sum_ab = av.mul_add(bv, sum_ab);
            sum_a2 = av.mul_add(av, sum_a2);
            sum_b2 = bv.mul_add(bv, sum_b2);
            sampled += 1;
        }
        if sampled < 64 {
            continue;
        }

        let denom = (sum_a2 * sum_b2).sqrt().max(1e-12);
        let corr = sum_ab / denom;
        if corr > best_corr {
            second_corr = best_corr;
            best_corr = corr;
            best_lag = lag;
        } else if corr > second_corr {
            second_corr = corr;
        }
    }

    LagEstimate {
        lag_samples: best_lag as f32,
        best_corr,
        second_corr,
        peak_margin: (best_corr - second_corr).max(0.0),
    }
}

#[inline]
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
    frac.mul_add(signal[i1] - signal[i0], signal[i0])
}

#[inline]
pub fn normalize_angle_deg(mut deg: f32) -> f32 {
    while deg <= -180.0 {
        deg += 360.0;
    }
    while deg > 180.0 {
        deg -= 360.0;
    }
    deg
}

#[cfg_attr(not(test), allow(dead_code))]
fn build_angle_grid_deg(step_deg: f32) -> Vec<f32> {
    build_angle_grid_deg_for_sector(step_deg, DoaSector::Full)
}

fn angle_in_sector(angle_deg: f32, sector: DoaSector) -> bool {
    match sector {
        DoaSector::Full => true,
        DoaSector::Front => (-90.0..=90.0).contains(&normalize_angle_deg(angle_deg)),
    }
}

fn build_angle_grid_deg_for_sector(step_deg: f32, sector: DoaSector) -> Vec<f32> {
    let step = step_deg.abs().max(0.5);
    let mut out = Vec::new();
    let (start, end) = match sector {
        DoaSector::Full => (-180.0f32, 180.0f32),
        DoaSector::Front => (-90.0f32, 90.0f32),
    };
    let mut angle = start;
    while angle < end {
        out.push(angle);
        angle += step;
    }
    if matches!(sector, DoaSector::Front)
        && out.last().copied().unwrap_or(f32::NEG_INFINITY) < 90.0
    {
        out.push(90.0);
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

fn linear2_geometry(spacing_m: f32) -> Vec<MicPosition> {
    let half_spacing = spacing_m * 0.5;
    vec![
        MicPosition {
            x_m: -half_spacing,
            y_m: 0.0,
        },
        MicPosition {
            x_m: half_spacing,
            y_m: 0.0,
        },
    ]
}

fn geometry_for_preset(preset: MicPreset, channels: usize, linear2_spacing_m: f32) -> Vec<MicPosition> {
    match preset {
        MicPreset::Default => default_geometry(channels),
        MicPreset::Linear2 => {
            if channels != 2 {
                return default_geometry(channels);
            }
            linear2_geometry(linear2_spacing_m)
        }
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
        MicPosition {
            x_m: 0.021,
            y_m: -0.063,
        },
        MicPosition {
            x_m: 0.063,
            y_m: -0.063,
        },
        MicPosition {
            x_m: 0.021,
            y_m: -0.021,
        },
        MicPosition {
            x_m: 0.063,
            y_m: -0.021,
        },
        MicPosition {
            x_m: 0.021,
            y_m: 0.021,
        },
        MicPosition {
            x_m: 0.063,
            y_m: 0.021,
        },
        MicPosition {
            x_m: 0.021,
            y_m: 0.063,
        },
        MicPosition {
            x_m: 0.063,
            y_m: 0.063,
        },
        MicPosition {
            x_m: -0.063,
            y_m: 0.063,
        },
        MicPosition {
            x_m: -0.021,
            y_m: 0.063,
        },
        MicPosition {
            x_m: -0.063,
            y_m: 0.021,
        },
        MicPosition {
            x_m: -0.021,
            y_m: 0.021,
        },
        MicPosition {
            x_m: -0.063,
            y_m: -0.021,
        },
        MicPosition {
            x_m: -0.021,
            y_m: -0.021,
        },
        MicPosition {
            x_m: -0.063,
            y_m: -0.063,
        },
        MicPosition {
            x_m: -0.021,
            y_m: -0.063,
        },
    ]
}

fn uma16_geometry_mirrored() -> Vec<MicPosition> {
    // Source: Acoular mic geometry XML `minidsp_uma-16_mirrored.xml` (units: meters).
    vec![
        MicPosition {
            x_m: -0.021,
            y_m: -0.063,
        },
        MicPosition {
            x_m: -0.063,
            y_m: -0.063,
        },
        MicPosition {
            x_m: -0.021,
            y_m: -0.021,
        },
        MicPosition {
            x_m: -0.063,
            y_m: -0.021,
        },
        MicPosition {
            x_m: -0.021,
            y_m: 0.021,
        },
        MicPosition {
            x_m: -0.063,
            y_m: 0.021,
        },
        MicPosition {
            x_m: -0.021,
            y_m: 0.063,
        },
        MicPosition {
            x_m: -0.063,
            y_m: 0.063,
        },
        MicPosition {
            x_m: 0.063,
            y_m: 0.063,
        },
        MicPosition {
            x_m: 0.021,
            y_m: 0.063,
        },
        MicPosition {
            x_m: 0.063,
            y_m: 0.021,
        },
        MicPosition {
            x_m: 0.021,
            y_m: 0.021,
        },
        MicPosition {
            x_m: 0.063,
            y_m: -0.021,
        },
        MicPosition {
            x_m: 0.021,
            y_m: -0.021,
        },
        MicPosition {
            x_m: 0.063,
            y_m: -0.063,
        },
        MicPosition {
            x_m: 0.021,
            y_m: -0.063,
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::{
        build_angle_grid_deg, build_angle_grid_deg_for_sector, default_geometry,
        estimate_doa_from_lags, linear2_geometry, normalize_angle_deg, sample_linear,
        uma16_geometry, uma16_geometry_mirrored, DoaSector, PairLag, SpatialFilterScaffold,
    };

    fn angle_diff_deg(a: f32, b: f32) -> f32 {
        let mut d = normalize_angle_deg(a - b);
        if d > 180.0 {
            d -= 360.0;
        }
        d.abs()
    }

    fn synthetic_pair_lags(
        mic_positions: &[super::MicPosition],
        sample_rate: u32,
        sound_speed: f32,
        angle_gt: f32,
    ) -> Vec<PairLag> {
        let rad = angle_gt.to_radians();
        let dir_x = rad.cos();
        let dir_y = rad.sin();
        let fs = sample_rate as f32;

        let mut delays = vec![0.0f32; mic_positions.len()];
        for (idx, pos) in mic_positions.iter().enumerate() {
            delays[idx] = -(pos.x_m * dir_x + pos.y_m * dir_y) * fs / sound_speed;
        }

        let mut observed = Vec::new();
        for i in 0..mic_positions.len() {
            for j in (i + 1)..mic_positions.len() {
                let distance_weight = mic_positions[i].pair_distance_m(mic_positions[j]).max(0.01);
                observed.push(PairLag {
                    i,
                    j,
                    lag_samples: -(delays[j] - delays[i]),
                    distance_weight,
                    weight: distance_weight,
                    best_corr: 1.0,
                    second_corr: 0.0,
                    peak_margin: 1.0,
                });
            }
        }

        observed
    }

    #[test]
    fn angle_normalization_is_stable() {
        assert!((normalize_angle_deg(190.0) + 170.0).abs() < 1e-5);
        assert!((normalize_angle_deg(-220.0) - 140.0).abs() < 1e-5);
    }

    #[test]
    fn linear2_geometry_uses_measured_spacing() {
        let geom = linear2_geometry(0.114);
        assert_eq!(geom.len(), 2);
        assert!((geom[0].x_m + 0.057).abs() < 1e-6);
        assert!((geom[1].x_m - 0.057).abs() < 1e-6);
        assert_eq!(geom[0].y_m, 0.0);
        assert_eq!(geom[1].y_m, 0.0);
    }

    #[test]
    fn front_sector_grid_stays_in_front_hemisphere() {
        let grid = build_angle_grid_deg_for_sector(8.0, DoaSector::Front);
        assert!(!grid.is_empty());
        assert!(grid.iter().all(|angle| (-90.0..=90.0).contains(angle)));
        assert_eq!(grid.first().copied(), Some(-90.0));
        assert_eq!(grid.last().copied(), Some(90.0));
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

    #[test]
    fn doa_solver_matches_synthetic_pairwise_lags() {
        let sample_rate = 16_000u32;
        let sound_speed = 343.0f32;
        let angle_gt = 35.0f32;
        let mic_positions = default_geometry(4);
        let angle_grid = build_angle_grid_deg(2.0);

        let observed = synthetic_pair_lags(&mic_positions, sample_rate, sound_speed, angle_gt);

        let mut doa_delay_samples = Vec::new();
        let est = estimate_doa_from_lags(
            sample_rate,
            sound_speed,
            &mic_positions,
            &mut doa_delay_samples,
            &angle_grid,
            &observed,
        );

        assert!(
            angle_diff_deg(est.angle_deg, angle_gt) <= 6.0,
            "estimated angle {} too far from ground truth {angle_gt}",
            est.angle_deg
        );
    }

    #[test]
    fn linear2_front_sector_keeps_signed_output_in_front_but_is_symmetrical() {
        let sample_rate = 16_000u32;
        let sound_speed = 343.0f32;
        let mic_positions = linear2_geometry(0.114);
        let angle_grid = build_angle_grid_deg_for_sector(2.0, DoaSector::Front);

        for angle_gt in [-60.0f32, -30.0, 0.0, 30.0, 60.0] {
            let observed = synthetic_pair_lags(&mic_positions, sample_rate, sound_speed, angle_gt);

            let mut doa_delay_samples = Vec::new();
            let est = estimate_doa_from_lags(
                sample_rate,
                sound_speed,
                &mic_positions,
                &mut doa_delay_samples,
                &angle_grid,
                &observed,
            );

            assert!(
                (-90.0..=90.0).contains(&est.angle_deg),
                "front-sector estimate {} escaped front hemisphere for {angle_gt}",
                est.angle_deg
            );
            assert!(
                angle_diff_deg(est.angle_deg.abs(), angle_gt.abs()) <= 4.0,
                "estimated angle {} did not preserve absolute angle for {angle_gt}",
                est.angle_deg
            );
        }
    }

    #[test]
    fn square4_front_sector_tracks_expected_signed_angles() {
        let sample_rate = 16_000u32;
        let sound_speed = 343.0f32;
        let mic_positions = default_geometry(4);
        let angle_grid = build_angle_grid_deg_for_sector(2.0, DoaSector::Front);

        for angle_gt in [-60.0f32, -30.0, 0.0, 30.0, 60.0] {
            let observed = synthetic_pair_lags(&mic_positions, sample_rate, sound_speed, angle_gt);
            let mut doa_delay_samples = Vec::new();
            let est = estimate_doa_from_lags(
                sample_rate,
                sound_speed,
                &mic_positions,
                &mut doa_delay_samples,
                &angle_grid,
                &observed,
            );
            assert!(
                (-90.0..=90.0).contains(&est.angle_deg),
                "front-sector estimate {} escaped front hemisphere",
                est.angle_deg
            );
            assert!(
                angle_diff_deg(est.angle_deg, angle_gt) <= 4.0,
                "estimated angle {} too far from ground truth {angle_gt}",
                est.angle_deg
            );
        }
    }

    #[test]
    fn uma16_mirrored_geometry_flips_signed_angle() {
        let sample_rate = 16_000u32;
        let sound_speed = 343.0f32;
        let angle_gt = 42.0f32;
        let angle_grid = build_angle_grid_deg(2.0);
        let observed = synthetic_pair_lags(&uma16_geometry(), sample_rate, sound_speed, angle_gt);

        let mut delays = Vec::new();
        let est_normal = estimate_doa_from_lags(
            sample_rate,
            sound_speed,
            &uma16_geometry(),
            &mut delays,
            &angle_grid,
            &observed,
        );
        let est_mirrored = estimate_doa_from_lags(
            sample_rate,
            sound_speed,
            &uma16_geometry_mirrored(),
            &mut delays,
            &angle_grid,
            &observed,
        );

        assert!(
            angle_diff_deg(est_normal.angle_deg, angle_gt) <= 6.0,
            "normal geometry estimate {} too far from {angle_gt}",
            est_normal.angle_deg
        );
        let mirrored_target = normalize_angle_deg(180.0 - angle_gt);
        assert!(
            angle_diff_deg(est_mirrored.angle_deg, mirrored_target) <= 6.0,
            "mirrored geometry estimate {} did not mirror {} into {}",
            est_mirrored.angle_deg,
            angle_gt,
            mirrored_target
        );
    }

    #[test]
    fn silence_yields_no_valid_pairs_or_confidence() {
        let mut spatial = SpatialFilterScaffold::from_preset_with_options(
            1,
            16_000,
            4,
            super::MicPreset::Square4,
            super::LINEAR2_DEFAULT_SPACING_M,
            DoaSector::Front,
        );
        let channels = vec![vec![0.0f32; 4096]; 4];
        let views: Vec<&[f32]> = channels.iter().map(Vec::as_slice).collect();

        let est = spatial
            .process_multichannel(&views, |_beam_id, _doa, _beam| {})
            .expect("silence should still yield an estimate container");

        assert_eq!(est.valid_pairs, 0);
        assert_eq!(est.confidence, 0.0);
    }

    #[test]
    fn periodic_tone_produces_low_confidence() {
        let sample_rate = 16_000u32;
        let sound_speed = 343.0f32;
        let angle_gt = 30.0f32;
        let mic_positions = default_geometry(4);
        let freq_hz = 1_000.0f32;
        let len = 8192usize;
        let mut channels = vec![vec![0.0f32; len]; mic_positions.len()];

        let rad = angle_gt.to_radians();
        let dir_x = rad.cos();
        let dir_y = rad.sin();
        let fs = sample_rate as f32;

        for (idx, pos) in mic_positions.iter().enumerate() {
            let delay_sec =
                -(pos.x_m * dir_x + pos.y_m * dir_y) / sound_speed;
            for n in 0..len {
                let t = n as f32 / fs - delay_sec;
                channels[idx][n] = (2.0 * std::f32::consts::PI * freq_hz * t).sin();
            }
        }

        let views: Vec<&[f32]> = channels.iter().map(Vec::as_slice).collect();
        let mut spatial = SpatialFilterScaffold::from_preset_with_options(
            1,
            sample_rate,
            4,
            super::MicPreset::Square4,
            super::LINEAR2_DEFAULT_SPACING_M,
            DoaSector::Front,
        );

        let est = spatial
            .process_multichannel(&views, |_beam_id, _doa, _beam| {})
            .expect("tone should yield an estimate");
        assert!(
            est.confidence < 0.15,
            "expected low-confidence periodic estimate, got {}",
            est.confidence
        );
    }
}
