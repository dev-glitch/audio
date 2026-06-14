use crate::SAMPLE_RATE;
use realfft::{num_complex::Complex32, ComplexToReal, RealFftPlanner, RealToComplex};
use smallvec::SmallVec;
use std::{env, fs::OpenOptions, io::Write, sync::Arc};

const TDOA_CORR_MAX_SAMPLES: usize = 65_536;
const TDOA_CORR_STRIDE: usize = 2;
// Keep enough signal context for weak known-angle UMA-16 captures. The max
// meaningful UMA-16 TDOA is still only ~21 samples at 48kHz, but a short
// 2048-sample correlation window let reflections dominate the 20260410
// 0/90/180/270 replay pack.
const GCC_PHAT_FFT_LEN: usize = TDOA_CORR_MAX_SAMPLES * 2;
const TDOA_ROBUST_ERR_SCALE_SAMPLES: f32 = 0.85;
const TDOA_INLIER_ERR_SAMPLES: f32 = 1.25;
const GCC_PHAT_MIN_FREQ_HZ: f32 = 250.0;
const GCC_PHAT_MAX_FREQ_HZ: f32 = 6000.0;
const DOA_TRACK_MATCH_MAX_GAP_DEG: f32 = 32.0;
const DOA_TRACK_PRIMARY_HOLD_MAX_MISSES: u8 = 1;
const DOA_TRACK_SOURCE_HOLD_MAX_MISSES: u8 = 12;
const DOA_TRACK_STABILITY_BONUS: f32 = 0.05;
const SECONDARY_CANDIDATE_REL_CONFIDENCE_FLOOR: f32 = 0.15;
const SECONDARY_CANDIDATE_ABS_CONFIDENCE_FLOOR: f32 = 0.00005;
// Keep the final candidate list aligned with the coarse search so a broad
// intermediate peak cannot erase a nearby true secondary source.
const DOA_DISTINCT_CANDIDATE_MIN_SEPARATION_DEG: f32 = 18.0;
const RESIDUAL_CANDIDATE_REL_CONFIDENCE_FLOOR: f32 = 0.10;
const RESIDUAL_CANDIDATE_ABS_CONFIDENCE_FLOOR: f32 = 0.001;
const RESIDUAL_PASS_MIN_OBSERVED_PAIRS: usize = 6;
const TWO_SOURCE_JOINT_MIN_PAIR_SUPPORT: usize = 3;
const TWO_SOURCE_JOINT_MAX_ERR_RATIO: f32 = 0.98;
const DOA_TRACK_PRIMARY_HELD_MIN_CONFIDENCE: f32 = 0.01;
const DOA_TRACK_SOURCE_HELD_MIN_CONFIDENCE: f32 = 0.002;
const DOA_TRACK_SOURCE_HELD_DECAY_BASE: f32 = 0.98;
const DOA_TRACK_SOURCE_HELD_DECAY_STEP: f32 = 0.01;
const DOA_TRACK_REPLACED_SOURCE_HOLD_MAX_MISSES: u8 = 4;
const DOA_TRACK_REPLACED_SOURCE_DECAY_STEP: f32 = 0.05;
const DOA_TRACK_PERSISTENCE_WEIGHT: f32 = 0.30;
const DOA_TRACK_UNTRACKED_FRESH_PENALTY: f32 = 0.12;
const DOA_TRACK_CONFIDENCE_MATCH_WEIGHT: f32 = 0.14;
const DOA_TRACK_SOURCE_BLEND_MAX_GAP_DEG: f32 = 8.0;
const DOA_TRACK_SOURCE_LOBE_SWITCH_GAP_DEG: f32 = 20.0;
const DOA_TRACK_REAR_SOURCE_CENTER_DEG: f32 = 180.0;
const DOA_TRACK_REAR_SOURCE_WINDOW_DEG: f32 = 24.0;
const DOA_TRACK_REAR_SOURCE_HOLD_MAX_MISSES: u8 = 18;
const DOA_TRACK_REAR_SOURCE_HELD_MIN_CONFIDENCE: f32 = 0.0015;
const DOA_TRACK_REAR_SOURCE_HELD_DECAY_BASE: f32 = 0.99;
const DOA_TRACK_REAR_SOURCE_HELD_DECAY_STEP: f32 = 0.005;
const DOA_TRACK_REAR_SOURCE_RANK_BONUS: f32 = 0.16;
const DOA_BEAM_SCAN_STEP_DEG: f32 = 5.0;
const DOA_BEAM_SCAN_MIN_CONFIDENCE: f32 = 0.08;
const DOA_BEAM_SCAN_AGREE_DEG: f32 = 28.0;
const DOA_BEAM_SCAN_REPLACE_CONFIDENCE: f32 = 0.18;
const DOA_BEAM_SCAN_MAX_PEAKS: usize = 3;
const DOA_BEAM_SCAN_DEBUG_MAX_PEAKS: usize = 12;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TdoaLagMode {
    XCorr,
    GccPhat,
}

#[derive(Clone, Copy, Debug)]
pub struct SpatialDoaConfig {
    pub lag_mode: TdoaLagMode,
    pub gcc_phat_min_hz: f32,
    pub gcc_phat_max_hz: f32,
    pub robust_err_scale_samples: f32,
    pub pair_inlier_threshold_samples: f32,
    pub band_voting_enabled: bool,
    pub band_count: usize,
    pub beam_scan_enabled: bool,
    pub beam_scan_step_deg: f32,
}

impl Default for SpatialDoaConfig {
    fn default() -> Self {
        Self {
            lag_mode: TdoaLagMode::GccPhat,
            gcc_phat_min_hz: GCC_PHAT_MIN_FREQ_HZ,
            gcc_phat_max_hz: GCC_PHAT_MAX_FREQ_HZ,
            robust_err_scale_samples: TDOA_ROBUST_ERR_SCALE_SAMPLES,
            pair_inlier_threshold_samples: TDOA_INLIER_ERR_SAMPLES,
            band_voting_enabled: true,
            band_count: 3,
            beam_scan_enabled: true,
            beam_scan_step_deg: DOA_BEAM_SCAN_STEP_DEG,
        }
    }
}

impl SpatialDoaConfig {
    fn sanitize(self, sample_rate: u32) -> Self {
        let nyquist_hz = 0.5 * sample_rate.max(1) as f32;
        let min_hz = if self.gcc_phat_min_hz.is_finite() {
            self.gcc_phat_min_hz.max(0.0)
        } else {
            GCC_PHAT_MIN_FREQ_HZ
        };
        let max_hz = if self.gcc_phat_max_hz.is_finite() {
            self.gcc_phat_max_hz
        } else {
            GCC_PHAT_MAX_FREQ_HZ
        };
        let mut band_low = min_hz.min(nyquist_hz);
        let mut band_high = max_hz.min(nyquist_hz);
        if band_high < band_low {
            std::mem::swap(&mut band_low, &mut band_high);
        }

        Self {
            lag_mode: self.lag_mode,
            gcc_phat_min_hz: band_low,
            gcc_phat_max_hz: band_high,
            robust_err_scale_samples: if self.robust_err_scale_samples.is_finite() {
                self.robust_err_scale_samples.max(0.1)
            } else {
                TDOA_ROBUST_ERR_SCALE_SAMPLES
            },
            pair_inlier_threshold_samples: if self.pair_inlier_threshold_samples.is_finite() {
                self.pair_inlier_threshold_samples.max(0.25)
            } else {
                TDOA_INLIER_ERR_SAMPLES
            },
            band_voting_enabled: self.band_voting_enabled,
            band_count: self.band_count.clamp(1, 4),
            beam_scan_enabled: self.beam_scan_enabled,
            beam_scan_step_deg: if self.beam_scan_step_deg.is_finite() {
                self.beam_scan_step_deg.clamp(1.0, 30.0)
            } else {
                DOA_BEAM_SCAN_STEP_DEG
            },
        }
    }
}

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
pub struct DoaCandidate {
    pub angle_deg: f32,
    pub geometry_deg: f32,
    pub confidence: f32,
    pub beam_score: f32,
    pub best_err: f32,
    pub second_err: f32,
    pub valid_pairs: usize,
}

#[derive(Clone, Debug)]
pub struct DoaEstimate {
    pub raw_deg: f32,
    pub geometry_deg: f32,
    pub secondary_deg: Option<f32>,
    pub confidence: f32,
    pub beam_score: f32,
    pub best_err: f32,
    pub second_err: f32,
    pub valid_pairs: usize,
    pub candidates: SmallVec<[DoaCandidate; 4]>,
}

impl DoaEstimate {
    fn invalid(raw_deg: f32) -> Self {
        Self {
            raw_deg: normalize_angle_deg(raw_deg),
            geometry_deg: normalize_angle_deg(raw_deg),
            secondary_deg: None,
            confidence: 0.0,
            beam_score: 0.0,
            best_err: f32::INFINITY,
            second_err: f32::INFINITY,
            valid_pairs: 0,
            candidates: SmallVec::new(),
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct TrackedDoaCandidate {
    angle_deg: f32,
    geometry_deg: f32,
    confidence: f32,
    best_err: f32,
    second_err: f32,
    persistence: f32,
    miss_frames: u8,
    is_source_hold: bool,
}

impl TrackedDoaCandidate {
    fn from_candidate(candidate: DoaCandidate) -> Self {
        Self {
            angle_deg: candidate.angle_deg,
            geometry_deg: candidate.geometry_deg,
            confidence: candidate.confidence,
            best_err: candidate.best_err,
            second_err: candidate.second_err,
            persistence: (0.35 + 0.65 * candidate.confidence).clamp(0.0, 1.0),
            miss_frames: 0,
            is_source_hold: false,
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

pub fn mic_positions_for_preset(
    preset: MicPreset,
    channels: usize,
    linear2_spacing_m: f32,
) -> Vec<MicPosition> {
    geometry_for_preset(preset, channels.max(1), linear2_spacing_m)
}

impl DoaSector {
    pub fn cli_name(self) -> &'static str {
        match self {
            DoaSector::Full => "full",
            DoaSector::Front => "front",
        }
    }
}

impl TdoaLagMode {
    pub fn cli_name(self) -> &'static str {
        match self {
            TdoaLagMode::XCorr => "xcorr",
            TdoaLagMode::GccPhat => "gcc-phat",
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
    doa_config: SpatialDoaConfig,
    mic_positions: Vec<MicPosition>,
    beam_buffer: Vec<f32>,
    beam_delays: Vec<f32>,
    steer_angles_deg: Vec<f32>,
    doa_delay_samples: Vec<f32>,
    pair_meta_sorted: Vec<PairMeta>,
    pair_lags: Vec<PairLag>,
    coarse_angle_grid_deg: Vec<f32>,
    candidate_tracks: SmallVec<[TrackedDoaCandidate; 4]>,
    gcc_phat: GccPhatWorkspace,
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

    pub fn from_preset_with_options(
        num_beams: usize,
        sample_rate: u32,
        channels: usize,
        preset: MicPreset,
        linear2_spacing_m: f32,
        doa_sector: DoaSector,
    ) -> Self {
        Self::from_preset_with_doa_config(
            num_beams,
            sample_rate,
            channels,
            preset,
            linear2_spacing_m,
            doa_sector,
            SpatialDoaConfig::default(),
        )
    }

    pub fn from_preset_with_doa_config(
        num_beams: usize,
        sample_rate: u32,
        channels: usize,
        preset: MicPreset,
        linear2_spacing_m: f32,
        doa_sector: DoaSector,
        doa_config: SpatialDoaConfig,
    ) -> Self {
        let ch = channels.max(1);
        let mic_positions = geometry_for_preset(preset, ch, linear2_spacing_m);
        Self::with_geometry_and_doa_config(
            num_beams,
            sample_rate,
            mic_positions,
            doa_sector,
            doa_config,
        )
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
        Self::with_geometry_and_doa_config(
            num_beams,
            sample_rate,
            mic_positions,
            doa_sector,
            SpatialDoaConfig::default(),
        )
    }

    pub fn with_geometry_and_doa_config(
        num_beams: usize,
        sample_rate: u32,
        mic_positions: Vec<MicPosition>,
        doa_sector: DoaSector,
        doa_config: SpatialDoaConfig,
    ) -> Self {
        let n = num_beams.max(1);
        let delay_len = mic_positions.len().max(1);
        let pair_lag_capacity = delay_len.saturating_sub(1) * delay_len / 2;
        let beam_delay_capacity = n.saturating_mul(delay_len);
        let pair_meta_sorted = build_pair_meta_sorted(&mic_positions);
        let sample_rate = sample_rate.max(1);
        let doa_config = doa_config.sanitize(sample_rate);
        Self {
            num_beams: n,
            sample_rate,
            sound_speed_mps: 343.0,
            beam_span_deg: 60.0,
            doa_sector,
            doa_config,
            mic_positions,
            beam_buffer: Vec::new(),
            beam_delays: Vec::with_capacity(beam_delay_capacity),
            steer_angles_deg: Vec::with_capacity(n),
            doa_delay_samples: vec![0.0; delay_len],
            pair_meta_sorted,
            pair_lags: Vec::with_capacity(pair_lag_capacity),
            coarse_angle_grid_deg: build_angle_grid_deg_for_sector(8.0, doa_sector),
            candidate_tracks: SmallVec::new(),
            gcc_phat: GccPhatWorkspace::new(GCC_PHAT_FFT_LEN),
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

    fn process_mono<F>(&mut self, mono_chunk: &[f32], mut per_beam: F)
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
            self.sample_rate,
            &self.pair_meta_sorted,
            self.doa_config,
            &mut self.gcc_phat,
            false, // spectra not cached yet — compute channel FFTs
            None,
        );
        let mut primary_doa = estimate_doa_with_band_voting(
            self.sample_rate,
            self.sound_speed_mps,
            self.doa_sector,
            &self.mic_positions,
            &mut self.doa_delay_samples,
            &self.coarse_angle_grid_deg,
            channels,
            used_channels,
            max_lag,
            &self.pair_meta_sorted,
            self.doa_config,
            &self.pair_lags,
            &mut self.gcc_phat,
        );
        if self.doa_config.beam_scan_enabled {
            if let Some(scan) = estimate_doa_from_beam_scan(
                self.sample_rate,
                self.sound_speed_mps,
                self.doa_sector,
                &self.mic_positions,
                &mut self.doa_delay_samples,
                &self.pair_lags,
                self.doa_config.pair_inlier_threshold_samples,
                channels,
                used_channels,
                frame_len,
                self.doa_config.beam_scan_step_deg,
            ) {
                merge_scan_candidates_into_estimate(&mut primary_doa, scan);
            }
        }
        if primary_doa.valid_pairs > 0 && !primary_doa.candidates.is_empty() {
            primary_doa.candidates =
                stabilize_estimate_candidates(&primary_doa.candidates, &mut self.candidate_tracks);
            refresh_estimate_from_candidates(&mut primary_doa);
        } else if !self.candidate_tracks.is_empty() {
            primary_doa.candidates =
                stabilize_estimate_candidates(&SmallVec::new(), &mut self.candidate_tracks);
            refresh_estimate_from_candidates(&mut primary_doa);
        } else {
            self.candidate_tracks.clear();
        }

        let beams = self.effective_beams();
        self.precompute_beam_delays(&primary_doa, beams, used_channels);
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
        self.beam_buffer.resize(frame_len, 0.0);
        // Zero-fill once; then accumulate channel contributions.
        self.beam_buffer.fill(0.0);

        let delay_slice_start = beam_idx * used_channels;
        let delay_slice_end = delay_slice_start + used_channels;
        let delay_samples = &self.beam_delays[delay_slice_start..delay_slice_end];
        let inv_ch = 1.0 / used_channels as f32;

        // Channel-major loop order: stream through each channel's samples
        // contiguously for cache-friendly sequential reads.
        for (ch_idx, ch) in channels.iter().take(used_channels).enumerate() {
            // x_i(t) = s(t - tau_i), so align via x_i(t + tau_i).
            add_delayed_channel_to_beam(&mut self.beam_buffer, ch, delay_samples[ch_idx]);
        }
        // Normalize after all channels are accumulated.
        for dst in self.beam_buffer.iter_mut() {
            *dst *= inv_ch;
        }
    }

    fn precompute_beam_delays(
        &mut self,
        doa_estimate: &DoaEstimate,
        beams: usize,
        used_channels: usize,
    ) {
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

        let selected_candidates: SmallVec<[DoaCandidate; 4]> = doa_estimate
            .candidates
            .iter()
            .copied()
            .filter(|candidate| candidate.angle_deg.is_finite())
            .take(beams.max(1))
            .collect();
        if selected_candidates.len() <= 1 {
            push_beam_cluster_angles(
                &mut self.steer_angles_deg,
                selected_candidates
                    .first()
                    .map(|candidate| candidate.angle_deg)
                    .unwrap_or(doa_estimate.raw_deg),
                beams,
                self.beam_span_deg,
            );
        } else {
            let cluster_span = (self.beam_span_deg * 0.55).clamp(18.0, 36.0);
            let cluster_count = selected_candidates.len().min(beams.max(1));
            let mut per_cluster = SmallVec::<[usize; 4]>::new();
            per_cluster.resize(cluster_count, 1usize);
            let mut remaining = beams.saturating_sub(cluster_count);
            let mut idx = 0usize;
            while remaining > 0 {
                per_cluster[idx % cluster_count] += 1;
                remaining -= 1;
                idx += 1;
            }

            for (candidate, beam_count) in selected_candidates.iter().zip(per_cluster.iter()) {
                let span = if *beam_count > 1 { cluster_span } else { 0.0 };
                push_beam_cluster_angles(
                    &mut self.steer_angles_deg,
                    candidate.angle_deg,
                    *beam_count,
                    span,
                );
            }
            self.steer_angles_deg.truncate(beams);
        }

        let fs = self.sample_rate as f32;
        for &steer_deg in self.steer_angles_deg.iter().take(beams) {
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

fn add_delayed_channel_to_beam(dst: &mut [f32], channel: &[f32], delay: f32) {
    if channel.is_empty() {
        return;
    }
    if !delay.is_finite() {
        for (n, out) in dst.iter_mut().enumerate() {
            *out += sample_linear(channel, n as f32 + delay);
        }
        return;
    }

    let last = channel.len() - 1;
    if last == 0 {
        let sample = channel[0];
        for out in dst.iter_mut() {
            *out += sample;
        }
        return;
    }

    let base_f = delay.floor();
    let frac = delay - base_f;
    let base = base_f as isize;
    let last_i = last as isize;

    for (n, out) in dst.iter_mut().enumerate() {
        let i0 = n as isize + base;
        let sample = if i0 < 0 {
            channel[0]
        } else if i0 >= last_i {
            channel[last]
        } else {
            let idx = i0 as usize;
            frac.mul_add(channel[idx + 1] - channel[idx], channel[idx])
        };
        *out += sample;
    }
}

fn push_beam_cluster_angles(out: &mut Vec<f32>, center_deg: f32, count: usize, span_deg: f32) {
    let count = count.max(1);
    if count == 1 {
        out.push(normalize_angle_deg(center_deg));
        return;
    }

    let mid = (count - 1) as f32 * 0.5;
    let step = span_deg / (count - 1) as f32;
    for idx in 0..count {
        let steer_deg = normalize_angle_deg(center_deg + (idx as f32 - mid) * step);
        out.push(steer_deg);
    }
}

struct GccPhatWorkspace {
    fft_len: usize,
    rfft: Arc<dyn RealToComplex<f32>>,
    irfft: Arc<dyn ComplexToReal<f32>>,
    fft_input: Vec<f32>,
    fft_output: Vec<Complex32>,
    rfft_scratch: Vec<Complex32>,
    cross_spectrum: Vec<Complex32>,
    corr_output: Vec<f32>,
    irfft_scratch: Vec<Complex32>,
    channel_spectra: Vec<Complex32>,
    window: Vec<f32>,
}

impl GccPhatWorkspace {
    fn new(fft_len: usize) -> Self {
        let fft_len = fft_len.max(128).next_power_of_two();
        let mut planner = RealFftPlanner::<f32>::new();
        let rfft = planner.plan_fft_forward(fft_len);
        let irfft = planner.plan_fft_inverse(fft_len);
        let fft_input = rfft.make_input_vec();
        let fft_output = rfft.make_output_vec();
        let rfft_scratch = rfft.make_scratch_vec();
        let cross_spectrum = irfft.make_input_vec();
        let corr_output = irfft.make_output_vec();
        let irfft_scratch = irfft.make_scratch_vec();

        Self {
            fft_len,
            rfft,
            irfft,
            fft_input,
            fft_output,
            rfft_scratch,
            cross_spectrum,
            corr_output,
            irfft_scratch,
            channel_spectra: Vec::new(),
            window: hann_window(fft_len),
        }
    }

    fn prepare_channel_spectra(&mut self, channels: &[&[f32]], used_channels: usize) {
        let bins = self.fft_output.len();
        self.channel_spectra
            .resize(used_channels * bins, Complex32::default());
        for (ch_idx, channel) in channels.iter().take(used_channels).enumerate() {
            self.transform_channel(channel, ch_idx, bins);
        }
    }

    fn estimate_lag(
        &mut self,
        ch_a: usize,
        ch_b: usize,
        sample_rate: u32,
        min_freq_hz: f32,
        max_freq_hz: f32,
        max_lag: i32,
    ) -> LagEstimate {
        let bins = self.fft_output.len();
        let a_start = ch_a * bins;
        let b_start = ch_b * bins;
        let bin_hz = sample_rate as f32 / self.fft_len as f32;
        let mut active_bins = 0usize;
        for (bin, dst) in self.cross_spectrum.iter_mut().enumerate() {
            let freq_hz = bin as f32 * bin_hz;
            if bin == 0 || freq_hz < min_freq_hz || freq_hz > max_freq_hz {
                *dst = Complex32::default();
                continue;
            }

            let cross =
                self.channel_spectra[a_start + bin] * self.channel_spectra[b_start + bin].conj();
            let mag = cross.norm();
            if mag > 1e-6 && mag.is_finite() {
                *dst = cross / mag;
                active_bins += 1;
            } else {
                *dst = Complex32::default();
            }
        }
        if active_bins < 8 {
            return LagEstimate {
                lag_samples: 0.0,
                best_corr: f32::NEG_INFINITY,
                second_corr: f32::NEG_INFINITY,
                peak_margin: 0.0,
            };
        }

        if self
            .irfft
            .process_with_scratch(
                &mut self.cross_spectrum,
                &mut self.corr_output,
                &mut self.irfft_scratch,
            )
            .is_err()
        {
            return LagEstimate {
                lag_samples: 0.0,
                best_corr: f32::NEG_INFINITY,
                second_corr: f32::NEG_INFINITY,
                peak_margin: 0.0,
            };
        }

        let mut best_lag = 0i32;
        let mut best_corr = f32::NEG_INFINITY;
        let mut second_corr = f32::NEG_INFINITY;
        let scale = 1.0 / self.fft_len as f32;

        for lag in -max_lag..=max_lag {
            let idx = wrap_corr_index(self.fft_len, lag);
            let corr = self.corr_output[idx] * scale;
            if corr > best_corr {
                second_corr = best_corr;
                best_corr = corr;
                best_lag = lag;
            } else if corr > second_corr {
                second_corr = corr;
            }
        }

        let left_corr = (best_lag > -max_lag)
            .then(|| self.corr_output[wrap_corr_index(self.fft_len, best_lag - 1)] * scale);
        let right_corr = (best_lag < max_lag)
            .then(|| self.corr_output[wrap_corr_index(self.fft_len, best_lag + 1)] * scale);
        let lag_samples =
            interpolated_lag_from_neighbors(best_lag, best_corr, left_corr, right_corr, 5e-4);

        LagEstimate {
            lag_samples,
            best_corr,
            second_corr,
            peak_margin: (best_corr - second_corr).max(0.0),
        }
    }

    fn transform_channel(&mut self, signal: &[f32], ch_idx: usize, bins: usize) {
        self.fft_input.fill(0.0);
        if signal.is_empty() {
            let start = ch_idx * bins;
            self.channel_spectra[start..start + bins].fill(Complex32::default());
            return;
        }

        let seg_len = signal.len().min(self.fft_len);
        let seg_start = (signal.len() - seg_len) / 2;
        let seg = &signal[seg_start..seg_start + seg_len];
        let mean = seg.iter().copied().sum::<f32>() / seg_len.max(1) as f32;
        // When seg_len == fft_len, use the pre-computed full-length Hann window.
        // For shorter segments, generate a correctly-sized window so that both the
        // rising and falling edges taper the signal — the previous code only
        // applied window[0..seg_len] from the full-length window, which is just
        // the rising edge and creates asymmetric spectral leakage.
        if seg_len == self.fft_len {
            for (idx, sample) in seg.iter().enumerate() {
                self.fft_input[idx] = (*sample - mean) * self.window[idx];
            }
        } else {
            let n_minus_1 = (seg_len.max(1) - 1).max(1) as f32;
            for (idx, sample) in seg.iter().enumerate() {
                let w = 0.5 * (1.0 - (2.0 * std::f32::consts::PI * idx as f32 / n_minus_1).cos());
                self.fft_input[idx] = (*sample - mean) * w;
            }
        }

        let start = ch_idx * bins;
        if self
            .rfft
            .process_with_scratch(
                &mut self.fft_input,
                &mut self.fft_output,
                &mut self.rfft_scratch,
            )
            .is_ok()
        {
            self.channel_spectra[start..start + bins].copy_from_slice(&self.fft_output);
        } else {
            self.channel_spectra[start..start + bins].fill(Complex32::default());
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
    geometry_weight: f32,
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
                // Long baselines help resolution, but in reflective rooms they can dominate too
                // aggressively. A softened distance weight keeps them useful without letting a few
                // wide pairs overpower the rest of the array.
                weight: distance_m.max(0.01).sqrt(),
                geometry_weight: geometry_pair_weight(
                    mic_positions[i],
                    mic_positions[j],
                    distance_m,
                ),
                distance_m,
            });
        }
    }
    out.sort_by(|a, b| {
        let a_selection = a.weight * a.geometry_weight;
        let b_selection = b.weight * b.geometry_weight;
        b_selection
            .partial_cmp(&a_selection)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| {
                b.distance_m
                    .partial_cmp(&a.distance_m)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .then_with(|| a.i.cmp(&b.i))
            .then_with(|| a.j.cmp(&b.j))
    });
    out
}

#[inline]
fn parabolic_peak_offset(left: f32, center: f32, right: f32) -> f32 {
    if !left.is_finite() || !center.is_finite() || !right.is_finite() {
        return 0.0;
    }
    let denom = left - 2.0 * center + right;
    if denom.abs() <= 1e-9 {
        return 0.0;
    }
    (0.5 * (left - right) / denom).clamp(-0.5, 0.5)
}

#[inline]
fn wrap_corr_index(fft_len: usize, lag: i32) -> usize {
    if lag >= 0 {
        lag as usize
    } else {
        fft_len - (-lag) as usize
    }
}

#[inline]
fn interpolated_lag_from_neighbors(
    best_lag: i32,
    best_corr: f32,
    left_corr: Option<f32>,
    right_corr: Option<f32>,
    min_peak_margin: f32,
) -> f32 {
    if !best_corr.is_finite() {
        return best_lag as f32;
    }
    let Some(left_corr) = left_corr else {
        return best_lag as f32;
    };
    let Some(right_corr) = right_corr else {
        return best_lag as f32;
    };
    if best_corr - left_corr.max(right_corr) <= min_peak_margin {
        return best_lag as f32;
    }
    best_lag as f32 + parabolic_peak_offset(left_corr, best_corr, right_corr)
}

#[allow(clippy::too_many_arguments)]
fn estimate_pairwise_lags_into(
    out: &mut Vec<PairLag>,
    channels: &[&[f32]],
    used_channels: usize,
    max_lag: i32,
    sample_rate: u32,
    pair_meta_sorted: &[PairMeta],
    doa_config: SpatialDoaConfig,
    gcc_phat: &mut GccPhatWorkspace,
    spectra_cached: bool,
    filter_lags: Option<&[PairLag]>,
) {
    let pairs = used_channels.saturating_sub(1) * used_channels / 2;
    out.clear();
    out.reserve(pairs.saturating_sub(out.capacity()));

    if matches!(doa_config.lag_mode, TdoaLagMode::GccPhat) && !spectra_cached {
        gcc_phat.prepare_channel_spectra(channels, used_channels);
    }

    let (min_best_corr, min_peak_margin) = match doa_config.lag_mode {
        TdoaLagMode::XCorr => (0.10f32, 1e-3f32),
        TdoaLagMode::GccPhat => (0.03f32, 5e-4f32),
    };

    let pair_cap = usize::MAX;

    if let Some(filter) = filter_lags {
        for lag in filter {
            let meta = match pair_meta_sorted
                .iter()
                .find(|m| m.i == lag.i && m.j == lag.j)
            {
                Some(m) => m,
                None => continue,
            };
            if meta.i >= used_channels || meta.j >= used_channels {
                continue;
            }
            let lag_res = match doa_config.lag_mode {
                TdoaLagMode::XCorr => {
                    estimate_lag_normalized(channels[meta.i], channels[meta.j], max_lag)
                }
                TdoaLagMode::GccPhat => gcc_phat.estimate_lag(
                    meta.i,
                    meta.j,
                    sample_rate,
                    doa_config.gcc_phat_min_hz,
                    doa_config.gcc_phat_max_hz,
                    max_lag,
                ),
            };
            if lag_res.best_corr < min_best_corr || lag_res.peak_margin <= min_peak_margin {
                continue;
            }
            let quality = pair_quality_raw(lag_res.best_corr, lag_res.peak_margin);
            let weight = meta.weight * quality;
            if !weight.is_finite() || weight <= 0.0 {
                continue;
            }
            out.push(PairLag {
                i: meta.i,
                j: meta.j,
                lag_samples: lag_res.lag_samples,
                distance_weight: meta.weight,
                weight,
                best_corr: lag_res.best_corr,
                second_corr: lag_res.second_corr,
                peak_margin: lag_res.peak_margin,
            });
            if out.len() >= pair_cap {
                break;
            }
        }
    } else {
        for meta in pair_meta_sorted {
            if meta.i >= used_channels || meta.j >= used_channels {
                continue;
            }
            let lag_res = match doa_config.lag_mode {
                TdoaLagMode::XCorr => {
                    estimate_lag_normalized(channels[meta.i], channels[meta.j], max_lag)
                }
                TdoaLagMode::GccPhat => gcc_phat.estimate_lag(
                    meta.i,
                    meta.j,
                    sample_rate,
                    doa_config.gcc_phat_min_hz,
                    doa_config.gcc_phat_max_hz,
                    max_lag,
                ),
            };
            if lag_res.best_corr < min_best_corr || lag_res.peak_margin <= min_peak_margin {
                continue;
            }
            let quality = pair_quality_raw(lag_res.best_corr, lag_res.peak_margin);
            let weight = meta.weight * quality;
            if !weight.is_finite() || weight <= 0.0 {
                continue;
            }
            out.push(PairLag {
                i: meta.i,
                j: meta.j,
                lag_samples: lag_res.lag_samples,
                distance_weight: meta.weight,
                weight,
                best_corr: lag_res.best_corr,
                second_corr: lag_res.second_corr,
                peak_margin: lag_res.peak_margin,
            });
            if out.len() >= pair_cap {
                break;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn estimate_doa_two_stage(
    sample_rate: u32,
    sound_speed_mps: f32,
    doa_sector: DoaSector,
    mic_positions: &[MicPosition],
    doa_delay_samples: &mut Vec<f32>,
    coarse_angle_grid_deg: &[f32],
    observed: &[PairLag],
    doa_config: SpatialDoaConfig,
) -> DoaEstimate {
    if observed.is_empty() {
        return DoaEstimate::invalid(0.0);
    }

    let Some((_coarse_angle, mut candidates)) = estimate_ranked_doa_candidates_from_observed(
        sample_rate,
        sound_speed_mps,
        doa_sector,
        mic_positions,
        doa_delay_samples,
        coarse_angle_grid_deg,
        observed,
        doa_config,
    ) else {
        let coarse_best = estimate_doa_from_lags(
            sample_rate,
            sound_speed_mps,
            mic_positions,
            doa_delay_samples,
            coarse_angle_grid_deg,
            observed,
            doa_config.robust_err_scale_samples,
        );
        return DoaEstimate::invalid(coarse_best.angle_deg);
    };

    if !candidates.is_empty() && observed.len() >= RESIDUAL_PASS_MIN_OBSERVED_PAIRS {
        let primary_confidence = candidates[0].confidence;
        let residual_observed = build_residual_observed_pairs(
            observed,
            &candidates,
            sample_rate,
            sound_speed_mps,
            mic_positions,
            doa_delay_samples,
            doa_config.pair_inlier_threshold_samples,
        );
        if residual_observed.len() >= RESIDUAL_PASS_MIN_OBSERVED_PAIRS {
            if let Some((_, residual_candidates)) = estimate_ranked_doa_candidates_from_observed(
                sample_rate,
                sound_speed_mps,
                doa_sector,
                mic_positions,
                doa_delay_samples,
                coarse_angle_grid_deg,
                &residual_observed,
                doa_config,
            ) {
                merge_residual_candidates(
                    &mut candidates,
                    &residual_candidates,
                    primary_confidence,
                );
            }
        }
    }
    refine_candidate_pair_selection(
        &mut candidates,
        observed,
        sample_rate,
        sound_speed_mps,
        mic_positions,
        doa_delay_samples,
        doa_config,
    );

    let primary = candidates[0];
    let second_err = candidates
        .get(1)
        .map(|candidate| candidate.best_err)
        .filter(|value| value.is_finite())
        .unwrap_or(primary.second_err);

    DoaEstimate {
        raw_deg: primary.angle_deg,
        geometry_deg: primary.geometry_deg,
        secondary_deg: candidates.get(1).map(|candidate| candidate.angle_deg),
        confidence: primary.confidence,
        beam_score: primary.beam_score,
        best_err: primary.best_err,
        second_err,
        valid_pairs: primary.valid_pairs,
        candidates,
    }
}

#[allow(clippy::too_many_arguments)]
fn estimate_ranked_doa_candidates_from_observed(
    sample_rate: u32,
    sound_speed_mps: f32,
    doa_sector: DoaSector,
    mic_positions: &[MicPosition],
    doa_delay_samples: &mut Vec<f32>,
    coarse_angle_grid_deg: &[f32],
    observed: &[PairLag],
    doa_config: SpatialDoaConfig,
) -> Option<(f32, SmallVec<[DoaCandidate; 4]>)> {
    let coarse_best = estimate_doa_from_lags(
        sample_rate,
        sound_speed_mps,
        mic_positions,
        doa_delay_samples,
        coarse_angle_grid_deg,
        observed,
        doa_config.robust_err_scale_samples,
    );
    let mut refined_candidates: SmallVec<[RefinedDoaCandidate; 4]> = SmallVec::new();
    for coarse_candidate in coarse_best.distinct_candidates.iter().take(4) {
        let refined = refine_doa_candidate(
            sample_rate,
            sound_speed_mps,
            doa_sector,
            mic_positions,
            doa_delay_samples,
            observed,
            doa_config,
            coarse_candidate.angle_deg,
        );
        if refined.best_err.is_finite() {
            refined_candidates.push(refined);
        }
    }

    if refined_candidates.is_empty() {
        return None;
    }

    let candidates = build_ranked_doa_candidates(&refined_candidates);
    if candidates.is_empty() {
        return None;
    }

    Some((coarse_best.angle_deg, candidates))
}

#[allow(clippy::too_many_arguments)]
fn estimate_doa_with_band_voting(
    sample_rate: u32,
    sound_speed_mps: f32,
    doa_sector: DoaSector,
    mic_positions: &[MicPosition],
    doa_delay_samples: &mut Vec<f32>,
    coarse_angle_grid_deg: &[f32],
    channels: &[&[f32]],
    used_channels: usize,
    max_lag: i32,
    pair_meta_sorted: &[PairMeta],
    doa_config: SpatialDoaConfig,
    full_band_lags: &[PairLag],
    gcc_phat: &mut GccPhatWorkspace,
) -> DoaEstimate {
    let full_band = estimate_doa_two_stage(
        sample_rate,
        sound_speed_mps,
        doa_sector,
        mic_positions,
        doa_delay_samples,
        coarse_angle_grid_deg,
        full_band_lags,
        doa_config,
    );
    if !doa_config.band_voting_enabled
        || doa_config.band_count <= 1
        || !matches!(doa_config.lag_mode, TdoaLagMode::GccPhat)
        || !full_band.raw_deg.is_finite()
    {
        return full_band;
    }

    let bands = split_gcc_bands(
        doa_config.gcc_phat_min_hz,
        doa_config.gcc_phat_max_hz,
        doa_config.band_count,
    );
    if bands.len() <= 1 {
        return full_band;
    }

    let mut vote_x = 0.0f32;
    let mut vote_y = 0.0f32;
    let mut vote_weight = 0.0f32;
    let full_weight = full_band.confidence.max(0.05) * 1.5;
    vote_x += full_weight * full_band.raw_deg.to_radians().cos();
    vote_y += full_weight * full_band.raw_deg.to_radians().sin();
    vote_weight += full_weight;

    let mut accepted_band_count = 0usize;
    let mut band_angle_error_sum = 0.0f32;
    let mut tmp_band_lags = Vec::with_capacity(full_band_lags.len());
    for (band_lo, band_hi) in bands {
        let band_config = SpatialDoaConfig {
            gcc_phat_min_hz: band_lo,
            gcc_phat_max_hz: band_hi,
            band_voting_enabled: false,
            band_count: 1,
            ..doa_config
        };
        // Reuse channel spectra from the full-band pass — the FFTs are
        // identical across bands; only the cross-spectrum frequency filter
        // differs. This eliminates band_count × used_channels redundant FFTs.
        estimate_pairwise_lags_into(
            &mut tmp_band_lags,
            channels,
            used_channels,
            max_lag,
            sample_rate,
            pair_meta_sorted,
            band_config,
            gcc_phat,
            true, // spectra already cached from full-band pass
            Some(full_band_lags),
        );
        if tmp_band_lags.len() < full_band.valid_pairs.clamp(1, 2) {
            continue;
        }
        let band_est = estimate_doa_two_stage(
            sample_rate,
            sound_speed_mps,
            doa_sector,
            mic_positions,
            doa_delay_samples,
            coarse_angle_grid_deg,
            &tmp_band_lags,
            band_config,
        );
        if !band_est.raw_deg.is_finite() || band_est.confidence < 0.05 {
            continue;
        }
        let agreement = angle_distance_deg(band_est.raw_deg, full_band.raw_deg);
        if agreement > 35.0 {
            continue;
        }
        let pair_term = band_est.valid_pairs as f32 / full_band.valid_pairs.max(1) as f32;
        let weight = band_est.confidence * (0.5 + 0.5 * pair_term.clamp(0.0, 1.0));
        vote_x += weight * band_est.raw_deg.to_radians().cos();
        vote_y += weight * band_est.raw_deg.to_radians().sin();
        vote_weight += weight;
        band_angle_error_sum += agreement;
        accepted_band_count += 1;
    }

    if accepted_band_count == 0 || vote_weight <= full_weight {
        return full_band;
    }

    let voted_angle = normalize_angle_deg(vote_y.atan2(vote_x).to_degrees());
    let avg_agreement = band_angle_error_sum / accepted_band_count as f32;
    let agreement_term = (1.0 - avg_agreement / 45.0).clamp(0.0, 1.0);
    let support_term =
        (accepted_band_count as f32 / (doa_config.band_count - 1).max(1) as f32).clamp(0.0, 1.0);
    if angle_distance_deg(voted_angle, full_band.raw_deg) > 30.0 && agreement_term < 0.45 {
        return full_band;
    }

    let refined_voted = refine_doa_candidate(
        sample_rate,
        sound_speed_mps,
        doa_sector,
        mic_positions,
        doa_delay_samples,
        full_band_lags,
        doa_config,
        voted_angle,
    );

    let mut voted = full_band.clone();
    voted.raw_deg = voted_angle;
    voted.geometry_deg = voted_angle;
    voted.best_err = refined_voted.best_err;
    voted.second_err = refined_voted.second_err;
    voted.valid_pairs = refined_voted.valid_pairs;
    voted.confidence = (refined_voted.confidence
        * (0.65 + 0.20 * agreement_term + 0.15 * support_term))
        .clamp(0.0, 1.0);
    if let Some(primary) = voted.candidates.first_mut() {
        primary.angle_deg = voted_angle;
        primary.geometry_deg = voted_angle;
        primary.confidence = voted.confidence;
        primary.best_err = voted.best_err;
        primary.second_err = voted.second_err;
        primary.valid_pairs = voted.valid_pairs;
    }
    // Shift secondary candidates by the same angular delta so the candidate
    // list stays internally consistent with the band-voted primary.
    let vote_shift = normalize_angle_deg(voted_angle - full_band.raw_deg);
    for candidate in voted.candidates.iter_mut().skip(1) {
        candidate.angle_deg = normalize_angle_deg(candidate.angle_deg + vote_shift);
        candidate.geometry_deg = normalize_angle_deg(candidate.geometry_deg + vote_shift);
    }
    voted
}

#[derive(Clone, Copy, Debug)]
struct SearchCandidate {
    angle_deg: f32,
    err: f32,
}

#[derive(Clone, Debug)]
struct DoaSearchResult {
    angle_deg: f32,
    best_err: f32,
    second_err: f32,
    distinct_candidates: SmallVec<[SearchCandidate; 4]>,
}

fn estimate_doa_from_lags(
    sample_rate: u32,
    sound_speed_mps: f32,
    mic_positions: &[MicPosition],
    doa_delay_samples: &mut Vec<f32>,
    angle_grid_deg: &[f32],
    observed: &[PairLag],
    robust_err_scale_samples: f32,
) -> DoaSearchResult {
    if observed.is_empty() || angle_grid_deg.is_empty() {
        return DoaSearchResult {
            angle_deg: 0.0,
            best_err: f32::INFINITY,
            second_err: f32::INFINITY,
            distinct_candidates: SmallVec::new(),
        };
    }

    let fs = sample_rate as f32;
    let mut distinct_candidates: SmallVec<[SearchCandidate; 4]> = SmallVec::new();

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
            err += weight * robust_tdoa_loss(e, robust_err_scale_samples);
            weight_sum += weight;
        }
        if weight_sum > 0.0 {
            err /= weight_sum;
        }
        insert_distinct_search_candidate(
            &mut distinct_candidates,
            angle_deg,
            err,
            DOA_DISTINCT_CANDIDATE_MIN_SEPARATION_DEG,
        );
    }

    let (best_angle, best_err) = distinct_candidates
        .first()
        .map(|candidate| (candidate.angle_deg, candidate.err))
        .unwrap_or((0.0, f32::INFINITY));
    let second = distinct_candidates.get(1).copied();

    DoaSearchResult {
        angle_deg: best_angle,
        best_err,
        second_err: second
            .map(|candidate| candidate.err)
            .unwrap_or(f32::INFINITY),
        distinct_candidates,
    }
}

fn insert_distinct_search_candidate(
    out: &mut SmallVec<[SearchCandidate; 4]>,
    angle_deg: f32,
    err: f32,
    min_sep_deg: f32,
) {
    if !err.is_finite() {
        return;
    }

    if let Some(existing) = out
        .iter_mut()
        .find(|candidate| angle_distance_deg(candidate.angle_deg, angle_deg) < min_sep_deg)
    {
        if err < existing.err {
            *existing = SearchCandidate { angle_deg, err };
        }
    } else {
        out.push(SearchCandidate { angle_deg, err });
    }

    out.sort_by(|a, b| {
        a.err
            .partial_cmp(&b.err)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    if out.len() > 4 {
        out.truncate(4);
    }
}

#[derive(Clone, Copy, Debug)]
struct RefinedDoaCandidate {
    angle_deg: f32,
    geometry_deg: f32,
    confidence: f32,
    best_err: f32,
    second_err: f32,
    valid_pairs: usize,
}

#[derive(Clone, Copy, Debug)]
struct BeamScanCandidate {
    angle_deg: f32,
    confidence: f32,
    power: f32,
    second_score: f32,
    pair_coherence: f32,
    score: f32,
}

#[derive(Clone, Copy, Debug)]
struct BeamScanSample {
    angle_deg: f32,
    power: f32,
    pair_coherence: f32,
    score: f32,
}

#[allow(clippy::too_many_arguments)]
fn refine_doa_candidate(
    sample_rate: u32,
    sound_speed_mps: f32,
    doa_sector: DoaSector,
    mic_positions: &[MicPosition],
    doa_delay_samples: &mut Vec<f32>,
    observed: &[PairLag],
    doa_config: SpatialDoaConfig,
    coarse_angle_deg: f32,
) -> RefinedDoaCandidate {
    let fine_grid = build_local_angle_grid(coarse_angle_deg, 12.0, 2.0, doa_sector);
    let seed = if fine_grid.is_empty() {
        DoaSearchResult {
            angle_deg: coarse_angle_deg,
            best_err: f32::INFINITY,
            second_err: f32::INFINITY,
            distinct_candidates: SmallVec::new(),
        }
    } else {
        estimate_doa_from_lags(
            sample_rate,
            sound_speed_mps,
            mic_positions,
            doa_delay_samples,
            &fine_grid,
            observed,
            doa_config.robust_err_scale_samples,
        )
    };

    let mut inliers: SmallVec<[PairLag; 48]> = SmallVec::new();
    collect_consistent_pairs(
        sample_rate,
        sound_speed_mps,
        mic_positions,
        doa_delay_samples,
        seed.angle_deg,
        observed,
        doa_config.pair_inlier_threshold_samples,
        &mut inliers,
    );

    let min_consensus_pairs = observed.len().clamp(2, 6);
    let consistent = if inliers.len() >= min_consensus_pairs {
        inliers.as_slice()
    } else {
        observed
    };

    let final_grid = build_local_angle_grid(seed.angle_deg, 6.0, 1.0, doa_sector);
    let refined = if final_grid.is_empty() {
        seed
    } else {
        estimate_doa_from_lags(
            sample_rate,
            sound_speed_mps,
            mic_positions,
            doa_delay_samples,
            &final_grid,
            consistent,
            doa_config.robust_err_scale_samples,
        )
    };

    let confidence = estimate_doa_confidence(
        consistent,
        observed.len(),
        refined.best_err,
        refined.second_err,
    );

    RefinedDoaCandidate {
        angle_deg: refined.angle_deg,
        geometry_deg: refined.angle_deg,
        confidence,
        best_err: refined.best_err,
        second_err: refined.second_err,
        valid_pairs: consistent.len(),
    }
}

fn rank_refined_candidates(candidates: &mut SmallVec<[RefinedDoaCandidate; 4]>) {
    candidates.sort_by(|a, b| {
        b.confidence
            .partial_cmp(&a.confidence)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| {
                a.best_err
                    .partial_cmp(&b.best_err)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
    });
}

fn retain_distinct_refined_candidates(
    candidates: &SmallVec<[RefinedDoaCandidate; 4]>,
    min_sep_deg: f32,
) -> SmallVec<[RefinedDoaCandidate; 4]> {
    let mut out = SmallVec::new();
    for candidate in candidates {
        if !candidate.angle_deg.is_finite() || !candidate.best_err.is_finite() {
            continue;
        }
        if out.iter().any(|kept: &RefinedDoaCandidate| {
            angle_distance_deg(kept.angle_deg, candidate.angle_deg) < min_sep_deg
        }) {
            continue;
        }
        out.push(*candidate);
        if out.len() >= 4 {
            break;
        }
    }
    out
}

fn build_ranked_doa_candidates(
    refined_candidates: &SmallVec<[RefinedDoaCandidate; 4]>,
) -> SmallVec<[DoaCandidate; 4]> {
    let mut ranked_candidates = refined_candidates.clone();
    rank_refined_candidates(&mut ranked_candidates);
    let ranked_candidates = retain_distinct_refined_candidates(
        &ranked_candidates,
        DOA_DISTINCT_CANDIDATE_MIN_SEPARATION_DEG,
    );

    let Some(primary_ref) = ranked_candidates.first().copied() else {
        return SmallVec::new();
    };

    let mut candidates: SmallVec<[DoaCandidate; 4]> = SmallVec::new();
    for candidate in ranked_candidates {
        if candidates.len() >= 4 {
            break;
        }
        if !candidates.is_empty() {
            let min_confidence = (primary_ref.confidence
                * SECONDARY_CANDIDATE_REL_CONFIDENCE_FLOOR)
                .max(SECONDARY_CANDIDATE_ABS_CONFIDENCE_FLOOR);
            if candidate.confidence < min_confidence {
                continue;
            }
        }

        candidates.push(DoaCandidate {
            angle_deg: candidate.angle_deg,
            geometry_deg: candidate.geometry_deg,
            confidence: candidate.confidence.clamp(0.0, 1.0),
            beam_score: 0.0,
            best_err: candidate.best_err,
            second_err: candidate.second_err,
            valid_pairs: candidate.valid_pairs,
        });
    }

    candidates
}

#[allow(clippy::too_many_arguments)]
fn estimate_doa_from_beam_scan(
    sample_rate: u32,
    sound_speed_mps: f32,
    doa_sector: DoaSector,
    mic_positions: &[MicPosition],
    doa_delay_samples: &mut Vec<f32>,
    observed: &[PairLag],
    pair_inlier_threshold_samples: f32,
    channels: &[&[f32]],
    used_channels: usize,
    frame_len: usize,
    step_deg: f32,
) -> Option<SmallVec<[BeamScanCandidate; 4]>> {
    if used_channels < 2 || frame_len == 0 || mic_positions.len() < used_channels {
        return None;
    }

    let grid = build_angle_grid_deg_for_sector(step_deg.clamp(1.0, 30.0), doa_sector);
    if grid.is_empty() {
        return None;
    }

    let fs = sample_rate.max(1) as f32;
    let mut delays = vec![0.0f32; used_channels];
    let mut samples = Vec::<BeamScanSample>::with_capacity(grid.len());

    for &angle_deg in &grid {
        let rad = angle_deg.to_radians();
        let dir_x = rad.cos();
        let dir_y = rad.sin();
        for (ch_idx, delay) in delays.iter_mut().enumerate().take(used_channels) {
            let pos = mic_positions[ch_idx];
            let tau = -(pos.x_m * dir_x + pos.y_m * dir_y) / sound_speed_mps;
            *delay = tau * fs;
        }

        let power = delay_and_sum_power(channels, used_channels, frame_len, &delays);
        let pair_coherence = srp_phat_pair_coherence_for_angle(
            observed,
            angle_deg,
            sample_rate,
            sound_speed_mps,
            mic_positions,
            doa_delay_samples,
            pair_inlier_threshold_samples,
        );
        let score = power * (0.35 + 0.65 * pair_coherence);
        samples.push(BeamScanSample {
            angle_deg,
            power,
            pair_coherence,
            score,
        });
    }

    let mut best_idx = None;
    let mut best_score = f32::NEG_INFINITY;
    let mut second_score = f32::NEG_INFINITY;
    for (idx, sample) in samples.iter().enumerate() {
        if !sample.score.is_finite() {
            continue;
        }
        if sample.score > best_score {
            second_score = best_score;
            best_score = sample.score;
            best_idx = Some(idx);
        } else if sample.score > second_score {
            second_score = sample.score;
        }
    }

    if !best_score.is_finite() || best_score <= 0.0 {
        return None;
    }

    let mut scan_candidates =
        collect_beam_scan_candidates(&samples, best_idx, best_score, second_score, doa_sector);
    maybe_write_beam_scan_debug_log(&samples, &scan_candidates, best_score, second_score);
    if scan_candidates.is_empty() {
        return None;
    }

    let contrast = if second_score.is_finite() && second_score > 0.0 {
        (best_score - second_score) / best_score.max(1e-9)
    } else {
        1.0
    };
    if let Some(primary) = scan_candidates.first_mut() {
        primary.confidence = (contrast * (0.45 + 0.55 * primary.pair_coherence)).clamp(0.0, 1.0);
    }
    Some(scan_candidates)
}

#[allow(clippy::too_many_arguments)]
fn srp_phat_pair_coherence_for_angle(
    observed: &[PairLag],
    angle_deg: f32,
    sample_rate: u32,
    sound_speed_mps: f32,
    mic_positions: &[MicPosition],
    doa_delay_samples: &mut Vec<f32>,
    pair_inlier_threshold_samples: f32,
) -> f32 {
    if observed.is_empty() || mic_positions.is_empty() {
        return 1.0;
    }

    let fs = sample_rate as f32;
    if doa_delay_samples.len() != mic_positions.len() {
        doa_delay_samples.resize(mic_positions.len(), 0.0);
    }

    let rad = angle_deg.to_radians();
    let dir_x = rad.cos();
    let dir_y = rad.sin();
    for (idx, pos) in mic_positions.iter().enumerate() {
        doa_delay_samples[idx] = -(pos.x_m * dir_x + pos.y_m * dir_y) * fs / sound_speed_mps;
    }

    let mut score = 0.0f32;
    let mut weight_sum = 0.0f32;
    let soft_window = (pair_inlier_threshold_samples * 2.0).max(0.5);
    for lag in observed {
        if lag.i >= doa_delay_samples.len() || lag.j >= doa_delay_samples.len() {
            continue;
        }
        let predicted = -(doa_delay_samples[lag.j] - doa_delay_samples[lag.i]);
        let err = (predicted - lag.lag_samples).abs();
        let support = (1.0 - err / soft_window).clamp(0.0, 1.0);
        let peak_quality =
            tdoa_peak_consistency_score(lag.best_corr, lag.second_corr, lag.peak_margin);
        let weight = lag.weight * peak_quality;
        score += weight * support;
        weight_sum += weight;
    }

    if weight_sum > 0.0 {
        (score / weight_sum).clamp(0.0, 1.0)
    } else {
        1.0
    }
}

fn maybe_write_beam_scan_debug_log(
    samples: &[BeamScanSample],
    selected: &SmallVec<[BeamScanCandidate; 4]>,
    best_score: f32,
    second_score: f32,
) {
    let Ok(path) = env::var("YAMNET_BEAM_SCAN_DEBUG_LOG_FILE") else {
        return;
    };
    if path.trim().is_empty() {
        return;
    }

    let mut ranked: Vec<BeamScanSample> = samples
        .iter()
        .copied()
        .filter(|sample| sample.score.is_finite() && sample.score > 0.0)
        .collect();
    ranked.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let Ok(mut file) = OpenOptions::new().create(true).append(true).open(path) else {
        return;
    };

    let norm = best_score.max(1e-12);
    let _ = write!(
        file,
        "{{\"best_score\":{},\"second_score\":{},\"selected\":[",
        best_score, second_score
    );
    for (idx, candidate) in selected.iter().enumerate() {
        if idx > 0 {
            let _ = write!(file, ",");
        }
        let _ = write!(
            file,
            "{{\"angle_deg\":{},\"confidence\":{},\"score\":{},\"rel_score\":{},\"power\":{},\"pair_coherence\":{}}}",
            candidate.angle_deg,
            candidate.confidence,
            candidate.score,
            candidate.score / norm,
            candidate.power,
            candidate.pair_coherence
        );
    }
    let _ = write!(file, "],\"top_peaks\":[");
    for (idx, sample) in ranked
        .iter()
        .take(DOA_BEAM_SCAN_DEBUG_MAX_PEAKS)
        .enumerate()
    {
        if idx > 0 {
            let _ = write!(file, ",");
        }
        let _ = write!(
            file,
            "{{\"angle_deg\":{},\"score\":{},\"rel_score\":{},\"power\":{},\"pair_coherence\":{}}}",
            sample.angle_deg,
            sample.score,
            sample.score / norm,
            sample.power,
            sample.pair_coherence
        );
    }
    let _ = writeln!(file, "]}}");
}

fn collect_beam_scan_candidates(
    samples: &[BeamScanSample],
    best_idx: Option<usize>,
    best_score: f32,
    second_score: f32,
    doa_sector: DoaSector,
) -> SmallVec<[BeamScanCandidate; 4]> {
    if samples.is_empty() {
        return SmallVec::new();
    }

    let mut selected = SmallVec::<[BeamScanCandidate; 4]>::new();
    let wrap = matches!(doa_sector, DoaSector::Full);
    let mut ranked_indices: Vec<usize> = Vec::new();
    for idx in 0..samples.len() {
        let sample = samples[idx];
        if !sample.score.is_finite() || sample.score <= 0.0 {
            continue;
        }

        let left_idx = if idx == 0 {
            if wrap && samples.len() > 1 {
                samples.len() - 1
            } else {
                idx
            }
        } else {
            idx - 1
        };
        let right_idx = if idx + 1 >= samples.len() {
            if wrap && samples.len() > 1 {
                0
            } else {
                idx
            }
        } else {
            idx + 1
        };

        let left_score = samples[left_idx].score;
        let right_score = samples[right_idx].score;
        let is_peak = (sample.score >= left_score && sample.score > right_score)
            || (sample.score > left_score && sample.score >= right_score);
        if is_peak {
            ranked_indices.push(idx);
        }
    }

    if ranked_indices.is_empty() {
        if let Some(best_idx) = best_idx {
            ranked_indices.push(best_idx);
        }
    }

    ranked_indices.sort_by(|a, b| {
        samples[*b]
            .score
            .partial_cmp(&samples[*a].score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.cmp(b))
    });

    for idx in ranked_indices {
        let sample = samples[idx];
        let left_idx = if idx == 0 {
            if wrap && samples.len() > 1 {
                samples.len() - 1
            } else {
                idx
            }
        } else {
            idx - 1
        };
        let right_idx = if idx + 1 >= samples.len() {
            if wrap && samples.len() > 1 {
                0
            } else {
                idx
            }
        } else {
            idx + 1
        };
        let support_score = samples[left_idx].score.max(samples[right_idx].score);
        let confidence = if sample.score > 0.0 {
            ((sample.score - support_score).max(0.0) / sample.score.max(1e-9)).clamp(0.0, 1.0)
        } else {
            0.0
        };

        let candidate = BeamScanCandidate {
            angle_deg: sample.angle_deg,
            confidence: (confidence * (0.45 + 0.55 * sample.pair_coherence)).clamp(0.0, 1.0),
            power: sample.power,
            second_score: support_score,
            pair_coherence: sample.pair_coherence,
            score: sample.score,
        };
        if selected.iter().any(|kept| {
            angle_distance_deg(kept.angle_deg, candidate.angle_deg)
                < DOA_DISTINCT_CANDIDATE_MIN_SEPARATION_DEG
        }) {
            continue;
        }
        selected.push(candidate);
        if selected.len() >= DOA_BEAM_SCAN_MAX_PEAKS {
            break;
        }
    }

    if selected.is_empty() {
        if let Some(best_idx) = best_idx {
            let best_sample = samples[best_idx];
            selected.push(BeamScanCandidate {
                angle_deg: best_sample.angle_deg,
                confidence: if best_score > 0.0 {
                    ((best_score - second_score).max(0.0) / best_score.max(1e-9)).clamp(0.0, 1.0)
                        * (0.45 + 0.55 * best_sample.pair_coherence)
                } else {
                    0.0
                },
                power: best_sample.power,
                second_score,
                pair_coherence: best_sample.pair_coherence,
                score: best_score,
            });
        }
    }

    selected
}

fn delay_and_sum_power(
    channels: &[&[f32]],
    used_channels: usize,
    frame_len: usize,
    delay_samples: &[f32],
) -> f32 {
    let mut power = 0.0f32;
    let inv_ch = 1.0 / used_channels as f32;
    for n in 0..frame_len {
        let mut sum = 0.0f32;
        for (ch_idx, ch) in channels.iter().take(used_channels).enumerate() {
            sum += sample_linear(ch, n as f32 + delay_samples[ch_idx]);
        }
        let beam = sum * inv_ch;
        power = beam.mul_add(beam, power);
    }
    power / frame_len.max(1) as f32
}

fn beam_scan_candidate_to_doa_candidate(
    scan: BeamScanCandidate,
    valid_pairs: usize,
) -> DoaCandidate {
    DoaCandidate {
        angle_deg: scan.angle_deg,
        geometry_deg: scan.angle_deg,
        confidence: scan.confidence,
        beam_score: scan.confidence,
        best_err: (1.0 - scan.confidence).max(0.0),
        second_err: (1.0 - scan.confidence + (scan.score - scan.second_score).abs()).max(0.0),
        valid_pairs,
    }
}

fn merge_scan_candidates_into_estimate(
    estimate: &mut DoaEstimate,
    scan_candidates: SmallVec<[BeamScanCandidate; 4]>,
) {
    let Some(primary_scan) = scan_candidates.first().copied() else {
        return;
    };

    let scan_candidate = beam_scan_candidate_to_doa_candidate(primary_scan, estimate.valid_pairs);
    let confidence = primary_scan.confidence.max(DOA_BEAM_SCAN_MIN_CONFIDENCE);
    if confidence < DOA_BEAM_SCAN_MIN_CONFIDENCE {
        return;
    }

    if estimate.candidates.is_empty() || estimate.valid_pairs == 0 {
        let mut merged: SmallVec<[DoaCandidate; 4]> = SmallVec::new();
        for scan in scan_candidates.into_iter().take(4) {
            let candidate = beam_scan_candidate_to_doa_candidate(scan, estimate.valid_pairs.max(1));
            if merged.iter().any(|kept| {
                angle_distance_deg(kept.angle_deg, candidate.angle_deg)
                    < DOA_DISTINCT_CANDIDATE_MIN_SEPARATION_DEG
            }) {
                continue;
            }
            merged.push(candidate);
        }
        if merged.is_empty() {
            return;
        }
        estimate.raw_deg = merged[0].angle_deg;
        estimate.geometry_deg = merged[0].geometry_deg;
        estimate.confidence = merged[0].confidence;
        estimate.beam_score = merged[0].beam_score;
        estimate.best_err = merged[0].best_err;
        estimate.second_err = merged
            .get(1)
            .map(|candidate| candidate.best_err)
            .unwrap_or(merged[0].second_err);
        estimate.valid_pairs = estimate.valid_pairs.max(1);
        estimate.candidates = merged;
        return;
    }

    let primary_angle = estimate.raw_deg;
    let agreement = angle_distance_deg(primary_angle, primary_scan.angle_deg);
    if agreement <= DOA_BEAM_SCAN_AGREE_DEG {
        let support =
            primary_scan.confidence * (1.0 - agreement / DOA_BEAM_SCAN_AGREE_DEG).clamp(0.0, 1.0);
        if let Some(primary) = estimate.candidates.first_mut() {
            primary.beam_score = primary.beam_score.max(support);
            primary.confidence = (primary.confidence * (0.92 + 0.12 * support)).clamp(0.0, 1.0);
            estimate.confidence = primary.confidence;
            estimate.beam_score = primary.beam_score;
        }
    } else if confidence >= DOA_BEAM_SCAN_REPLACE_CONFIDENCE
        && confidence > estimate.confidence * 1.8
    {
        estimate.candidates.insert(0, scan_candidate);
        estimate.candidates.truncate(4);
        estimate.confidence = confidence;
        estimate.beam_score = confidence;
        estimate.best_err = scan_candidate.best_err;
        estimate.second_err = scan_candidate.second_err;
    }

    let mut merged_tail: SmallVec<[DoaCandidate; 4]> =
        estimate.candidates.iter().copied().skip(1).collect();
    for scan in scan_candidates {
        let candidate = beam_scan_candidate_to_doa_candidate(scan, estimate.valid_pairs);
        if estimate.candidates.iter().any(|kept| {
            angle_distance_deg(kept.angle_deg, candidate.angle_deg)
                < DOA_DISTINCT_CANDIDATE_MIN_SEPARATION_DEG
        }) || merged_tail.iter().any(|kept| {
            angle_distance_deg(kept.angle_deg, candidate.angle_deg)
                < DOA_DISTINCT_CANDIDATE_MIN_SEPARATION_DEG
        }) {
            continue;
        }
        if merged_tail.len() < 3 {
            merged_tail.push(candidate);
            continue;
        }
        let weakest_idx = merged_tail
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| {
                a.confidence
                    .partial_cmp(&b.confidence)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| {
                        a.best_err
                            .partial_cmp(&b.best_err)
                            .unwrap_or(std::cmp::Ordering::Equal)
                    })
            })
            .map(|(idx, _)| idx)
            .unwrap_or(0);
        if candidate.confidence > merged_tail[weakest_idx].confidence {
            merged_tail[weakest_idx] = candidate;
        }
    }

    merged_tail.sort_by(|a, b| {
        b.confidence
            .partial_cmp(&a.confidence)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| {
                a.best_err
                    .partial_cmp(&b.best_err)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
    });
    merged_tail.truncate(3);

    estimate.candidates.truncate(1);
    estimate.candidates.extend(merged_tail);
    refresh_estimate_from_candidates(estimate);
}

fn tracked_candidate_rank_score(candidate: &DoaCandidate, track: &TrackedDoaCandidate) -> f32 {
    let pair_term = (candidate.valid_pairs as f32 / 8.0).clamp(0.0, 1.0);
    let untracked_fresh_penalty = if track.is_source_hold {
        0.0
    } else {
        DOA_TRACK_UNTRACKED_FRESH_PENALTY
    };
    candidate.confidence + 0.04 * pair_term + DOA_TRACK_PERSISTENCE_WEIGHT * track.persistence
        - untracked_fresh_penalty
        + if track.is_source_hold
            && angle_distance_deg(track.angle_deg, DOA_TRACK_REAR_SOURCE_CENTER_DEG)
                <= DOA_TRACK_REAR_SOURCE_WINDOW_DEG
        {
            DOA_TRACK_REAR_SOURCE_RANK_BONUS
        } else {
            0.0
        }
}

fn track_candidate_match_score(
    track: &TrackedDoaCandidate,
    candidate: &DoaCandidate,
) -> Option<f32> {
    let distance = angle_distance_deg(track.angle_deg, candidate.angle_deg);
    if distance > DOA_TRACK_MATCH_MAX_GAP_DEG {
        return None;
    }
    if track.is_source_hold && distance > DOA_TRACK_SOURCE_LOBE_SWITCH_GAP_DEG {
        return None;
    }
    let agreement = (1.0 - distance / DOA_TRACK_MATCH_MAX_GAP_DEG).clamp(0.0, 1.0);
    let confidence_match = 1.0
        - (track.confidence - candidate.confidence)
            .abs()
            .clamp(0.0, 1.0);
    let pair_term = (candidate.valid_pairs as f32 / 10.0).clamp(0.0, 1.0);
    Some(
        agreement
            + DOA_TRACK_PERSISTENCE_WEIGHT * track.persistence
            + DOA_TRACK_CONFIDENCE_MATCH_WEIGHT * confidence_match
            + 0.05 * pair_term,
    )
}

fn assign_tracks_to_candidates(
    tracks: &[TrackedDoaCandidate],
    candidates: &[DoaCandidate],
) -> Vec<Option<usize>> {
    if tracks.is_empty() || candidates.is_empty() {
        return vec![None; tracks.len()];
    }

    struct AssignState<'a> {
        tracks: &'a [TrackedDoaCandidate],
        candidates: &'a [DoaCandidate],
        used: Vec<bool>,
        current: Vec<Option<usize>>,
        best: Vec<Option<usize>>,
        current_score: f32,
        best_score: f32,
    }

    fn dfs(idx: usize, state: &mut AssignState<'_>) {
        if idx == state.tracks.len() {
            if state.current_score > state.best_score {
                state.best_score = state.current_score;
                state.best.clone_from(&state.current);
            }
            return;
        }

        state.current[idx] = None;
        dfs(idx + 1, state);

        for cand_idx in 0..state.candidates.len() {
            if state.used[cand_idx] {
                continue;
            }
            let Some(score) =
                track_candidate_match_score(&state.tracks[idx], &state.candidates[cand_idx])
            else {
                continue;
            };
            state.used[cand_idx] = true;
            state.current[idx] = Some(cand_idx);
            state.current_score += score;
            dfs(idx + 1, state);
            state.current_score -= score;
            state.current[idx] = None;
            state.used[cand_idx] = false;
        }
    }

    let mut state = AssignState {
        tracks,
        candidates,
        used: vec![false; candidates.len()],
        current: vec![None; tracks.len()],
        best: vec![None; tracks.len()],
        current_score: 0.0,
        best_score: f32::NEG_INFINITY,
    };
    dfs(0, &mut state);
    state.best
}

fn tracked_candidate_hold_policy(track: &TrackedDoaCandidate) -> (u8, f32, f32) {
    if track.is_source_hold
        && angle_distance_deg(track.angle_deg, DOA_TRACK_REAR_SOURCE_CENTER_DEG)
            <= DOA_TRACK_REAR_SOURCE_WINDOW_DEG
    {
        (
            DOA_TRACK_REAR_SOURCE_HOLD_MAX_MISSES,
            DOA_TRACK_REAR_SOURCE_HELD_DECAY_BASE,
            DOA_TRACK_REAR_SOURCE_HELD_MIN_CONFIDENCE,
        )
    } else if track.is_source_hold {
        (
            DOA_TRACK_SOURCE_HOLD_MAX_MISSES,
            DOA_TRACK_SOURCE_HELD_DECAY_BASE,
            DOA_TRACK_SOURCE_HELD_MIN_CONFIDENCE,
        )
    } else {
        (
            DOA_TRACK_PRIMARY_HOLD_MAX_MISSES,
            0.70,
            DOA_TRACK_PRIMARY_HELD_MIN_CONFIDENCE,
        )
    }
}

fn rank_tracked_candidates(candidates: &mut [(DoaCandidate, TrackedDoaCandidate, bool)]) {
    candidates.sort_by(
        |(candidate_a, track_a, fresh_a), (candidate_b, track_b, fresh_b)| {
            tracked_candidate_rank_score(candidate_b, track_b)
                .partial_cmp(&tracked_candidate_rank_score(candidate_a, track_a))
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| fresh_b.cmp(fresh_a))
                .then_with(|| {
                    candidate_a
                        .best_err
                        .partial_cmp(&candidate_b.best_err)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
        },
    );

    if let Some(first_fresh_idx) = candidates.iter().position(|(_, _, fresh)| *fresh) {
        if first_fresh_idx != 0 {
            candidates.swap(0, first_fresh_idx);
        }
    }
}

fn blend_tracked_angle_deg(previous_deg: f32, current_deg: f32, current_weight: f32) -> f32 {
    let current_weight = current_weight.clamp(0.05, 0.95);
    let previous_weight = 1.0 - current_weight;
    let x = previous_weight * previous_deg.to_radians().cos()
        + current_weight * current_deg.to_radians().cos();
    let y = previous_weight * previous_deg.to_radians().sin()
        + current_weight * current_deg.to_radians().sin();
    normalize_angle_deg(y.atan2(x).to_degrees())
}

fn stabilize_estimate_candidates(
    candidates: &SmallVec<[DoaCandidate; 4]>,
    tracks: &mut SmallVec<[TrackedDoaCandidate; 4]>,
) -> SmallVec<[DoaCandidate; 4]> {
    let mut previous_tracks = std::mem::take(tracks);
    if candidates.is_empty() && previous_tracks.is_empty() {
        return SmallVec::new();
    }
    previous_tracks.sort_by(|a, b| {
        b.persistence
            .partial_cmp(&a.persistence)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let assignment = assign_tracks_to_candidates(&previous_tracks, candidates.as_slice());
    let replacement_pressure = !candidates.is_empty();
    let mut matched = vec![false; candidates.len()];
    let mut out =
        Vec::<(DoaCandidate, TrackedDoaCandidate, bool)>::with_capacity(candidates.len() + 2);

    for (track_idx, track) in previous_tracks.into_iter().enumerate() {
        if let Some(idx) = assignment.get(track_idx).copied().flatten() {
            let candidate = candidates[idx];
            matched[idx] = true;
            let distance = angle_distance_deg(track.angle_deg, candidate.angle_deg);
            let agreement = (1.0 - distance / DOA_TRACK_MATCH_MAX_GAP_DEG).clamp(0.0, 1.0);
            let current_weight =
                (0.48 + 0.28 * candidate.confidence + 0.24 * (1.0 - agreement)).clamp(0.40, 0.92);
            let stabilized_angle =
                if track.is_source_hold && distance > DOA_TRACK_SOURCE_BLEND_MAX_GAP_DEG {
                    track.angle_deg
                } else {
                    blend_tracked_angle_deg(track.angle_deg, candidate.angle_deg, current_weight)
                };
            let stabilized_confidence = (candidate.confidence
                + DOA_TRACK_STABILITY_BONUS * track.persistence * agreement)
                .clamp(0.0, 1.0);
            let stabilized_candidate = DoaCandidate {
                angle_deg: stabilized_angle,
                confidence: stabilized_confidence,
                ..candidate
            };
            let next_track = TrackedDoaCandidate {
                angle_deg: stabilized_angle,
                geometry_deg: candidate.geometry_deg,
                confidence: stabilized_confidence,
                best_err: candidate.best_err,
                second_err: candidate.second_err,
                persistence: (0.58 * track.persistence
                    + 0.42 * (0.35 + 0.65 * candidate.confidence))
                    .clamp(0.0, 1.0),
                miss_frames: 0,
                is_source_hold: track.is_source_hold,
            };
            out.push((stabilized_candidate, next_track, true));
            continue;
        }

        let miss_frames = track.miss_frames.saturating_add(1);
        let (mut max_misses, decay_base, min_visibility_confidence) =
            tracked_candidate_hold_policy(&track);
        if replacement_pressure && track.is_source_hold {
            max_misses = max_misses.min(DOA_TRACK_REPLACED_SOURCE_HOLD_MAX_MISSES);
        }
        if miss_frames > max_misses {
            continue;
        }

        let mut decay = if track.is_source_hold
            && angle_distance_deg(track.angle_deg, DOA_TRACK_REAR_SOURCE_CENTER_DEG)
                <= DOA_TRACK_REAR_SOURCE_WINDOW_DEG
        {
            (decay_base - DOA_TRACK_REAR_SOURCE_HELD_DECAY_STEP * track.miss_frames as f32)
                .clamp(0.88, decay_base)
        } else if track.is_source_hold {
            (decay_base - DOA_TRACK_SOURCE_HELD_DECAY_STEP * track.miss_frames as f32)
                .clamp(0.82, decay_base)
        } else {
            (decay_base - 0.10 * track.miss_frames as f32).clamp(0.45, decay_base)
        };
        if replacement_pressure && track.is_source_hold {
            decay = (decay - DOA_TRACK_REPLACED_SOURCE_DECAY_STEP * miss_frames as f32)
                .clamp(0.60, decay_base);
        }
        let held_confidence = (track.confidence * decay).clamp(0.0, 1.0);
        if held_confidence < min_visibility_confidence {
            continue;
        }

        out.push((
            DoaCandidate {
                angle_deg: track.angle_deg,
                geometry_deg: track.geometry_deg,
                confidence: held_confidence,
                beam_score: 0.0,
                best_err: track.best_err,
                second_err: track.second_err,
                valid_pairs: 0,
            },
            TrackedDoaCandidate {
                confidence: held_confidence,
                persistence: if track.is_source_hold {
                    if angle_distance_deg(track.angle_deg, DOA_TRACK_REAR_SOURCE_CENTER_DEG)
                        <= DOA_TRACK_REAR_SOURCE_WINDOW_DEG
                    {
                        (track.persistence * 0.95).clamp(0.0, 1.0)
                    } else {
                        (track.persistence * 0.90).clamp(0.0, 1.0)
                    }
                } else {
                    (track.persistence * 0.82).clamp(0.0, 1.0)
                },
                miss_frames,
                ..track
            },
            false,
        ));
    }

    for (idx, candidate) in candidates.iter().copied().enumerate() {
        if matched[idx] {
            continue;
        }
        out.push((
            candidate,
            TrackedDoaCandidate::from_candidate(candidate),
            true,
        ));
    }

    rank_tracked_candidates(&mut out);

    let mut distinct = SmallVec::<[DoaCandidate; 4]>::new();
    let mut next_tracks = SmallVec::<[TrackedDoaCandidate; 4]>::new();
    for (candidate, track, _) in out {
        if distinct.iter().any(|kept| {
            angle_distance_deg(kept.angle_deg, candidate.angle_deg)
                < DOA_DISTINCT_CANDIDATE_MIN_SEPARATION_DEG
        }) {
            continue;
        }
        distinct.push(candidate);
        next_tracks.push(track);
        if distinct.len() >= 4 {
            break;
        }
    }

    if next_tracks.len() > 1 {
        for track in next_tracks.iter_mut() {
            track.is_source_hold = true;
        }
    }

    tracks.clear();
    tracks.extend(next_tracks);
    distinct
}

fn refresh_estimate_from_candidates(estimate: &mut DoaEstimate) {
    let Some(primary) = estimate.candidates.first().copied() else {
        return;
    };

    estimate.raw_deg = primary.angle_deg;
    estimate.geometry_deg = primary.geometry_deg;
    estimate.confidence = primary.confidence;
    estimate.beam_score = primary.beam_score;
    estimate.best_err = primary.best_err;
    estimate.valid_pairs = primary.valid_pairs;
    estimate.secondary_deg = estimate
        .candidates
        .get(1)
        .map(|candidate| candidate.angle_deg);
    estimate.second_err = estimate
        .candidates
        .get(1)
        .map(|candidate| candidate.best_err)
        .filter(|value| value.is_finite())
        .unwrap_or(primary.second_err);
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
    // Use corr × sqrt(margin) instead of corr² × margin so that typical
    // speech GCC-PHAT correlations (0.08-0.25 corr, 0.01-0.15 margin)
    // produce quality values in the 0.02-0.10 range instead of the
    // microscopic 0.0001-0.009 range that made all confidence gating
    // thresholds ineffective.
    corr * margin.sqrt()
}

#[inline]
fn geometry_pair_weight(a: MicPosition, b: MicPosition, distance_m: f32) -> f32 {
    let denom = distance_m.max(1e-6);
    let dx = (a.x_m - b.x_m).abs();
    let dy = (a.y_m - b.y_m).abs();
    let horizontal_ratio = (dx / denom).clamp(0.0, 1.0);
    let vertical_ratio = (dy / denom).clamp(0.0, 1.0);
    let crosses_center = (a.x_m.signum() != b.x_m.signum()) as u8 as f32;

    (0.80 + 0.30 * horizontal_ratio + 0.15 * crosses_center - 0.10 * vertical_ratio)
        .clamp(0.60, 1.25)
}

#[inline]
fn tdoa_peak_consistency_score(best_corr: f32, second_corr: f32, peak_margin: f32) -> f32 {
    let corr = best_corr.max(0.0);
    if corr <= 1e-6 {
        return 0.0;
    }
    let dominance = ((corr - second_corr.max(0.0)) / corr.max(1e-6)).clamp(0.0, 1.0);
    let margin_term = (peak_margin.max(0.0) / (peak_margin.max(0.0) + 0.05)).clamp(0.0, 1.0);
    (0.55 * dominance + 0.45 * margin_term).clamp(0.15, 1.0)
}

#[inline]
fn reflection_broad_peak_penalty(observed: &[PairLag]) -> f32 {
    if observed.is_empty() {
        return 1.0;
    }
    let mut broad_count = 0usize;
    let mut sharpness_sum = 0.0f32;
    for lag in observed {
        let sharpness =
            tdoa_peak_consistency_score(lag.best_corr, lag.second_corr, lag.peak_margin);
        if sharpness < 0.35 {
            broad_count += 1;
        }
        sharpness_sum += sharpness;
    }
    let broad_ratio = broad_count as f32 / observed.len().max(1) as f32;
    let avg_sharpness = sharpness_sum / observed.len().max(1) as f32;
    ((1.0 - 0.45 * broad_ratio) * (0.70 + 0.30 * avg_sharpness)).clamp(0.45, 1.0)
}

fn estimate_doa_confidence(
    observed: &[PairLag],
    total_observed: usize,
    best_err: f32,
    second_err: f32,
) -> f32 {
    if observed.is_empty() || total_observed == 0 {
        return 0.0;
    }

    let mut quality_sum = 0.0f32;
    let mut distance_sum = 0.0f32;
    for lag in observed {
        let ambiguity = (lag.best_corr - lag.second_corr)
            .max(lag.peak_margin)
            .clamp(0.0, 1.0);
        let quality = pair_quality_raw(lag.best_corr, ambiguity).clamp(0.0, 1.0)
            * tdoa_peak_consistency_score(lag.best_corr, lag.second_corr, lag.peak_margin);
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
    let consensus_term = (observed.len() as f32 / total_observed as f32).clamp(0.0, 1.0);
    let tdoa_consistency_term =
        (1.0 / (1.0 + best_err.max(0.0) / TDOA_INLIER_ERR_SAMPLES.max(0.25))).clamp(0.0, 1.0);
    let reflection_penalty = reflection_broad_peak_penalty(observed);

    (quality_term
        * (0.45 + 0.55 * contrast_term)
        * (0.55 + 0.45 * tdoa_consistency_term)
        * (0.45 + 0.55 * count_term)
        * (0.35 + 0.65 * consensus_term)
        * reflection_penalty)
        .clamp(0.0, 1.0)
}

#[inline]
fn estimate_lag_normalized(a: &[f32], b: &[f32], max_lag: i32) -> LagEstimate {
    let mut best_lag = 0i32;
    let mut best_corr = f32::NEG_INFINITY;
    let mut second_corr = f32::NEG_INFINITY;

    for lag in -max_lag..=max_lag {
        if let Some(corr) = centered_corr_for_lag(a, b, lag) {
            if corr > best_corr {
                second_corr = best_corr;
                best_corr = corr;
                best_lag = lag;
            } else if corr > second_corr {
                second_corr = corr;
            }
        }
    }

    let left_corr = (best_lag > -max_lag)
        .then(|| centered_corr_for_lag(a, b, best_lag - 1))
        .flatten();
    let right_corr = (best_lag < max_lag)
        .then(|| centered_corr_for_lag(a, b, best_lag + 1))
        .flatten();
    let lag_samples =
        interpolated_lag_from_neighbors(best_lag, best_corr, left_corr, right_corr, 1e-3);

    LagEstimate {
        lag_samples,
        best_corr,
        second_corr,
        peak_margin: (best_corr - second_corr).max(0.0),
    }
}

#[inline]
fn centered_corr_for_lag(a: &[f32], b: &[f32], lag: i32) -> Option<f32> {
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
        return None;
    }
    let n_used = n.min(TDOA_CORR_MAX_SAMPLES);
    let center_offset = (n - n_used) / 2;
    let a_base = a_start + center_offset;
    let b_base = b_start + center_offset;

    compute_centered_corr(a, b, a_base, b_base, n_used)
}

#[inline]
fn compute_centered_corr(
    a: &[f32],
    b: &[f32],
    a_base: usize,
    b_base: usize,
    n_used: usize,
) -> Option<f32> {
    let a_slice = &a[a_base..a_base + n_used];
    let b_slice = &b[b_base..b_base + n_used];

    let mut sum_ab = 0.0f32;
    let mut sum_a = 0.0f32;
    let mut sum_b = 0.0f32;
    let mut sum_a2 = 0.0f32;
    let mut sum_b2 = 0.0f32;
    let mut sampled = 0usize;

    for (av, bv) in a_slice
        .iter()
        .step_by(TDOA_CORR_STRIDE)
        .zip(b_slice.iter().step_by(TDOA_CORR_STRIDE))
    {
        sum_ab = av.mul_add(*bv, sum_ab);
        sum_a += *av;
        sum_b += *bv;
        sum_a2 = av.mul_add(*av, sum_a2);
        sum_b2 = bv.mul_add(*bv, sum_b2);
        sampled += 1;
    }
    if sampled < 64 {
        return None;
    }

    let inv_n = 1.0 / sampled as f32;
    let cov = sum_ab - sum_a * sum_b * inv_n;
    let var_a = (sum_a2 - sum_a * sum_a * inv_n).max(0.0);
    let var_b = (sum_b2 - sum_b * sum_b * inv_n).max(0.0);
    let denom = (var_a * var_b).sqrt().max(1e-12);
    Some(cov / denom)
}

#[allow(clippy::too_many_arguments)]
fn collect_consistent_pairs(
    sample_rate: u32,
    sound_speed_mps: f32,
    mic_positions: &[MicPosition],
    doa_delay_samples: &mut Vec<f32>,
    angle_deg: f32,
    observed: &[PairLag],
    pair_inlier_threshold_samples: f32,
    out: &mut SmallVec<[PairLag; 48]>,
) {
    out.clear();
    if observed.is_empty() {
        return;
    }

    let fs = sample_rate as f32;
    if doa_delay_samples.len() != mic_positions.len() {
        doa_delay_samples.resize(mic_positions.len(), 0.0);
    }

    let rad = angle_deg.to_radians();
    let dir_x = rad.cos();
    let dir_y = rad.sin();
    for (idx, pos) in mic_positions.iter().enumerate() {
        doa_delay_samples[idx] = -(pos.x_m * dir_x + pos.y_m * dir_y) * fs / sound_speed_mps;
    }

    for lag in observed {
        let predicted = -(doa_delay_samples[lag.j] - doa_delay_samples[lag.i]);
        if (predicted - lag.lag_samples).abs() <= pair_inlier_threshold_samples {
            out.push(*lag);
        }
    }
}

fn pair_is_consistent_with_angle(
    lag: &PairLag,
    angle_deg: f32,
    sample_rate: u32,
    sound_speed_mps: f32,
    mic_positions: &[MicPosition],
    doa_delay_samples: &mut Vec<f32>,
    pair_inlier_threshold_samples: f32,
) -> bool {
    let fs = sample_rate as f32;
    if doa_delay_samples.len() != mic_positions.len() {
        doa_delay_samples.resize(mic_positions.len(), 0.0);
    }

    let rad = angle_deg.to_radians();
    let dir_x = rad.cos();
    let dir_y = rad.sin();
    for (idx, pos) in mic_positions.iter().enumerate() {
        doa_delay_samples[idx] = -(pos.x_m * dir_x + pos.y_m * dir_y) * fs / sound_speed_mps;
    }

    let predicted = -(doa_delay_samples[lag.j] - doa_delay_samples[lag.i]);
    (predicted - lag.lag_samples).abs() <= pair_inlier_threshold_samples
}

#[allow(clippy::too_many_arguments)]
fn build_residual_observed_pairs(
    observed: &[PairLag],
    support_candidates: &SmallVec<[DoaCandidate; 4]>,
    sample_rate: u32,
    sound_speed_mps: f32,
    mic_positions: &[MicPosition],
    doa_delay_samples: &mut Vec<f32>,
    pair_inlier_threshold_samples: f32,
) -> Vec<PairLag> {
    let mut out = Vec::with_capacity(observed.len());
    let support_angles: SmallVec<[f32; 2]> = support_candidates
        .iter()
        .take(2)
        .map(|candidate| candidate.angle_deg)
        .collect();
    if support_angles.is_empty() {
        return out;
    }

    for lag in observed.iter().copied() {
        if support_angles.iter().any(|&angle_deg| {
            pair_is_consistent_with_angle(
                &lag,
                angle_deg,
                sample_rate,
                sound_speed_mps,
                mic_positions,
                doa_delay_samples,
                pair_inlier_threshold_samples,
            )
        }) {
            continue;
        }
        out.push(lag);
    }

    out
}

fn weighted_tdoa_err_for_angle(
    observed: &[PairLag],
    angle_deg: f32,
    sample_rate: u32,
    sound_speed_mps: f32,
    mic_positions: &[MicPosition],
    doa_delay_samples: &mut Vec<f32>,
    robust_err_scale_samples: f32,
) -> f32 {
    if observed.is_empty() {
        return f32::INFINITY;
    }
    let fs = sample_rate as f32;
    if doa_delay_samples.len() != mic_positions.len() {
        doa_delay_samples.resize(mic_positions.len(), 0.0);
    }
    let rad = angle_deg.to_radians();
    let dir_x = rad.cos();
    let dir_y = rad.sin();
    for (idx, pos) in mic_positions.iter().enumerate() {
        doa_delay_samples[idx] = -(pos.x_m * dir_x + pos.y_m * dir_y) * fs / sound_speed_mps;
    }

    let mut weighted_err = 0.0f32;
    let mut weighted_sum = 0.0f32;
    for lag in observed {
        let predicted = -(doa_delay_samples[lag.j] - doa_delay_samples[lag.i]);
        let err = predicted - lag.lag_samples;
        weighted_err += lag.weight * robust_tdoa_loss(err, robust_err_scale_samples);
        weighted_sum += lag.weight;
    }
    if weighted_sum <= 0.0 {
        return f32::INFINITY;
    }
    weighted_err / weighted_sum
}

#[allow(clippy::too_many_arguments)]
fn two_source_joint_fit_stats(
    observed: &[PairLag],
    a_deg: f32,
    b_deg: f32,
    sample_rate: u32,
    sound_speed_mps: f32,
    mic_positions: &[MicPosition],
    doa_delay_samples: &mut Vec<f32>,
    robust_err_scale_samples: f32,
    pair_inlier_threshold_samples: f32,
) -> (f32, usize, usize) {
    if observed.is_empty() {
        return (f32::INFINITY, 0, 0);
    }

    let fs = sample_rate as f32;
    if doa_delay_samples.len() != mic_positions.len() {
        doa_delay_samples.resize(mic_positions.len(), 0.0);
    }

    let mut delays_a = vec![0.0f32; mic_positions.len()];
    let mut delays_b = vec![0.0f32; mic_positions.len()];
    for (angle_deg, delays) in [(a_deg, &mut delays_a), (b_deg, &mut delays_b)] {
        let rad = angle_deg.to_radians();
        let dir_x = rad.cos();
        let dir_y = rad.sin();
        for (idx, pos) in mic_positions.iter().enumerate() {
            delays[idx] = -(pos.x_m * dir_x + pos.y_m * dir_y) * fs / sound_speed_mps;
        }
    }

    let mut weighted_err = 0.0f32;
    let mut weighted_sum = 0.0f32;
    let mut support_a = 0usize;
    let mut support_b = 0usize;
    for lag in observed {
        let predicted_a = -(delays_a[lag.j] - delays_a[lag.i]);
        let predicted_b = -(delays_b[lag.j] - delays_b[lag.i]);
        let err_a = predicted_a - lag.lag_samples;
        let err_b = predicted_b - lag.lag_samples;
        let abs_a = err_a.abs();
        let abs_b = err_b.abs();
        if abs_a <= pair_inlier_threshold_samples {
            support_a += 1;
        }
        if abs_b <= pair_inlier_threshold_samples {
            support_b += 1;
        }
        let min_err = if abs_a <= abs_b { err_a } else { err_b };
        weighted_err += lag.weight * robust_tdoa_loss(min_err, robust_err_scale_samples);
        weighted_sum += lag.weight;
    }
    if weighted_sum <= 0.0 {
        return (f32::INFINITY, support_a, support_b);
    }
    (weighted_err / weighted_sum, support_a, support_b)
}

#[allow(clippy::too_many_arguments)]
fn refine_candidate_pair_selection(
    candidates: &mut SmallVec<[DoaCandidate; 4]>,
    observed: &[PairLag],
    sample_rate: u32,
    sound_speed_mps: f32,
    mic_positions: &[MicPosition],
    doa_delay_samples: &mut Vec<f32>,
    doa_config: SpatialDoaConfig,
) {
    if candidates.len() < 2 || observed.len() < RESIDUAL_PASS_MIN_OBSERVED_PAIRS {
        return;
    }

    let primary_single_err = weighted_tdoa_err_for_angle(
        observed,
        candidates[0].angle_deg,
        sample_rate,
        sound_speed_mps,
        mic_positions,
        doa_delay_samples,
        doa_config.robust_err_scale_samples,
    );
    if !primary_single_err.is_finite() {
        return;
    }

    let mut best_pair = None::<(usize, usize, f32, usize, usize)>;
    for i in 0..candidates.len().min(4) {
        for j in (i + 1)..candidates.len().min(4) {
            let (joint_err, support_i, support_j) = two_source_joint_fit_stats(
                observed,
                candidates[i].angle_deg,
                candidates[j].angle_deg,
                sample_rate,
                sound_speed_mps,
                mic_positions,
                doa_delay_samples,
                doa_config.robust_err_scale_samples,
                doa_config.pair_inlier_threshold_samples,
            );
            if !joint_err.is_finite()
                || support_i < TWO_SOURCE_JOINT_MIN_PAIR_SUPPORT
                || support_j < TWO_SOURCE_JOINT_MIN_PAIR_SUPPORT
            {
                continue;
            }
            match best_pair {
                Some((_, _, best_err, _, _)) if joint_err >= best_err => {}
                _ => best_pair = Some((i, j, joint_err, support_i, support_j)),
            }
        }
    }

    let Some((idx_a, idx_b, pair_err, support_a, support_b)) = best_pair else {
        return;
    };
    if pair_err > primary_single_err * TWO_SOURCE_JOINT_MAX_ERR_RATIO {
        return;
    }

    let (primary_angle, secondary_angle) = if support_b > support_a {
        (candidates[idx_b].angle_deg, candidates[idx_a].angle_deg)
    } else {
        (candidates[idx_a].angle_deg, candidates[idx_b].angle_deg)
    };
    if let Some(primary_idx) = candidates
        .iter()
        .position(|candidate| angle_distance_deg(candidate.angle_deg, primary_angle) < 0.01)
    {
        if primary_idx != 0 {
            candidates.swap(0, primary_idx);
        }
    }
    if let Some(secondary_idx) = candidates
        .iter()
        .position(|candidate| angle_distance_deg(candidate.angle_deg, secondary_angle) < 0.01)
    {
        if secondary_idx != 1 && secondary_idx < candidates.len() {
            candidates.swap(1, secondary_idx);
        }
    }
}

fn merge_residual_candidates(
    candidates: &mut SmallVec<[DoaCandidate; 4]>,
    residual_candidates: &SmallVec<[DoaCandidate; 4]>,
    primary_confidence: f32,
) {
    if candidates.is_empty() || residual_candidates.is_empty() {
        return;
    }

    let mut merged_tail: SmallVec<[DoaCandidate; 4]> = candidates.iter().copied().skip(1).collect();
    let residual_min_confidence = (primary_confidence * RESIDUAL_CANDIDATE_REL_CONFIDENCE_FLOOR)
        .max(RESIDUAL_CANDIDATE_ABS_CONFIDENCE_FLOOR);
    for residual in residual_candidates.iter().copied() {
        if residual.confidence < residual_min_confidence {
            continue;
        }
        if candidates.iter().any(|kept| {
            angle_distance_deg(kept.angle_deg, residual.angle_deg)
                < DOA_DISTINCT_CANDIDATE_MIN_SEPARATION_DEG
        }) || merged_tail.iter().any(|kept| {
            angle_distance_deg(kept.angle_deg, residual.angle_deg)
                < DOA_DISTINCT_CANDIDATE_MIN_SEPARATION_DEG
        }) {
            continue;
        }

        if merged_tail.len() < 2 {
            merged_tail.push(residual);
            continue;
        }

        let weakest_idx = merged_tail
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| {
                a.confidence
                    .partial_cmp(&b.confidence)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| {
                        a.best_err
                            .partial_cmp(&b.best_err)
                            .unwrap_or(std::cmp::Ordering::Equal)
                    })
            })
            .map(|(idx, _)| idx)
            .unwrap_or(0);
        merged_tail[weakest_idx] = residual;
    }

    merged_tail.sort_by(|a, b| {
        b.confidence
            .partial_cmp(&a.confidence)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| {
                a.best_err
                    .partial_cmp(&b.best_err)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
    });
    merged_tail.truncate(2);

    candidates.truncate(1);
    candidates.extend(merged_tail);
}

fn build_local_angle_grid(
    center_deg: f32,
    radius_deg: f32,
    step_deg: f32,
    sector: DoaSector,
) -> SmallVec<[f32; 16]> {
    let mut grid = SmallVec::new();
    let step = step_deg.abs().max(0.5);
    let radius = radius_deg.abs().max(step);
    let mut angle = center_deg - radius;
    while angle <= center_deg + radius {
        let normalized = normalize_angle_deg(angle);
        if angle_in_sector(normalized, sector) {
            grid.push(normalized);
        }
        angle += step;
    }
    grid
}

#[inline]
fn robust_tdoa_loss(error_samples: f32, scale_samples: f32) -> f32 {
    let scale = if scale_samples.is_finite() {
        scale_samples.max(0.1)
    } else {
        TDOA_ROBUST_ERR_SCALE_SAMPLES
    };
    let scaled = error_samples / scale;
    let scale_sq = scale * scale;
    scale_sq * (1.0 + scaled * scaled).ln()
}

fn split_gcc_bands(min_hz: f32, max_hz: f32, band_count: usize) -> SmallVec<[(f32, f32); 4]> {
    let mut out = SmallVec::new();
    let count = band_count.clamp(1, 4);
    let low = min_hz.max(10.0);
    let high = max_hz.max(low + 10.0);
    if count == 1 || high - low < 600.0 {
        out.push((low, high));
        return out;
    }

    let log_low = low.ln();
    let log_high = high.ln();
    let step = (log_high - log_low) / count as f32;
    for idx in 0..count {
        let band_lo = (log_low + step * idx as f32).exp();
        let band_hi = if idx + 1 == count {
            high
        } else {
            (log_low + step * (idx + 1) as f32).exp()
        };
        out.push((band_lo, band_hi));
    }
    out
}

/// Symmetric Hann window: divides by `size-1` instead of `size`.
///
/// This is the correct variant for windowing time-domain signals before
/// GCC-PHAT cross-correlation, where the first and last samples should
/// taper to zero. It differs from the periodic Hann in `feature_extraction.rs`,
/// which divides by `size` for STFT analysis.
fn hann_window(size: usize) -> Vec<f32> {
    let n_minus_1 = (size.max(1) - 1).max(1) as f32;
    (0..size)
        .map(|i| 0.5 * (1.0 - (2.0 * std::f32::consts::PI * i as f32 / n_minus_1).cos()))
        .collect()
}

// sample_linear is shared via crate::sample_linear (consolidated from duplicate).
use crate::sample_linear;

#[inline]
pub fn normalize_angle_deg(deg: f32) -> f32 {
    if !deg.is_finite() {
        return 0.0;
    }
    // Use rem_euclid for O(1) modular reduction — the previous while-loop
    // could hang indefinitely on extreme-but-finite inputs (e.g. 1e30).
    ((deg + 180.0).rem_euclid(360.0)) - 180.0
}

#[inline]
fn angle_distance_deg(a: f32, b: f32) -> f32 {
    normalize_angle_deg(a - b).abs()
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
    if matches!(sector, DoaSector::Front) && out.last().copied().unwrap_or(f32::NEG_INFINITY) < 90.0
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

fn geometry_for_preset(
    preset: MicPreset,
    channels: usize,
    linear2_spacing_m: f32,
) -> Vec<MicPosition> {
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
        add_delayed_channel_to_beam, build_angle_grid_deg, build_angle_grid_deg_for_sector,
        build_pair_meta_sorted, build_ranked_doa_candidates, build_residual_observed_pairs,
        collect_beam_scan_candidates, default_geometry, estimate_doa_from_lags,
        estimate_doa_two_stage, estimate_pairwise_lags_into,
        estimate_ranked_doa_candidates_from_observed, interpolated_lag_from_neighbors,
        linear2_geometry, normalize_angle_deg, refresh_estimate_from_candidates, sample_linear,
        stabilize_estimate_candidates, uma16_geometry, uma16_geometry_mirrored, BeamScanSample,
        DoaCandidate, DoaEstimate, DoaSector, GccPhatWorkspace, PairLag, RefinedDoaCandidate,
        SpatialDoaConfig, SpatialFilterScaffold, TdoaLagMode, TrackedDoaCandidate,
        DOA_TRACK_REPLACED_SOURCE_HOLD_MAX_MISSES, GCC_PHAT_FFT_LEN,
    };
    use smallvec::{smallvec, SmallVec};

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

    fn mixed_pair_lags_for_residual_recovery(
        mic_positions: &[super::MicPosition],
        sample_rate: u32,
        sound_speed: f32,
    ) -> Vec<PairLag> {
        let primary = synthetic_pair_lags(mic_positions, sample_rate, sound_speed, 90.0);
        let secondary = synthetic_pair_lags(mic_positions, sample_rate, sound_speed, 130.0);
        let minority = synthetic_pair_lags(mic_positions, sample_rate, sound_speed, 165.0);

        let mut observed = primary;
        for (idx, lag) in observed.iter_mut().enumerate() {
            if idx % 4 == 0 {
                *lag = minority[idx];
                lag.best_corr = 0.60;
                lag.second_corr = 0.42;
                lag.peak_margin = 0.08;
                lag.weight = lag.distance_weight
                    * super::pair_quality_raw(lag.best_corr, lag.peak_margin)
                    * 0.80;
            } else if idx % 3 == 0 {
                *lag = secondary[idx];
                lag.best_corr = 0.79;
                lag.second_corr = 0.41;
                lag.peak_margin = 0.23;
                lag.weight =
                    lag.distance_weight * super::pair_quality_raw(lag.best_corr, lag.peak_margin);
            } else {
                lag.best_corr = 0.86;
                lag.second_corr = 0.39;
                lag.peak_margin = 0.30;
                lag.weight =
                    lag.distance_weight * super::pair_quality_raw(lag.best_corr, lag.peak_margin);
            }
        }

        observed
    }

    fn test_candidate(
        angle_deg: f32,
        confidence: f32,
        best_err: f32,
        valid_pairs: usize,
    ) -> DoaCandidate {
        DoaCandidate {
            angle_deg,
            geometry_deg: angle_deg,
            confidence,
            beam_score: 0.0,
            best_err,
            second_err: best_err + 0.10,
            valid_pairs,
        }
    }

    fn add_multitone_burst(dst: &mut [f32], start: usize, amp: f32, sample_rate: u32) {
        let burst_len = 640usize;
        let fs = sample_rate as f32;
        let last = burst_len.saturating_sub(1).max(1) as f32;
        for n in 0..burst_len {
            let idx = start + n;
            if idx >= dst.len() {
                break;
            }
            let t = n as f32 / fs;
            let env = 0.5 * (1.0 - (2.0 * std::f32::consts::PI * n as f32 / last).cos());
            let sample = (2.0 * std::f32::consts::PI * 420.0 * t).sin()
                + 0.8 * (2.0 * std::f32::consts::PI * 1330.0 * t).sin()
                + 0.6 * (2.0 * std::f32::consts::PI * 2410.0 * t).sin();
            dst[idx] += amp * env * sample;
        }
    }

    fn add_geometry_aligned_burst(
        channels: &mut [Vec<f32>],
        mic_positions: &[super::MicPosition],
        sample_rate: u32,
        sound_speed: f32,
        angle_gt: f32,
        start: usize,
        amp: f32,
    ) {
        let rad = angle_gt.to_radians();
        let dir_x = rad.cos();
        let dir_y = rad.sin();
        let fs = sample_rate as f32;

        let delays = mic_positions
            .iter()
            .map(|pos| -(pos.x_m * dir_x + pos.y_m * dir_y) * fs / sound_speed)
            .collect::<Vec<_>>();
        let min_delay = delays.iter().copied().fold(f32::INFINITY, f32::min);

        for (channel, delay_samples) in channels.iter_mut().zip(delays.iter()) {
            let start_offset = (*delay_samples - min_delay).round().max(0.0) as usize;
            add_multitone_burst(channel, start + start_offset, amp, sample_rate);
        }
    }

    #[test]
    fn angle_normalization_is_stable() {
        assert!((normalize_angle_deg(190.0) + 170.0).abs() < 1e-5);
        assert!((normalize_angle_deg(-220.0) - 140.0).abs() < 1e-5);
        // Critical: NaN and Infinity must not cause infinite loops (#28).
        assert_eq!(normalize_angle_deg(f32::NAN), 0.0);
        assert_eq!(normalize_angle_deg(f32::INFINITY), 0.0);
        assert_eq!(normalize_angle_deg(f32::NEG_INFINITY), 0.0);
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
    fn delayed_channel_accumulation_matches_linear_sampler() {
        let channel = [0.0f32, 3.0, 7.0, 9.0, 12.0];
        for delay in [-2.25, -0.5, 0.0, 0.25, 1.75, 4.0, 8.5] {
            let mut got = [1.0f32; 8];
            let mut expected = [1.0f32; 8];
            add_delayed_channel_to_beam(&mut got, &channel, delay);
            for (n, out) in expected.iter_mut().enumerate() {
                *out += sample_linear(&channel, n as f32 + delay);
            }
            for (a, b) in got.iter().zip(expected.iter()) {
                assert!((a - b).abs() < 1e-6, "delay={delay} got={a} expected={b}");
            }
        }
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
    fn process_multichannel_returns_none_for_zero_channels() {
        let mut spatial = SpatialFilterScaffold::from_channels(3, 16_000, 4);
        let channels: Vec<&[f32]> = Vec::new();
        let mut seen = 0usize;

        let doa = spatial.process_multichannel(&channels, |_beam_id, _doa, _beam| {
            seen += 1;
        });

        assert!(doa.is_none());
        assert_eq!(seen, 0);
    }

    #[test]
    fn process_multichannel_uses_mono_fallback_for_single_channel() {
        let mut spatial = SpatialFilterScaffold::from_channels(3, 16_000, 1);
        let mono = vec![0.25f32; 1024];
        let channels: Vec<&[f32]> = vec![&mono];
        let mut seen = 0usize;

        let doa = spatial.process_multichannel(&channels, |_beam_id, doa, beam| {
            assert!(doa.is_none());
            assert_eq!(beam, mono.as_slice());
            seen += 1;
        });

        assert!(doa.is_none());
        assert_eq!(
            seen, 1,
            "single-channel path should delegate to mono processing once"
        );
    }

    #[test]
    fn process_multichannel_returns_none_for_empty_frames() {
        let mut spatial = SpatialFilterScaffold::from_channels(3, 16_000, 4);
        let a = vec![0.0f32; 0];
        let b = vec![0.0f32; 0];
        let c = vec![0.0f32; 0];
        let d = vec![0.0f32; 0];
        let channels: Vec<&[f32]> = vec![&a, &b, &c, &d];
        let mut seen = 0usize;

        let doa = spatial.process_multichannel(&channels, |_beam_id, _doa, _beam| {
            seen += 1;
        });

        assert!(doa.is_none());
        assert_eq!(seen, 0);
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
            SpatialDoaConfig::default().robust_err_scale_samples,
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
                SpatialDoaConfig::default().robust_err_scale_samples,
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
                SpatialDoaConfig::default().robust_err_scale_samples,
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
            SpatialDoaConfig::default().robust_err_scale_samples,
        );
        let est_mirrored = estimate_doa_from_lags(
            sample_rate,
            sound_speed,
            &uma16_geometry_mirrored(),
            &mut delays,
            &angle_grid,
            &observed,
            SpatialDoaConfig::default().robust_err_scale_samples,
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
            let delay_sec = -(pos.x_m * dir_x + pos.y_m * dir_y) / sound_speed;
            for (n, sample) in channels[idx].iter_mut().enumerate().take(len) {
                let t = n as f32 / fs - delay_sec;
                *sample = (2.0 * std::f32::consts::PI * freq_hz * t).sin();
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

    #[test]
    fn gcc_phat_pair_estimator_recovers_direct_lag_with_echo() {
        let sample_rate = 16_000u32;
        let len = super::GCC_PHAT_FFT_LEN;
        let mut ch0 = vec![0.0f32; len];
        let mut ch1 = vec![0.0f32; len];

        for base in (700..len.saturating_sub(1800)).step_by(4096) {
            add_multitone_burst(&mut ch0, base, 1.0, sample_rate);
            add_multitone_burst(&mut ch1, base + 4, 1.0, sample_rate);
            add_multitone_burst(&mut ch0, base + 900, 0.35, sample_rate);
            add_multitone_burst(&mut ch1, base + 898, 0.35, sample_rate);
        }

        for n in 0..len {
            let t = n as f32 / sample_rate as f32;
            let hum = 0.08 * (2.0 * std::f32::consts::PI * 85.0 * t).sin();
            ch0[n] += hum;
            ch1[n] += hum;
        }

        let channels: Vec<&[f32]> = vec![&ch0, &ch1];
        let mut gcc = GccPhatWorkspace::new(super::GCC_PHAT_FFT_LEN);
        gcc.prepare_channel_spectra(&channels, 2);
        let lag = gcc.estimate_lag(0, 1, sample_rate, 250.0, 6000.0, 12);

        assert!(
            (lag.lag_samples + 4.0).abs() <= 1.0,
            "expected direct lag near -4 samples, got {}",
            lag.lag_samples
        );
        assert!(lag.best_corr > 0.03, "expected usable gcc-phat peak");
    }

    #[test]
    fn lag_interpolation_returns_fractional_peak_when_neighbors_are_asymmetric() {
        let lag = interpolated_lag_from_neighbors(7, 1.0, Some(0.72), Some(0.88), 0.05);
        assert!(
            lag > 7.0 && lag < 7.5,
            "expected interpolation to nudge toward the stronger right neighbor, got {lag}"
        );

        let flat = interpolated_lag_from_neighbors(7, 1.0, Some(0.98), Some(0.99), 0.05);
        assert_eq!(flat, 7.0);
    }

    #[test]
    fn xcorr_multichannel_path_estimates_doa_even_when_band_voting_is_configured() {
        let sample_rate = 16_000u32;
        let sound_speed = 343.0f32;
        let angle_gt = 28.0f32;
        let mic_positions = default_geometry(4);
        let mut channels = vec![vec![0.0f32; 4096]; mic_positions.len()];

        add_geometry_aligned_burst(
            &mut channels,
            &mic_positions,
            sample_rate,
            sound_speed,
            angle_gt,
            1200,
            1.0,
        );
        add_geometry_aligned_burst(
            &mut channels,
            &mic_positions,
            sample_rate,
            sound_speed,
            angle_gt,
            2200,
            0.55,
        );

        let views: Vec<&[f32]> = channels.iter().map(Vec::as_slice).collect();
        let mut spatial = SpatialFilterScaffold::with_geometry_and_doa_config(
            1,
            sample_rate,
            mic_positions,
            DoaSector::Front,
            SpatialDoaConfig {
                lag_mode: TdoaLagMode::XCorr,
                band_voting_enabled: true,
                band_count: 4,
                ..SpatialDoaConfig::default()
            },
        );

        let est = spatial
            .process_multichannel(&views, |_beam_id, _doa, _beam| {})
            .expect("xcorr path should still yield an estimate");

        assert!(
            angle_diff_deg(est.raw_deg, angle_gt) <= 12.0,
            "xcorr estimate {} too far from ground truth {angle_gt}",
            est.raw_deg
        );
        assert!(
            est.valid_pairs >= 4,
            "xcorr path should recover usable pair support, got {}",
            est.valid_pairs
        );
        assert!(
            est.confidence > 0.0,
            "xcorr estimate should not be fully suppressed"
        );
    }

    #[test]
    fn synthetic_small_room_scene_keeps_direct_path_doa() {
        let sample_rate = 16_000u32;
        let sound_speed = 343.0f32;
        let angle_gt = 24.0f32;
        let mic_positions = uma16_geometry();
        let direct = synthetic_pair_lags(&mic_positions, sample_rate, sound_speed, angle_gt);
        let reflection_a = synthetic_pair_lags(&mic_positions, sample_rate, sound_speed, -58.0);
        let reflection_b = synthetic_pair_lags(&mic_positions, sample_rate, sound_speed, 78.0);
        let mut observed = direct.clone();

        for (idx, lag) in observed.iter_mut().enumerate() {
            let mixed = 0.78 * direct[idx].lag_samples
                + 0.16 * reflection_a[idx].lag_samples
                + 0.06 * reflection_b[idx].lag_samples;
            let perturb = match idx % 7 {
                0 => 0.65,
                3 => -0.35,
                _ => 0.0,
            };
            lag.lag_samples = mixed + perturb;
            lag.best_corr = 0.78;
            lag.second_corr = 0.40;
            lag.peak_margin = 0.22;
            lag.weight =
                lag.distance_weight * super::pair_quality_raw(lag.best_corr, lag.peak_margin);
        }

        for lag in observed.iter_mut().step_by(8).take(4) {
            lag.lag_samples += 2.8;
            lag.best_corr = 0.58;
            lag.second_corr = 0.48;
            lag.peak_margin = 0.10;
            lag.weight =
                lag.distance_weight * super::pair_quality_raw(lag.best_corr, lag.peak_margin);
        }

        let mut doa_delay_samples = Vec::new();
        let est = estimate_doa_two_stage(
            sample_rate,
            sound_speed,
            DoaSector::Full,
            &mic_positions,
            &mut doa_delay_samples,
            &build_angle_grid_deg_for_sector(8.0, DoaSector::Full),
            &observed,
            SpatialDoaConfig {
                lag_mode: TdoaLagMode::GccPhat,
                gcc_phat_min_hz: 350.0,
                gcc_phat_max_hz: 3200.0,
                robust_err_scale_samples: 0.65,
                pair_inlier_threshold_samples: 0.90,
                band_voting_enabled: true,
                band_count: 3,
                ..SpatialDoaConfig::default()
            },
        );

        assert!(
            angle_diff_deg(est.raw_deg, angle_gt) <= 12.0,
            "synthetic room estimate {} too far from ground truth {angle_gt}",
            est.raw_deg
        );
        assert!(
            est.confidence >= 0.09,
            "expected usable confidence in synthetic room scene, got {}",
            est.confidence
        );
    }

    #[test]
    fn doa_two_stage_rejects_inconsistent_pair_outliers() {
        let sample_rate = 16_000u32;
        let sound_speed = 343.0f32;
        let angle_gt = 32.0f32;
        let mic_positions = uma16_geometry();
        let mut observed = synthetic_pair_lags(&mic_positions, sample_rate, sound_speed, angle_gt);
        let original_pairs = observed.len();

        for lag in observed.iter_mut().step_by(3).take(18) {
            lag.lag_samples += 5.0;
            lag.best_corr = 0.92;
            lag.second_corr = 0.40;
            lag.peak_margin = 0.52;
            lag.weight =
                lag.distance_weight * super::pair_quality_raw(lag.best_corr, lag.peak_margin);
        }

        let mut doa_delay_samples = Vec::new();
        let est = estimate_doa_two_stage(
            sample_rate,
            sound_speed,
            DoaSector::Front,
            &mic_positions,
            &mut doa_delay_samples,
            &build_angle_grid_deg_for_sector(8.0, DoaSector::Front),
            &observed,
            SpatialDoaConfig {
                lag_mode: TdoaLagMode::GccPhat,
                ..SpatialDoaConfig::default()
            },
        );

        assert!(
            angle_diff_deg(est.raw_deg, angle_gt) <= 8.0,
            "estimated angle {} too far from ground truth {angle_gt}",
            est.raw_deg
        );
        assert!(
            est.valid_pairs < original_pairs,
            "expected inlier refinement to drop some inconsistent pairs"
        );
        assert!(
            est.confidence > 0.15,
            "expected inlier refinement to preserve a usable confidence, got {}",
            est.confidence
        );
    }

    #[test]
    fn pair_meta_ordering_uses_geometry_weighted_baseline_value() {
        let pairs = build_pair_meta_sorted(&uma16_geometry_mirrored());
        assert!(!pairs.is_empty());
        let first_score = pairs[0].weight * pairs[0].geometry_weight;
        for pair in pairs.iter().skip(1).take(39) {
            let score = pair.weight * pair.geometry_weight;
            assert!(
                first_score >= score - 1e-6,
                "first pair should have the highest geometry-weighted selection score"
            );
        }
    }

    #[test]
    fn uma16_pair_lag_extraction_retains_vertical_pairs() {
        let sample_rate = 48_000u32;
        let mic_positions = uma16_geometry();
        let pair_meta = build_pair_meta_sorted(&mic_positions);
        let mut channels = vec![vec![0.0f32; 4096]; mic_positions.len()];
        let center = 2048usize;
        for (idx, channel) in channels.iter_mut().enumerate() {
            channel[center + (idx % 7)] = 1.0;
        }
        let channel_views: Vec<&[f32]> = channels.iter().map(Vec::as_slice).collect();
        let mut out = Vec::new();
        let mut gcc = GccPhatWorkspace::new(GCC_PHAT_FFT_LEN);
        let config = SpatialDoaConfig {
            lag_mode: TdoaLagMode::XCorr,
            ..SpatialDoaConfig::default()
        };
        estimate_pairwise_lags_into(
            &mut out,
            &channel_views,
            channel_views.len(),
            32,
            sample_rate,
            &pair_meta,
            config,
            &mut gcc,
            false,
            None,
        );

        assert!(
            out.len() > 40,
            "expected clean UMA-16 lag extraction to retain more than the old 40-pair cap, got {}",
            out.len()
        );
        assert!(
            out.iter().any(|lag| {
                let a = mic_positions[lag.i];
                let b = mic_positions[lag.j];
                (a.y_m - b.y_m).abs() > (a.x_m - b.x_m).abs() * 1.5
            }),
            "expected retained UMA-16 lag observations to include vertical baselines"
        );
    }

    #[test]
    fn residual_pass_recovers_minority_source_from_mixed_pairs() {
        let sample_rate = 16_000u32;
        let sound_speed = 343.0f32;
        let mic_positions = uma16_geometry_mirrored();
        let observed =
            mixed_pair_lags_for_residual_recovery(&mic_positions, sample_rate, sound_speed);
        let support_candidates = smallvec![
            test_candidate(90.0, 0.22, 0.10, 40),
            test_candidate(130.0, 0.14, 0.11, 18),
        ];
        let mut doa_delay_samples = Vec::new();
        let residual_observed = build_residual_observed_pairs(
            &observed,
            &support_candidates,
            sample_rate,
            sound_speed,
            &mic_positions,
            &mut doa_delay_samples,
            0.90,
        );
        assert!(
            residual_observed.len() < observed.len(),
            "residual pass should remove support-consistent pairs"
        );

        let Some((_coarse_angle, residual_candidates)) =
            estimate_ranked_doa_candidates_from_observed(
                sample_rate,
                sound_speed,
                DoaSector::Full,
                &mic_positions,
                &mut doa_delay_samples,
                &build_angle_grid_deg_for_sector(8.0, DoaSector::Full),
                &residual_observed,
                SpatialDoaConfig {
                    lag_mode: TdoaLagMode::GccPhat,
                    gcc_phat_min_hz: 350.0,
                    gcc_phat_max_hz: 3200.0,
                    robust_err_scale_samples: 0.65,
                    pair_inlier_threshold_samples: 0.90,
                    band_voting_enabled: false,
                    band_count: 1,
                    ..SpatialDoaConfig::default()
                },
            )
        else {
            panic!("expected residual candidate search to produce a result");
        };

        assert!(
            residual_candidates
                .iter()
                .any(|candidate| angle_diff_deg(candidate.angle_deg, 165.0) <= 12.0),
            "expected the residual pass to recover the minority 165-degree source"
        );
    }

    #[test]
    fn beam_scan_refines_empty_estimate_from_delay_and_sum_power() {
        let sample_rate = 16_000u32;
        let sound_speed = 343.0f32;
        let angle_gt = 10.0f32;
        let mic_positions = default_geometry(4);
        let mut channels = vec![vec![0.0f32; 4096]; mic_positions.len()];

        add_geometry_aligned_burst(
            &mut channels,
            &mic_positions,
            sample_rate,
            sound_speed,
            angle_gt,
            1200,
            1.0,
        );

        let views: Vec<&[f32]> = channels.iter().map(Vec::as_slice).collect();
        let mut doa_delay_samples = Vec::new();
        let scan = super::estimate_doa_from_beam_scan(
            sample_rate,
            sound_speed,
            DoaSector::Front,
            &mic_positions,
            &mut doa_delay_samples,
            &[],
            SpatialDoaConfig::default().pair_inlier_threshold_samples,
            &views,
            views.len(),
            4096,
            5.0,
        )
        .expect("beam scan should find a candidate");
        let mut estimate = DoaEstimate::invalid(0.0);
        super::merge_scan_candidates_into_estimate(&mut estimate, scan);

        assert!(
            angle_diff_deg(estimate.raw_deg, angle_gt) <= 15.0,
            "beam scan estimate {} too far from ground truth {angle_gt}",
            estimate.raw_deg
        );
        assert!(estimate.confidence > 0.0);
        assert_eq!(estimate.candidates.len(), 1);
    }

    #[test]
    fn beam_scan_collects_distinct_multi_source_peaks() {
        let sample_rate = 16_000u32;
        let sound_speed = 343.0f32;
        let mic_positions = uma16_geometry_mirrored();
        let mut channels = vec![vec![0.0f32; 4096]; mic_positions.len()];

        add_geometry_aligned_burst(
            &mut channels,
            &mic_positions,
            sample_rate,
            sound_speed,
            90.0,
            900,
            1.0,
        );
        add_geometry_aligned_burst(
            &mut channels,
            &mic_positions,
            sample_rate,
            sound_speed,
            180.0,
            2400,
            0.9,
        );

        let views: Vec<&[f32]> = channels.iter().map(Vec::as_slice).collect();
        let mut doa_delay_samples = Vec::new();
        let scan = super::estimate_doa_from_beam_scan(
            sample_rate,
            sound_speed,
            DoaSector::Full,
            &mic_positions,
            &mut doa_delay_samples,
            &[],
            SpatialDoaConfig::default().pair_inlier_threshold_samples,
            &views,
            views.len(),
            4096,
            5.0,
        )
        .expect("beam scan should find multiple peaks");
        assert!(scan.len() >= 2, "expected multiple beam-scan peaks");

        let mut estimate = DoaEstimate::invalid(0.0);
        super::merge_scan_candidates_into_estimate(&mut estimate, scan);
        assert!(estimate.candidates.len() >= 2);
    }

    #[test]
    fn beam_scan_ranking_prefers_pair_coherent_peak_over_power_only_lobe() {
        let samples = vec![
            BeamScanSample {
                angle_deg: 0.0,
                power: 1.20,
                pair_coherence: 0.10,
                score: 1.20 * (0.35 + 0.65 * 0.10),
            },
            BeamScanSample {
                angle_deg: 40.0,
                power: 1.00,
                pair_coherence: 0.95,
                score: 1.00 * (0.35 + 0.65 * 0.95),
            },
            BeamScanSample {
                angle_deg: 80.0,
                power: 0.60,
                pair_coherence: 0.40,
                score: 0.60 * (0.35 + 0.65 * 0.40),
            },
        ];
        let candidates = collect_beam_scan_candidates(
            &samples,
            Some(1),
            samples[1].score,
            samples[0].score,
            DoaSector::Full,
        );
        assert_eq!(candidates[0].angle_deg, 40.0);
        assert!(candidates[0].pair_coherence > 0.90);
    }

    #[test]
    fn beam_scan_is_opt_in_for_multichannel_path() {
        let sample_rate = 16_000u32;
        let sound_speed = 343.0f32;
        let angle_gt = 10.0f32;
        let mic_positions = default_geometry(4);
        let mut channels = vec![vec![0.0f32; 4096]; mic_positions.len()];

        add_geometry_aligned_burst(
            &mut channels,
            &mic_positions,
            sample_rate,
            sound_speed,
            angle_gt,
            1200,
            1.0,
        );

        let views: Vec<&[f32]> = channels.iter().map(Vec::as_slice).collect();
        let mut spatial = SpatialFilterScaffold::with_geometry_and_doa_config(
            1,
            sample_rate,
            mic_positions,
            DoaSector::Front,
            SpatialDoaConfig {
                beam_scan_enabled: true,
                beam_scan_step_deg: 5.0,
                ..SpatialDoaConfig::default()
            },
        );

        let est = spatial
            .process_multichannel(&views, |_beam_id, _doa, _beam| {})
            .expect("beam-scan path should yield an estimate");

        assert!(!est.candidates.is_empty());
    }

    #[test]
    fn ranked_candidates_keep_top_three_distinct_local_maxima() {
        let refined = smallvec![
            RefinedDoaCandidate {
                angle_deg: 12.0,
                geometry_deg: 12.0,
                confidence: 0.72,
                best_err: 0.11,
                second_err: 0.20,
                valid_pairs: 12,
            },
            RefinedDoaCandidate {
                angle_deg: 88.0,
                geometry_deg: 88.0,
                confidence: 0.61,
                best_err: 0.13,
                second_err: 0.21,
                valid_pairs: 11,
            },
            RefinedDoaCandidate {
                angle_deg: -76.0,
                geometry_deg: -76.0,
                confidence: 0.46,
                best_err: 0.15,
                second_err: 0.24,
                valid_pairs: 10,
            },
        ];

        let candidates = build_ranked_doa_candidates(&refined);
        assert_eq!(candidates.len(), 3);
        assert!((candidates[0].angle_deg - 12.0).abs() < 1e-6);
        assert!((candidates[1].angle_deg - 88.0).abs() < 1e-6);
        assert!((candidates[2].angle_deg + 76.0).abs() < 1e-6);
    }

    #[test]
    fn ranked_candidates_prune_close_angles_inside_min_separation() {
        let refined = smallvec![
            RefinedDoaCandidate {
                angle_deg: 15.0,
                geometry_deg: 15.0,
                confidence: 0.70,
                best_err: 0.10,
                second_err: 0.20,
                valid_pairs: 12,
            },
            RefinedDoaCandidate {
                angle_deg: 32.0,
                geometry_deg: 32.0,
                confidence: 0.65,
                best_err: 0.11,
                second_err: 0.21,
                valid_pairs: 12,
            },
            RefinedDoaCandidate {
                angle_deg: 90.0,
                geometry_deg: 90.0,
                confidence: 0.58,
                best_err: 0.14,
                second_err: 0.23,
                valid_pairs: 11,
            },
        ];

        let candidates = build_ranked_doa_candidates(&refined);
        assert_eq!(candidates.len(), 2);
        assert!((candidates[0].angle_deg - 15.0).abs() < 1e-6);
        assert!((candidates[1].angle_deg - 90.0).abs() < 1e-6);
    }

    #[test]
    fn ranked_candidates_keep_true_secondary_near_broad_intermediate_peak() {
        let refined = smallvec![
            RefinedDoaCandidate {
                angle_deg: 101.0,
                geometry_deg: 101.0,
                confidence: 0.70,
                best_err: 0.10,
                second_err: 0.18,
                valid_pairs: 12,
            },
            RefinedDoaCandidate {
                angle_deg: 153.0,
                geometry_deg: 153.0,
                confidence: 0.64,
                best_err: 0.11,
                second_err: 0.19,
                valid_pairs: 11,
            },
            RefinedDoaCandidate {
                angle_deg: 176.0,
                geometry_deg: 176.0,
                confidence: 0.60,
                best_err: 0.12,
                second_err: 0.20,
                valid_pairs: 11,
            },
        ];

        let candidates = build_ranked_doa_candidates(&refined);
        assert_eq!(candidates.len(), 3);
        assert!(candidates
            .iter()
            .any(|candidate| angle_diff_deg(candidate.angle_deg, 176.0) <= 1.0));
    }

    #[test]
    fn ranked_candidates_suppress_weak_later_peaks() {
        // With primary confidence 0.80, secondary gate = max(0.80 * 0.15, 0.00005) = 0.12.
        // Candidate at 0.10 (below 0.12) should be suppressed.
        // Candidate at 0.33 (above 0.12) should survive.
        let refined = smallvec![
            RefinedDoaCandidate {
                angle_deg: 0.0,
                geometry_deg: 0.0,
                confidence: 0.80,
                best_err: 0.10,
                second_err: 0.18,
                valid_pairs: 12,
            },
            RefinedDoaCandidate {
                angle_deg: 70.0,
                geometry_deg: 70.0,
                confidence: 0.10,
                best_err: 0.14,
                second_err: 0.25,
                valid_pairs: 10,
            },
            RefinedDoaCandidate {
                angle_deg: -75.0,
                geometry_deg: -75.0,
                confidence: 0.33,
                best_err: 0.13,
                second_err: 0.24,
                valid_pairs: 10,
            },
        ];

        let candidates = build_ranked_doa_candidates(&refined);
        assert_eq!(candidates.len(), 2);
        assert!((candidates[0].angle_deg - 0.0).abs() < 1e-6);
        assert!((candidates[1].angle_deg + 75.0).abs() < 1e-6);
    }

    #[test]
    fn ranked_candidates_keep_secondary_at_speech_level_confidence() {
        // Typical speech GCC-PHAT in synthetic tests produces primary confidence
        // ~0.10-0.15 and secondary confidence ~0.04-0.06. The secondary must
        // survive the relative gate.
        let refined = smallvec![
            RefinedDoaCandidate {
                angle_deg: 30.0,
                geometry_deg: 30.0,
                confidence: 0.12,
                best_err: 0.12,
                second_err: 0.20,
                valid_pairs: 8,
            },
            RefinedDoaCandidate {
                angle_deg: -55.0,
                geometry_deg: -55.0,
                confidence: 0.05,
                best_err: 0.15,
                second_err: 0.22,
                valid_pairs: 6,
            },
        ];

        let candidates = build_ranked_doa_candidates(&refined);
        assert_eq!(
            candidates.len(),
            2,
            "secondary with speech-level confidence 0.05 should survive the gate"
        );
        assert!((candidates[0].angle_deg - 30.0).abs() < 1e-6);
        assert!((candidates[1].angle_deg + 55.0).abs() < 1e-6);
    }

    #[test]
    fn ranked_candidates_keep_secondary_at_orangepi_live_confidence_scale() {
        // Live UMA-16 / Orange Pi frames commonly produce accepted primary
        // confidence below 0.02, so the secondary gate must stay relative to
        // the primary instead of using the old synthetic-only 0.03 floor.
        let refined = smallvec![
            RefinedDoaCandidate {
                angle_deg: -174.0,
                geometry_deg: -174.0,
                confidence: 0.0040,
                best_err: 1.74,
                second_err: 2.30,
                valid_pairs: 40,
            },
            RefinedDoaCandidate {
                angle_deg: 66.0,
                geometry_deg: 66.0,
                confidence: 0.0010,
                best_err: 2.10,
                second_err: 2.80,
                valid_pairs: 22,
            },
            RefinedDoaCandidate {
                angle_deg: -18.0,
                geometry_deg: -18.0,
                confidence: 0.0007,
                best_err: 2.20,
                second_err: 2.90,
                valid_pairs: 18,
            },
        ];

        let candidates = build_ranked_doa_candidates(&refined);
        assert_eq!(
            candidates.len(),
            3,
            "low-confidence live-scale secondaries should remain available for multi-source beam steering"
        );
        assert!((candidates[0].angle_deg + 174.0).abs() < 1e-6);
        assert!((candidates[1].angle_deg - 66.0).abs() < 1e-6);
        assert!((candidates[2].angle_deg + 18.0).abs() < 1e-6);
    }

    #[test]
    fn tdoa_peak_consistency_rewards_sharp_peaks() {
        let sharp = super::tdoa_peak_consistency_score(0.42, 0.11, 0.20);
        let broad = super::tdoa_peak_consistency_score(0.42, 0.38, 0.01);
        assert!(
            sharp > broad,
            "sharp peak should score higher than broad/ambiguous peak"
        );
    }

    #[test]
    fn reflection_broad_peak_penalty_downweights_broad_reflective_mix() {
        let make_lag = |best_corr: f32, second_corr: f32, peak_margin: f32| PairLag {
            i: 0,
            j: 1,
            lag_samples: 0.0,
            distance_weight: 1.0,
            weight: 1.0,
            best_corr,
            second_corr,
            peak_margin,
        };
        let clean = vec![
            make_lag(0.40, 0.10, 0.22),
            make_lag(0.38, 0.09, 0.19),
            make_lag(0.36, 0.08, 0.18),
        ];
        let broad = vec![
            make_lag(0.40, 0.36, 0.01),
            make_lag(0.38, 0.35, 0.01),
            make_lag(0.36, 0.33, 0.01),
        ];
        let clean_penalty = super::reflection_broad_peak_penalty(&clean);
        let broad_penalty = super::reflection_broad_peak_penalty(&broad);
        assert!(
            clean_penalty > broad_penalty,
            "broad/reflective peaks should get stronger penalty"
        );
    }

    #[test]
    fn geometry_pair_weight_prefers_cross_center_horizontal_pairs() {
        let cross = super::geometry_pair_weight(
            super::MicPosition {
                x_m: -0.063,
                y_m: 0.021,
            },
            super::MicPosition {
                x_m: 0.063,
                y_m: 0.021,
            },
            0.126,
        );
        let vertical = super::geometry_pair_weight(
            super::MicPosition {
                x_m: -0.021,
                y_m: -0.063,
            },
            super::MicPosition {
                x_m: -0.021,
                y_m: 0.063,
            },
            0.126,
        );
        assert!(
            cross > vertical,
            "cross-center horizontal baseline should carry higher geometry weight"
        );
    }

    #[test]
    fn tracked_candidates_hold_a_briefly_missing_secondary_source() {
        let mut tracks = SmallVec::<[TrackedDoaCandidate; 4]>::new();

        let initial = smallvec![
            test_candidate(18.0, 0.16, 0.11, 12),
            test_candidate(84.0, 0.05, 0.16, 7),
        ];
        let tracked_initial = stabilize_estimate_candidates(&initial, &mut tracks);
        assert_eq!(tracked_initial.len(), 2);
        assert_eq!(tracks.len(), 2);

        let next = smallvec![test_candidate(21.0, 0.17, 0.10, 12)];
        let tracked_next = stabilize_estimate_candidates(&next, &mut tracks);
        assert_eq!(tracked_next.len(), 2);

        let held_secondary = tracked_next
            .iter()
            .find(|candidate| angle_diff_deg(candidate.angle_deg, 84.0) <= 6.0)
            .expect("expected prior secondary source to persist for one missing frame");
        assert!(
            held_secondary.confidence >= 0.03,
            "held secondary should stay above multi-source visibility floor, got {}",
            held_secondary.confidence
        );
        assert_eq!(held_secondary.valid_pairs, 0);
    }

    #[test]
    fn tracked_candidates_keep_multi_source_candidate_visible_after_becoming_primary() {
        let mut tracks = SmallVec::<[TrackedDoaCandidate; 4]>::new();

        let seeded = stabilize_estimate_candidates(
            &smallvec![
                test_candidate(178.0, 0.18, 0.11, 12),
                test_candidate(96.0, 0.16, 0.09, 11),
            ],
            &mut tracks,
        );
        assert_eq!(seeded.len(), 2);
        assert!(
            angle_diff_deg(seeded[0].angle_deg, 178.0) <= 3.0,
            "expected the weak 178-degree source to start as the primary output"
        );
        assert!(
            angle_diff_deg(seeded[1].angle_deg, 96.0) <= 3.0,
            "expected the 96-degree source to start as the secondary output"
        );

        for frame in [
            smallvec![
                test_candidate(96.0, 0.22, 0.09, 12),
                test_candidate(134.0, 0.14, 0.10, 11),
            ],
            smallvec![
                test_candidate(96.0, 0.21, 0.09, 12),
                test_candidate(128.0, 0.15, 0.10, 11),
            ],
            smallvec![
                test_candidate(96.0, 0.23, 0.09, 12),
                test_candidate(133.0, 0.14, 0.10, 11),
            ],
            smallvec![
                test_candidate(96.0, 0.22, 0.09, 12),
                test_candidate(129.0, 0.13, 0.10, 11),
            ],
        ] {
            let tracked = stabilize_estimate_candidates(&frame, &mut tracks);
            assert_eq!(tracked.len(), 3);
            assert!(
                angle_diff_deg(tracked[0].angle_deg, 96.0) <= 2.0,
                "fresh strong primary must stay first"
            );
            assert!(
                tracked
                    .iter()
                    .any(|candidate| angle_diff_deg(candidate.angle_deg, 178.0) <= 3.0),
                "expected weak 178-degree source to remain visible across noisy alternation"
            );
            assert!(
                angle_diff_deg(tracked[0].angle_deg, 178.0) > 3.0,
                "held 178-degree candidate must not become first while fresh candidates exist"
            );
        }
    }

    #[test]
    fn tracked_source_candidates_outrank_new_scan_lobes_after_primary_slot() {
        let mut tracks = SmallVec::<[TrackedDoaCandidate; 4]>::new();

        let _ = stabilize_estimate_candidates(
            &smallvec![
                test_candidate(100.0, 0.20, 0.09, 12),
                test_candidate(175.0, 0.16, 0.10, 10),
            ],
            &mut tracks,
        );

        let tracked = stabilize_estimate_candidates(
            &smallvec![
                test_candidate(100.0, 0.22, 0.09, 12),
                test_candidate(-100.0, 0.07, 0.08, 12),
                test_candidate(130.0, 0.06, 0.08, 12),
                test_candidate(-150.0, 0.06, 0.08, 12),
            ],
            &mut tracks,
        );

        assert!(
            angle_diff_deg(tracked[0].angle_deg, 100.0) <= 3.0,
            "fresh primary should stay first"
        );
        assert!(
            tracked
                .iter()
                .take(3)
                .any(|candidate| angle_diff_deg(candidate.angle_deg, 175.0) <= 3.0),
            "tracked 175-degree source should stay in the emitted source slots"
        );
    }

    #[test]
    fn tracked_source_candidates_survive_multiple_mid_lobe_misses() {
        let mut tracks = SmallVec::<[TrackedDoaCandidate; 4]>::new();

        let _ = stabilize_estimate_candidates(
            &smallvec![
                test_candidate(180.0, 0.19, 0.10, 12),
                test_candidate(92.0, 0.17, 0.09, 11),
            ],
            &mut tracks,
        );

        for frame in [
            smallvec![
                test_candidate(136.0, 0.16, 0.10, 12),
                test_candidate(91.0, 0.18, 0.09, 11),
            ],
            smallvec![
                test_candidate(141.0, 0.17, 0.10, 12),
                test_candidate(90.0, 0.18, 0.09, 11),
            ],
            smallvec![
                test_candidate(133.0, 0.16, 0.10, 12),
                test_candidate(94.0, 0.17, 0.09, 11),
            ],
            smallvec![
                test_candidate(139.0, 0.17, 0.10, 12),
                test_candidate(88.0, 0.18, 0.09, 11),
            ],
        ] {
            let tracked = stabilize_estimate_candidates(&frame, &mut tracks);
            assert!(
                tracked
                    .iter()
                    .any(|candidate| angle_diff_deg(candidate.angle_deg, 180.0) <= 3.0),
                "held 180-degree source should survive repeated mid-lobe misses"
            );
        }
    }

    #[test]
    fn held_source_candidates_do_not_lose_primary_to_fresh_mid_lobes() {
        let mut tracks = SmallVec::<[TrackedDoaCandidate; 4]>::new();

        let _ = stabilize_estimate_candidates(
            &smallvec![
                test_candidate(180.0, 0.20, 0.09, 12),
                test_candidate(132.0, 0.16, 0.10, 11),
            ],
            &mut tracks,
        );

        let tracked = stabilize_estimate_candidates(
            &smallvec![
                test_candidate(136.0, 0.15, 0.10, 12),
                test_candidate(142.0, 0.14, 0.10, 11),
                test_candidate(180.0, 0.03, 0.12, 10),
            ],
            &mut tracks,
        );

        assert!(
            angle_diff_deg(tracked[0].angle_deg, 180.0) <= 3.0,
            "established 180-degree source should stay primary instead of yielding to a fresher mid-lobe"
        );
        assert!(
            tracked
                .iter()
                .any(|candidate| angle_diff_deg(candidate.angle_deg, 180.0) <= 3.0),
            "established 180-degree source should remain visible in the emitted candidates"
        );
    }

    #[test]
    fn tracked_source_candidates_do_not_blend_onto_adjacent_lobes() {
        let mut tracks = SmallVec::<[TrackedDoaCandidate; 4]>::new();

        let _ = stabilize_estimate_candidates(
            &smallvec![
                test_candidate(90.0, 0.20, 0.09, 12),
                test_candidate(180.0, 0.18, 0.10, 10),
            ],
            &mut tracks,
        );

        let tracked = stabilize_estimate_candidates(
            &smallvec![
                test_candidate(90.0, 0.20, 0.09, 12),
                test_candidate(-150.0, 0.22, 0.08, 12),
            ],
            &mut tracks,
        );

        assert!(
            tracked
                .iter()
                .any(|candidate| angle_diff_deg(candidate.angle_deg, 180.0) <= 3.0),
            "established 180-degree source should not blend onto a nearby -150-degree lobe"
        );
    }

    #[test]
    fn tracked_source_candidates_resist_nearby_180_degree_lobe_pull() {
        let mut tracks = SmallVec::<[TrackedDoaCandidate; 4]>::new();

        let _ = stabilize_estimate_candidates(
            &smallvec![
                test_candidate(90.0, 0.20, 0.09, 12),
                test_candidate(180.0, 0.18, 0.10, 10),
            ],
            &mut tracks,
        );

        let tracked = stabilize_estimate_candidates(
            &smallvec![
                test_candidate(90.0, 0.20, 0.09, 12),
                test_candidate(-166.0, 0.24, 0.08, 12),
            ],
            &mut tracks,
        );

        assert!(
            tracked
                .iter()
                .any(|candidate| angle_diff_deg(candidate.angle_deg, 180.0) <= 3.0),
            "established 180-degree source should stay locked when a nearby -166-degree lobe appears"
        );
    }

    #[test]
    fn tracked_source_candidates_survive_candidate_dropout_frame() {
        let mut tracks = SmallVec::<[TrackedDoaCandidate; 4]>::new();

        let _ = stabilize_estimate_candidates(
            &smallvec![
                test_candidate(90.0, 0.20, 0.09, 12),
                test_candidate(180.0, 0.18, 0.10, 10),
            ],
            &mut tracks,
        );

        let tracked = stabilize_estimate_candidates(&SmallVec::new(), &mut tracks);
        assert!(
            tracked
                .iter()
                .any(|candidate| angle_diff_deg(candidate.angle_deg, 90.0) <= 3.0),
            "established 90-degree source should survive a no-candidate frame"
        );
        assert!(
            tracked
                .iter()
                .any(|candidate| angle_diff_deg(candidate.angle_deg, 180.0) <= 3.0),
            "established 180-degree source should survive a no-candidate frame"
        );
    }

    #[test]
    fn tracked_source_candidates_release_after_sustained_replacement_pressure() {
        let mut tracks = SmallVec::<[TrackedDoaCandidate; 4]>::new();

        let _ = stabilize_estimate_candidates(
            &smallvec![
                test_candidate(90.0, 0.20, 0.09, 12),
                test_candidate(180.0, 0.18, 0.10, 10),
            ],
            &mut tracks,
        );

        for _ in 0..DOA_TRACK_REPLACED_SOURCE_HOLD_MAX_MISSES {
            let tracked = stabilize_estimate_candidates(
                &smallvec![
                    test_candidate(35.0, 0.22, 0.09, 12),
                    test_candidate(-45.0, 0.21, 0.09, 12),
                ],
                &mut tracks,
            );
            assert!(
                tracked
                    .iter()
                    .any(|candidate| angle_diff_deg(candidate.angle_deg, 180.0) <= 3.0),
                "old 180-degree source should survive the short replacement grace window"
            );
        }

        let released = stabilize_estimate_candidates(
            &smallvec![
                test_candidate(35.0, 0.22, 0.09, 12),
                test_candidate(-45.0, 0.21, 0.09, 12),
            ],
            &mut tracks,
        );
        assert!(
            !released
                .iter()
                .any(|candidate| angle_diff_deg(candidate.angle_deg, 180.0) <= 3.0),
            "old source should drop after sustained incompatible fresh candidates"
        );
    }

    #[test]
    fn tracked_source_candidates_treat_large_jump_as_new_lobe() {
        let mut tracks = SmallVec::<[TrackedDoaCandidate; 4]>::new();

        let _ = stabilize_estimate_candidates(
            &smallvec![
                test_candidate(90.0, 0.20, 0.09, 12),
                test_candidate(180.0, 0.18, 0.10, 10),
            ],
            &mut tracks,
        );

        let tracked = stabilize_estimate_candidates(
            &smallvec![
                test_candidate(124.0, 0.24, 0.08, 12),
                test_candidate(180.0, 0.20, 0.10, 10),
            ],
            &mut tracks,
        );

        assert!(
            tracked
                .iter()
                .any(|candidate| angle_diff_deg(candidate.angle_deg, 90.0) <= 3.0),
            "established 90-degree source should not reset onto a 124-degree side lobe"
        );
        assert!(
            tracked
                .iter()
                .any(|candidate| angle_diff_deg(candidate.angle_deg, 124.0) <= 3.0),
            "fresh 124-degree lobe should remain visible as a separate candidate"
        );
    }

    #[test]
    fn tracked_source_candidates_use_global_assignment_for_identity() {
        let mut tracks = SmallVec::<[TrackedDoaCandidate; 4]>::new();
        let _ = stabilize_estimate_candidates(
            &smallvec![
                test_candidate(40.0, 0.24, 0.09, 12),
                test_candidate(100.0, 0.23, 0.09, 12),
            ],
            &mut tracks,
        );

        // Fresh candidate list is intentionally ordered to make greedy
        // nearest-first assignment collide; global assignment should preserve
        // both source identities.
        let tracked = stabilize_estimate_candidates(
            &smallvec![
                test_candidate(72.0, 0.26, 0.08, 12),
                test_candidate(68.0, 0.25, 0.08, 12),
            ],
            &mut tracks,
        );

        assert!(
            tracked
                .iter()
                .any(|candidate| angle_diff_deg(candidate.angle_deg, 68.0) <= 8.0),
            "expected one stabilized track near 68 degrees"
        );
        assert!(
            tracked
                .iter()
                .any(|candidate| angle_diff_deg(candidate.angle_deg, 72.0) <= 8.0),
            "expected one stabilized track near 72 degrees"
        );
    }

    #[test]
    fn two_source_joint_fit_promotes_pair_with_lower_combined_residual() {
        let sample_rate = 16_000u32;
        let sound_speed = 343.0f32;
        let mic_positions = uma16_geometry_mirrored();
        let observed =
            mixed_pair_lags_for_residual_recovery(&mic_positions, sample_rate, sound_speed);
        let mut doa_delay_samples = vec![0.0f32; mic_positions.len()];
        let mut candidates = smallvec![
            test_candidate(130.0, 0.22, 0.09, 12),
            test_candidate(90.0, 0.20, 0.10, 12),
            test_candidate(165.0, 0.16, 0.11, 9),
        ];
        let doa_config = SpatialDoaConfig {
            pair_inlier_threshold_samples: 0.90,
            ..SpatialDoaConfig::default()
        };
        super::refine_candidate_pair_selection(
            &mut candidates,
            &observed,
            sample_rate,
            sound_speed,
            &mic_positions,
            &mut doa_delay_samples,
            doa_config,
        );
        assert!(
            angle_diff_deg(candidates[0].angle_deg, 90.0) <= 8.0
                || angle_diff_deg(candidates[0].angle_deg, 165.0) <= 8.0,
            "expected a joint-fit-supported source to lead candidate ordering"
        );
        let top_three = candidates.iter().take(3).collect::<Vec<_>>();
        assert!(
            top_three
                .iter()
                .any(|candidate| angle_diff_deg(candidate.angle_deg, 90.0) <= 8.0)
                && top_three
                    .iter()
                    .any(|candidate| angle_diff_deg(candidate.angle_deg, 165.0) <= 8.0),
            "expected the joint-fit-supported pair to remain visible in the top emitted candidates"
        );
    }

    #[test]
    fn held_candidate_never_promotes_above_fresh_live_primary() {
        let mut tracks = SmallVec::<[TrackedDoaCandidate; 4]>::new();
        let _ = stabilize_estimate_candidates(
            &smallvec![test_candidate(92.0, 0.30, 0.09, 12)],
            &mut tracks,
        );

        let stabilized = stabilize_estimate_candidates(
            &smallvec![test_candidate(14.0, 0.05, 0.15, 4)],
            &mut tracks,
        );
        assert!(
            angle_diff_deg(stabilized[0].angle_deg, 14.0) <= 2.0,
            "fresh live candidate should remain primary even when a stronger held track exists"
        );
        assert!(
            stabilized
                .iter()
                .skip(1)
                .any(|candidate| angle_diff_deg(candidate.angle_deg, 92.0) <= 2.0),
            "expected previous source to remain only as a secondary held candidate"
        );

        let mut estimate = DoaEstimate {
            raw_deg: 92.0,
            geometry_deg: 92.0,
            secondary_deg: None,
            confidence: 0.30,
            beam_score: 0.0,
            best_err: 0.09,
            second_err: 0.20,
            valid_pairs: 12,
            candidates: stabilized,
        };
        refresh_estimate_from_candidates(&mut estimate);
        assert!(
            angle_diff_deg(estimate.raw_deg, 14.0) <= 2.0,
            "refresh_estimate_from_candidates must not promote a held source over the fresh primary"
        );
    }

    #[test]
    fn tracked_candidates_smooth_small_frame_to_frame_jitter() {
        let mut tracks = SmallVec::<[TrackedDoaCandidate; 4]>::new();

        let _ = stabilize_estimate_candidates(
            &smallvec![test_candidate(44.0, 0.18, 0.10, 12)],
            &mut tracks,
        );
        let tracked = stabilize_estimate_candidates(
            &smallvec![test_candidate(52.0, 0.18, 0.09, 12)],
            &mut tracks,
        );
        let smoothed = tracked[0].angle_deg;
        assert!(
            smoothed > 44.0 && smoothed < 52.0,
            "expected tracked candidate to smooth a small jitter jump, got {smoothed}"
        );
    }

    #[test]
    fn refreshed_estimate_follows_stabilized_candidate_order() {
        let mut estimate = DoaEstimate {
            raw_deg: 12.0,
            geometry_deg: 12.0,
            secondary_deg: Some(72.0),
            confidence: 0.18,
            beam_score: 0.0,
            best_err: 0.12,
            second_err: 0.20,
            valid_pairs: 11,
            candidates: smallvec![
                test_candidate(14.0, 0.19, 0.10, 12),
                test_candidate(78.0, 0.06, 0.15, 6),
            ],
        };

        refresh_estimate_from_candidates(&mut estimate);
        assert!((estimate.raw_deg - 14.0).abs() < 1e-6);
        assert_eq!(estimate.secondary_deg, Some(78.0));
        assert_eq!(estimate.valid_pairs, 12);
    }
}
