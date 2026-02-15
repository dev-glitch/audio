// Newbie note: Import a name so this file can refer to it directly.
use crate::SAMPLE_RATE;
// Newbie note: Import a name so this file can refer to it directly.
use smallvec::SmallVec;

// Newbie note: Define a constant value that does not change at runtime.
const TDOA_CORR_MAX_SAMPLES: usize = 4096;
// Newbie note: Define a constant value that does not change at runtime.
const TDOA_CORR_STRIDE: usize = 2;

// Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
#[derive(Clone, Copy, Debug)]
// Newbie note: Declare a public struct (a custom data type with named fields).
pub struct MicPosition {
    // Newbie note: Execute this statement: pub x_m: f32,
    pub x_m: f32,
    // Newbie note: Execute this statement: pub y_m: f32,
    pub y_m: f32,
// Newbie note: End the current block of code.
}

// Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
#[derive(Clone, Copy, Debug)]
// Newbie note: Declare a public enum so code can choose from named variants.
pub enum MicPreset {
    /// A generic fallback geometry (square for 4ch, otherwise a circle).
    // Newbie note: Execute this statement: Default,
    Default,
    /// miniDSP UMA-16 MEMS array geometry (from Acoular `minidsp_uma-16.xml`).
    // Newbie note: Execute this statement: Uma16,
    Uma16,
    /// miniDSP UMA-16 MEMS array mirrored geometry (from Acoular `minidsp_uma-16_mirrored.xml`).
    // Newbie note: Execute this statement: Uma16Mirrored,
    Uma16Mirrored,
    /// 4-channel square array with ~5cm spacing.
    // Newbie note: Execute this statement: Square4,
    Square4,
// Newbie note: End the current block of code.
}

// Newbie note: Start an implementation block that adds methods to a type.
impl MicPosition {
    // Newbie note: Declare a function/method that performs a specific task.
    fn pair_distance_m(self, other: Self) -> f32 {
        // Newbie note: Create a local variable for temporary data.
        let dx = self.x_m - other.x_m;
        // Newbie note: Create a local variable for temporary data.
        let dy = self.y_m - other.y_m;
        // Newbie note: Execute this statement: (dx * dx + dy * dy).sqrt()
        (dx * dx + dy * dy).sqrt()
    // Newbie note: End the current block of code.
    }
// Newbie note: End the current block of code.
}

// Newbie note: Declare a public struct (a custom data type with named fields).
pub struct SpatialFilterScaffold {
    // Newbie note: Execute this statement: num_beams: usize,
    num_beams: usize,
    // Newbie note: Execute this statement: sample_rate: u32,
    sample_rate: u32,
    // Newbie note: Execute this statement: sound_speed_mps: f32,
    sound_speed_mps: f32,
    // Newbie note: Execute this statement: beam_span_deg: f32,
    beam_span_deg: f32,
    // Newbie note: Execute this statement: mic_positions: Vec<MicPosition>,
    mic_positions: Vec<MicPosition>,
    // Newbie note: Execute this statement: beam_buffer: Vec<f32>,
    beam_buffer: Vec<f32>,
    // Newbie note: Execute this statement: beam_delays: Vec<f32>,
    beam_delays: Vec<f32>,
    // Newbie note: Execute this statement: steer_angles_deg: Vec<f32>,
    steer_angles_deg: Vec<f32>,
    // Newbie note: Execute this statement: doa_delay_samples: Vec<f32>,
    doa_delay_samples: Vec<f32>,
    // Newbie note: Execute this statement: pair_meta_sorted: Vec<PairMeta>,
    pair_meta_sorted: Vec<PairMeta>,
    // Newbie note: Execute this statement: pair_lags: Vec<PairLag>,
    pair_lags: Vec<PairLag>,
    // Newbie note: Execute this statement: coarse_angle_grid_deg: Vec<f32>,
    coarse_angle_grid_deg: Vec<f32>,
// Newbie note: End the current block of code.
}

// Newbie note: Start an implementation block that adds methods to a type.
impl SpatialFilterScaffold {
    // Newbie note: Declare a public function/method that other modules can call.
    pub fn new(num_beams: usize) -> Self {
        // Newbie note: Execute this statement: Self::from_channels(num_beams, SAMPLE_RATE, 1)
        Self::from_channels(num_beams, SAMPLE_RATE, 1)
    // Newbie note: End the current block of code.
    }

    // Newbie note: Declare a public function/method that other modules can call.
    pub fn from_channels(num_beams: usize, sample_rate: u32, channels: usize) -> Self {
        // Newbie note: Create a local variable for temporary data.
        let ch = channels.max(1);
        // Newbie note: Create a local variable for temporary data.
        let mic_positions = default_geometry(ch);
        // Newbie note: Execute this statement: Self::with_geometry(num_beams, sample_rate, mic_positions)
        Self::with_geometry(num_beams, sample_rate, mic_positions)
    // Newbie note: End the current block of code.
    }

    // Newbie note: Declare a public function/method that other modules can call.
    pub fn from_preset(
        // Newbie note: Execute this statement: num_beams: usize,
        num_beams: usize,
        // Newbie note: Execute this statement: sample_rate: u32,
        sample_rate: u32,
        // Newbie note: Execute this statement: channels: usize,
        channels: usize,
        // Newbie note: Execute this statement: preset: MicPreset,
        preset: MicPreset,
    // Newbie note: Start a new block for: ) -> Self.
    ) -> Self {
        // Newbie note: Create a local variable for temporary data.
        let ch = channels.max(1);
        // Newbie note: Create a local variable for temporary data.
        let mic_positions = geometry_for_preset(preset, ch);
        // Newbie note: Execute this statement: Self::with_geometry(num_beams, sample_rate, mic_positions)
        Self::with_geometry(num_beams, sample_rate, mic_positions)
    // Newbie note: End the current block of code.
    }

    // Newbie note: Declare a public function/method that other modules can call.
    pub fn with_geometry(
        // Newbie note: Execute this statement: num_beams: usize,
        num_beams: usize,
        // Newbie note: Execute this statement: sample_rate: u32,
        sample_rate: u32,
        // Newbie note: Execute this statement: mic_positions: Vec<MicPosition>,
        mic_positions: Vec<MicPosition>,
    // Newbie note: Start a new block for: ) -> Self.
    ) -> Self {
        // Newbie note: Create a local variable for temporary data.
        let n = num_beams.max(1);
        // Newbie note: Create a local variable for temporary data.
        let delay_len = mic_positions.len().max(1);
        // Newbie note: Create a local variable for temporary data.
        let pair_lag_capacity = delay_len.saturating_sub(1) * delay_len / 2;
        // Newbie note: Create a local variable for temporary data.
        let beam_delay_capacity = n.saturating_mul(delay_len);
        // Newbie note: Create a local variable for temporary data.
        let pair_meta_sorted = build_pair_meta_sorted(&mic_positions);
        // Newbie note: Start a new block for: Self.
        Self {
            // Newbie note: Execute this statement: num_beams: n,
            num_beams: n,
            // Newbie note: Execute this statement: sample_rate: sample_rate.max(1),
            sample_rate: sample_rate.max(1),
            // Newbie note: Execute this statement: sound_speed_mps: 343.0,
            sound_speed_mps: 343.0,
            // Newbie note: Execute this statement: beam_span_deg: 60.0,
            beam_span_deg: 60.0,
            // Newbie note: Execute this statement: mic_positions,
            mic_positions,
            // Newbie note: Execute this statement: beam_buffer: Vec::new(),
            beam_buffer: Vec::new(),
            // Newbie note: Execute this statement: beam_delays: Vec::with_capacity(beam_delay_capacity),
            beam_delays: Vec::with_capacity(beam_delay_capacity),
            // Newbie note: Execute this statement: steer_angles_deg: Vec::with_capacity(n),
            steer_angles_deg: Vec::with_capacity(n),
            // Newbie note: Execute this statement: doa_delay_samples: vec![0.0; delay_len],
            doa_delay_samples: vec![0.0; delay_len],
            // Newbie note: Execute this statement: pair_meta_sorted,
            pair_meta_sorted,
            // Newbie note: Execute this statement: pair_lags: Vec::with_capacity(pair_lag_capacity),
            pair_lags: Vec::with_capacity(pair_lag_capacity),
            // Newbie note: Execute this statement: coarse_angle_grid_deg: build_angle_grid_deg(8.0),
            coarse_angle_grid_deg: build_angle_grid_deg(8.0),
        // Newbie note: End the current block of code.
        }
    // Newbie note: End the current block of code.
    }

    // Newbie note: Declare a public function/method that other modules can call.
    pub fn num_beams(&self) -> usize {
        // Newbie note: Execute this statement: self.num_beams
        self.num_beams
    // Newbie note: End the current block of code.
    }

    // Newbie note: Declare a public function/method that other modules can call.
    pub fn channel_count(&self) -> usize {
        // Newbie note: Execute this statement: self.mic_positions.len()
        self.mic_positions.len()
    // Newbie note: End the current block of code.
    }

    // Newbie note: Declare a public function/method that other modules can call.
    pub fn effective_beams(&self) -> usize {
        // Newbie note: Check a condition and run this block only when it is true.
        if self.mic_positions.len() < 2 {
            // Newbie note: Execute this statement: 1
            1
        // Newbie note: Start a new block for: } else.
        } else {
            // Newbie note: Execute this statement: self.num_beams
            self.num_beams
        // Newbie note: End the current block of code.
        }
    // Newbie note: End the current block of code.
    }

    // Newbie note: Declare a public function/method that other modules can call.
    pub fn process_mono<F>(&mut self, mono_chunk: &[f32], mut per_beam: F)
    // Newbie note: Start extra trait bounds that constrain generic types.
    where
        // Newbie note: Define the trait requirements for this generic type parameter.
        F: FnMut(usize, Option<f32>, &[f32]),
    // Newbie note: Start a new block of code.
    {
        // Newbie note: Loop over values and run this code for each one.
        for beam_id in 0..self.effective_beams() {
            // Newbie note: Execute this statement: per_beam(beam_id, None, mono_chunk);
            per_beam(beam_id, None, mono_chunk);
        // Newbie note: End the current block of code.
        }
    // Newbie note: End the current block of code.
    }

    // Newbie note: Declare a public function/method that other modules can call.
    pub fn process_multichannel<F>(&mut self, channels: &[&[f32]], mut per_beam: F) -> Option<f32>
    // Newbie note: Start extra trait bounds that constrain generic types.
    where
        // Newbie note: Define the trait requirements for this generic type parameter.
        F: FnMut(usize, Option<f32>, &[f32]),
    // Newbie note: Start a new block of code.
    {
        // Newbie note: Create a local variable for temporary data.
        let used_channels = channels.len().min(self.mic_positions.len());
        // Newbie note: Check a condition and run this block only when it is true.
        if used_channels == 0 {
            // Newbie note: Return a value early from this function.
            return None;
        // Newbie note: End the current block of code.
        }
        // Newbie note: Check a condition and run this block only when it is true.
        if used_channels == 1 {
            // Newbie note: Execute this statement: self.process_mono(channels[0], per_beam);
            self.process_mono(channels[0], per_beam);
            // Newbie note: Return a value early from this function.
            return None;
        // Newbie note: End the current block of code.
        }

        // Newbie note: Create a local variable for temporary data.
        let frame_len = channels
            // Newbie note: Execute this statement: .iter()
            .iter()
            // Newbie note: Execute this statement: .take(used_channels)
            .take(used_channels)
            // Newbie note: Execute this statement: .map(|ch| ch.len())
            .map(|ch| ch.len())
            // Newbie note: Execute this statement: .min()
            .min()
            // Newbie note: Execute this statement: .unwrap_or(0);
            .unwrap_or(0);
        // Newbie note: Check a condition and run this block only when it is true.
        if frame_len == 0 {
            // Newbie note: Return a value early from this function.
            return None;
        // Newbie note: End the current block of code.
        }

        // Newbie note: Create a local variable for temporary data.
        let max_lag = self.max_tdoa_lag_samples(used_channels);
        // Newbie note: Execute this statement: estimate_pairwise_lags_into(
        estimate_pairwise_lags_into(
            // Newbie note: Execute this statement: &mut self.pair_lags,
            &mut self.pair_lags,
            // Newbie note: Execute this statement: channels,
            channels,
            // Newbie note: Execute this statement: used_channels,
            used_channels,
            // Newbie note: Execute this statement: max_lag,
            max_lag,
            // Newbie note: Execute this statement: &self.pair_meta_sorted,
            &self.pair_meta_sorted,
        // Newbie note: Execute this statement: );
        );
        // Newbie note: Create a local variable for temporary data.
        let primary_doa = estimate_doa_two_stage(
            // Newbie note: Execute this statement: self.sample_rate,
            self.sample_rate,
            // Newbie note: Execute this statement: self.sound_speed_mps,
            self.sound_speed_mps,
            // Newbie note: Execute this statement: &self.mic_positions,
            &self.mic_positions,
            // Newbie note: Execute this statement: &mut self.doa_delay_samples,
            &mut self.doa_delay_samples,
            // Newbie note: Execute this statement: &self.coarse_angle_grid_deg,
            &self.coarse_angle_grid_deg,
            // Newbie note: Execute this statement: &self.pair_lags,
            &self.pair_lags,
        // Newbie note: Execute this statement: );
        );

        // Newbie note: Create a local variable for temporary data.
        let beams = self.effective_beams();
        // Newbie note: Execute this statement: self.precompute_beam_delays(primary_doa, beams, used_channels);
        self.precompute_beam_delays(primary_doa, beams, used_channels);
        // Newbie note: Loop over values and run this code for each one.
        for beam_idx in 0..beams {
            // Newbie note: Create a local variable for temporary data.
            let steer_deg = self.steer_angles_deg[beam_idx];
            // Newbie note: Execute this statement: self.delay_and_sum(channels, used_channels, frame_len, beam_idx);
            self.delay_and_sum(channels, used_channels, frame_len, beam_idx);
            // Newbie note: Execute this statement: per_beam(beam_idx, Some(steer_deg), &self.beam_buffer);
            per_beam(beam_idx, Some(steer_deg), &self.beam_buffer);
        // Newbie note: End the current block of code.
        }

        // Newbie note: Execute this statement: Some(primary_doa)
        Some(primary_doa)
    // Newbie note: End the current block of code.
    }

    // Newbie note: Declare a function/method that performs a specific task.
    fn max_tdoa_lag_samples(&self, used_channels: usize) -> i32 {
        // Newbie note: Create a mutable local variable that can be updated later.
        let mut max_dist = 0.0f32;
        // Newbie note: Loop over values and run this code for each one.
        for meta in &self.pair_meta_sorted {
            // Newbie note: Check a condition and run this block only when it is true.
            if meta.i < used_channels && meta.j < used_channels && meta.distance_m > max_dist {
                // Newbie note: Execute this statement: max_dist = meta.distance_m;
                max_dist = meta.distance_m;
            // Newbie note: End the current block of code.
            }
        // Newbie note: End the current block of code.
        }
        // Newbie note: Create a local variable for temporary data.
        let lag = (max_dist * self.sample_rate as f32 / self.sound_speed_mps).ceil() as i32;
        // Newbie note: Execute this statement: (lag + 2).clamp(1, 96)
        (lag + 2).clamp(1, 96)
    // Newbie note: End the current block of code.
    }

    // Newbie note: Declare a function/method that performs a specific task.
    fn delay_and_sum(
        // Newbie note: Execute this statement: &mut self,
        &mut self,
        // Newbie note: Execute this statement: channels: &[&[f32]],
        channels: &[&[f32]],
        // Newbie note: Execute this statement: used_channels: usize,
        used_channels: usize,
        // Newbie note: Execute this statement: frame_len: usize,
        frame_len: usize,
        // Newbie note: Execute this statement: beam_idx: usize,
        beam_idx: usize,
    // Newbie note: Start a new block for: ).
    ) {
        // Newbie note: Execute this statement: self.beam_buffer.clear();
        self.beam_buffer.clear();
        // Newbie note: Execute this statement: self.beam_buffer.resize(frame_len, 0.0);
        self.beam_buffer.resize(frame_len, 0.0);

        // Newbie note: Create a local variable for temporary data.
        let delay_slice_start = beam_idx * used_channels;
        // Newbie note: Create a local variable for temporary data.
        let delay_slice_end = delay_slice_start + used_channels;
        // Newbie note: Create a local variable for temporary data.
        let delay_samples = &self.beam_delays[delay_slice_start..delay_slice_end];

        // Newbie note: Loop over values and run this code for each one.
        for n in 0..frame_len {
            // Newbie note: Create a mutable local variable that can be updated later.
            let mut sum = 0.0f32;
            // Newbie note: Loop over values and run this code for each one.
            for (ch_idx, ch) in channels.iter().take(used_channels).enumerate() {
                // x_i(t) = s(t - tau_i), so align via x_i(t + tau_i)
                // Newbie note: Create a local variable for temporary data.
                let src_idx = n as f32 + delay_samples[ch_idx];
                // Newbie note: Execute this statement: sum += sample_linear(ch, src_idx);
                sum += sample_linear(ch, src_idx);
            // Newbie note: End the current block of code.
            }
            // Newbie note: Execute this statement: self.beam_buffer[n] = sum / used_channels as f32;
            self.beam_buffer[n] = sum / used_channels as f32;
        // Newbie note: End the current block of code.
        }
    // Newbie note: End the current block of code.
    }

    // Newbie note: Declare a function/method that performs a specific task.
    fn precompute_beam_delays(&mut self, primary_doa: f32, beams: usize, used_channels: usize) {
        // Newbie note: Execute this statement: self.steer_angles_deg.clear();
        self.steer_angles_deg.clear();
        // Newbie note: Execute this statement: self.steer_angles_deg
        self.steer_angles_deg
            // Newbie note: Execute this statement: .reserve(beams.saturating_sub(self.steer_angles_deg.len()));
            .reserve(beams.saturating_sub(self.steer_angles_deg.len()));

        // Newbie note: Execute this statement: self.beam_delays.clear();
        self.beam_delays.clear();
        // Newbie note: Execute this statement: self.beam_delays.reserve(
        self.beam_delays.reserve(
            // Newbie note: Execute this statement: beams
            beams
                // Newbie note: Execute this statement: .saturating_mul(used_channels)
                .saturating_mul(used_channels)
                // Newbie note: Execute this statement: .saturating_sub(self.beam_delays.len()),
                .saturating_sub(self.beam_delays.len()),
        // Newbie note: Execute this statement: );
        );

        // Newbie note: Create a local variable for temporary data.
        let fs = self.sample_rate as f32;
        // Newbie note: Loop over values and run this code for each one.
        for beam_idx in 0..beams {
            // Newbie note: Create a local variable for temporary data.
            let steer_deg = if beams == 1 {
                // Newbie note: Execute this statement: primary_doa
                primary_doa
            // Newbie note: Start a new block for: } else.
            } else {
                // Newbie note: Create a local variable for temporary data.
                let mid = (beams - 1) as f32 * 0.5;
                // Newbie note: Create a local variable for temporary data.
                let step = self.beam_span_deg / (beams - 1) as f32;
                // Newbie note: Execute this statement: normalize_angle_deg(primary_doa + (beam_idx as f32 - mid) * step)
                normalize_angle_deg(primary_doa + (beam_idx as f32 - mid) * step)
            // Newbie note: End the current block and complete this statement.
            };
            // Newbie note: Execute this statement: self.steer_angles_deg.push(steer_deg);
            self.steer_angles_deg.push(steer_deg);

            // Newbie note: Create a local variable for temporary data.
            let rad = steer_deg.to_radians();
            // Newbie note: Create a local variable for temporary data.
            let dir_x = rad.cos();
            // Newbie note: Create a local variable for temporary data.
            let dir_y = rad.sin();
            // Newbie note: Loop over values and run this code for each one.
            for ch_idx in 0..used_channels {
                // Newbie note: Create a local variable for temporary data.
                let pos = self.mic_positions[ch_idx];
                // Newbie note: Create a local variable for temporary data.
                let tau = -(pos.x_m * dir_x + pos.y_m * dir_y) / self.sound_speed_mps;
                // Newbie note: Execute this statement: self.beam_delays.push(tau * fs);
                self.beam_delays.push(tau * fs);
            // Newbie note: End the current block of code.
            }
        // Newbie note: End the current block of code.
        }
    // Newbie note: End the current block of code.
    }
// Newbie note: End the current block of code.
}

// Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
#[derive(Clone, Copy)]
// Newbie note: Declare a struct (a custom data type with named fields).
struct PairLag {
    // Newbie note: Execute this statement: i: usize,
    i: usize,
    // Newbie note: Execute this statement: j: usize,
    j: usize,
    // Newbie note: Execute this statement: lag_samples: f32,
    lag_samples: f32,
    // Newbie note: Execute this statement: weight: f32,
    weight: f32,
// Newbie note: End the current block of code.
}

// Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
#[derive(Clone, Copy)]
// Newbie note: Declare a struct (a custom data type with named fields).
struct PairMeta {
    // Newbie note: Execute this statement: i: usize,
    i: usize,
    // Newbie note: Execute this statement: j: usize,
    j: usize,
    // Newbie note: Execute this statement: weight: f32,
    weight: f32,
    // Newbie note: Execute this statement: distance_m: f32,
    distance_m: f32,
// Newbie note: End the current block of code.
}

// Newbie note: Declare a function/method that performs a specific task.
fn build_pair_meta_sorted(mic_positions: &[MicPosition]) -> Vec<PairMeta> {
    // Newbie note: Create a mutable local variable that can be updated later.
    let mut out = Vec::new();
    // Newbie note: Loop over values and run this code for each one.
    for i in 0..mic_positions.len() {
        // Newbie note: Loop over values and run this code for each one.
        for j in (i + 1)..mic_positions.len() {
            // Newbie note: Create a local variable for temporary data.
            let distance_m = mic_positions[i].pair_distance_m(mic_positions[j]);
            // Newbie note: Start a new block for: out.push(PairMeta.
            out.push(PairMeta {
                // Newbie note: Execute this statement: i,
                i,
                // Newbie note: Execute this statement: j,
                j,
                // Newbie note: Execute this statement: weight: distance_m.max(0.01),
                weight: distance_m.max(0.01),
                // Newbie note: Execute this statement: distance_m,
                distance_m,
            // Newbie note: Execute this statement: });
            });
        // Newbie note: End the current block of code.
        }
    // Newbie note: End the current block of code.
    }
    // Newbie note: Start a new block for: out.sort_by(|a, b|.
    out.sort_by(|a, b| {
        // Newbie note: Execute this statement: b.weight
        b.weight
            // Newbie note: Execute this statement: .partial_cmp(&a.weight)
            .partial_cmp(&a.weight)
            // Newbie note: Execute this statement: .unwrap_or(std::cmp::Ordering::Equal)
            .unwrap_or(std::cmp::Ordering::Equal)
    // Newbie note: Execute this statement: });
    });
    // Newbie note: Execute this statement: out
    out
// Newbie note: End the current block of code.
}

// Newbie note: Declare a function/method that performs a specific task.
fn estimate_pairwise_lags_into(
    // Newbie note: Execute this statement: out: &mut Vec<PairLag>,
    out: &mut Vec<PairLag>,
    // Newbie note: Execute this statement: channels: &[&[f32]],
    channels: &[&[f32]],
    // Newbie note: Execute this statement: used_channels: usize,
    used_channels: usize,
    // Newbie note: Execute this statement: max_lag: i32,
    max_lag: i32,
    // Newbie note: Execute this statement: pair_meta_sorted: &[PairMeta],
    pair_meta_sorted: &[PairMeta],
// Newbie note: Start a new block for: ).
) {
    // Newbie note: Create a local variable for temporary data.
    let pairs = used_channels.saturating_sub(1) * used_channels / 2;
    // Newbie note: Execute this statement: out.clear();
    out.clear();
    // Newbie note: Execute this statement: out.reserve(pairs.saturating_sub(out.capacity()));
    out.reserve(pairs.saturating_sub(out.capacity()));

    // Newbie note: Create a local variable for temporary data.
    let pair_cap = if used_channels >= 8 { 40usize } else { usize::MAX };
    // Newbie note: Loop over values and run this code for each one.
    for meta in pair_meta_sorted {
        // Newbie note: Check a condition and run this block only when it is true.
        if meta.i >= used_channels || meta.j >= used_channels {
            // Newbie note: Skip the rest of this loop iteration and move to the next one.
            continue;
        // Newbie note: End the current block of code.
        }
        // Newbie note: Create a local variable for temporary data.
        let lag = estimate_lag_normalized(channels[meta.i], channels[meta.j], max_lag);
        // Newbie note: Start a new block for: out.push(PairLag.
        out.push(PairLag {
            // Newbie note: Execute this statement: i: meta.i,
            i: meta.i,
            // Newbie note: Execute this statement: j: meta.j,
            j: meta.j,
            // Newbie note: Execute this statement: lag_samples: lag,
            lag_samples: lag,
            // Newbie note: Execute this statement: weight: meta.weight,
            weight: meta.weight,
        // Newbie note: Execute this statement: });
        });
        // Newbie note: Check a condition and run this block only when it is true.
        if out.len() >= pair_cap {
            // Newbie note: Exit the current loop right away.
            break;
        // Newbie note: End the current block of code.
        }
    // Newbie note: End the current block of code.
    }
// Newbie note: End the current block of code.
}

// Newbie note: Declare a function/method that performs a specific task.
fn estimate_doa_two_stage(
    // Newbie note: Execute this statement: sample_rate: u32,
    sample_rate: u32,
    // Newbie note: Execute this statement: sound_speed_mps: f32,
    sound_speed_mps: f32,
    // Newbie note: Execute this statement: mic_positions: &[MicPosition],
    mic_positions: &[MicPosition],
    // Newbie note: Execute this statement: doa_delay_samples: &mut Vec<f32>,
    doa_delay_samples: &mut Vec<f32>,
    // Newbie note: Execute this statement: coarse_angle_grid_deg: &[f32],
    coarse_angle_grid_deg: &[f32],
    // Newbie note: Execute this statement: observed: &[PairLag],
    observed: &[PairLag],
// Newbie note: Start a new block for: ) -> f32.
) -> f32 {
    // Newbie note: Create a local variable for temporary data.
    let coarse_best = estimate_doa_from_lags(
        // Newbie note: Execute this statement: sample_rate,
        sample_rate,
        // Newbie note: Execute this statement: sound_speed_mps,
        sound_speed_mps,
        // Newbie note: Execute this statement: mic_positions,
        mic_positions,
        // Newbie note: Execute this statement: doa_delay_samples,
        doa_delay_samples,
        // Newbie note: Execute this statement: coarse_angle_grid_deg,
        coarse_angle_grid_deg,
        // Newbie note: Execute this statement: observed,
        observed,
    // Newbie note: Execute this statement: );
    );

    // Fine local search around the best coarse angle.
    // Newbie note: Create a local variable for temporary data.
    let fine_step = 2.0f32;
    // Newbie note: Create a local variable for temporary data.
    let fine_radius = 12.0f32;
    // Newbie note: Create a mutable local variable that can be updated later.
    let mut fine_grid: SmallVec<[f32; 16]> = SmallVec::new();
    // Newbie note: Create a mutable local variable that can be updated later.
    let mut angle = coarse_best - fine_radius;
    // Newbie note: Repeat this block while the condition stays true.
    while angle <= coarse_best + fine_radius {
        // Newbie note: Execute this statement: fine_grid.push(normalize_angle_deg(angle));
        fine_grid.push(normalize_angle_deg(angle));
        // Newbie note: Execute this statement: angle += fine_step;
        angle += fine_step;
    // Newbie note: End the current block of code.
    }

    // Newbie note: Execute this statement: estimate_doa_from_lags(
    estimate_doa_from_lags(
        // Newbie note: Execute this statement: sample_rate,
        sample_rate,
        // Newbie note: Execute this statement: sound_speed_mps,
        sound_speed_mps,
        // Newbie note: Execute this statement: mic_positions,
        mic_positions,
        // Newbie note: Execute this statement: doa_delay_samples,
        doa_delay_samples,
        // Newbie note: Execute this statement: &fine_grid,
        &fine_grid,
        // Newbie note: Execute this statement: observed,
        observed,
    // Newbie note: Close this grouped expression or argument list.
    )
// Newbie note: End the current block of code.
}

// Newbie note: Declare a function/method that performs a specific task.
fn estimate_doa_from_lags(
    // Newbie note: Execute this statement: sample_rate: u32,
    sample_rate: u32,
    // Newbie note: Execute this statement: sound_speed_mps: f32,
    sound_speed_mps: f32,
    // Newbie note: Execute this statement: mic_positions: &[MicPosition],
    mic_positions: &[MicPosition],
    // Newbie note: Execute this statement: doa_delay_samples: &mut Vec<f32>,
    doa_delay_samples: &mut Vec<f32>,
    // Newbie note: Execute this statement: angle_grid_deg: &[f32],
    angle_grid_deg: &[f32],
    // Newbie note: Execute this statement: observed: &[PairLag],
    observed: &[PairLag],
// Newbie note: Start a new block for: ) -> f32.
) -> f32 {
    // Newbie note: Create a local variable for temporary data.
    let fs = sample_rate as f32;
    // Newbie note: Create a mutable local variable that can be updated later.
    let mut best_angle = 0.0f32;
    // Newbie note: Create a mutable local variable that can be updated later.
    let mut best_err = f32::INFINITY;

    // Newbie note: Check a condition and run this block only when it is true.
    if doa_delay_samples.len() != mic_positions.len() {
        // Newbie note: Execute this statement: doa_delay_samples.resize(mic_positions.len(), 0.0);
        doa_delay_samples.resize(mic_positions.len(), 0.0);
    // Newbie note: End the current block of code.
    }

    // Newbie note: Loop over values and run this code for each one.
    for &angle_deg in angle_grid_deg {
        // Newbie note: Create a local variable for temporary data.
        let rad = angle_deg.to_radians();
        // Newbie note: Create a local variable for temporary data.
        let dir_x = rad.cos();
        // Newbie note: Create a local variable for temporary data.
        let dir_y = rad.sin();
        // Newbie note: Loop over values and run this code for each one.
        for (idx, pos) in mic_positions.iter().enumerate() {
            // Newbie note: Execute this statement: doa_delay_samples[idx] = -(pos.x_m * dir_x + pos.y_m * dir_y) * fs / sound_speed_mps;
            doa_delay_samples[idx] = -(pos.x_m * dir_x + pos.y_m * dir_y) * fs / sound_speed_mps;
        // Newbie note: End the current block of code.
        }

        // Newbie note: Create a mutable local variable that can be updated later.
        let mut err = 0.0f32;
        // Newbie note: Create a mutable local variable that can be updated later.
        let mut weight_sum = 0.0f32;
        // Newbie note: Loop over values and run this code for each one.
        for lag in observed {
            // observed lag sign convention matches -(tau_j - tau_i) in samples.
            // Newbie note: Create a local variable for temporary data.
            let predicted = -(doa_delay_samples[lag.j] - doa_delay_samples[lag.i]);
            // Newbie note: Create a local variable for temporary data.
            let weight = lag.weight;
            // Newbie note: Create a local variable for temporary data.
            let e = predicted - lag.lag_samples;
            // Newbie note: Execute this statement: err += weight * e * e;
            err += weight * e * e;
            // Newbie note: Execute this statement: weight_sum += weight;
            weight_sum += weight;
        // Newbie note: End the current block of code.
        }
        // Newbie note: Check a condition and run this block only when it is true.
        if weight_sum > 0.0 {
            // Newbie note: Execute this statement: err /= weight_sum;
            err /= weight_sum;
        // Newbie note: End the current block of code.
        }

        // Newbie note: Check a condition and run this block only when it is true.
        if err < best_err {
            // Newbie note: Execute this statement: best_err = err;
            best_err = err;
            // Newbie note: Execute this statement: best_angle = angle_deg;
            best_angle = angle_deg;
        // Newbie note: End the current block of code.
        }
    // Newbie note: End the current block of code.
    }

    // Newbie note: Execute this statement: best_angle
    best_angle
// Newbie note: End the current block of code.
}

// Newbie note: Declare a function/method that performs a specific task.
fn estimate_lag_normalized(a: &[f32], b: &[f32], max_lag: i32) -> f32 {
    // Newbie note: Create a mutable local variable that can be updated later.
    let mut best_lag = 0i32;
    // Newbie note: Create a mutable local variable that can be updated later.
    let mut best_corr = f32::NEG_INFINITY;

    // Newbie note: Loop over values and run this code for each one.
    for lag in -max_lag..=max_lag {
        // Newbie note: Create a local variable for temporary data.
        let (a_start, b_start) = if lag >= 0 {
            // Newbie note: Execute this statement: (lag as usize, 0usize)
            (lag as usize, 0usize)
        // Newbie note: Start a new block for: } else.
        } else {
            // Newbie note: Execute this statement: (0usize, (-lag) as usize)
            (0usize, (-lag) as usize)
        // Newbie note: End the current block and complete this statement.
        };

        // Newbie note: Create a local variable for temporary data.
        let n = a
            // Newbie note: Execute this statement: .len()
            .len()
            // Newbie note: Execute this statement: .saturating_sub(a_start)
            .saturating_sub(a_start)
            // Newbie note: Execute this statement: .min(b.len().saturating_sub(b_start));
            .min(b.len().saturating_sub(b_start));
        // Newbie note: Check a condition and run this block only when it is true.
        if n < 128 {
            // Newbie note: Skip the rest of this loop iteration and move to the next one.
            continue;
        // Newbie note: End the current block of code.
        }
        // Newbie note: Create a local variable for temporary data.
        let n_used = n.min(TDOA_CORR_MAX_SAMPLES);
        // Newbie note: Create a local variable for temporary data.
        let center_offset = (n - n_used) / 2;
        // Newbie note: Create a local variable for temporary data.
        let a_base = a_start + center_offset;
        // Newbie note: Create a local variable for temporary data.
        let b_base = b_start + center_offset;

        // Newbie note: Create a mutable local variable that can be updated later.
        let mut sum_ab = 0.0f32;
        // Newbie note: Create a mutable local variable that can be updated later.
        let mut sum_a2 = 0.0f32;
        // Newbie note: Create a mutable local variable that can be updated later.
        let mut sum_b2 = 0.0f32;
        // Newbie note: Create a mutable local variable that can be updated later.
        let mut sampled = 0usize;
        // Newbie note: Loop over values and run this code for each one.
        for k in (0..n_used).step_by(TDOA_CORR_STRIDE) {
            // Newbie note: Create a local variable for temporary data.
            let av = a[a_base + k];
            // Newbie note: Create a local variable for temporary data.
            let bv = b[b_base + k];
            // Newbie note: Execute this statement: sum_ab += av * bv;
            sum_ab += av * bv;
            // Newbie note: Execute this statement: sum_a2 += av * av;
            sum_a2 += av * av;
            // Newbie note: Execute this statement: sum_b2 += bv * bv;
            sum_b2 += bv * bv;
            // Newbie note: Execute this statement: sampled += 1;
            sampled += 1;
        // Newbie note: End the current block of code.
        }
        // Newbie note: Check a condition and run this block only when it is true.
        if sampled < 64 {
            // Newbie note: Skip the rest of this loop iteration and move to the next one.
            continue;
        // Newbie note: End the current block of code.
        }

        // Newbie note: Create a local variable for temporary data.
        let denom = (sum_a2 * sum_b2).sqrt().max(1e-12);
        // Newbie note: Create a local variable for temporary data.
        let corr = sum_ab / denom;
        // Newbie note: Check a condition and run this block only when it is true.
        if corr > best_corr {
            // Newbie note: Execute this statement: best_corr = corr;
            best_corr = corr;
            // Newbie note: Execute this statement: best_lag = lag;
            best_lag = lag;
        // Newbie note: End the current block of code.
        }
    // Newbie note: End the current block of code.
    }

    // Newbie note: Execute this statement: best_lag as f32
    best_lag as f32
// Newbie note: End the current block of code.
}

// Newbie note: Declare a function/method that performs a specific task.
fn sample_linear(signal: &[f32], idx: f32) -> f32 {
    // Newbie note: Check a condition and run this block only when it is true.
    if signal.is_empty() {
        // Newbie note: Return a value early from this function.
        return 0.0;
    // Newbie note: End the current block of code.
    }
    // Newbie note: Check a condition and run this block only when it is true.
    if idx <= 0.0 {
        // Newbie note: Return a value early from this function.
        return signal[0];
    // Newbie note: End the current block of code.
    }
    // Newbie note: Create a local variable for temporary data.
    let last = signal.len() - 1;
    // Newbie note: Check a condition and run this block only when it is true.
    if idx >= last as f32 {
        // Newbie note: Return a value early from this function.
        return signal[last];
    // Newbie note: End the current block of code.
    }

    // Newbie note: Create a local variable for temporary data.
    let i0 = idx.floor() as usize;
    // Newbie note: Create a local variable for temporary data.
    let frac = idx - i0 as f32;
    // Newbie note: Create a local variable for temporary data.
    let i1 = (i0 + 1).min(last);
    // Newbie note: Execute this statement: signal[i0] * (1.0 - frac) + signal[i1] * frac
    signal[i0] * (1.0 - frac) + signal[i1] * frac
// Newbie note: End the current block of code.
}

// Newbie note: Declare a public function/method that other modules can call.
pub fn normalize_angle_deg(mut deg: f32) -> f32 {
    // Newbie note: Repeat this block while the condition stays true.
    while deg <= -180.0 {
        // Newbie note: Execute this statement: deg += 360.0;
        deg += 360.0;
    // Newbie note: End the current block of code.
    }
    // Newbie note: Repeat this block while the condition stays true.
    while deg > 180.0 {
        // Newbie note: Execute this statement: deg -= 360.0;
        deg -= 360.0;
    // Newbie note: End the current block of code.
    }
    // Newbie note: Execute this statement: deg
    deg
// Newbie note: End the current block of code.
}

// Newbie note: Declare a function/method that performs a specific task.
fn build_angle_grid_deg(step_deg: f32) -> Vec<f32> {
    // Newbie note: Create a local variable for temporary data.
    let step = step_deg.abs().max(0.5);
    // Newbie note: Create a mutable local variable that can be updated later.
    let mut out = Vec::new();
    // Newbie note: Create a mutable local variable that can be updated later.
    let mut angle = -180.0f32;
    // Newbie note: Repeat this block while the condition stays true.
    while angle < 180.0 {
        // Newbie note: Execute this statement: out.push(angle);
        out.push(angle);
        // Newbie note: Execute this statement: angle += step;
        angle += step;
    // Newbie note: End the current block of code.
    }
    // Newbie note: Execute this statement: out
    out
// Newbie note: End the current block of code.
}

// Newbie note: Declare a function/method that performs a specific task.
fn default_geometry(channels: usize) -> Vec<MicPosition> {
    // Newbie note: Check a condition and run this block only when it is true.
    if channels == 1 {
        // Newbie note: Return a value early from this function.
        return vec![MicPosition { x_m: 0.0, y_m: 0.0 }];
    // Newbie note: End the current block of code.
    }

    // Newbie note: Check a condition and run this block only when it is true.
    if channels == 4 {
        // 4-channel square array, ~5cm spacing.
        // Newbie note: Create a local variable for temporary data.
        let d = 0.025f32;
        // Newbie note: Return a value early from this function.
        return vec![
            // Newbie note: Execute this statement: MicPosition { x_m: -d, y_m: d },
            MicPosition { x_m: -d, y_m: d },
            // Newbie note: Execute this statement: MicPosition { x_m: d, y_m: d },
            MicPosition { x_m: d, y_m: d },
            // Newbie note: Execute this statement: MicPosition { x_m: -d, y_m: -d },
            MicPosition { x_m: -d, y_m: -d },
            // Newbie note: Execute this statement: MicPosition { x_m: d, y_m: -d },
            MicPosition { x_m: d, y_m: -d },
        // Newbie note: Execute this statement: ];
        ];
    // Newbie note: End the current block of code.
    }

    // Newbie note: Create a local variable for temporary data.
    let radius = 0.04f32;
    // Newbie note: Execute this statement: (0..channels)
    (0..channels)
        // Newbie note: Start a new block for: .map(|i|.
        .map(|i| {
            // Newbie note: Create a local variable for temporary data.
            let theta = (2.0 * std::f32::consts::PI * i as f32) / channels as f32;
            // Newbie note: Start a new block for: MicPosition.
            MicPosition {
                // Newbie note: Execute this statement: x_m: radius * theta.cos(),
                x_m: radius * theta.cos(),
                // Newbie note: Execute this statement: y_m: radius * theta.sin(),
                y_m: radius * theta.sin(),
            // Newbie note: End the current block of code.
            }
        // Newbie note: Execute this statement: })
        })
        // Newbie note: Execute this statement: .collect()
        .collect()
// Newbie note: End the current block of code.
}

// Newbie note: Declare a function/method that performs a specific task.
fn geometry_for_preset(preset: MicPreset, channels: usize) -> Vec<MicPosition> {
    // Newbie note: Branch on pattern matches to handle different cases cleanly.
    match preset {
        // Newbie note: Execute this statement: MicPreset::Default => default_geometry(channels),
        MicPreset::Default => default_geometry(channels),
        // Newbie note: Start a new block for: MicPreset::Square4 =>.
        MicPreset::Square4 => {
            // Preserve prior semantics: if someone selects Square4 but has != 4 channels,
            // fall back to default geometry so things still run.
            // Newbie note: Check a condition and run this block only when it is true.
            if channels != 4 {
                // Newbie note: Return a value early from this function.
                return default_geometry(channels);
            // Newbie note: End the current block of code.
            }
            // Newbie note: Execute this statement: default_geometry(4)
            default_geometry(4)
        // Newbie note: End the current block of code.
        }
        // Newbie note: Start a new block for: MicPreset::Uma16 | MicPreset::Uma16Mirrored =>.
        MicPreset::Uma16 | MicPreset::Uma16Mirrored => {
            // Newbie note: Create a local variable for temporary data.
            let full = if matches!(preset, MicPreset::Uma16Mirrored) {
                // Newbie note: Execute this statement: uma16_geometry_mirrored()
                uma16_geometry_mirrored()
            // Newbie note: Start a new block for: } else.
            } else {
                // Newbie note: Execute this statement: uma16_geometry()
                uma16_geometry()
            // Newbie note: End the current block and complete this statement.
            };
            // Newbie note: Check a condition and run this block only when it is true.
            if channels <= full.len() {
                // Newbie note: Execute this statement: full.into_iter().take(channels).collect()
                full.into_iter().take(channels).collect()
            // Newbie note: Start a new block for: } else.
            } else {
                // Newbie note: Execute this statement: default_geometry(channels)
                default_geometry(channels)
            // Newbie note: End the current block of code.
            }
        // Newbie note: End the current block of code.
        }
    // Newbie note: End the current block of code.
    }
// Newbie note: End the current block of code.
}

// Newbie note: Declare a function/method that performs a specific task.
fn uma16_geometry() -> Vec<MicPosition> {
    // Source: Acoular mic geometry XML `minidsp_uma-16.xml` (units: meters).
    // Newbie note: Execute this statement: vec![
    vec![
        // Newbie note: Start a new block for: MicPosition.
        MicPosition {
            // Newbie note: Execute this statement: x_m: 0.021,
            x_m: 0.021,
            // Newbie note: Execute this statement: y_m: -0.063,
            y_m: -0.063,
        // Newbie note: Execute this statement: },
        },
        // Newbie note: Start a new block for: MicPosition.
        MicPosition {
            // Newbie note: Execute this statement: x_m: 0.063,
            x_m: 0.063,
            // Newbie note: Execute this statement: y_m: -0.063,
            y_m: -0.063,
        // Newbie note: Execute this statement: },
        },
        // Newbie note: Start a new block for: MicPosition.
        MicPosition {
            // Newbie note: Execute this statement: x_m: 0.021,
            x_m: 0.021,
            // Newbie note: Execute this statement: y_m: -0.021,
            y_m: -0.021,
        // Newbie note: Execute this statement: },
        },
        // Newbie note: Start a new block for: MicPosition.
        MicPosition {
            // Newbie note: Execute this statement: x_m: 0.063,
            x_m: 0.063,
            // Newbie note: Execute this statement: y_m: -0.021,
            y_m: -0.021,
        // Newbie note: Execute this statement: },
        },
        // Newbie note: Start a new block for: MicPosition.
        MicPosition {
            // Newbie note: Execute this statement: x_m: 0.021,
            x_m: 0.021,
            // Newbie note: Execute this statement: y_m: 0.021,
            y_m: 0.021,
        // Newbie note: Execute this statement: },
        },
        // Newbie note: Start a new block for: MicPosition.
        MicPosition {
            // Newbie note: Execute this statement: x_m: 0.063,
            x_m: 0.063,
            // Newbie note: Execute this statement: y_m: 0.021,
            y_m: 0.021,
        // Newbie note: Execute this statement: },
        },
        // Newbie note: Start a new block for: MicPosition.
        MicPosition {
            // Newbie note: Execute this statement: x_m: 0.021,
            x_m: 0.021,
            // Newbie note: Execute this statement: y_m: 0.063,
            y_m: 0.063,
        // Newbie note: Execute this statement: },
        },
        // Newbie note: Start a new block for: MicPosition.
        MicPosition {
            // Newbie note: Execute this statement: x_m: 0.063,
            x_m: 0.063,
            // Newbie note: Execute this statement: y_m: 0.063,
            y_m: 0.063,
        // Newbie note: Execute this statement: },
        },
        // Newbie note: Start a new block for: MicPosition.
        MicPosition {
            // Newbie note: Execute this statement: x_m: -0.063,
            x_m: -0.063,
            // Newbie note: Execute this statement: y_m: 0.063,
            y_m: 0.063,
        // Newbie note: Execute this statement: },
        },
        // Newbie note: Start a new block for: MicPosition.
        MicPosition {
            // Newbie note: Execute this statement: x_m: -0.021,
            x_m: -0.021,
            // Newbie note: Execute this statement: y_m: 0.063,
            y_m: 0.063,
        // Newbie note: Execute this statement: },
        },
        // Newbie note: Start a new block for: MicPosition.
        MicPosition {
            // Newbie note: Execute this statement: x_m: -0.063,
            x_m: -0.063,
            // Newbie note: Execute this statement: y_m: 0.021,
            y_m: 0.021,
        // Newbie note: Execute this statement: },
        },
        // Newbie note: Start a new block for: MicPosition.
        MicPosition {
            // Newbie note: Execute this statement: x_m: -0.021,
            x_m: -0.021,
            // Newbie note: Execute this statement: y_m: 0.021,
            y_m: 0.021,
        // Newbie note: Execute this statement: },
        },
        // Newbie note: Start a new block for: MicPosition.
        MicPosition {
            // Newbie note: Execute this statement: x_m: -0.063,
            x_m: -0.063,
            // Newbie note: Execute this statement: y_m: -0.021,
            y_m: -0.021,
        // Newbie note: Execute this statement: },
        },
        // Newbie note: Start a new block for: MicPosition.
        MicPosition {
            // Newbie note: Execute this statement: x_m: -0.021,
            x_m: -0.021,
            // Newbie note: Execute this statement: y_m: -0.021,
            y_m: -0.021,
        // Newbie note: Execute this statement: },
        },
        // Newbie note: Start a new block for: MicPosition.
        MicPosition {
            // Newbie note: Execute this statement: x_m: -0.063,
            x_m: -0.063,
            // Newbie note: Execute this statement: y_m: -0.063,
            y_m: -0.063,
        // Newbie note: Execute this statement: },
        },
        // Newbie note: Start a new block for: MicPosition.
        MicPosition {
            // Newbie note: Execute this statement: x_m: -0.021,
            x_m: -0.021,
            // Newbie note: Execute this statement: y_m: -0.063,
            y_m: -0.063,
        // Newbie note: Execute this statement: },
        },
    // Newbie note: Close this list or array.
    ]
// Newbie note: End the current block of code.
}

// Newbie note: Declare a function/method that performs a specific task.
fn uma16_geometry_mirrored() -> Vec<MicPosition> {
    // Source: Acoular mic geometry XML `minidsp_uma-16_mirrored.xml` (units: meters).
    // Newbie note: Execute this statement: vec![
    vec![
        // Newbie note: Start a new block for: MicPosition.
        MicPosition {
            // Newbie note: Execute this statement: x_m: -0.021,
            x_m: -0.021,
            // Newbie note: Execute this statement: y_m: -0.063,
            y_m: -0.063,
        // Newbie note: Execute this statement: },
        },
        // Newbie note: Start a new block for: MicPosition.
        MicPosition {
            // Newbie note: Execute this statement: x_m: -0.063,
            x_m: -0.063,
            // Newbie note: Execute this statement: y_m: -0.063,
            y_m: -0.063,
        // Newbie note: Execute this statement: },
        },
        // Newbie note: Start a new block for: MicPosition.
        MicPosition {
            // Newbie note: Execute this statement: x_m: -0.021,
            x_m: -0.021,
            // Newbie note: Execute this statement: y_m: -0.021,
            y_m: -0.021,
        // Newbie note: Execute this statement: },
        },
        // Newbie note: Start a new block for: MicPosition.
        MicPosition {
            // Newbie note: Execute this statement: x_m: -0.063,
            x_m: -0.063,
            // Newbie note: Execute this statement: y_m: -0.021,
            y_m: -0.021,
        // Newbie note: Execute this statement: },
        },
        // Newbie note: Start a new block for: MicPosition.
        MicPosition {
            // Newbie note: Execute this statement: x_m: -0.021,
            x_m: -0.021,
            // Newbie note: Execute this statement: y_m: 0.021,
            y_m: 0.021,
        // Newbie note: Execute this statement: },
        },
        // Newbie note: Start a new block for: MicPosition.
        MicPosition {
            // Newbie note: Execute this statement: x_m: -0.063,
            x_m: -0.063,
            // Newbie note: Execute this statement: y_m: 0.021,
            y_m: 0.021,
        // Newbie note: Execute this statement: },
        },
        // Newbie note: Start a new block for: MicPosition.
        MicPosition {
            // Newbie note: Execute this statement: x_m: -0.021,
            x_m: -0.021,
            // Newbie note: Execute this statement: y_m: 0.063,
            y_m: 0.063,
        // Newbie note: Execute this statement: },
        },
        // Newbie note: Start a new block for: MicPosition.
        MicPosition {
            // Newbie note: Execute this statement: x_m: -0.063,
            x_m: -0.063,
            // Newbie note: Execute this statement: y_m: 0.063,
            y_m: 0.063,
        // Newbie note: Execute this statement: },
        },
        // Newbie note: Start a new block for: MicPosition.
        MicPosition {
            // Newbie note: Execute this statement: x_m: 0.063,
            x_m: 0.063,
            // Newbie note: Execute this statement: y_m: 0.063,
            y_m: 0.063,
        // Newbie note: Execute this statement: },
        },
        // Newbie note: Start a new block for: MicPosition.
        MicPosition {
            // Newbie note: Execute this statement: x_m: 0.021,
            x_m: 0.021,
            // Newbie note: Execute this statement: y_m: 0.063,
            y_m: 0.063,
        // Newbie note: Execute this statement: },
        },
        // Newbie note: Start a new block for: MicPosition.
        MicPosition {
            // Newbie note: Execute this statement: x_m: 0.063,
            x_m: 0.063,
            // Newbie note: Execute this statement: y_m: 0.021,
            y_m: 0.021,
        // Newbie note: Execute this statement: },
        },
        // Newbie note: Start a new block for: MicPosition.
        MicPosition {
            // Newbie note: Execute this statement: x_m: 0.021,
            x_m: 0.021,
            // Newbie note: Execute this statement: y_m: 0.021,
            y_m: 0.021,
        // Newbie note: Execute this statement: },
        },
        // Newbie note: Start a new block for: MicPosition.
        MicPosition {
            // Newbie note: Execute this statement: x_m: 0.063,
            x_m: 0.063,
            // Newbie note: Execute this statement: y_m: -0.021,
            y_m: -0.021,
        // Newbie note: Execute this statement: },
        },
        // Newbie note: Start a new block for: MicPosition.
        MicPosition {
            // Newbie note: Execute this statement: x_m: 0.021,
            x_m: 0.021,
            // Newbie note: Execute this statement: y_m: -0.021,
            y_m: -0.021,
        // Newbie note: Execute this statement: },
        },
        // Newbie note: Start a new block for: MicPosition.
        MicPosition {
            // Newbie note: Execute this statement: x_m: 0.063,
            x_m: 0.063,
            // Newbie note: Execute this statement: y_m: -0.063,
            y_m: -0.063,
        // Newbie note: Execute this statement: },
        },
        // Newbie note: Start a new block for: MicPosition.
        MicPosition {
            // Newbie note: Execute this statement: x_m: 0.021,
            x_m: 0.021,
            // Newbie note: Execute this statement: y_m: -0.063,
            y_m: -0.063,
        // Newbie note: Execute this statement: },
        },
    // Newbie note: Close this list or array.
    ]
// Newbie note: End the current block of code.
}

// Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
#[cfg(test)]
// Newbie note: Declare an internal module for organizing related code.
mod tests {
    // Newbie note: Import a name so this file can refer to it directly.
    use super::{
        // Newbie note: Execute this statement: build_angle_grid_deg, default_geometry, estimate_doa_from_lags, normalize_angle_deg,
        build_angle_grid_deg, default_geometry, estimate_doa_from_lags, normalize_angle_deg,
        // Newbie note: Execute this statement: sample_linear, PairLag, SpatialFilterScaffold,
        sample_linear, PairLag, SpatialFilterScaffold,
    // Newbie note: End the current block and complete this statement.
    };

    // Newbie note: Declare a function/method that performs a specific task.
    fn angle_diff_deg(a: f32, b: f32) -> f32 {
        // Newbie note: Create a mutable local variable that can be updated later.
        let mut d = normalize_angle_deg(a - b);
        // Newbie note: Check a condition and run this block only when it is true.
        if d > 180.0 {
            // Newbie note: Execute this statement: d -= 360.0;
            d -= 360.0;
        // Newbie note: End the current block of code.
        }
        // Newbie note: Execute this statement: d.abs()
        d.abs()
    // Newbie note: End the current block of code.
    }

    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[test]
    // Newbie note: Declare a function/method that performs a specific task.
    fn angle_normalization_is_stable() {
        // Newbie note: Assert that this condition is true; tests fail if it is not.
        assert!((normalize_angle_deg(190.0) + 170.0).abs() < 1e-5);
        // Newbie note: Assert that this condition is true; tests fail if it is not.
        assert!((normalize_angle_deg(-220.0) - 140.0).abs() < 1e-5);
    // Newbie note: End the current block of code.
    }

    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[test]
    // Newbie note: Declare a function/method that performs a specific task.
    fn linear_sampler_interpolates() {
        // Newbie note: Create a local variable for temporary data.
        let v = [0.0f32, 10.0];
        // Newbie note: Create a local variable for temporary data.
        let mid = sample_linear(&v, 0.5);
        // Newbie note: Assert that this condition is true; tests fail if it is not.
        assert!((mid - 5.0).abs() < 1e-5);
    // Newbie note: End the current block of code.
    }

    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[test]
    // Newbie note: Declare a function/method that performs a specific task.
    fn multichannel_path_produces_beam() {
        // Newbie note: Create a mutable local variable that can be updated later.
        let mut spatial = SpatialFilterScaffold::from_channels(3, 16_000, 4);
        // Newbie note: Create a local variable for temporary data.
        let a = vec![0.0f32; 15360];
        // Newbie note: Create a local variable for temporary data.
        let b = vec![0.0f32; 15360];
        // Newbie note: Create a local variable for temporary data.
        let c = vec![0.0f32; 15360];
        // Newbie note: Create a local variable for temporary data.
        let d = vec![0.0f32; 15360];
        // Newbie note: Create a local variable for temporary data.
        let channels: Vec<&[f32]> = vec![&a, &b, &c, &d];

        // Newbie note: Create a mutable local variable that can be updated later.
        let mut seen = 0usize;
        // Newbie note: Create a local variable for temporary data.
        let doa = spatial.process_multichannel(&channels, |_beam_id, _doa, beam| {
            // Newbie note: Execute this statement: assert_eq!(beam.len(), 15360);
            assert_eq!(beam.len(), 15360);
            // Newbie note: Execute this statement: seen += 1;
            seen += 1;
        // Newbie note: Execute this statement: });
        });

        // Newbie note: Assert that this condition is true; tests fail if it is not.
        assert!(doa.is_some());
        // Newbie note: Execute this statement: assert_eq!(seen, 3);
        assert_eq!(seen, 3);
    // Newbie note: End the current block of code.
    }

    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[test]
    // Newbie note: Declare a function/method that performs a specific task.
    fn doa_solver_matches_synthetic_pairwise_lags() {
        // Newbie note: Create a local variable for temporary data.
        let sample_rate = 16_000u32;
        // Newbie note: Create a local variable for temporary data.
        let sound_speed = 343.0f32;
        // Newbie note: Create a local variable for temporary data.
        let angle_gt = 35.0f32;
        // Newbie note: Create a local variable for temporary data.
        let mic_positions = default_geometry(4);
        // Newbie note: Create a local variable for temporary data.
        let angle_grid = build_angle_grid_deg(2.0);

        // Newbie note: Create a local variable for temporary data.
        let rad = angle_gt.to_radians();
        // Newbie note: Create a local variable for temporary data.
        let dir_x = rad.cos();
        // Newbie note: Create a local variable for temporary data.
        let dir_y = rad.sin();
        // Newbie note: Create a local variable for temporary data.
        let fs = sample_rate as f32;

        // Newbie note: Create a mutable local variable that can be updated later.
        let mut delays = vec![0.0f32; mic_positions.len()];
        // Newbie note: Loop over values and run this code for each one.
        for (idx, pos) in mic_positions.iter().enumerate() {
            // Newbie note: Execute this statement: delays[idx] = -(pos.x_m * dir_x + pos.y_m * dir_y) * fs / sound_speed;
            delays[idx] = -(pos.x_m * dir_x + pos.y_m * dir_y) * fs / sound_speed;
        // Newbie note: End the current block of code.
        }

        // Newbie note: Create a mutable local variable that can be updated later.
        let mut observed = Vec::new();
        // Newbie note: Loop over values and run this code for each one.
        for i in 0..mic_positions.len() {
            // Newbie note: Loop over values and run this code for each one.
            for j in (i + 1)..mic_positions.len() {
                // Newbie note: Start a new block for: observed.push(PairLag.
                observed.push(PairLag {
                    // Newbie note: Execute this statement: i,
                    i,
                    // Newbie note: Execute this statement: j,
                    j,
                    // Newbie note: Execute this statement: lag_samples: -(delays[j] - delays[i]),
                    lag_samples: -(delays[j] - delays[i]),
                    // Newbie note: Execute this statement: weight: mic_positions[i].pair_distance_m(mic_positions[j]).max(0.01),
                    weight: mic_positions[i].pair_distance_m(mic_positions[j]).max(0.01),
                // Newbie note: Execute this statement: });
                });
            // Newbie note: End the current block of code.
            }
        // Newbie note: End the current block of code.
        }

        // Newbie note: Create a mutable local variable that can be updated later.
        let mut doa_delay_samples = Vec::new();
        // Newbie note: Create a local variable for temporary data.
        let est = estimate_doa_from_lags(
            // Newbie note: Execute this statement: sample_rate,
            sample_rate,
            // Newbie note: Execute this statement: sound_speed,
            sound_speed,
            // Newbie note: Execute this statement: &mic_positions,
            &mic_positions,
            // Newbie note: Execute this statement: &mut doa_delay_samples,
            &mut doa_delay_samples,
            // Newbie note: Execute this statement: &angle_grid,
            &angle_grid,
            // Newbie note: Execute this statement: &observed,
            &observed,
        // Newbie note: Execute this statement: );
        );

        // Newbie note: Assert that this condition is true; tests fail if it is not.
        assert!(
            // Newbie note: Execute this statement: angle_diff_deg(est, angle_gt) <= 6.0,
            angle_diff_deg(est, angle_gt) <= 6.0,
            // Newbie note: Execute this statement: "estimated angle {est} too far from ground truth {angle_gt}"
            "estimated angle {est} too far from ground truth {angle_gt}"
        // Newbie note: Execute this statement: );
        );
    // Newbie note: End the current block of code.
    }
// Newbie note: End the current block of code.
}
