pub struct MovingAverage {
    window: usize,
    class_count: usize,
    index: usize,
    filled: usize,
    updates_since_refresh: usize,
    history: Vec<f32>,
    accum: Vec<f32>,
    output: Vec<f32>,
}

impl MovingAverage {
    pub fn new(window: usize) -> Self {
        Self {
            window: window.max(1),
            class_count: 0,
            index: 0,
            filled: 0,
            updates_since_refresh: 0,
            history: Vec::new(),
            accum: Vec::new(),
            output: Vec::new(),
        }
    }

    #[inline]
    pub fn update(&mut self, values: &[f32]) -> &[f32] {
        if self.class_count != values.len() {
            self.class_count = values.len();
            self.index = 0;
            self.filled = 0;
            self.updates_since_refresh = 0;
            self.history = vec![0.0; self.window * self.class_count];
            self.accum = vec![0.0; self.class_count];
            self.output = vec![0.0; self.class_count];
        }

        let full = self.filled == self.window;
        if !full {
            self.filled += 1;
        }
        let inv_denom = 1.0 / self.filled as f32;

        for (i, &val) in values.iter().enumerate().take(self.class_count) {
            let hist_idx = i * self.window + self.index;
            if full {
                self.accum[i] -= self.history[hist_idx];
            }
            self.history[hist_idx] = val;
            self.accum[i] += val;
            self.output[i] = self.accum[i] * inv_denom;
        }

        self.index = (self.index + 1) % self.window;
        self.updates_since_refresh += 1;

        // Periodically recompute accumulators from scratch to prevent
        // floating-point drift from the incremental add/subtract pattern.
        if self.updates_since_refresh >= self.window {
            self.refresh_accum();
            self.updates_since_refresh = 0;
        }

        &self.output
    }

    /// Recompute accumulators by summing the history ring, eliminating
    /// any accumulated floating-point rounding error.
    fn refresh_accum(&mut self) {
        for i in 0..self.class_count {
            let base = i * self.window;
            let mut sum = 0.0f32;
            for slot in 0..self.filled {
                sum += self.history[base + slot];
            }
            self.accum[i] = sum;
        }
    }
}

pub struct Hysteresis {
    on_threshold: f32,
    off_threshold: f32,
    state: Vec<bool>,
}

impl Hysteresis {
    pub fn new(on_threshold: f32, off_threshold: f32) -> Self {
        let (on, off) = if on_threshold >= off_threshold {
            (on_threshold, off_threshold)
        } else {
            (off_threshold, on_threshold)
        };

        Self {
            on_threshold: on,
            off_threshold: off,
            state: Vec::new(),
        }
    }

    #[inline]
    pub fn update(&mut self, values: &[f32]) -> &[bool] {
        if self.state.len() != values.len() {
            self.state = vec![false; values.len()];
        }

        for (is_active, &score) in self.state.iter_mut().zip(values.iter()) {
            if *is_active {
                if score < self.off_threshold {
                    *is_active = false;
                }
            } else if score >= self.on_threshold {
                *is_active = true;
            }
        }

        &self.state
    }
}

#[cfg(test)]
mod tests {
    use super::{Hysteresis, MovingAverage};

    #[test]
    fn moving_average_tracks_window() {
        let mut ma = MovingAverage::new(2);
        assert_eq!(ma.update(&[1.0, 3.0]), [1.0, 3.0]);
        assert_eq!(ma.update(&[3.0, 5.0]), [2.0, 4.0]);
        assert_eq!(ma.update(&[5.0, 7.0]), [4.0, 6.0]);
    }

    #[test]
    fn moving_average_does_not_drift_over_many_updates() {
        let window = 4;
        let mut ma = MovingAverage::new(window);
        // Feed a constant value for many iterations. Due to the periodic
        // refresh, the accumulator should stay exact.
        let constant = [0.1f32, 0.3];
        for _ in 0..10_000 {
            ma.update(&constant);
        }
        let result = ma.update(&constant);
        // With perfect accumulation, the result should be exactly the constant.
        for (i, &v) in result.iter().enumerate() {
            assert!(
                (v - constant[i]).abs() < 1e-7,
                "drift detected at class {i}: expected {}, got {v}",
                constant[i]
            );
        }
    }

    #[test]
    fn hysteresis_latches_until_off_threshold() {
        let mut h = Hysteresis::new(0.6, 0.4);
        assert_eq!(h.update(&[0.5]), [false]);
        assert_eq!(h.update(&[0.7]), [true]);
        assert_eq!(h.update(&[0.45]), [true]);
        assert_eq!(h.update(&[0.35]), [false]);
    }
}
