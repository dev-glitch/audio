// Newbie note: Declare a public struct (a custom data type with named fields).
pub struct MovingAverage {
    // Newbie note: Execute this statement: window: usize,
    window: usize,
    // Newbie note: Execute this statement: class_count: usize,
    class_count: usize,
    // Newbie note: Execute this statement: index: usize,
    index: usize,
    // Newbie note: Execute this statement: filled: usize,
    filled: usize,
    // Newbie note: Execute this statement: history: Vec<f32>,
    history: Vec<f32>,
    // Newbie note: Execute this statement: accum: Vec<f32>,
    accum: Vec<f32>,
    // Newbie note: Execute this statement: output: Vec<f32>,
    output: Vec<f32>,
// Newbie note: End the current block of code.
}

// Newbie note: Start an implementation block that adds methods to a type.
impl MovingAverage {
    // Newbie note: Declare a public function/method that other modules can call.
    pub fn new(window: usize) -> Self {
        // Newbie note: Start a new block for: Self.
        Self {
            // Newbie note: Execute this statement: window: window.max(1),
            window: window.max(1),
            // Newbie note: Execute this statement: class_count: 0,
            class_count: 0,
            // Newbie note: Execute this statement: index: 0,
            index: 0,
            // Newbie note: Execute this statement: filled: 0,
            filled: 0,
            // Newbie note: Execute this statement: history: Vec::new(),
            history: Vec::new(),
            // Newbie note: Execute this statement: accum: Vec::new(),
            accum: Vec::new(),
            // Newbie note: Execute this statement: output: Vec::new(),
            output: Vec::new(),
        // Newbie note: End the current block of code.
        }
    // Newbie note: End the current block of code.
    }

    // Newbie note: Declare a public function/method that other modules can call.
    pub fn update(&mut self, values: &[f32]) -> &[f32] {
        // Newbie note: Check a condition and run this block only when it is true.
        if self.class_count != values.len() {
            // Newbie note: Execute this statement: self.class_count = values.len();
            self.class_count = values.len();
            // Newbie note: Execute this statement: self.index = 0;
            self.index = 0;
            // Newbie note: Execute this statement: self.filled = 0;
            self.filled = 0;
            // Newbie note: Execute this statement: self.history = vec![0.0; self.window * self.class_count];
            self.history = vec![0.0; self.window * self.class_count];
            // Newbie note: Execute this statement: self.accum = vec![0.0; self.class_count];
            self.accum = vec![0.0; self.class_count];
            // Newbie note: Execute this statement: self.output = vec![0.0; self.class_count];
            self.output = vec![0.0; self.class_count];
        // Newbie note: End the current block of code.
        }

        // Newbie note: Create a local variable for temporary data.
        let base = self.index * self.class_count;

        // Newbie note: Check a condition and run this block only when it is true.
        if self.filled == self.window {
            // Newbie note: Loop over values and run this code for each one.
            for (i, acc) in self.accum.iter_mut().enumerate() {
                // Newbie note: Execute this statement: *acc -= self.history[base + i];
                *acc -= self.history[base + i];
            // Newbie note: End the current block of code.
            }
        // Newbie note: Start a new block for: } else.
        } else {
            // Newbie note: Execute this statement: self.filled += 1;
            self.filled += 1;
        // Newbie note: End the current block of code.
        }

        // Newbie note: Loop over values and run this code for each one.
        for (i, &val) in values.iter().enumerate() {
            // Newbie note: Execute this statement: self.history[base + i] = val;
            self.history[base + i] = val;
            // Newbie note: Execute this statement: self.accum[i] += val;
            self.accum[i] += val;
        // Newbie note: End the current block of code.
        }

        // Newbie note: Create a local variable for temporary data.
        let denom = self.filled as f32;
        // Newbie note: Loop over values and run this code for each one.
        for (i, out) in self.output.iter_mut().enumerate() {
            // Newbie note: Execute this statement: *out = self.accum[i] / denom;
            *out = self.accum[i] / denom;
        // Newbie note: End the current block of code.
        }

        // Newbie note: Execute this statement: self.index = (self.index + 1) % self.window;
        self.index = (self.index + 1) % self.window;
        // Newbie note: Execute this statement: &self.output
        &self.output
    // Newbie note: End the current block of code.
    }
// Newbie note: End the current block of code.
}

// Newbie note: Declare a public struct (a custom data type with named fields).
pub struct Hysteresis {
    // Newbie note: Execute this statement: on_threshold: f32,
    on_threshold: f32,
    // Newbie note: Execute this statement: off_threshold: f32,
    off_threshold: f32,
    // Newbie note: Execute this statement: state: Vec<bool>,
    state: Vec<bool>,
// Newbie note: End the current block of code.
}

// Newbie note: Start an implementation block that adds methods to a type.
impl Hysteresis {
    // Newbie note: Declare a public function/method that other modules can call.
    pub fn new(on_threshold: f32, off_threshold: f32) -> Self {
        // Newbie note: Create a local variable for temporary data.
        let (on, off) = if on_threshold >= off_threshold {
            // Newbie note: Execute this statement: (on_threshold, off_threshold)
            (on_threshold, off_threshold)
        // Newbie note: Start a new block for: } else.
        } else {
            // Newbie note: Execute this statement: (off_threshold, on_threshold)
            (off_threshold, on_threshold)
        // Newbie note: End the current block and complete this statement.
        };

        // Newbie note: Start a new block for: Self.
        Self {
            // Newbie note: Execute this statement: on_threshold: on,
            on_threshold: on,
            // Newbie note: Execute this statement: off_threshold: off,
            off_threshold: off,
            // Newbie note: Execute this statement: state: Vec::new(),
            state: Vec::new(),
        // Newbie note: End the current block of code.
        }
    // Newbie note: End the current block of code.
    }

    // Newbie note: Declare a public function/method that other modules can call.
    pub fn update(&mut self, values: &[f32]) -> &[bool] {
        // Newbie note: Check a condition and run this block only when it is true.
        if self.state.len() != values.len() {
            // Newbie note: Execute this statement: self.state = vec![false; values.len()];
            self.state = vec![false; values.len()];
        // Newbie note: End the current block of code.
        }

        // Newbie note: Loop over values and run this code for each one.
        for (is_active, &score) in self.state.iter_mut().zip(values.iter()) {
            // Newbie note: Check a condition and run this block only when it is true.
            if *is_active {
                // Newbie note: Check a condition and run this block only when it is true.
                if score < self.off_threshold {
                    // Newbie note: Execute this statement: *is_active = false;
                    *is_active = false;
                // Newbie note: End the current block of code.
                }
            // Newbie note: Start a new block for: } else if score >= self.on_threshold.
            } else if score >= self.on_threshold {
                // Newbie note: Execute this statement: *is_active = true;
                *is_active = true;
            // Newbie note: End the current block of code.
            }
        // Newbie note: End the current block of code.
        }

        // Newbie note: Execute this statement: &self.state
        &self.state
    // Newbie note: End the current block of code.
    }
// Newbie note: End the current block of code.
}

// Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
#[cfg(test)]
// Newbie note: Declare an internal module for organizing related code.
mod tests {
    // Newbie note: Import a name so this file can refer to it directly.
    use super::{Hysteresis, MovingAverage};

    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[test]
    // Newbie note: Declare a function/method that performs a specific task.
    fn moving_average_tracks_window() {
        // Newbie note: Create a mutable local variable that can be updated later.
        let mut ma = MovingAverage::new(2);
        // Newbie note: Assert a condition in tests; execution fails if it is not true.
        assert_eq!(ma.update(&[1.0, 3.0]), [1.0, 3.0]);
        // Newbie note: Assert a condition in tests; execution fails if it is not true.
        assert_eq!(ma.update(&[3.0, 5.0]), [2.0, 4.0]);
        // Newbie note: Assert a condition in tests; execution fails if it is not true.
        assert_eq!(ma.update(&[5.0, 7.0]), [4.0, 6.0]);
    // Newbie note: End the current block of code.
    }

    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[test]
    // Newbie note: Declare a function/method that performs a specific task.
    fn hysteresis_latches_until_off_threshold() {
        // Newbie note: Create a mutable local variable that can be updated later.
        let mut h = Hysteresis::new(0.6, 0.4);
        // Newbie note: Assert a condition in tests; execution fails if it is not true.
        assert_eq!(h.update(&[0.5]), [false]);
        // Newbie note: Assert a condition in tests; execution fails if it is not true.
        assert_eq!(h.update(&[0.7]), [true]);
        // Newbie note: Assert a condition in tests; execution fails if it is not true.
        assert_eq!(h.update(&[0.45]), [true]);
        // Newbie note: Assert a condition in tests; execution fails if it is not true.
        assert_eq!(h.update(&[0.35]), [false]);
    // Newbie note: End the current block of code.
    }
// Newbie note: End the current block of code.
}
