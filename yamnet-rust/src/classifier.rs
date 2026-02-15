// Newbie note: Import a name so this file can refer to it directly.
use anyhow::{Context, Result};
// Newbie note: Import a name so this file can refer to it directly.
use csv::ReaderBuilder;
// Newbie note: Import a name so this file can refer to it directly.
use std::cmp::Ordering;
// Newbie note: Import a name so this file can refer to it directly.
use std::fs::File;
// Newbie note: Import a name so this file can refer to it directly.
use std::path::Path;

// Newbie note: Declare a public struct (a custom data type with named fields).
pub struct Classifier {
    // Newbie note: Execute this statement: class_names: Vec<String>, // Indexed by class ID
    class_names: Vec<String>, // Indexed by class ID
// Newbie note: End the current block of code.
}

// Newbie note: Start an implementation block that adds methods to a type.
impl Classifier {
    // Newbie note: Declare a public function/method that other modules can call.
    pub fn new<P: AsRef<Path>>(class_map_path: P) -> Result<Self> {
        // Newbie note: Create a local variable for temporary data.
        let file = File::open(class_map_path).context("Failed to open class map CSV")?;
        // Newbie note: Create a mutable local variable that can be updated later.
        let mut rdr = ReaderBuilder::new().has_headers(true).from_reader(file);

        // Newbie note: Create a mutable local variable that can be updated later.
        let mut class_names = Vec::new();

        // Newbie note: Loop over values and run this code for each one.
        for result in rdr.records() {
            // Newbie note: Create a local variable for temporary data.
            let record = result?;
            // format: index, mid, display_name
            // Newbie note: Create a local variable for temporary data.
            let id: usize = record[0].parse()?;
            // Newbie note: Create a local variable for temporary data.
            let display_name = record[2].to_string();

            // Newbie note: Check a condition and run this block only when it is true.
            if id >= class_names.len() {
                // Newbie note: Execute this statement: class_names.resize(id + 1, String::new());
                class_names.resize(id + 1, String::new());
            // Newbie note: End the current block of code.
            }
            // Newbie note: Execute this statement: class_names[id] = display_name;
            class_names[id] = display_name;
        // Newbie note: End the current block of code.
        }

        // Newbie note: Execute this statement: Ok(Classifier { class_names })
        Ok(Classifier { class_names })
    // Newbie note: End the current block of code.
    }

    // Newbie note: Declare a public function/method that other modules can call.
    pub fn get_top_k(&self, predictions: &[f32], k: usize) -> Vec<(usize, f32)> {
        // Newbie note: Create a mutable local variable that can be updated later.
        let mut out = Vec::with_capacity(k.min(predictions.len()));
        // Newbie note: Execute this statement: self.get_top_k_into(predictions, k, &mut out);
        self.get_top_k_into(predictions, k, &mut out);
        // Newbie note: Execute this statement: out
        out
    // Newbie note: End the current block of code.
    }

    // Newbie note: Declare a public function/method that other modules can call.
    pub fn get_top_k_into(&self, predictions: &[f32], k: usize, out: &mut Vec<(usize, f32)>) {
        // Newbie note: Execute this statement: out.clear();
        out.clear();
        // Newbie note: Create a local variable for temporary data.
        let k = k.min(predictions.len());
        // Newbie note: Check a condition and run this block only when it is true.
        if k == 0 {
            // Newbie note: Execute this statement: return;
            return;
        // Newbie note: End the current block of code.
        }

        // Newbie note: Loop over values and run this code for each one.
        for (idx, &score) in predictions.iter().enumerate() {
            // Newbie note: Check a condition and run this block only when it is true.
            if !score.is_finite() {
                // Newbie note: Skip the rest of this loop iteration and move to the next one.
                continue;
            // Newbie note: End the current block of code.
            }

            // Newbie note: Check a condition and run this block only when it is true.
            if out.len() < k {
                // Newbie note: Execute this statement: out.push((idx, score));
                out.push((idx, score));
                // Newbie note: Check a condition and run this block only when it is true.
                if out.len() == k {
                    // Newbie note: Execute this statement: out.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));
                    out.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));
                // Newbie note: End the current block of code.
                }
                // Newbie note: Skip the rest of this loop iteration and move to the next one.
                continue;
            // Newbie note: End the current block of code.
            }

            // Newbie note: Check a condition and run this block only when it is true.
            if score <= out[k - 1].1 {
                // Newbie note: Skip the rest of this loop iteration and move to the next one.
                continue;
            // Newbie note: End the current block of code.
            }

            // Newbie note: Execute this statement: out[k - 1] = (idx, score);
            out[k - 1] = (idx, score);
            // Newbie note: Create a mutable local variable that can be updated later.
            let mut i = k - 1;
            // Newbie note: Repeat this block while the condition stays true.
            while i > 0 && out[i].1 > out[i - 1].1 {
                // Newbie note: Execute this statement: out.swap(i, i - 1);
                out.swap(i, i - 1);
                // Newbie note: Execute this statement: i -= 1;
                i -= 1;
            // Newbie note: End the current block of code.
            }
        // Newbie note: End the current block of code.
        }

        // Newbie note: Check a condition and run this block only when it is true.
        if out.len() < k {
            // Newbie note: Execute this statement: out.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));
            out.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));
        // Newbie note: End the current block of code.
        }
    // Newbie note: End the current block of code.
    }

    // Newbie note: Declare a public function/method that other modules can call.
    pub fn check_targets(&self, predictions: &[f32], threshold: f32) -> Vec<(usize, f32)> {
        // Newbie note: Create a mutable local variable that can be updated later.
        let mut out = Vec::with_capacity(TARGET_CLASS_IDS.len());
        // Newbie note: Execute this statement: self.check_targets_into(predictions, threshold, &mut out);
        self.check_targets_into(predictions, threshold, &mut out);
        // Newbie note: Execute this statement: out
        out
    // Newbie note: End the current block of code.
    }

    // Newbie note: Declare a public function/method that other modules can call.
    pub fn check_targets_into(
        // Newbie note: Execute this statement: &self,
        &self,
        // Newbie note: Execute this statement: predictions: &[f32],
        predictions: &[f32],
        // Newbie note: Execute this statement: threshold: f32,
        threshold: f32,
        // Newbie note: Execute this statement: out: &mut Vec<(usize, f32)>,
        out: &mut Vec<(usize, f32)>,
    // Newbie note: Start a new block for: ).
    ) {
        // Newbie note: Execute this statement: out.clear();
        out.clear();
        // Newbie note: Loop over values and run this code for each one.
        for &id in &TARGET_CLASS_IDS {
            // Newbie note: Check a condition and run this block only when it is true.
            if let Some(&score) = predictions.get(id) {
                // Newbie note: Check a condition and run this block only when it is true.
                if score >= threshold {
                    // Newbie note: Execute this statement: out.push((id, score));
                    out.push((id, score));
                // Newbie note: End the current block of code.
                }
            // Newbie note: End the current block of code.
            }
        // Newbie note: End the current block of code.
        }
    // Newbie note: End the current block of code.
    }

    // Newbie note: Declare a public function/method that other modules can call.
    pub fn check_targets_from_state(
        // Newbie note: Execute this statement: &self,
        &self,
        // Newbie note: Execute this statement: predictions: &[f32],
        predictions: &[f32],
        // Newbie note: Execute this statement: states: &[bool],
        states: &[bool],
    // Newbie note: Start a new block for: ) -> Vec<(usize, f32)>.
    ) -> Vec<(usize, f32)> {
        // Newbie note: Create a mutable local variable that can be updated later.
        let mut out = Vec::with_capacity(TARGET_CLASS_IDS.len());
        // Newbie note: Execute this statement: self.check_targets_from_state_into(predictions, states, &mut out);
        self.check_targets_from_state_into(predictions, states, &mut out);
        // Newbie note: Execute this statement: out
        out
    // Newbie note: End the current block of code.
    }

    // Newbie note: Declare a public function/method that other modules can call.
    pub fn check_targets_from_state_into(
        // Newbie note: Execute this statement: &self,
        &self,
        // Newbie note: Execute this statement: predictions: &[f32],
        predictions: &[f32],
        // Newbie note: Execute this statement: states: &[bool],
        states: &[bool],
        // Newbie note: Execute this statement: out: &mut Vec<(usize, f32)>,
        out: &mut Vec<(usize, f32)>,
    // Newbie note: Start a new block for: ).
    ) {
        // Newbie note: Execute this statement: out.clear();
        out.clear();
        // Newbie note: Loop over values and run this code for each one.
        for &id in &TARGET_CLASS_IDS {
            // Newbie note: Create a local variable for temporary data.
            let is_active = states.get(id).copied().unwrap_or(false);
            // Newbie note: Check a condition and run this block only when it is true.
            if is_active {
                // Newbie note: Check a condition and run this block only when it is true.
                if let Some(&score) = predictions.get(id) {
                    // Newbie note: Execute this statement: out.push((id, score));
                    out.push((id, score));
                // Newbie note: End the current block of code.
                }
            // Newbie note: End the current block of code.
            }
        // Newbie note: End the current block of code.
        }
    // Newbie note: End the current block of code.
    }

    // Newbie note: Declare a public function/method that other modules can call.
    pub fn class_name(&self, idx: usize) -> &str {
        // Newbie note: Execute this statement: self.class_names
        self.class_names
            // Newbie note: Execute this statement: .get(idx)
            .get(idx)
            // Newbie note: Execute this statement: .map(String::as_str)
            .map(String::as_str)
            // Newbie note: Execute this statement: .filter(|s| !s.is_empty())
            .filter(|s| !s.is_empty())
            // Newbie note: Execute this statement: .unwrap_or("Unknown")
            .unwrap_or("Unknown")
    // Newbie note: End the current block of code.
    }

    // Newbie note: Declare a public function/method that other modules can call.
    pub fn target_label(&self, idx: usize) -> &str {
        // Newbie note: Branch on pattern matches to handle different cases cleanly.
        match idx {
            // Newbie note: Execute this statement: 418 => "🚨 SCREAM",
            418 => "🚨 SCREAM",
            // Newbie note: Execute this statement: 0 => "🗣️  SPEECH",
            0 => "🗣️  SPEECH",
            // Newbie note: Execute this statement: _ => self.class_name(idx),
            _ => self.class_name(idx),
        // Newbie note: End the current block of code.
        }
    // Newbie note: End the current block of code.
    }
// Newbie note: End the current block of code.
}

// Keep the built-in "target" set conservative to avoid false positives in noisy rescue settings.
// (Top-K output still shows whatever the model thinks is most likely.)
// Newbie note: Define a constant value that does not change at runtime.
const TARGET_CLASS_IDS: [usize; 2] = [418, 0];
