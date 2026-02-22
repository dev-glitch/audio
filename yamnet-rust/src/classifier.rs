use anyhow::{Context, Result};
use csv::ReaderBuilder;
use std::cmp::Ordering;
use std::fs::File;
use std::path::Path;

pub struct Classifier {
    class_names: Vec<String>, // Indexed by class ID
}

impl Classifier {
    pub fn new<P: AsRef<Path>>(class_map_path: P) -> Result<Self> {
        let file = File::open(class_map_path).context("Failed to open class map CSV")?;
        let mut rdr = ReaderBuilder::new().has_headers(true).from_reader(file);

        let mut class_names = Vec::new();

        for result in rdr.records() {
            let record = result?;
            // format: index, mid, display_name
            let id: usize = record[0].parse()?;
            let display_name = record[2].to_string();

            if id >= class_names.len() {
                class_names.resize(id + 1, String::new());
            }
            class_names[id] = display_name;
        }

        Ok(Classifier { class_names })
    }

    #[allow(dead_code)]
    pub fn get_top_k(&self, predictions: &[f32], k: usize) -> Vec<(usize, f32)> {
        let mut out = Vec::with_capacity(k.min(predictions.len()));
        self.get_top_k_into(predictions, k, &mut out);
        out
    }

    #[inline]
    pub fn get_top_k_into(&self, predictions: &[f32], k: usize, out: &mut Vec<(usize, f32)>) {
        out.clear();
        let k = k.min(predictions.len());
        if k == 0 {
            return;
        }

        for (idx, &score) in predictions.iter().enumerate() {
            if !score.is_finite() {
                continue;
            }

            if out.len() < k {
                out.push((idx, score));
                if out.len() == k {
                    out.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));
                }
                continue;
            }

            if score <= out[k - 1].1 {
                continue;
            }

            out[k - 1] = (idx, score);
            let mut i = k - 1;
            while i > 0 && out[i].1 > out[i - 1].1 {
                out.swap(i, i - 1);
                i -= 1;
            }
        }

        if out.len() < k {
            out.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));
        }
    }

    #[allow(dead_code)]
    pub fn check_targets(&self, predictions: &[f32], threshold: f32) -> Vec<(usize, f32)> {
        let mut out = Vec::with_capacity(TARGET_CLASS_IDS.len());
        self.check_targets_into(predictions, threshold, &mut out);
        out
    }

    #[inline]
    pub fn check_targets_into(
        &self,
        predictions: &[f32],
        threshold: f32,
        out: &mut Vec<(usize, f32)>,
    ) {
        out.clear();
        for &id in &TARGET_CLASS_IDS {
            if let Some(&score) = predictions.get(id) {
                if score >= threshold {
                    out.push((id, score));
                }
            }
        }
    }

    #[allow(dead_code)]
    pub fn check_targets_from_state(
        &self,
        predictions: &[f32],
        states: &[bool],
    ) -> Vec<(usize, f32)> {
        let mut out = Vec::with_capacity(TARGET_CLASS_IDS.len());
        self.check_targets_from_state_into(predictions, states, &mut out);
        out
    }

    pub fn check_targets_from_state_into(
        &self,
        predictions: &[f32],
        states: &[bool],
        out: &mut Vec<(usize, f32)>,
    ) {
        out.clear();
        for &id in &TARGET_CLASS_IDS {
            let is_active = states.get(id).copied().unwrap_or(false);
            if is_active {
                if let Some(&score) = predictions.get(id) {
                    out.push((id, score));
                }
            }
        }
    }

    #[inline]
    pub fn class_name(&self, idx: usize) -> &str {
        self.class_names
            .get(idx)
            .map(String::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or("Unknown")
    }

    #[inline]
    pub fn target_label(&self, idx: usize) -> &str {
        match idx {
            418 => "🚨 SCREAM",
            0 => "🗣️  SPEECH",
            _ => self.class_name(idx),
        }
    }
}

// Keep the built-in "target" set conservative to avoid false positives in noisy rescue settings.
// (Top-K output still shows whatever the model thinks is most likely.)
const TARGET_CLASS_IDS: [usize; 2] = [418, 0];
