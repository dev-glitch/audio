use anyhow::{Context, Result};
use csv::ReaderBuilder;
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

    pub fn get_top_k(&self, predictions: &[f32], k: usize) -> Vec<(usize, f32)> {
        let k = k.min(predictions.len());
        if k == 0 {
            return Vec::new();
        }
        let mut top: Vec<(usize, f32)> = Vec::with_capacity(k);

        for (idx, &score) in predictions.iter().enumerate() {
            if top.len() < k {
                top.push((idx, score));
                continue;
            }

            let mut min_idx = 0usize;
            let mut min_score = top[0].1;
            for (i, &(_, s)) in top.iter().enumerate().skip(1) {
                if s < min_score {
                    min_score = s;
                    min_idx = i;
                }
            }
            if score > min_score {
                top[min_idx] = (idx, score);
            }
        }

        top.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        top
    }

    pub fn check_targets(&self, predictions: &[f32], threshold: f32) -> Vec<(usize, f32)> {
        let mut alerts = Vec::new();
        for &id in &TARGET_CLASS_IDS {
            if let Some(&score) = predictions.get(id) {
                if score >= threshold {
                    alerts.push((id, score));
                }
            }
        }
        alerts
    }

    pub fn check_targets_from_state(
        &self,
        predictions: &[f32],
        states: &[bool],
    ) -> Vec<(usize, f32)> {
        let mut alerts = Vec::new();
        for &id in &TARGET_CLASS_IDS {
            let is_active = states.get(id).copied().unwrap_or(false);
            if is_active {
                if let Some(&score) = predictions.get(id) {
                    alerts.push((id, score));
                }
            }
        }
        alerts
    }

    pub fn class_name(&self, idx: usize) -> &str {
        self.class_names
            .get(idx)
            .map(String::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or("Unknown")
    }

    pub fn target_label(&self, idx: usize) -> &str {
        match idx {
            418 => "🚨 SCREAM",
            37 => "😤 BREATHING",
            448 => "⌨️  TYPING",
            0 => "🗣️  SPEECH",
            494 => "🔇 SILENCE",
            _ => self.class_name(idx),
        }
    }
}

const TARGET_CLASS_IDS: [usize; 5] = [418, 37, 448, 0, 494];
