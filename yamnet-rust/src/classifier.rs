use anyhow::{Context, Result};
use csv::ReaderBuilder;
use std::cmp::Ordering;
use std::collections::BinaryHeap;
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
        let mut heap = BinaryHeap::with_capacity(k);

        for (idx, &score) in predictions.iter().enumerate() {
            if !score.is_finite() {
                continue;
            }
            let item = TopKMinItem { idx, score };
            if heap.len() < k {
                heap.push(item);
            } else if let Some(&min_item) = heap.peek() {
                if score > min_item.score {
                    let _ = heap.pop();
                    heap.push(item);
                }
            }
        }

        let mut top: Vec<(usize, f32)> = heap.into_iter().map(|x| (x.idx, x.score)).collect();
        top.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));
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
            0 => "🗣️  SPEECH",
            _ => self.class_name(idx),
        }
    }
}

// Keep the built-in "target" set conservative to avoid false positives in noisy rescue settings.
// (Top-K output still shows whatever the model thinks is most likely.)
const TARGET_CLASS_IDS: [usize; 2] = [418, 0];

#[derive(Clone, Copy, Debug)]
struct TopKMinItem {
    idx: usize,
    score: f32,
}

impl PartialEq for TopKMinItem {
    fn eq(&self, other: &Self) -> bool {
        self.idx == other.idx && self.score.to_bits() == other.score.to_bits()
    }
}

impl Eq for TopKMinItem {}

impl PartialOrd for TopKMinItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for TopKMinItem {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reverse ordering so BinaryHeap behaves like a min-heap on score.
        other
            .score
            .partial_cmp(&self.score)
            .unwrap_or(Ordering::Equal)
            .then_with(|| other.idx.cmp(&self.idx))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::NamedTempFile;

    #[test]
    fn test_classifier_new_valid_csv() {
        let mut temp_file = NamedTempFile::new().expect("Failed to create temp file");
        writeln!(temp_file, "index,mid,display_name").unwrap();
        writeln!(temp_file, "0,/m/09x0r,Speech").unwrap();
        writeln!(temp_file, "1,/m/05zppz,\"Male speech, man speaking\"").unwrap();
        writeln!(temp_file, "418,/m/01w250,Scream").unwrap();

        let classifier = Classifier::new(temp_file.path()).expect("Failed to create classifier");

        assert_eq!(classifier.class_names.len(), 419);
        assert_eq!(classifier.class_names[0], "Speech");
        assert_eq!(classifier.class_names[1], "Male speech, man speaking");
        assert_eq!(classifier.class_names[418], "Scream");
        assert_eq!(classifier.class_names[2], ""); // Uninitialized gaps are empty strings
    }

    #[test]
    fn test_classifier_missing_file() {
        let result = Classifier::new("non_existent_file.csv");
        assert!(result.is_err());
    }

    #[test]
    fn test_get_top_k() {
        let classifier = Classifier { class_names: vec![] };
        let predictions = vec![0.1, 0.5, 0.2, 0.9, std::f32::NAN, 0.4];

        // k = 0
        let top0 = classifier.get_top_k(&predictions, 0);
        assert!(top0.is_empty());

        // k = 3
        let top3 = classifier.get_top_k(&predictions, 3);
        assert_eq!(top3.len(), 3);
        assert_eq!(top3[0], (3, 0.9));
        assert_eq!(top3[1], (1, 0.5));
        assert_eq!(top3[2], (5, 0.4));

        // k larger than predictions (only finite scores are kept)
        let top_all = classifier.get_top_k(&predictions, 10);
        assert_eq!(top_all.len(), 5);
        assert_eq!(top_all[0], (3, 0.9));
        assert_eq!(top_all[4], (0, 0.1));
    }

    #[test]
    fn test_check_targets() {
        let classifier = Classifier { class_names: vec![] };
        let mut predictions = vec![0.0; 500]; // Target IDs are 0 and 418
        predictions[0] = 0.8;
        predictions[418] = 0.6;
        predictions[10] = 0.9; // Not a target

        let alerts = classifier.check_targets(&predictions, 0.7);
        assert_eq!(alerts.len(), 1);
        assert_eq!(alerts[0], (0, 0.8));

        let alerts_lower = classifier.check_targets(&predictions, 0.5);
        assert_eq!(alerts_lower.len(), 2);
        // Ordering should match iteration order in TARGET_CLASS_IDS which is [418, 0]
        assert_eq!(alerts_lower[0], (418, 0.6));
        assert_eq!(alerts_lower[1], (0, 0.8));
    }

    #[test]
    fn test_check_targets_from_state() {
        let classifier = Classifier { class_names: vec![] };
        let mut predictions = vec![0.0; 500];
        predictions[0] = 0.8;
        predictions[418] = 0.6;

        let mut states = vec![false; 500];
        states[418] = true; // Only 418 is active

        let alerts = classifier.check_targets_from_state(&predictions, &states);
        assert_eq!(alerts.len(), 1);
        assert_eq!(alerts[0], (418, 0.6));

        states[0] = true; // Both active
        let alerts_both = classifier.check_targets_from_state(&predictions, &states);
        assert_eq!(alerts_both.len(), 2);
        assert_eq!(alerts_both[0], (418, 0.6));
        assert_eq!(alerts_both[1], (0, 0.8));
    }

    #[test]
    fn test_class_name_and_target_label() {
        let mut class_names = vec!["".to_string(); 500];
        class_names[0] = "Speech".to_string();
        class_names[1] = "Other".to_string();
        class_names[418] = "Scream".to_string();

        let classifier = Classifier { class_names };

        assert_eq!(classifier.class_name(0), "Speech");
        assert_eq!(classifier.class_name(1), "Other");
        assert_eq!(classifier.class_name(2), "Unknown");
        assert_eq!(classifier.class_name(418), "Scream");

        assert_eq!(classifier.target_label(0), "🗣️  SPEECH");
        assert_eq!(classifier.target_label(1), "Other");
        assert_eq!(classifier.target_label(2), "Unknown");
        assert_eq!(classifier.target_label(418), "🚨 SCREAM");
    }
}
