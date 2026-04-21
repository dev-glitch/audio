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

    // Helper to create a classifier with dummy class names.
    fn create_dummy_classifier() -> Classifier {
        let mut class_names = vec![String::new(); 500];
        class_names[0] = "Speech".to_string();
        class_names[418] = "Scream".to_string();
        class_names[42] = "Dog bark".to_string();
        Classifier { class_names }
    }

    #[test]
    fn test_new_classifier_from_csv() {
        let dir = std::env::temp_dir();
        let file_path = dir.join("test_class_map.csv");

        let csv_content = "\
index,mid,display_name
0,/m/09x0r,Speech
42,/m/0bt9lr,Dog
418,/m/03qc9zr,Scream
";
        {
            let mut file = File::create(&file_path).expect("Failed to create temp csv");
            file.write_all(csv_content.as_bytes()).expect("Failed to write temp csv");
        }

        let classifier = Classifier::new(&file_path).expect("Failed to create Classifier");
        assert_eq!(classifier.class_name(0), "Speech");
        assert_eq!(classifier.class_name(42), "Dog");
        assert_eq!(classifier.class_name(418), "Scream");
        assert_eq!(classifier.class_name(1), "Unknown"); // Not in CSV

        std::fs::remove_file(file_path).expect("Failed to remove temp csv");
    }

    #[test]
    fn test_get_top_k() {
        let classifier = create_dummy_classifier();
        let predictions = vec![0.1, 0.5, 0.2, 0.9, 0.3];

        let top_3 = classifier.get_top_k(&predictions, 3);
        assert_eq!(top_3.len(), 3);
        assert_eq!(top_3[0], (3, 0.9));
        assert_eq!(top_3[1], (1, 0.5));
        assert_eq!(top_3[2], (4, 0.3));

        // Test with k > len
        let top_10 = classifier.get_top_k(&predictions, 10);
        assert_eq!(top_10.len(), 5);

        // Test with empty predictions
        let empty_preds: Vec<f32> = Vec::new();
        let top_empty = classifier.get_top_k(&empty_preds, 3);
        assert!(top_empty.is_empty());

        // Test k = 0
        let top_0 = classifier.get_top_k(&predictions, 0);
        assert!(top_0.is_empty());
    }

    #[test]
    fn test_get_top_k_with_nan_and_inf() {
        let classifier = create_dummy_classifier();
        let predictions = vec![0.1, std::f32::NAN, 0.8, std::f32::INFINITY, 0.5];

        let top_k = classifier.get_top_k(&predictions, 3);
        // Should ignore NaN and INFINITY since they aren't finite.
        assert_eq!(top_k.len(), 3);
        assert_eq!(top_k[0], (2, 0.8));
        assert_eq!(top_k[1], (4, 0.5));
        assert_eq!(top_k[2], (0, 0.1));
    }

    #[test]
    fn test_check_targets() {
        let classifier = create_dummy_classifier();
        let mut predictions = vec![0.0; 500];

        predictions[0] = 0.6;   // Target
        predictions[418] = 0.8; // Target
        predictions[42] = 0.9;  // Non-target

        let alerts = classifier.check_targets(&predictions, 0.7);
        // Only 418 should cross 0.7
        assert_eq!(alerts.len(), 1);
        assert_eq!(alerts[0], (418, 0.8));

        let alerts_low = classifier.check_targets(&predictions, 0.5);
        // Both targets cross 0.5
        assert_eq!(alerts_low.len(), 2);
        // check_targets iterates over TARGET_CLASS_IDS which is [418, 0]
        assert_eq!(alerts_low[0], (418, 0.8));
        assert_eq!(alerts_low[1], (0, 0.6));
    }

    #[test]
    fn test_check_targets_from_state() {
        let classifier = create_dummy_classifier();
        let mut predictions = vec![0.0; 500];
        let mut states = vec![false; 500];

        predictions[0] = 0.6;
        predictions[418] = 0.8;

        // Activate 0 but not 418
        states[0] = true;

        let alerts = classifier.check_targets_from_state(&predictions, &states);
        assert_eq!(alerts.len(), 1);
        assert_eq!(alerts[0], (0, 0.6));
    }

    #[test]
    fn test_class_name() {
        let classifier = create_dummy_classifier();
        assert_eq!(classifier.class_name(0), "Speech");
        assert_eq!(classifier.class_name(418), "Scream");
        assert_eq!(classifier.class_name(42), "Dog bark");
        assert_eq!(classifier.class_name(999), "Unknown"); // Out of bounds
    }

    #[test]
    fn test_target_label() {
        let classifier = create_dummy_classifier();
        // Target labels override the class name for these specific IDs
        assert_eq!(classifier.target_label(0), "🗣️  SPEECH");
        assert_eq!(classifier.target_label(418), "🚨 SCREAM");

        // Non-target returns class name
        assert_eq!(classifier.target_label(42), "Dog bark");
        assert_eq!(classifier.target_label(999), "Unknown");
    }
}
