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

    #[test]
    fn test_get_top_k_basic() {
        let classifier = Classifier { class_names: vec![] };
        let predictions = vec![0.1, 0.5, 0.2, 0.9, 0.4];
        let top_2 = classifier.get_top_k(&predictions, 2);
        assert_eq!(top_2, vec![(3, 0.9), (1, 0.5)]);
    }

    #[test]
    fn test_get_top_k_empty() {
        let classifier = Classifier { class_names: vec![] };
        let predictions: Vec<f32> = vec![];
        let top_3 = classifier.get_top_k(&predictions, 3);
        assert_eq!(top_3, vec![]);
    }

    #[test]
    fn test_get_top_k_zero() {
        let classifier = Classifier { class_names: vec![] };
        let predictions = vec![0.1, 0.5, 0.2, 0.9, 0.4];
        let top_0 = classifier.get_top_k(&predictions, 0);
        assert_eq!(top_0, vec![]);
    }

    #[test]
    fn test_get_top_k_greater_than_len() {
        let classifier = Classifier { class_names: vec![] };
        let predictions = vec![0.5, 0.2];
        let top_5 = classifier.get_top_k(&predictions, 5);
        assert_eq!(top_5, vec![(0, 0.5), (1, 0.2)]);
    }

    #[test]
    fn test_get_top_k_non_finite() {
        let classifier = Classifier { class_names: vec![] };
        let predictions = vec![0.5, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.2];
        let top_3 = classifier.get_top_k(&predictions, 3);
        // The implementation skips all non-finite values.
        assert_eq!(top_3, vec![(0, 0.5), (4, 0.2)]);
    }

    #[test]
    fn test_get_top_k_equal_scores() {
        let classifier = Classifier { class_names: vec![] };
        let predictions = vec![0.5, 0.5, 0.5];
        let top_2 = classifier.get_top_k(&predictions, 2);
        assert_eq!(top_2.len(), 2);
        assert_eq!(top_2[0].1, 0.5);
        assert_eq!(top_2[1].1, 0.5);
    }
}
