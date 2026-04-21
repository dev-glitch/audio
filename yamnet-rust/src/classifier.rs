use anyhow::{Context, Result};
use csv::ReaderBuilder;
use std::cmp::Ordering;
use std::fs::File;
use std::path::Path;

pub struct Classifier {
    class_names: Vec<String>, // Indexed by class ID
    human_vocalization_ids: Vec<usize>,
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

        let human_vocalization_ids = class_names
            .iter()
            .enumerate()
            .filter_map(|(idx, name)| is_human_vocalization_name(name).then_some(idx))
            .collect();

        Ok(Classifier {
            class_names,
            human_vocalization_ids,
        })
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

    pub fn best_human_vocalization(&self, predictions: &[f32]) -> Option<(usize, f32)> {
        let mut best: Option<(usize, f32)> = None;
        for &idx in &self.human_vocalization_ids {
            let Some(&score) = predictions.get(idx) else {
                continue;
            };
            if !score.is_finite() {
                continue;
            }
            if let Some((_, best_score)) = best {
                if score <= best_score {
                    continue;
                }
            }
            best = Some((idx, score));
        }
        best
    }
}

const HUMAN_VOCAL_INCLUDE_TOKENS: &[&str] = &[
    "speech",
    "speaking",
    "conversation",
    "babbl",
    "shout",
    "yell",
    "scream",
    "whisper",
    "laugh",
    "giggle",
    "cry",
    "sob",
    "wail",
    "moan",
    "sing",
    "chant",
    "hum",
    "groan",
    "grunt",
    "breath",
    "wheeze",
    "gasp",
    "cough",
    "sneeze",
    "sniff",
    "burp",
    "hiccup",
    "cheer",
];

const HUMAN_VOCAL_EXCLUDE_TOKENS: &[&str] = &[
    "bird",
    "whale",
    "singing bowl",
    "vocal music",
    "car passing",
    "reversing beeps",
    "whistle",
    "synthetic",
    "synthesizer",
    "mains hum",
    "steam whistle",
    "train whistle",
];

fn is_human_vocalization_name(name: &str) -> bool {
    let normalized = name.to_ascii_lowercase();
    if HUMAN_VOCAL_EXCLUDE_TOKENS
        .iter()
        .any(|token| normalized.contains(token))
    {
        return false;
    }
    HUMAN_VOCAL_INCLUDE_TOKENS
        .iter()
        .any(|token| normalized.contains(token))
}

// Keep the built-in "target" set conservative to avoid false positives in noisy rescue settings.
// (Top-K output still shows whatever the model thinks is most likely.)
const TARGET_CLASS_IDS: [usize; 2] = [418, 0];

#[cfg(test)]
impl Classifier {
    /// Convenience wrapper for tests — allocates a new Vec.
    pub fn get_top_k(&self, predictions: &[f32], k: usize) -> Vec<(usize, f32)> {
        let mut out = Vec::with_capacity(k.min(predictions.len()));
        self.get_top_k_into(predictions, k, &mut out);
        out
    }

    /// Convenience wrapper for tests — allocates a new Vec.
    pub fn check_targets(&self, predictions: &[f32], threshold: f32) -> Vec<(usize, f32)> {
        let mut out = Vec::with_capacity(TARGET_CLASS_IDS.len());
        self.check_targets_into(predictions, threshold, &mut out);
        out
    }

    /// Convenience wrapper for tests — allocates a new Vec.
    pub fn check_targets_from_state(
        &self,
        predictions: &[f32],
        states: &[bool],
    ) -> Vec<(usize, f32)> {
        let mut out = Vec::with_capacity(TARGET_CLASS_IDS.len());
        self.check_targets_from_state_into(predictions, states, &mut out);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::{is_human_vocalization_name, Classifier};
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    static TEMP_CLASS_MAP_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn write_temp_class_map(contents: &str) -> PathBuf {
        let timestamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system time should be after epoch")
            .as_nanos();
        let counter = TEMP_CLASS_MAP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "yamnet-class-map-{}-{timestamp}-{counter}.csv",
            std::process::id()
        ));
        fs::write(&path, contents).expect("should write temp class map");
        path
    }

    #[test]
    fn human_vocalization_name_filter_accepts_expected_labels() {
        assert!(is_human_vocalization_name("Speech"));
        assert!(is_human_vocalization_name("Whispering"));
        assert!(is_human_vocalization_name("Crying, sobbing"));
        assert!(is_human_vocalization_name("Breathing"));
    }

    #[test]
    fn human_vocalization_name_filter_rejects_non_human_collisions() {
        assert!(!is_human_vocalization_name(
            "Bird vocalization, bird call, bird song"
        ));
        assert!(!is_human_vocalization_name("Whale vocalization"));
        assert!(!is_human_vocalization_name("Vocal music"));
        assert!(!is_human_vocalization_name("Train whistle"));
        assert!(!is_human_vocalization_name("Synthetic singing"));
    }

    #[test]
    fn classifier_loads_sparse_class_map_rows() {
        let path = write_temp_class_map(
            "index,mid,display_name\n0,/m/speech,Speech\n3,/m/typing,Typing\n418,/m/scream,Scream\n",
        );
        let classifier = Classifier::new(&path).expect("classifier should load csv");
        fs::remove_file(&path).expect("temp class map should be removed");

        assert_eq!(classifier.class_name(0), "Speech");
        assert_eq!(classifier.class_name(3), "Typing");
        assert_eq!(classifier.class_name(418), "Scream");
        assert_eq!(classifier.class_name(999), "Unknown");
    }

    #[test]
    fn classifier_top_k_is_sorted_descending() {
        let path = write_temp_class_map(
            "index,mid,display_name\n0,/m/speech,Speech\n1,/m/typing,Typing\n2,/m/scream,Scream\n3,/m/breathing,Breathing\n",
        );
        let classifier = Classifier::new(&path).expect("classifier should load csv");
        fs::remove_file(&path).expect("temp class map should be removed");

        let top = classifier.get_top_k(&[0.40, 0.95, 0.60, 0.20], 3);
        assert_eq!(top, vec![(1, 0.95), (2, 0.60), (0, 0.40)]);
    }

    #[test]
    fn classifier_target_checks_respect_threshold() {
        let path = write_temp_class_map(
            "index,mid,display_name\n0,/m/speech,Speech\n418,/m/scream,Scream\n",
        );
        let classifier = Classifier::new(&path).expect("classifier should load csv");
        fs::remove_file(&path).expect("temp class map should be removed");

        let mut predictions = vec![0.0f32; 419];
        predictions[0] = 0.11;
        predictions[418] = 0.09;

        assert_eq!(
            classifier.check_targets(&predictions, 0.10),
            vec![(0, 0.11)]
        );
        assert_eq!(
            classifier.check_targets(&predictions, 0.08),
            vec![(418, 0.09), (0, 0.11)]
        );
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
