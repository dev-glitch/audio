use anyhow::{bail, Context, Result};
use serde::Deserialize;
use std::path::Path;

#[derive(Debug, Deserialize)]
struct CustomHeadArtifact {
    #[serde(default)]
    version: Option<u32>,
    #[serde(rename = "type")]
    artifact_type: String,
    #[serde(default)]
    class_names: Vec<String>,
    feature_dim: usize,
    scaler_mean: Vec<f32>,
    scaler_std: Vec<f32>,
    weights: Vec<f32>,
    bias: f32,
    #[serde(default)]
    extra_yamnet_class_ids: Vec<usize>,
}

pub struct CustomHead {
    feature_dim: usize,
    positive_label: String,
    raw_weights: Vec<f32>,
    raw_bias: f32,
    extra_yamnet_class_ids: Vec<usize>,
}

impl CustomHead {
    pub fn from_json<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path = path.as_ref();
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("Failed to read custom head JSON at {}", path.display()))?;
        let artifact = parse_artifact(&raw)
            .with_context(|| format!("Failed to parse custom head JSON at {}", path.display()))?;
        Self::from_artifact(artifact).with_context(|| {
            format!(
                "Invalid custom head artifact at {} (schema or numeric validation failed)",
                path.display()
            )
        })
    }

    pub fn feature_dim(&self) -> usize {
        self.feature_dim
    }

    pub fn positive_label(&self) -> &str {
        &self.positive_label
    }

    pub fn extra_yamnet_class_ids(&self) -> &[usize] {
        &self.extra_yamnet_class_ids
    }

    pub fn score_prob(&self, features: &[f32]) -> Result<f32> {
        if features.len() != self.feature_dim {
            bail!(
                "Feature length mismatch: head expects {}, got {}",
                self.feature_dim,
                features.len()
            );
        }

        let mut z = self.raw_bias;
        for (&feature, &weight) in features.iter().zip(self.raw_weights.iter()) {
            z += feature * weight;
        }

        let prob = if z >= 0.0 {
            let ez = (-z).exp();
            1.0 / (1.0 + ez)
        } else {
            let ez = z.exp();
            ez / (1.0 + ez)
        };
        Ok(prob)
    }

    fn from_artifact(artifact: CustomHeadArtifact) -> Result<Self> {
        if artifact.feature_dim == 0 {
            bail!("feature_dim must be > 0");
        }

        if artifact.artifact_type != "binary_logreg" {
            bail!(
                "Unsupported custom head type '{}' (expected 'binary_logreg')",
                artifact.artifact_type
            );
        }

        if artifact.scaler_mean.len() != artifact.feature_dim {
            bail!(
                "scaler_mean len {} != feature_dim {}",
                artifact.scaler_mean.len(),
                artifact.feature_dim
            );
        }
        if artifact.scaler_std.len() != artifact.feature_dim {
            bail!(
                "scaler_std len {} != feature_dim {}",
                artifact.scaler_std.len(),
                artifact.feature_dim
            );
        }
        if artifact.weights.len() != artifact.feature_dim {
            bail!(
                "weights len {} != feature_dim {}",
                artifact.weights.len(),
                artifact.feature_dim
            );
        }

        if !artifact.bias.is_finite() {
            bail!("bias must be finite");
        }
        ensure_finite_array("scaler_mean", &artifact.scaler_mean)?;
        ensure_finite_array("scaler_std", &artifact.scaler_std)?;
        ensure_finite_array("weights", &artifact.weights)?;

        let mut raw_weights = vec![0.0f32; artifact.feature_dim];
        let mut raw_bias = artifact.bias;
        for (idx, dst) in raw_weights.iter_mut().enumerate() {
            let std = if artifact.scaler_std[idx].abs() < 1e-6 {
                1.0
            } else {
                artifact.scaler_std[idx]
            };
            let alpha = artifact.weights[idx] / std;
            if !alpha.is_finite() {
                bail!("derived raw weight at index {} is not finite", idx);
            }
            *dst = alpha;
            raw_bias -= artifact.scaler_mean[idx] * alpha;
        }
        if !raw_bias.is_finite() {
            bail!("derived raw bias is not finite");
        }

        // Keep behavior stable with current artifacts (version 2/3).
        let _version = artifact.version.unwrap_or(2);
        let positive_label = artifact
            .class_names
            .get(1)
            .cloned()
            .unwrap_or_else(|| "human_vocalization".to_string());

        Ok(Self {
            feature_dim: artifact.feature_dim,
            positive_label,
            raw_weights,
            raw_bias,
            extra_yamnet_class_ids: artifact.extra_yamnet_class_ids,
        })
    }
}

fn parse_artifact(raw: &str) -> Result<CustomHeadArtifact> {
    serde_json::from_str::<CustomHeadArtifact>(raw)
        .context("serde_json failed to deserialize custom head artifact")
}

fn ensure_finite_array(field: &str, values: &[f32]) -> Result<()> {
    if let Some((idx, _)) = values.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        bail!("{} contains non-finite value at index {}", field, idx);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{parse_artifact, CustomHead};

    #[test]
    fn artifact_parser_and_scorer_work() {
        let raw = r#"{
            "version": 2,
            "type": "binary_logreg",
            "class_names": ["background", "human_vocalization"],
            "feature_dim": 2,
            "scaler_mean": [0.0, 0.0],
            "scaler_std": [1.0, 1.0],
            "weights": [2.0, -2.0],
            "bias": 0.0
        }"#;

        let artifact = parse_artifact(raw).expect("parse should succeed");
        let head = CustomHead::from_artifact(artifact).expect("head should build");
        let positive = head.score_prob(&[1.0, -1.0]).expect("score should succeed");
        let negative = head.score_prob(&[-1.0, 1.0]).expect("score should succeed");

        assert!(positive > 0.95);
        assert!(negative < 0.05);
    }

    #[test]
    fn parser_accepts_v3_artifact_shape() {
        let raw = r#"{
            "version": 3,
            "type": "binary_logreg",
            "head_name": "rescue_combined",
            "class_names": ["background", "rescue_combined"],
            "feature_output": "embeddings",
            "feature_dim": 3,
            "positive_labels": ["speech"],
            "scaler_mean": [0.0, 0.0, 0.0],
            "scaler_std": [1.0, 1.0, 1.0],
            "weights": [0.1, -0.2, 0.3],
            "bias": 0.0,
            "meta": {"merge_method": "average_raw_logit"},
            "extra_yamnet_class_ids": [52]
        }"#;

        let artifact = parse_artifact(raw).expect("parse should succeed");
        let head = CustomHead::from_artifact(artifact).expect("head should build");
        assert_eq!(head.feature_dim(), 3);
        assert_eq!(head.positive_label(), "rescue_combined");
        assert_eq!(head.extra_yamnet_class_ids(), [52usize].as_ref());
    }

    #[test]
    fn scorer_is_stable_and_finite_under_repeated_calls() {
        let raw = r#"{
            "type": "binary_logreg",
            "class_names": ["background", "rescue"],
            "feature_dim": 3,
            "scaler_mean": [0.0, 0.0, 0.0],
            "scaler_std": [1.0, 1.0, 1.0],
            "weights": [1.5, -0.5, 0.25],
            "bias": 0.1
        }"#;

        let artifact = parse_artifact(raw).expect("parse should succeed");
        let head = CustomHead::from_artifact(artifact).expect("head should build");
        let features = [0.25f32, -0.75, 2.0];

        let baseline = head.score_prob(&features).expect("score should succeed");
        assert!((0.0..=1.0).contains(&baseline));
        assert!(baseline.is_finite());

        for _ in 0..64 {
            let value = head.score_prob(&features).expect("score should succeed");
            assert!(
                (value - baseline).abs() <= f32::EPSILON * 16.0,
                "score drifted: baseline={baseline}, value={value}"
            );
            assert!((0.0..=1.0).contains(&value));
            assert!(value.is_finite());
        }
    }
}
