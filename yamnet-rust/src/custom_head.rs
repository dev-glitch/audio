use anyhow::{bail, Context, Result};
use std::path::Path;

#[derive(serde::Deserialize)]
struct CustomHeadArtifact {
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
        Self::from_artifact(artifact)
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

        // Runtime uses precomputed raw linear form:
        // z = dot(raw_weights, features) + raw_bias
        let mut z = self.raw_bias;
        for (&feature, &weight) in features.iter().zip(self.raw_weights.iter()) {
            z += feature * weight;
        }

        // Stable sigmoid for large |z|.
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
            bail!("Invalid custom head: feature_dim must be > 0");
        }

        if artifact.artifact_type != "binary_logreg" {
            bail!(
                "Unsupported custom head type: {} (expected binary_logreg)",
                artifact.artifact_type
            );
        }

        if artifact.scaler_mean.len() != artifact.feature_dim {
            bail!(
                "Invalid custom head: scaler_mean len {} != feature_dim {}",
                artifact.scaler_mean.len(),
                artifact.feature_dim
            );
        }
        if artifact.scaler_std.len() != artifact.feature_dim {
            bail!(
                "Invalid custom head: scaler_std len {} != feature_dim {}",
                artifact.scaler_std.len(),
                artifact.feature_dim
            );
        }
        if artifact.weights.len() != artifact.feature_dim {
            bail!(
                "Invalid custom head: weights len {} != feature_dim {}",
                artifact.weights.len(),
                artifact.feature_dim
            );
        }

        // Convert standardized logistic model to raw-feature-space linear model:
        // z = sum_j (((x_j - mean_j) / std_j) * w_j) + b
        //   = sum_j (x_j * (w_j / std_j)) + (b - sum_j(mean_j * w_j / std_j))
        let mut raw_weights = vec![0.0f32; artifact.feature_dim];
        let mut raw_bias = artifact.bias;
        for j in 0..artifact.feature_dim {
            let std = if artifact.scaler_std[j].abs() < 1e-6 {
                1.0
            } else {
                artifact.scaler_std[j]
            };
            let alpha = artifact.weights[j] / std;
            raw_weights[j] = alpha;
            raw_bias -= artifact.scaler_mean[j] * alpha;
        }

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
    serde_json::from_str(raw).context("Failed to parse JSON")
}

#[cfg(test)]
mod tests {
    use super::{parse_artifact, CustomHead, CustomHeadArtifact};

    #[test]
    fn artifact_parser_and_scorer_work() {
        let raw = r#"{
            "type": "binary_logreg",
            "class_names": ["background", "human_vocalization"],
            "feature_dim": 2,
            "scaler_mean": [0.0, 0.0],
            "scaler_std": [1.0, 1.0],
            "weights": [2.0, -2.0],
            "bias": 0.0
        }"#;

        let artifact: CustomHeadArtifact = parse_artifact(raw).expect("parse should succeed");
        let head = CustomHead::from_artifact(artifact).expect("head should build");
        let positive = head.score_prob(&[1.0, -1.0]).expect("score should succeed");
        let negative = head.score_prob(&[-1.0, 1.0]).expect("score should succeed");

        assert!(positive > 0.95);
        assert!(negative < 0.05);
    }
}
