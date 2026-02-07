use anyhow::{bail, Context, Result};
use serde::Deserialize;
use std::path::Path;

#[derive(Deserialize)]
struct CustomHeadArtifact {
    #[serde(rename = "type", default)]
    artifact_type: String,
    #[serde(default)]
    class_names: Vec<String>,
    feature_dim: usize,
    scaler_mean: Vec<f32>,
    scaler_std: Vec<f32>,
    weights: Vec<f32>,
    bias: f32,
}

pub struct CustomHead {
    feature_dim: usize,
    positive_label: String,
    scaler_mean: Vec<f32>,
    scaler_inv_std: Vec<f32>,
    weights: Vec<f32>,
    bias: f32,
}

impl CustomHead {
    pub fn from_json<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path = path.as_ref();
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("Failed to read custom head JSON at {}", path.display()))?;
        let artifact: CustomHeadArtifact = serde_json::from_str(&raw)
            .with_context(|| format!("Failed to parse custom head JSON at {}", path.display()))?;
        Self::from_artifact(artifact)
    }

    pub fn feature_dim(&self) -> usize {
        self.feature_dim
    }

    pub fn positive_label(&self) -> &str {
        &self.positive_label
    }

    pub fn score_prob(&self, features: &[f32]) -> Result<f32> {
        if features.len() != self.feature_dim {
            bail!(
                "Feature length mismatch: head expects {}, got {}",
                self.feature_dim,
                features.len()
            );
        }

        let mut z = self.bias;
        for i in 0..self.feature_dim {
            let normalized = (features[i] - self.scaler_mean[i]) * self.scaler_inv_std[i];
            z += normalized * self.weights[i];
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

        let scaler_inv_std = artifact
            .scaler_std
            .iter()
            .map(|v| if v.abs() < 1e-6 { 1.0 } else { 1.0 / *v })
            .collect();
        let positive_label = artifact
            .class_names
            .get(1)
            .cloned()
            .unwrap_or_else(|| "human_vocalization".to_string());

        Ok(Self {
            feature_dim: artifact.feature_dim,
            positive_label,
            scaler_mean: artifact.scaler_mean,
            scaler_inv_std,
            weights: artifact.weights,
            bias: artifact.bias,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{CustomHead, CustomHeadArtifact};

    #[test]
    fn custom_head_scores_high_for_positive_direction() {
        let artifact = CustomHeadArtifact {
            artifact_type: "binary_logreg".to_string(),
            class_names: vec!["background".to_string(), "human_vocalization".to_string()],
            feature_dim: 2,
            scaler_mean: vec![0.0, 0.0],
            scaler_std: vec![1.0, 1.0],
            weights: vec![2.0, -2.0],
            bias: 0.0,
        };

        let head = CustomHead::from_artifact(artifact).expect("head should parse");
        let positive = head.score_prob(&[1.0, -1.0]).expect("score should succeed");
        let negative = head.score_prob(&[-1.0, 1.0]).expect("score should succeed");

        assert!(positive > 0.95);
        assert!(negative < 0.05);
    }
}
