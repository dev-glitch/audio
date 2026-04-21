use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

#[derive(Debug, Deserialize)]
pub struct MergeableHead {
    pub feature_dim: usize,
    #[serde(default = "default_feature_output")]
    pub feature_output: String,
    #[serde(default)]
    pub scaler_mean: Vec<f32>,
    #[serde(default)]
    pub scaler_std: Vec<f32>,
    #[serde(default)]
    pub weights: Vec<f32>,
    pub bias: f32,
    #[serde(default)]
    pub positive_labels: Vec<String>,
}

#[derive(Debug, Serialize)]
pub struct MergedHeadArtifact {
    pub version: u32,
    #[serde(rename = "type")]
    pub artifact_type: &'static str,
    pub head_name: String,
    pub class_names: Vec<String>,
    pub feature_output: String,
    pub feature_dim: usize,
    pub positive_labels: Vec<String>,
    pub scaler_mean: Vec<f32>,
    pub scaler_std: Vec<f32>,
    pub weights: Vec<f32>,
    pub bias: f32,
    pub meta: MergedHeadMeta,
}

#[derive(Debug, Serialize)]
pub struct MergedHeadMeta {
    pub merged_from: Vec<String>,
    pub merge_method: &'static str,
}

pub fn load_head(path: &Path) -> Result<MergeableHead> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("read head JSON {}", path.display()))?;
    let head: MergeableHead =
        serde_json::from_str(&raw).with_context(|| format!("parse head JSON {}", path.display()))?;
    validate_head(&head, path)?;
    Ok(head)
}

pub fn merge_heads(
    input_paths: &[PathBuf],
    head_name: &str,
    add_labels: &[String],
) -> Result<MergedHeadArtifact> {
    if input_paths.is_empty() {
        bail!("no inputs provided");
    }

    let heads = input_paths
        .iter()
        .map(|path| load_head(path))
        .collect::<Result<Vec<_>>>()?;

    let feature_dim = heads[0].feature_dim;
    let feature_output = heads[0].feature_output.clone();
    for (index, head) in heads.iter().enumerate().skip(1) {
        if head.feature_dim != feature_dim {
            bail!(
                "head {} feature_dim mismatch: expected {}, got {}",
                index,
                feature_dim,
                head.feature_dim
            );
        }
    }

    let mut positive_labels = BTreeSet::new();
    let mut merged_weights = vec![0.0f32; feature_dim];
    let mut merged_bias = 0.0f32;

    for head in &heads {
        let (raw_weights, raw_bias) = to_raw_linear(head)?;
        for (dst, value) in merged_weights.iter_mut().zip(raw_weights.iter()) {
            *dst += *value;
        }
        merged_bias += raw_bias;
        for label in &head.positive_labels {
            positive_labels.insert(label.clone());
        }
    }

    for label in add_labels {
        if !label.is_empty() {
            positive_labels.insert(label.clone());
        }
    }

    let count = heads.len() as f32;
    for weight in &mut merged_weights {
        *weight /= count;
    }
    merged_bias /= count;

    Ok(MergedHeadArtifact {
        version: 3,
        artifact_type: "binary_logreg",
        head_name: head_name.to_string(),
        class_names: vec!["background".to_string(), head_name.to_string()],
        feature_output,
        feature_dim,
        positive_labels: positive_labels.into_iter().collect(),
        scaler_mean: vec![0.0; feature_dim],
        scaler_std: vec![1.0; feature_dim],
        weights: merged_weights,
        bias: merged_bias,
        meta: MergedHeadMeta {
            merged_from: input_paths
                .iter()
                .map(|path| path.display().to_string())
                .collect(),
            merge_method: "average_raw_logit",
        },
    })
}

fn default_feature_output() -> String {
    "embeddings".to_string()
}

fn validate_head(head: &MergeableHead, path: &Path) -> Result<()> {
    if head.scaler_mean.len() != head.feature_dim {
        bail!(
            "{} scaler_mean length {} does not match feature_dim {}",
            path.display(),
            head.scaler_mean.len(),
            head.feature_dim
        );
    }
    if head.scaler_std.len() != head.feature_dim {
        bail!(
            "{} scaler_std length {} does not match feature_dim {}",
            path.display(),
            head.scaler_std.len(),
            head.feature_dim
        );
    }
    if head.weights.len() != head.feature_dim {
        bail!(
            "{} weights length {} does not match feature_dim {}",
            path.display(),
            head.weights.len(),
            head.feature_dim
        );
    }
    Ok(())
}

fn to_raw_linear(head: &MergeableHead) -> Result<(Vec<f32>, f32)> {
    if head.scaler_mean.len() != head.feature_dim
        || head.scaler_std.len() != head.feature_dim
        || head.weights.len() != head.feature_dim
    {
        bail!("feature vector lengths must match feature_dim {}", head.feature_dim);
    }

    let raw_weights = head
        .weights
        .iter()
        .zip(head.scaler_std.iter())
        .map(|(weight, std)| {
            if std.abs() < 1e-6 {
                *weight
            } else {
                *weight / *std
            }
        })
        .collect::<Vec<_>>();
    let offset = head
        .scaler_mean
        .iter()
        .zip(raw_weights.iter())
        .map(|(mean, raw_weight)| mean * raw_weight)
        .sum::<f32>();
    Ok((raw_weights, head.bias - offset))
}
