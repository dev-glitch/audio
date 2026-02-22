use anyhow::{bail, Context, Result};
use serde::Deserialize;
use std::path::Path;

#[derive(Debug, Deserialize)]
struct LinearArtifactMember {
    #[serde(default)]
    scaler_mean: Vec<f32>,
    #[serde(default)]
    scaler_std: Vec<f32>,
    #[serde(default)]
    weights: Vec<f32>,
    bias: f32,
}

#[derive(Debug, Deserialize)]
struct PlattCalibrationArtifact {
    #[serde(rename = "type")]
    calibration_type: String,
    a: f32,
    b: f32,
}

#[derive(Debug, Deserialize)]
struct RecommendedThresholdsArtifact {
    on: f32,
    off: f32,
    #[serde(default)]
    objective: String,
}

#[derive(Debug, Deserialize)]
struct CustomHeadArtifact {
    #[serde(default)]
    version: Option<u32>,
    #[serde(rename = "type")]
    artifact_type: String,
    #[serde(default)]
    model_type: Option<String>,
    #[serde(default)]
    class_names: Vec<String>,
    feature_dim: usize,
    #[serde(default)]
    scaler_mean: Vec<f32>,
    #[serde(default)]
    scaler_std: Vec<f32>,
    #[serde(default)]
    weights: Vec<f32>,
    #[serde(default)]
    bias: f32,
    #[serde(default)]
    ensemble_members: Vec<LinearArtifactMember>,
    #[serde(default)]
    calibration: Option<PlattCalibrationArtifact>,
    #[serde(default)]
    recommended_thresholds: Option<RecommendedThresholdsArtifact>,
    #[serde(default)]
    extra_yamnet_class_ids: Vec<usize>,
}

struct RawLinearModel {
    raw_weights: Vec<f32>,
    raw_bias: f32,
}

struct PlattCalibration {
    a: f32,
    b: f32,
}

struct RecommendedThresholds {
    on: f32,
    off: f32,
    objective: String,
}

enum CustomHeadModel {
    BinaryLogReg(RawLinearModel),
    BinaryLogRegEnsemble(Vec<RawLinearModel>),
}

pub struct CustomHead {
    feature_dim: usize,
    positive_label: String,
    model: CustomHeadModel,
    calibration: Option<PlattCalibration>,
    recommended_thresholds: Option<RecommendedThresholds>,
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

    pub fn model_type(&self) -> &'static str {
        match self.model {
            CustomHeadModel::BinaryLogReg(_) => "binary_logreg",
            CustomHeadModel::BinaryLogRegEnsemble(_) => "binary_logreg_ensemble",
        }
    }

    pub fn has_artifact_calibration(&self) -> bool {
        self.calibration.is_some()
    }

    pub fn recommended_thresholds(&self) -> Option<(f32, f32, &str)> {
        self.recommended_thresholds
            .as_ref()
            .map(|t| (t.on, t.off, t.objective.as_str()))
    }

    pub fn extra_yamnet_class_ids(&self) -> &[usize] {
        &self.extra_yamnet_class_ids
    }

    pub fn score_prob(&self, features: &[f32]) -> Result<f32> {
        self.score_prob_with_options(features, true)
    }

    pub fn score_prob_with_options(
        &self,
        features: &[f32],
        use_artifact_calibration: bool,
    ) -> Result<f32> {
        let z = self.score_logit(features)?;
        let z = if use_artifact_calibration {
            if let Some(cal) = &self.calibration {
                cal.a.mul_add(z, cal.b)
            } else {
                z
            }
        } else {
            z
        };
        Ok(sigmoid(z))
    }

    fn score_logit(&self, features: &[f32]) -> Result<f32> {
        if features.len() != self.feature_dim {
            bail!(
                "Feature length mismatch: head expects {}, got {}",
                self.feature_dim,
                features.len()
            );
        }

        let dim = self.feature_dim;
        let score_single = |linear: &RawLinearModel| -> f32 {
            let mut z = linear.raw_bias;
            let feat_ptr = features.as_ptr();
            let w_ptr = linear.raw_weights.as_ptr();
            let mut i = 0usize;
            while i < dim {
                // Safety: `features` and `raw_weights` lengths were validated to `feature_dim`.
                let f = unsafe { *feat_ptr.add(i) };
                let w = unsafe { *w_ptr.add(i) };
                z = f.mul_add(w, z);
                i += 1;
            }
            z
        };

        let z = match &self.model {
            CustomHeadModel::BinaryLogReg(linear) => score_single(linear),
            CustomHeadModel::BinaryLogRegEnsemble(members) => {
                let sum = members.iter().map(score_single).sum::<f32>();
                sum / members.len() as f32
            }
        };
        if !z.is_finite() {
            bail!("head produced non-finite logit");
        }
        Ok(z)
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

        let model_type = artifact
            .model_type
            .as_deref()
            .unwrap_or("binary_logreg")
            .to_string();

        let model = match model_type.as_str() {
            "binary_logreg" => {
                let linear = build_raw_linear(
                    "root model",
                    artifact.feature_dim,
                    &artifact.scaler_mean,
                    &artifact.scaler_std,
                    &artifact.weights,
                    artifact.bias,
                )?;
                CustomHeadModel::BinaryLogReg(linear)
            }
            "binary_logreg_ensemble" => {
                if artifact.ensemble_members.is_empty() {
                    bail!("model_type=binary_logreg_ensemble requires non-empty ensemble_members");
                }
                let mut members = Vec::with_capacity(artifact.ensemble_members.len());
                for (idx, member) in artifact.ensemble_members.iter().enumerate() {
                    let linear = build_raw_linear(
                        &format!("ensemble_members[{idx}]"),
                        artifact.feature_dim,
                        &member.scaler_mean,
                        &member.scaler_std,
                        &member.weights,
                        member.bias,
                    )?;
                    members.push(linear);
                }
                CustomHeadModel::BinaryLogRegEnsemble(members)
            }
            other => {
                bail!(
                    "Unsupported model_type '{}' (expected binary_logreg or binary_logreg_ensemble)",
                    other
                );
            }
        };

        let calibration = if let Some(cal) = artifact.calibration {
            if cal.calibration_type != "platt" {
                bail!(
                    "Unsupported calibration type '{}' (expected 'platt')",
                    cal.calibration_type
                );
            }
            if !cal.a.is_finite() || !cal.b.is_finite() {
                bail!("calibration coefficients must be finite");
            }
            Some(PlattCalibration { a: cal.a, b: cal.b })
        } else {
            None
        };

        let recommended_thresholds = if let Some(t) = artifact.recommended_thresholds {
            if !t.on.is_finite() || !t.off.is_finite() {
                bail!("recommended_thresholds values must be finite");
            }
            if !(0.0..=1.0).contains(&t.on) || !(0.0..=1.0).contains(&t.off) {
                bail!("recommended_thresholds values must be in [0, 1]");
            }
            let (on, off) = if t.on >= t.off {
                (t.on, t.off)
            } else {
                (t.off, t.on)
            };
            Some(RecommendedThresholds {
                on,
                off,
                objective: if t.objective.is_empty() {
                    "balanced_f1".to_string()
                } else {
                    t.objective
                },
            })
        } else {
            None
        };

        // Keep behavior stable with current artifacts (version 2/3/4).
        let _version = artifact.version.unwrap_or(2);
        let positive_label = artifact
            .class_names
            .get(1)
            .cloned()
            .unwrap_or_else(|| "human_vocalization".to_string());

        Ok(Self {
            feature_dim: artifact.feature_dim,
            positive_label,
            model,
            calibration,
            recommended_thresholds,
            extra_yamnet_class_ids: artifact.extra_yamnet_class_ids,
        })
    }
}

fn build_raw_linear(
    ctx: &str,
    feature_dim: usize,
    scaler_mean: &[f32],
    scaler_std: &[f32],
    weights: &[f32],
    bias: f32,
) -> Result<RawLinearModel> {
    if scaler_mean.len() != feature_dim {
        bail!(
            "{}: scaler_mean len {} != feature_dim {}",
            ctx,
            scaler_mean.len(),
            feature_dim
        );
    }
    if scaler_std.len() != feature_dim {
        bail!(
            "{}: scaler_std len {} != feature_dim {}",
            ctx,
            scaler_std.len(),
            feature_dim
        );
    }
    if weights.len() != feature_dim {
        bail!(
            "{}: weights len {} != feature_dim {}",
            ctx,
            weights.len(),
            feature_dim
        );
    }
    if !bias.is_finite() {
        bail!("{}: bias must be finite", ctx);
    }
    ensure_finite_array(&format!("{ctx}.scaler_mean"), scaler_mean)?;
    ensure_finite_array(&format!("{ctx}.scaler_std"), scaler_std)?;
    ensure_finite_array(&format!("{ctx}.weights"), weights)?;

    let mut raw_weights = vec![0.0f32; feature_dim];
    let mut raw_bias = bias;
    for idx in 0..feature_dim {
        let std = if scaler_std[idx].abs() < 1e-6 {
            1.0
        } else {
            scaler_std[idx]
        };
        let alpha = weights[idx] / std;
        if !alpha.is_finite() {
            bail!("{ctx}: derived raw weight at index {} is not finite", idx);
        }
        raw_weights[idx] = alpha;
        raw_bias = (-alpha).mul_add(scaler_mean[idx], raw_bias);
    }
    if !raw_bias.is_finite() {
        bail!("{ctx}: derived raw bias is not finite");
    }

    Ok(RawLinearModel {
        raw_weights,
        raw_bias,
    })
}

#[inline]
fn sigmoid(z: f32) -> f32 {
    if z >= 0.0 {
        let ez = (-z).exp();
        1.0 / (1.0 + ez)
    } else {
        let ez = z.exp();
        ez / (1.0 + ez)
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
        assert_eq!(head.model_type(), "binary_logreg");
    }

    #[test]
    fn parser_accepts_v4_with_calibration_and_thresholds() {
        let raw = r#"{
            "version": 4,
            "type": "binary_logreg",
            "model_type": "binary_logreg",
            "class_names": ["background", "human_presence_nonresp"],
            "feature_dim": 3,
            "scaler_mean": [0.0, 0.0, 0.0],
            "scaler_std": [1.0, 1.0, 1.0],
            "weights": [0.4, -0.2, 0.1],
            "bias": 0.3,
            "calibration": {"type": "platt", "a": 1.2, "b": -0.1},
            "recommended_thresholds": {"on": 0.62, "off": 0.48, "objective": "balanced_f1"}
        }"#;

        let artifact = parse_artifact(raw).expect("parse should succeed");
        let head = CustomHead::from_artifact(artifact).expect("head should build");
        assert!(head.has_artifact_calibration());
        let thresholds = head
            .recommended_thresholds()
            .expect("thresholds should exist");
        assert_eq!(thresholds.0, 0.62);
        assert_eq!(thresholds.1, 0.48);
        assert_eq!(thresholds.2, "balanced_f1");
    }

    #[test]
    fn ensemble_scoring_is_stable_and_finite() {
        let raw = r#"{
            "version": 4,
            "type": "binary_logreg",
            "model_type": "binary_logreg_ensemble",
            "class_names": ["background", "human_presence_nonresp"],
            "feature_dim": 3,
            "ensemble_members": [
                {
                    "scaler_mean": [0.0, 0.0, 0.0],
                    "scaler_std": [1.0, 1.0, 1.0],
                    "weights": [1.0, 0.0, -1.0],
                    "bias": 0.0
                },
                {
                    "scaler_mean": [0.0, 0.0, 0.0],
                    "scaler_std": [1.0, 1.0, 1.0],
                    "weights": [0.5, 0.5, -0.5],
                    "bias": 0.2
                }
            ],
            "calibration": {"type": "platt", "a": 1.0, "b": 0.0}
        }"#;

        let artifact = parse_artifact(raw).expect("parse should succeed");
        let head = CustomHead::from_artifact(artifact).expect("head should build");
        assert_eq!(head.model_type(), "binary_logreg_ensemble");
        let features = [0.25f32, -0.75, 2.0];

        let baseline = head
            .score_prob_with_options(&features, true)
            .expect("score should succeed");
        assert!((0.0..=1.0).contains(&baseline));
        assert!(baseline.is_finite());

        for _ in 0..64 {
            let value = head
                .score_prob_with_options(&features, true)
                .expect("score should succeed");
            assert!(
                (value - baseline).abs() <= f32::EPSILON * 16.0,
                "score drifted: baseline={baseline}, value={value}"
            );
            assert!((0.0..=1.0).contains(&value));
            assert!(value.is_finite());
        }
    }
}
