// Newbie note: Import a name so this file can refer to it directly.
use anyhow::{bail, Context, Result};
// Newbie note: Import a name so this file can refer to it directly.
use serde::Deserialize;
// Newbie note: Import a name so this file can refer to it directly.
use std::path::Path;

// Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
#[derive(Debug, Deserialize)]
// Newbie note: Declare a struct (a custom data type with named fields).
struct LinearArtifactMember {
    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[serde(default)]
    // Newbie note: Execute this statement: scaler_mean: Vec<f32>,
    scaler_mean: Vec<f32>,
    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[serde(default)]
    // Newbie note: Execute this statement: scaler_std: Vec<f32>,
    scaler_std: Vec<f32>,
    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[serde(default)]
    // Newbie note: Execute this statement: weights: Vec<f32>,
    weights: Vec<f32>,
    // Newbie note: Execute this statement: bias: f32,
    bias: f32,
// Newbie note: End the current block of code.
}

// Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
#[derive(Debug, Deserialize)]
// Newbie note: Declare a struct (a custom data type with named fields).
struct PlattCalibrationArtifact {
    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[serde(rename = "type")]
    // Newbie note: Execute this statement: calibration_type: String,
    calibration_type: String,
    // Newbie note: Execute this statement: a: f32,
    a: f32,
    // Newbie note: Execute this statement: b: f32,
    b: f32,
// Newbie note: End the current block of code.
}

// Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
#[derive(Debug, Deserialize)]
// Newbie note: Declare a struct (a custom data type with named fields).
struct RecommendedThresholdsArtifact {
    // Newbie note: Execute this statement: on: f32,
    on: f32,
    // Newbie note: Execute this statement: off: f32,
    off: f32,
    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[serde(default)]
    // Newbie note: Execute this statement: objective: String,
    objective: String,
// Newbie note: End the current block of code.
}

// Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
#[derive(Debug, Deserialize)]
// Newbie note: Declare a struct (a custom data type with named fields).
struct CustomHeadArtifact {
    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[serde(default)]
    // Newbie note: Execute this statement: version: Option<u32>,
    version: Option<u32>,
    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[serde(rename = "type")]
    // Newbie note: Execute this statement: artifact_type: String,
    artifact_type: String,
    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[serde(default)]
    // Newbie note: Execute this statement: model_type: Option<String>,
    model_type: Option<String>,
    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[serde(default)]
    // Newbie note: Execute this statement: class_names: Vec<String>,
    class_names: Vec<String>,
    // Newbie note: Execute this statement: feature_dim: usize,
    feature_dim: usize,
    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[serde(default)]
    // Newbie note: Execute this statement: scaler_mean: Vec<f32>,
    scaler_mean: Vec<f32>,
    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[serde(default)]
    // Newbie note: Execute this statement: scaler_std: Vec<f32>,
    scaler_std: Vec<f32>,
    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[serde(default)]
    // Newbie note: Execute this statement: weights: Vec<f32>,
    weights: Vec<f32>,
    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[serde(default)]
    // Newbie note: Execute this statement: bias: f32,
    bias: f32,
    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[serde(default)]
    // Newbie note: Execute this statement: ensemble_members: Vec<LinearArtifactMember>,
    ensemble_members: Vec<LinearArtifactMember>,
    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[serde(default)]
    // Newbie note: Execute this statement: calibration: Option<PlattCalibrationArtifact>,
    calibration: Option<PlattCalibrationArtifact>,
    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[serde(default)]
    // Newbie note: Execute this statement: recommended_thresholds: Option<RecommendedThresholdsArtifact>,
    recommended_thresholds: Option<RecommendedThresholdsArtifact>,
    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[serde(default)]
    // Newbie note: Execute this statement: extra_yamnet_class_ids: Vec<usize>,
    extra_yamnet_class_ids: Vec<usize>,
// Newbie note: End the current block of code.
}

// Newbie note: Declare a struct (a custom data type with named fields).
struct RawLinearModel {
    // Newbie note: Execute this statement: raw_weights: Vec<f32>,
    raw_weights: Vec<f32>,
    // Newbie note: Execute this statement: raw_bias: f32,
    raw_bias: f32,
// Newbie note: End the current block of code.
}

// Newbie note: Declare a struct (a custom data type with named fields).
struct PlattCalibration {
    // Newbie note: Execute this statement: a: f32,
    a: f32,
    // Newbie note: Execute this statement: b: f32,
    b: f32,
// Newbie note: End the current block of code.
}

// Newbie note: Declare a struct (a custom data type with named fields).
struct RecommendedThresholds {
    // Newbie note: Execute this statement: on: f32,
    on: f32,
    // Newbie note: Execute this statement: off: f32,
    off: f32,
    // Newbie note: Execute this statement: objective: String,
    objective: String,
// Newbie note: End the current block of code.
}

// Newbie note: Declare an enum so code can choose from named variants.
enum CustomHeadModel {
    // Newbie note: Execute this statement: BinaryLogReg(RawLinearModel),
    BinaryLogReg(RawLinearModel),
    // Newbie note: Execute this statement: BinaryLogRegEnsemble(Vec<RawLinearModel>),
    BinaryLogRegEnsemble(Vec<RawLinearModel>),
// Newbie note: End the current block of code.
}

// Newbie note: Declare a public struct (a custom data type with named fields).
pub struct CustomHead {
    // Newbie note: Execute this statement: feature_dim: usize,
    feature_dim: usize,
    // Newbie note: Execute this statement: positive_label: String,
    positive_label: String,
    // Newbie note: Execute this statement: model: CustomHeadModel,
    model: CustomHeadModel,
    // Newbie note: Execute this statement: calibration: Option<PlattCalibration>,
    calibration: Option<PlattCalibration>,
    // Newbie note: Execute this statement: recommended_thresholds: Option<RecommendedThresholds>,
    recommended_thresholds: Option<RecommendedThresholds>,
    // Newbie note: Execute this statement: extra_yamnet_class_ids: Vec<usize>,
    extra_yamnet_class_ids: Vec<usize>,
// Newbie note: End the current block of code.
}

// Newbie note: Start an implementation block that adds methods to a type.
impl CustomHead {
    // Newbie note: Declare a public function/method that other modules can call.
    pub fn from_json<P: AsRef<Path>>(path: P) -> Result<Self> {
        // Newbie note: Create a local variable for temporary data.
        let path = path.as_ref();
        // Newbie note: Create a local variable for temporary data.
        let raw = std::fs::read_to_string(path)
            // Newbie note: Execute this statement: .with_context(|| format!("Failed to read custom head JSON at {}", path.display()))?;
            .with_context(|| format!("Failed to read custom head JSON at {}", path.display()))?;
        // Newbie note: Create a local variable for temporary data.
        let artifact = parse_artifact(&raw)
            // Newbie note: Execute this statement: .with_context(|| format!("Failed to parse custom head JSON at {}", path.display()))?;
            .with_context(|| format!("Failed to parse custom head JSON at {}", path.display()))?;
        // Newbie note: Define trait requirements for this generic type parameter.
        Self::from_artifact(artifact).with_context(|| {
            // Newbie note: Execute this statement: format!(
            format!(
                // Newbie note: Execute this statement: "Invalid custom head artifact at {} (schema or numeric validation failed)",
                "Invalid custom head artifact at {} (schema or numeric validation failed)",
                // Newbie note: Execute this statement: path.display()
                path.display()
            // Newbie note: Close this grouped expression or argument list.
            )
        // Newbie note: Execute this statement: })
        })
    // Newbie note: End the current block of code.
    }

    // Newbie note: Declare a public function/method that other modules can call.
    pub fn feature_dim(&self) -> usize {
        // Newbie note: Execute this statement: self.feature_dim
        self.feature_dim
    // Newbie note: End the current block of code.
    }

    // Newbie note: Declare a public function/method that other modules can call.
    pub fn positive_label(&self) -> &str {
        // Newbie note: Execute this statement: &self.positive_label
        &self.positive_label
    // Newbie note: End the current block of code.
    }

    // Newbie note: Declare a public function/method that other modules can call.
    pub fn model_type(&self) -> &'static str {
        // Newbie note: Branch on pattern matches to handle different cases cleanly.
        match self.model {
            // Newbie note: Define trait requirements for this generic type parameter.
            CustomHeadModel::BinaryLogReg(_) => "binary_logreg",
            // Newbie note: Define trait requirements for this generic type parameter.
            CustomHeadModel::BinaryLogRegEnsemble(_) => "binary_logreg_ensemble",
        // Newbie note: End the current block of code.
        }
    // Newbie note: End the current block of code.
    }

    // Newbie note: Declare a public function/method that other modules can call.
    pub fn has_artifact_calibration(&self) -> bool {
        // Newbie note: Execute this statement: self.calibration.is_some()
        self.calibration.is_some()
    // Newbie note: End the current block of code.
    }

    // Newbie note: Declare a public function/method that other modules can call.
    pub fn recommended_thresholds(&self) -> Option<(f32, f32, &str)> {
        // Newbie note: Execute this statement: self.recommended_thresholds
        self.recommended_thresholds
            // Newbie note: Execute this statement: .as_ref()
            .as_ref()
            // Newbie note: Execute this statement: .map(|t| (t.on, t.off, t.objective.as_str()))
            .map(|t| (t.on, t.off, t.objective.as_str()))
    // Newbie note: End the current block of code.
    }

    // Newbie note: Declare a public function/method that other modules can call.
    pub fn extra_yamnet_class_ids(&self) -> &[usize] {
        // Newbie note: Execute this statement: &self.extra_yamnet_class_ids
        &self.extra_yamnet_class_ids
    // Newbie note: End the current block of code.
    }

    // Newbie note: Declare a public function/method that other modules can call.
    pub fn score_prob(&self, features: &[f32]) -> Result<f32> {
        // Newbie note: Execute this statement: self.score_prob_with_options(features, true)
        self.score_prob_with_options(features, true)
    // Newbie note: End the current block of code.
    }

    // Newbie note: Declare a public function/method that other modules can call.
    pub fn score_prob_with_options(
        // Newbie note: Execute this statement: &self,
        &self,
        // Newbie note: Execute this statement: features: &[f32],
        features: &[f32],
        // Newbie note: Execute this statement: use_artifact_calibration: bool,
        use_artifact_calibration: bool,
    // Newbie note: Start a new block for: ) -> Result<f32>.
    ) -> Result<f32> {
        // Newbie note: Create a local variable for temporary data.
        let z = self.score_logit(features)?;
        // Newbie note: Create a local variable for temporary data.
        let z = if use_artifact_calibration {
            // Newbie note: Check a condition and run this block only when it is true.
            if let Some(cal) = &self.calibration {
                // Newbie note: Execute this statement: cal.a * z + cal.b
                cal.a * z + cal.b
            // Newbie note: Start a new block for: } else.
            } else {
                // Newbie note: Execute this statement: z
                z
            // Newbie note: End the current block of code.
            }
        // Newbie note: Start a new block for: } else.
        } else {
            // Newbie note: Execute this statement: z
            z
        // Newbie note: End the current block and complete this statement.
        };
        // Newbie note: Execute this statement: Ok(sigmoid(z))
        Ok(sigmoid(z))
    // Newbie note: End the current block of code.
    }

    // Newbie note: Declare a function/method that performs a specific task.
    fn score_logit(&self, features: &[f32]) -> Result<f32> {
        // Newbie note: Check a condition and run this block only when it is true.
        if features.len() != self.feature_dim {
            // Newbie note: Execute this statement: bail!(
            bail!(
                // Newbie note: Execute this statement: "Feature length mismatch: head expects {}, got {}",
                "Feature length mismatch: head expects {}, got {}",
                // Newbie note: Execute this statement: self.feature_dim,
                self.feature_dim,
                // Newbie note: Execute this statement: features.len()
                features.len()
            // Newbie note: Execute this statement: );
            );
        // Newbie note: End the current block of code.
        }

        // Newbie note: Create a local variable for temporary data.
        let score_single = |linear: &RawLinearModel| -> f32 {
            // Newbie note: Create a mutable local variable that can be updated later.
            let mut z = linear.raw_bias;
            // Newbie note: Loop over values and run this code for each one.
            for (&feature, &weight) in features.iter().zip(linear.raw_weights.iter()) {
                // Newbie note: Execute this statement: z += feature * weight;
                z += feature * weight;
            // Newbie note: End the current block of code.
            }
            // Newbie note: Execute this statement: z
            z
        // Newbie note: End the current block and complete this statement.
        };

        // Newbie note: Create a local variable for temporary data.
        let z = match &self.model {
            // Newbie note: Define trait requirements for this generic type parameter.
            CustomHeadModel::BinaryLogReg(linear) => score_single(linear),
            // Newbie note: Define trait requirements for this generic type parameter.
            CustomHeadModel::BinaryLogRegEnsemble(members) => {
                // Newbie note: Create a local variable for temporary data.
                let sum = members.iter().map(score_single).sum::<f32>();
                // Newbie note: Execute this statement: sum / members.len() as f32
                sum / members.len() as f32
            // Newbie note: End the current block of code.
            }
        // Newbie note: End the current block and complete this statement.
        };
        // Newbie note: Check a condition and run this block only when it is true.
        if !z.is_finite() {
            // Newbie note: Execute this statement: bail!("head produced non-finite logit");
            bail!("head produced non-finite logit");
        // Newbie note: End the current block of code.
        }
        // Newbie note: Execute this statement: Ok(z)
        Ok(z)
    // Newbie note: End the current block of code.
    }

    // Newbie note: Declare a function/method that performs a specific task.
    fn from_artifact(artifact: CustomHeadArtifact) -> Result<Self> {
        // Newbie note: Check a condition and run this block only when it is true.
        if artifact.feature_dim == 0 {
            // Newbie note: Execute this statement: bail!("feature_dim must be > 0");
            bail!("feature_dim must be > 0");
        // Newbie note: End the current block of code.
        }

        // Newbie note: Check a condition and run this block only when it is true.
        if artifact.artifact_type != "binary_logreg" {
            // Newbie note: Execute this statement: bail!(
            bail!(
                // Newbie note: Execute this statement: "Unsupported custom head type '{}' (expected 'binary_logreg')",
                "Unsupported custom head type '{}' (expected 'binary_logreg')",
                // Newbie note: Execute this statement: artifact.artifact_type
                artifact.artifact_type
            // Newbie note: Execute this statement: );
            );
        // Newbie note: End the current block of code.
        }

        // Newbie note: Create a local variable for temporary data.
        let model_type = artifact
            // Newbie note: Execute this statement: .model_type
            .model_type
            // Newbie note: Execute this statement: .as_deref()
            .as_deref()
            // Newbie note: Execute this statement: .unwrap_or("binary_logreg")
            .unwrap_or("binary_logreg")
            // Newbie note: Execute this statement: .to_string();
            .to_string();

        // Newbie note: Create a local variable for temporary data.
        let model = match model_type.as_str() {
            // Newbie note: Start a new block for: "binary_logreg" =>.
            "binary_logreg" => {
                // Newbie note: Create a local variable for temporary data.
                let linear = build_raw_linear(
                    // Newbie note: Execute this statement: "root model",
                    "root model",
                    // Newbie note: Execute this statement: artifact.feature_dim,
                    artifact.feature_dim,
                    // Newbie note: Execute this statement: &artifact.scaler_mean,
                    &artifact.scaler_mean,
                    // Newbie note: Execute this statement: &artifact.scaler_std,
                    &artifact.scaler_std,
                    // Newbie note: Execute this statement: &artifact.weights,
                    &artifact.weights,
                    // Newbie note: Execute this statement: artifact.bias,
                    artifact.bias,
                // Newbie note: Execute this statement: )?;
                )?;
                // Newbie note: Define trait requirements for this generic type parameter.
                CustomHeadModel::BinaryLogReg(linear)
            // Newbie note: End the current block of code.
            }
            // Newbie note: Start a new block for: "binary_logreg_ensemble" =>.
            "binary_logreg_ensemble" => {
                // Newbie note: Check a condition and run this block only when it is true.
                if artifact.ensemble_members.is_empty() {
                    // Newbie note: Execute this statement: bail!("model_type=binary_logreg_ensemble requires non-empty ensemble_members");
                    bail!("model_type=binary_logreg_ensemble requires non-empty ensemble_members");
                // Newbie note: End the current block of code.
                }
                // Newbie note: Create a mutable local variable that can be updated later.
                let mut members = Vec::with_capacity(artifact.ensemble_members.len());
                // Newbie note: Loop over values and run this code for each one.
                for (idx, member) in artifact.ensemble_members.iter().enumerate() {
                    // Newbie note: Create a local variable for temporary data.
                    let linear = build_raw_linear(
                        // Newbie note: Execute this statement: &format!("ensemble_members[{idx}]"),
                        &format!("ensemble_members[{idx}]"),
                        // Newbie note: Execute this statement: artifact.feature_dim,
                        artifact.feature_dim,
                        // Newbie note: Execute this statement: &member.scaler_mean,
                        &member.scaler_mean,
                        // Newbie note: Execute this statement: &member.scaler_std,
                        &member.scaler_std,
                        // Newbie note: Execute this statement: &member.weights,
                        &member.weights,
                        // Newbie note: Execute this statement: member.bias,
                        member.bias,
                    // Newbie note: Execute this statement: )?;
                    )?;
                    // Newbie note: Execute this statement: members.push(linear);
                    members.push(linear);
                // Newbie note: End the current block of code.
                }
                // Newbie note: Define trait requirements for this generic type parameter.
                CustomHeadModel::BinaryLogRegEnsemble(members)
            // Newbie note: End the current block of code.
            }
            // Newbie note: Start a new block for: other =>.
            other => {
                // Newbie note: Execute this statement: bail!(
                bail!(
                    // Newbie note: Execute this statement: "Unsupported model_type '{}' (expected binary_logreg or binary_logreg_ensemble)",
                    "Unsupported model_type '{}' (expected binary_logreg or binary_logreg_ensemble)",
                    // Newbie note: Execute this statement: other
                    other
                // Newbie note: Execute this statement: );
                );
            // Newbie note: End the current block of code.
            }
        // Newbie note: End the current block and complete this statement.
        };

        // Newbie note: Create a local variable for temporary data.
        let calibration = if let Some(cal) = artifact.calibration {
            // Newbie note: Check a condition and run this block only when it is true.
            if cal.calibration_type != "platt" {
                // Newbie note: Execute this statement: bail!(
                bail!(
                    // Newbie note: Execute this statement: "Unsupported calibration type '{}' (expected 'platt')",
                    "Unsupported calibration type '{}' (expected 'platt')",
                    // Newbie note: Execute this statement: cal.calibration_type
                    cal.calibration_type
                // Newbie note: Execute this statement: );
                );
            // Newbie note: End the current block of code.
            }
            // Newbie note: Check a condition and run this block only when it is true.
            if !cal.a.is_finite() || !cal.b.is_finite() {
                // Newbie note: Execute this statement: bail!("calibration coefficients must be finite");
                bail!("calibration coefficients must be finite");
            // Newbie note: End the current block of code.
            }
            // Newbie note: Execute this statement: Some(PlattCalibration { a: cal.a, b: cal.b })
            Some(PlattCalibration { a: cal.a, b: cal.b })
        // Newbie note: Start a new block for: } else.
        } else {
            // Newbie note: Execute this statement: None
            None
        // Newbie note: End the current block and complete this statement.
        };

        // Newbie note: Create a local variable for temporary data.
        let recommended_thresholds = if let Some(t) = artifact.recommended_thresholds {
            // Newbie note: Check a condition and run this block only when it is true.
            if !t.on.is_finite() || !t.off.is_finite() {
                // Newbie note: Execute this statement: bail!("recommended_thresholds values must be finite");
                bail!("recommended_thresholds values must be finite");
            // Newbie note: End the current block of code.
            }
            // Newbie note: Check a condition and run this block only when it is true.
            if !(0.0..=1.0).contains(&t.on) || !(0.0..=1.0).contains(&t.off) {
                // Newbie note: Execute this statement: bail!("recommended_thresholds values must be in [0, 1]");
                bail!("recommended_thresholds values must be in [0, 1]");
            // Newbie note: End the current block of code.
            }
            // Newbie note: Create a local variable for temporary data.
            let (on, off) = if t.on >= t.off {
                // Newbie note: Execute this statement: (t.on, t.off)
                (t.on, t.off)
            // Newbie note: Start a new block for: } else.
            } else {
                // Newbie note: Execute this statement: (t.off, t.on)
                (t.off, t.on)
            // Newbie note: End the current block and complete this statement.
            };
            // Newbie note: Start a new block for: Some(RecommendedThresholds.
            Some(RecommendedThresholds {
                // Newbie note: Execute this statement: on,
                on,
                // Newbie note: Execute this statement: off,
                off,
                // Newbie note: Start a new block for: objective: if t.objective.is_empty().
                objective: if t.objective.is_empty() {
                    // Newbie note: Execute this statement: "balanced_f1".to_string()
                    "balanced_f1".to_string()
                // Newbie note: Start a new block for: } else.
                } else {
                    // Newbie note: Execute this statement: t.objective
                    t.objective
                // Newbie note: Execute this statement: },
                },
            // Newbie note: Execute this statement: })
            })
        // Newbie note: Start a new block for: } else.
        } else {
            // Newbie note: Execute this statement: None
            None
        // Newbie note: End the current block and complete this statement.
        };

        // Keep behavior stable with current artifacts (version 2/3/4).
        // Newbie note: Create a local variable for temporary data.
        let _version = artifact.version.unwrap_or(2);
        // Newbie note: Create a local variable for temporary data.
        let positive_label = artifact
            // Newbie note: Execute this statement: .class_names
            .class_names
            // Newbie note: Execute this statement: .get(1)
            .get(1)
            // Newbie note: Execute this statement: .cloned()
            .cloned()
            // Newbie note: Execute this statement: .unwrap_or_else(|| "human_vocalization".to_string());
            .unwrap_or_else(|| "human_vocalization".to_string());

        // Newbie note: Start a new block for: Ok(Self.
        Ok(Self {
            // Newbie note: Execute this statement: feature_dim: artifact.feature_dim,
            feature_dim: artifact.feature_dim,
            // Newbie note: Execute this statement: positive_label,
            positive_label,
            // Newbie note: Execute this statement: model,
            model,
            // Newbie note: Execute this statement: calibration,
            calibration,
            // Newbie note: Execute this statement: recommended_thresholds,
            recommended_thresholds,
            // Newbie note: Execute this statement: extra_yamnet_class_ids: artifact.extra_yamnet_class_ids,
            extra_yamnet_class_ids: artifact.extra_yamnet_class_ids,
        // Newbie note: Execute this statement: })
        })
    // Newbie note: End the current block of code.
    }
// Newbie note: End the current block of code.
}

// Newbie note: Declare a function/method that performs a specific task.
fn build_raw_linear(
    // Newbie note: Execute this statement: ctx: &str,
    ctx: &str,
    // Newbie note: Execute this statement: feature_dim: usize,
    feature_dim: usize,
    // Newbie note: Execute this statement: scaler_mean: &[f32],
    scaler_mean: &[f32],
    // Newbie note: Execute this statement: scaler_std: &[f32],
    scaler_std: &[f32],
    // Newbie note: Execute this statement: weights: &[f32],
    weights: &[f32],
    // Newbie note: Execute this statement: bias: f32,
    bias: f32,
// Newbie note: Start a new block for: ) -> Result<RawLinearModel>.
) -> Result<RawLinearModel> {
    // Newbie note: Check a condition and run this block only when it is true.
    if scaler_mean.len() != feature_dim {
        // Newbie note: Execute this statement: bail!(
        bail!(
            // Newbie note: Execute this statement: "{}: scaler_mean len {} != feature_dim {}",
            "{}: scaler_mean len {} != feature_dim {}",
            // Newbie note: Execute this statement: ctx,
            ctx,
            // Newbie note: Execute this statement: scaler_mean.len(),
            scaler_mean.len(),
            // Newbie note: Execute this statement: feature_dim
            feature_dim
        // Newbie note: Execute this statement: );
        );
    // Newbie note: End the current block of code.
    }
    // Newbie note: Check a condition and run this block only when it is true.
    if scaler_std.len() != feature_dim {
        // Newbie note: Execute this statement: bail!(
        bail!(
            // Newbie note: Execute this statement: "{}: scaler_std len {} != feature_dim {}",
            "{}: scaler_std len {} != feature_dim {}",
            // Newbie note: Execute this statement: ctx,
            ctx,
            // Newbie note: Execute this statement: scaler_std.len(),
            scaler_std.len(),
            // Newbie note: Execute this statement: feature_dim
            feature_dim
        // Newbie note: Execute this statement: );
        );
    // Newbie note: End the current block of code.
    }
    // Newbie note: Check a condition and run this block only when it is true.
    if weights.len() != feature_dim {
        // Newbie note: Execute this statement: bail!(
        bail!(
            // Newbie note: Execute this statement: "{}: weights len {} != feature_dim {}",
            "{}: weights len {} != feature_dim {}",
            // Newbie note: Execute this statement: ctx,
            ctx,
            // Newbie note: Execute this statement: weights.len(),
            weights.len(),
            // Newbie note: Execute this statement: feature_dim
            feature_dim
        // Newbie note: Execute this statement: );
        );
    // Newbie note: End the current block of code.
    }
    // Newbie note: Check a condition and run this block only when it is true.
    if !bias.is_finite() {
        // Newbie note: Execute this statement: bail!("{}: bias must be finite", ctx);
        bail!("{}: bias must be finite", ctx);
    // Newbie note: End the current block of code.
    }
    // Newbie note: Execute this statement: ensure_finite_array(&format!("{ctx}.scaler_mean"), scaler_mean)?;
    ensure_finite_array(&format!("{ctx}.scaler_mean"), scaler_mean)?;
    // Newbie note: Execute this statement: ensure_finite_array(&format!("{ctx}.scaler_std"), scaler_std)?;
    ensure_finite_array(&format!("{ctx}.scaler_std"), scaler_std)?;
    // Newbie note: Execute this statement: ensure_finite_array(&format!("{ctx}.weights"), weights)?;
    ensure_finite_array(&format!("{ctx}.weights"), weights)?;

    // Newbie note: Create a mutable local variable that can be updated later.
    let mut raw_weights = vec![0.0f32; feature_dim];
    // Newbie note: Create a mutable local variable that can be updated later.
    let mut raw_bias = bias;
    // Newbie note: Loop over values and run this code for each one.
    for idx in 0..feature_dim {
        // Newbie note: Create a local variable for temporary data.
        let std = if scaler_std[idx].abs() < 1e-6 {
            // Newbie note: Execute this statement: 1.0
            1.0
        // Newbie note: Start a new block for: } else.
        } else {
            // Newbie note: Execute this statement: scaler_std[idx]
            scaler_std[idx]
        // Newbie note: End the current block and complete this statement.
        };
        // Newbie note: Create a local variable for temporary data.
        let alpha = weights[idx] / std;
        // Newbie note: Check a condition and run this block only when it is true.
        if !alpha.is_finite() {
            // Newbie note: Execute this statement: bail!("{ctx}: derived raw weight at index {} is not finite", idx);
            bail!("{ctx}: derived raw weight at index {} is not finite", idx);
        // Newbie note: End the current block of code.
        }
        // Newbie note: Execute this statement: raw_weights[idx] = alpha;
        raw_weights[idx] = alpha;
        // Newbie note: Execute this statement: raw_bias -= scaler_mean[idx] * alpha;
        raw_bias -= scaler_mean[idx] * alpha;
    // Newbie note: End the current block of code.
    }
    // Newbie note: Check a condition and run this block only when it is true.
    if !raw_bias.is_finite() {
        // Newbie note: Execute this statement: bail!("{ctx}: derived raw bias is not finite");
        bail!("{ctx}: derived raw bias is not finite");
    // Newbie note: End the current block of code.
    }

    // Newbie note: Start a new block for: Ok(RawLinearModel.
    Ok(RawLinearModel {
        // Newbie note: Execute this statement: raw_weights,
        raw_weights,
        // Newbie note: Execute this statement: raw_bias,
        raw_bias,
    // Newbie note: Execute this statement: })
    })
// Newbie note: End the current block of code.
}

// Newbie note: Declare a function/method that performs a specific task.
fn sigmoid(z: f32) -> f32 {
    // Newbie note: Check a condition and run this block only when it is true.
    if z >= 0.0 {
        // Newbie note: Create a local variable for temporary data.
        let ez = (-z).exp();
        // Newbie note: Execute this statement: 1.0 / (1.0 + ez)
        1.0 / (1.0 + ez)
    // Newbie note: Start a new block for: } else.
    } else {
        // Newbie note: Create a local variable for temporary data.
        let ez = z.exp();
        // Newbie note: Execute this statement: ez / (1.0 + ez)
        ez / (1.0 + ez)
    // Newbie note: End the current block of code.
    }
// Newbie note: End the current block of code.
}

// Newbie note: Declare a function/method that performs a specific task.
fn parse_artifact(raw: &str) -> Result<CustomHeadArtifact> {
    // Newbie note: Execute this statement: serde_json::from_str::<CustomHeadArtifact>(raw)
    serde_json::from_str::<CustomHeadArtifact>(raw)
        // Newbie note: Execute this statement: .context("serde_json failed to deserialize custom head artifact")
        .context("serde_json failed to deserialize custom head artifact")
// Newbie note: End the current block of code.
}

// Newbie note: Declare a function/method that performs a specific task.
fn ensure_finite_array(field: &str, values: &[f32]) -> Result<()> {
    // Newbie note: Check a condition and run this block only when it is true.
    if let Some((idx, _)) = values.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        // Newbie note: Execute this statement: bail!("{} contains non-finite value at index {}", field, idx);
        bail!("{} contains non-finite value at index {}", field, idx);
    // Newbie note: End the current block of code.
    }
    // Newbie note: Execute this statement: Ok(())
    Ok(())
// Newbie note: End the current block of code.
}

// Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
#[cfg(test)]
// Newbie note: Declare an internal module for organizing related code.
mod tests {
    // Newbie note: Import a name so this file can refer to it directly.
    use super::{parse_artifact, CustomHead};

    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[test]
    // Newbie note: Declare a function/method that performs a specific task.
    fn artifact_parser_and_scorer_work() {
        // Newbie note: Create a local variable for temporary data.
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

        // Newbie note: Create a local variable for temporary data.
        let artifact = parse_artifact(raw).expect("parse should succeed");
        // Newbie note: Create a local variable for temporary data.
        let head = CustomHead::from_artifact(artifact).expect("head should build");
        // Newbie note: Create a local variable for temporary data.
        let positive = head.score_prob(&[1.0, -1.0]).expect("score should succeed");
        // Newbie note: Create a local variable for temporary data.
        let negative = head.score_prob(&[-1.0, 1.0]).expect("score should succeed");

        // Newbie note: Assert a condition in tests; execution fails if it is not true.
        assert!(positive > 0.95);
        // Newbie note: Assert a condition in tests; execution fails if it is not true.
        assert!(negative < 0.05);
    // Newbie note: End the current block of code.
    }

    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[test]
    // Newbie note: Declare a function/method that performs a specific task.
    fn parser_accepts_v3_artifact_shape() {
        // Newbie note: Create a local variable for temporary data.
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

        // Newbie note: Create a local variable for temporary data.
        let artifact = parse_artifact(raw).expect("parse should succeed");
        // Newbie note: Create a local variable for temporary data.
        let head = CustomHead::from_artifact(artifact).expect("head should build");
        // Newbie note: Assert a condition in tests; execution fails if it is not true.
        assert_eq!(head.feature_dim(), 3);
        // Newbie note: Assert a condition in tests; execution fails if it is not true.
        assert_eq!(head.positive_label(), "rescue_combined");
        // Newbie note: Assert a condition in tests; execution fails if it is not true.
        assert_eq!(head.extra_yamnet_class_ids(), [52usize].as_ref());
        // Newbie note: Assert a condition in tests; execution fails if it is not true.
        assert_eq!(head.model_type(), "binary_logreg");
    // Newbie note: End the current block of code.
    }

    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[test]
    // Newbie note: Declare a function/method that performs a specific task.
    fn parser_accepts_v4_with_calibration_and_thresholds() {
        // Newbie note: Create a local variable for temporary data.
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

        // Newbie note: Create a local variable for temporary data.
        let artifact = parse_artifact(raw).expect("parse should succeed");
        // Newbie note: Create a local variable for temporary data.
        let head = CustomHead::from_artifact(artifact).expect("head should build");
        // Newbie note: Assert a condition in tests; execution fails if it is not true.
        assert!(head.has_artifact_calibration());
        // Newbie note: Create a local variable for temporary data.
        let thresholds = head.recommended_thresholds().expect("thresholds should exist");
        // Newbie note: Assert a condition in tests; execution fails if it is not true.
        assert_eq!(thresholds.0, 0.62);
        // Newbie note: Assert a condition in tests; execution fails if it is not true.
        assert_eq!(thresholds.1, 0.48);
        // Newbie note: Assert a condition in tests; execution fails if it is not true.
        assert_eq!(thresholds.2, "balanced_f1");
    // Newbie note: End the current block of code.
    }

    // Newbie note: Apply a Rust attribute that changes how the next item is compiled or derived.
    #[test]
    // Newbie note: Declare a function/method that performs a specific task.
    fn ensemble_scoring_is_stable_and_finite() {
        // Newbie note: Create a local variable for temporary data.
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

        // Newbie note: Create a local variable for temporary data.
        let artifact = parse_artifact(raw).expect("parse should succeed");
        // Newbie note: Create a local variable for temporary data.
        let head = CustomHead::from_artifact(artifact).expect("head should build");
        // Newbie note: Assert a condition in tests; execution fails if it is not true.
        assert_eq!(head.model_type(), "binary_logreg_ensemble");
        // Newbie note: Create a local variable for temporary data.
        let features = [0.25f32, -0.75, 2.0];

        // Newbie note: Create a local variable for temporary data.
        let baseline = head
            // Newbie note: Execute this statement: .score_prob_with_options(&features, true)
            .score_prob_with_options(&features, true)
            // Newbie note: Execute this statement: .expect("score should succeed");
            .expect("score should succeed");
        // Newbie note: Assert a condition in tests; execution fails if it is not true.
        assert!((0.0..=1.0).contains(&baseline));
        // Newbie note: Assert a condition in tests; execution fails if it is not true.
        assert!(baseline.is_finite());

        // Newbie note: Loop over values and run this code for each one.
        for _ in 0..64 {
            // Newbie note: Create a local variable for temporary data.
            let value = head
                // Newbie note: Execute this statement: .score_prob_with_options(&features, true)
                .score_prob_with_options(&features, true)
                // Newbie note: Execute this statement: .expect("score should succeed");
                .expect("score should succeed");
            // Newbie note: Assert a condition in tests; execution fails if it is not true.
            assert!(
                // Newbie note: Execute this statement: (value - baseline).abs() <= f32::EPSILON * 16.0,
                (value - baseline).abs() <= f32::EPSILON * 16.0,
                // Newbie note: Execute this statement: "score drifted: baseline={baseline}, value={value}"
                "score drifted: baseline={baseline}, value={value}"
            // Newbie note: Execute this statement: );
            );
            // Newbie note: Assert a condition in tests; execution fails if it is not true.
            assert!((0.0..=1.0).contains(&value));
            // Newbie note: Assert a condition in tests; execution fails if it is not true.
            assert!(value.is_finite());
        // Newbie note: End the current block of code.
        }
    // Newbie note: End the current block of code.
    }
// Newbie note: End the current block of code.
}
