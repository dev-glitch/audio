use anyhow::{bail, Context, Result};
use std::path::Path;

struct CustomHeadArtifact {
    artifact_type: String,
    class_names: Vec<String>,
    feature_dim: usize,
    scaler_mean: Vec<f32>,
    scaler_std: Vec<f32>,
    weights: Vec<f32>,
    bias: f32,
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
    Ok(CustomHeadArtifact {
        artifact_type: extract_string(raw, "type")?,
        class_names: extract_string_array(raw, "class_names").unwrap_or_default(),
        feature_dim: extract_usize(raw, "feature_dim")?,
        scaler_mean: extract_f32_array(raw, "scaler_mean")?,
        scaler_std: extract_f32_array(raw, "scaler_std")?,
        weights: extract_f32_array(raw, "weights")?,
        bias: extract_f32(raw, "bias")?,
        extra_yamnet_class_ids: extract_usize_array(raw, "extra_yamnet_class_ids")
            .unwrap_or_default(),
    })
}

fn extract_string(raw: &str, key: &str) -> Result<String> {
    let start = find_value_start(raw, key)?;
    let (value, _) = parse_json_string(raw, start)?;
    Ok(value)
}

fn extract_usize(raw: &str, key: &str) -> Result<usize> {
    let start = find_value_start(raw, key)?;
    let (token, _) = parse_number_token(raw, start)?;
    token
        .parse::<usize>()
        .with_context(|| format!("Failed to parse key '{}' as usize", key))
}

fn extract_f32(raw: &str, key: &str) -> Result<f32> {
    let start = find_value_start(raw, key)?;
    let (token, _) = parse_number_token(raw, start)?;
    token
        .parse::<f32>()
        .with_context(|| format!("Failed to parse key '{}' as f32", key))
}

fn extract_f32_array(raw: &str, key: &str) -> Result<Vec<f32>> {
    let (start, end) = find_array_body(raw, key)?;
    let mut out = Vec::new();
    let body = &raw[start..end];
    for token in body.split(',') {
        let token = token.trim();
        if token.is_empty() {
            continue;
        }
        out.push(
            token.parse::<f32>().with_context(|| {
                format!("Failed to parse key '{}' array value '{}'", key, token)
            })?,
        );
    }
    Ok(out)
}

fn extract_usize_array(raw: &str, key: &str) -> Result<Vec<usize>> {
    let (start, end) = find_array_body(raw, key)?;
    let mut out = Vec::new();
    let body = &raw[start..end];
    for token in body.split(',') {
        let token = token.trim();
        if token.is_empty() {
            continue;
        }
        out.push(token.parse::<usize>().with_context(|| {
            format!(
                "Failed to parse key '{}' array value '{}' as usize",
                key, token
            )
        })?);
    }
    Ok(out)
}

fn extract_string_array(raw: &str, key: &str) -> Result<Vec<String>> {
    let (start, end) = find_array_body(raw, key)?;
    let mut out = Vec::new();
    let mut idx = start;
    while idx < end {
        idx = skip_ws_commas(raw, idx, end);
        if idx >= end {
            break;
        }
        let (s, next) = parse_json_string(raw, idx)?;
        out.push(s);
        idx = next;
    }
    Ok(out)
}

fn find_value_start(raw: &str, key: &str) -> Result<usize> {
    let key_pat = format!("\"{}\"", key);
    let key_pos = raw
        .find(&key_pat)
        .with_context(|| format!("Missing key '{}'", key))?;
    let after_key = key_pos + key_pat.len();
    let colon_rel = raw[after_key..]
        .find(':')
        .with_context(|| format!("Missing ':' after key '{}'", key))?;
    let mut idx = after_key + colon_rel + 1;
    while idx < raw.len() && raw.as_bytes()[idx].is_ascii_whitespace() {
        idx += 1;
    }
    if idx >= raw.len() {
        bail!("Missing value for key '{}'", key);
    }
    Ok(idx)
}

fn parse_number_token(raw: &str, start: usize) -> Result<(&str, usize)> {
    let mut end = start;
    while end < raw.len() {
        let ch = raw.as_bytes()[end];
        if matches!(ch, b'+' | b'-' | b'.' | b'0'..=b'9' | b'e' | b'E') {
            end += 1;
            continue;
        }
        break;
    }
    if end == start {
        bail!("Expected number token");
    }
    Ok((&raw[start..end], end))
}

fn parse_json_string(raw: &str, start: usize) -> Result<(String, usize)> {
    if raw.as_bytes().get(start).copied() != Some(b'"') {
        bail!("Expected JSON string");
    }

    let mut out = String::new();
    let mut i = start + 1;
    let bytes = raw.as_bytes();
    while i < raw.len() {
        let b = bytes[i];
        if b == b'\\' {
            i += 1;
            if i >= raw.len() {
                bail!("Invalid escape sequence in JSON string");
            }
            let esc = bytes[i];
            match esc {
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'/' => out.push('/'),
                b'b' => out.push('\u{0008}'),
                b'f' => out.push('\u{000C}'),
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                _ => bail!("Unsupported escape sequence in JSON string"),
            }
            i += 1;
            continue;
        }
        if b == b'"' {
            return Ok((out, i + 1));
        }
        out.push(b as char);
        i += 1;
    }
    bail!("Unterminated JSON string")
}

fn find_array_body(raw: &str, key: &str) -> Result<(usize, usize)> {
    let start = find_value_start(raw, key)?;
    if raw.as_bytes().get(start).copied() != Some(b'[') {
        bail!("Expected JSON array for key '{}'", key);
    }

    let mut depth = 0isize;
    let mut idx = start;
    while idx < raw.len() {
        let b = raw.as_bytes()[idx];
        if b == b'[' {
            depth += 1;
        } else if b == b']' {
            depth -= 1;
            if depth == 0 {
                return Ok((start + 1, idx));
            }
        }
        idx += 1;
    }
    bail!("Unterminated JSON array for key '{}'", key)
}

fn skip_ws_commas(raw: &str, mut idx: usize, end: usize) -> usize {
    while idx < end {
        let b = raw.as_bytes()[idx];
        if b.is_ascii_whitespace() || b == b',' {
            idx += 1;
        } else {
            break;
        }
    }
    idx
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

        let artifact: CustomHeadArtifact = parse_artifact(raw).expect("parse should succeed");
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
