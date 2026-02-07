use anyhow::{Context, Result};
use ort::{
    session::{builder::GraphOptimizationLevel, Session},
    value::{TensorRef, ValueType},
};
use std::path::Path;

pub struct PredictionView<'a> {
    pub scores: &'a [f32],
    pub embeddings: Option<&'a [f32]>,
}

pub struct YamnetModel {
    session: Session,
    scores_output_idx: usize,
    embedding_output_idx: Option<usize>,
    input_buffer: Vec<f32>,
    scores_buffer: Vec<f32>,
    embedding_buffer: Vec<f32>,
}

impl YamnetModel {
    pub fn new<P: AsRef<Path>>(model_path: P, intra_threads: usize) -> Result<Self> {
        let model_path = model_path.as_ref();

        let _ = ort::init().with_name("Yamnet").commit();

        let session = Session::builder()?
            .with_optimization_level(GraphOptimizationLevel::Level3)?
            .with_intra_threads(intra_threads.max(1))?
            .with_inter_threads(1)?
            .commit_from_file(model_path)
            .context("Failed to load ONNX model")?;

        let outputs = session.outputs();
        let scores_output_idx = outputs
            .iter()
            .position(|o| tensor_last_dim(o.dtype()) == Some(521))
            .unwrap_or(0);
        let embedding_output_idx = outputs
            .iter()
            .position(|o| tensor_last_dim(o.dtype()) == Some(1024));

        Ok(YamnetModel {
            session,
            scores_output_idx,
            embedding_output_idx,
            input_buffer: vec![0.0; 96 * 64],
            scores_buffer: Vec::new(),
            embedding_buffer: Vec::new(),
        })
    }

    pub fn describe_io(&self) -> String {
        let mut lines = Vec::new();
        lines.push("Inputs:".to_string());
        for input in self.session.inputs() {
            lines.push(format!("  - {}: {}", input.name(), input.dtype()));
        }

        lines.push("Outputs:".to_string());
        for (idx, output) in self.session.outputs().iter().enumerate() {
            let mut suffix = String::new();
            if idx == self.scores_output_idx {
                suffix.push_str(" [scores]");
            }
            if Some(idx) == self.embedding_output_idx {
                suffix.push_str(" [embeddings]");
            }
            lines.push(format!(
                "  - {}: {}{}",
                output.name(),
                output.dtype(),
                suffix
            ));
        }
        lines.join("\n")
    }

    pub fn has_embeddings(&self) -> bool {
        self.embedding_output_idx.is_some()
    }

    pub fn predict(&mut self, spectrogram: &[f32]) -> Result<&[f32]> {
        let pred = self.predict_with_embeddings(spectrogram)?;
        Ok(pred.scores)
    }

    pub fn predict_with_embeddings(&mut self, spectrogram: &[f32]) -> Result<PredictionView<'_>> {
        if spectrogram.len() != self.input_buffer.len() {
            anyhow::bail!(
                "Invalid spectrogram length: expected {}, got {}",
                self.input_buffer.len(),
                spectrogram.len()
            );
        }

        self.input_buffer.copy_from_slice(spectrogram);
        let input_value =
            TensorRef::from_array_view(([1_usize, 96, 64], self.input_buffer.as_slice()))?;
        let inputs = ort::inputs![input_value];

        let outputs = self.session.run(inputs)?;
        let (_, score_data) = outputs[self.scores_output_idx].try_extract_tensor::<f32>()?;
        self.scores_buffer.clear();
        self.scores_buffer.extend_from_slice(score_data);

        let embeddings = if let Some(idx) = self.embedding_output_idx {
            let (_, emb_data) = outputs[idx].try_extract_tensor::<f32>()?;
            self.embedding_buffer.clear();
            self.embedding_buffer.extend_from_slice(emb_data);
            Some(self.embedding_buffer.as_slice())
        } else {
            None
        };

        Ok(PredictionView {
            scores: self.scores_buffer.as_slice(),
            embeddings,
        })
    }
}

fn tensor_last_dim(dtype: &ValueType) -> Option<i64> {
    match dtype {
        ValueType::Tensor { shape, .. } => shape.iter().last().copied(),
        _ => None,
    }
}
