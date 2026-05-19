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

pub struct BatchPredictionView<'a> {
    batch_size: usize,
    score_stride: usize,
    embedding_stride: usize,
    pub scores: &'a [f32],
    pub embeddings: Option<&'a [f32]>,
}

impl<'a> BatchPredictionView<'a> {
    #[inline]
    pub fn new(
        batch_size: usize,
        score_stride: usize,
        embedding_stride: usize,
        scores: &'a [f32],
        embeddings: Option<&'a [f32]>,
    ) -> Self {
        Self {
            batch_size,
            score_stride,
            embedding_stride,
            scores,
            embeddings,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.batch_size
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.batch_size == 0
    }

    #[inline]
    pub fn scores_at(&self, idx: usize) -> &'a [f32] {
        let start = idx * self.score_stride;
        &self.scores[start..start + self.score_stride]
    }

    #[inline]
    pub fn embeddings_at(&self, idx: usize) -> Option<&'a [f32]> {
        let all = self.embeddings?;
        let start = idx * self.embedding_stride;
        Some(&all[start..start + self.embedding_stride])
    }
}

pub struct YamnetModel {
    session: Session,
    scores_output_idx: usize,
    embedding_output_idx: Option<usize>,
    scores_buffer: Vec<f32>,
    embedding_buffer: Vec<f32>,
}

pub const INPUT_FRAMES: usize = 96;
pub const INPUT_BANDS: usize = 64;
pub const INPUT_LEN: usize = INPUT_FRAMES * INPUT_BANDS;
pub const SCORES_LEN: usize = 521;
pub const EMBEDDING_LEN: usize = 1024;
const SCORES_LEN_I64: i64 = SCORES_LEN as i64;
const EMBEDDING_LEN_I64: i64 = EMBEDDING_LEN as i64;

pub trait InferenceBackend {
    fn backend_name(&self) -> &'static str;
    fn has_embeddings(&self) -> bool;
    fn describe_io(&self) -> String;
    fn predict(&mut self, spectrogram: &[f32]) -> Result<&[f32]>;
    fn predict_with_embeddings(&mut self, spectrogram: &[f32]) -> Result<PredictionView<'_>>;
    fn predict_batch_scores(
        &mut self,
        spectrogram_batch: &[f32],
        batch_size: usize,
    ) -> Result<&[f32]>;
    fn predict_batch_with_embeddings(
        &mut self,
        spectrogram_batch: &[f32],
        batch_size: usize,
    ) -> Result<BatchPredictionView<'_>>;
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

        let (scores_output_idx, embedding_output_idx) = detect_outputs(&session)?;

        Ok(YamnetModel {
            session,
            scores_output_idx,
            embedding_output_idx,
            scores_buffer: Vec::with_capacity(SCORES_LEN),
            embedding_buffer: Vec::with_capacity(EMBEDDING_LEN),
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
        self.predict_batch_scores(spectrogram, 1)
    }

    pub fn predict_with_embeddings(&mut self, spectrogram: &[f32]) -> Result<PredictionView<'_>> {
        let batch = self.predict_batch_with_embeddings(spectrogram, 1)?;
        Ok(PredictionView {
            scores: batch.scores_at(0),
            embeddings: batch.embeddings_at(0),
        })
    }

    pub fn predict_batch_with_embeddings(
        &mut self,
        spectrogram_batch: &[f32],
        batch_size: usize,
    ) -> Result<BatchPredictionView<'_>> {
        if batch_size == 0 {
            anyhow::bail!("Batch size must be >= 1");
        }
        let expected = batch_size * INPUT_LEN;
        if spectrogram_batch.len() != expected {
            anyhow::bail!(
                "Invalid spectrogram batch length: expected {} (batch {} x {}), got {}",
                expected,
                batch_size,
                INPUT_LEN,
                spectrogram_batch.len()
            );
        }

        let input_value = TensorRef::from_array_view((
            [batch_size, INPUT_FRAMES, INPUT_BANDS],
            spectrogram_batch,
        ))?;
        let inputs = ort::inputs![input_value];
        let outputs = self.session.run(inputs)?;
        extract_scores_from_outputs(
            &outputs,
            self.scores_output_idx,
            &mut self.scores_buffer,
            batch_size,
        )?;

        let embeddings = if let Some(idx) = self.embedding_output_idx {
            let (_, emb_data) = outputs[idx].try_extract_tensor::<f32>()?;
            let expected_embeddings = batch_size * EMBEDDING_LEN;
            if emb_data.len() != expected_embeddings {
                anyhow::bail!(
                    "Unexpected embeddings output length: expected {} (batch {} x {}), got {}",
                    expected_embeddings,
                    batch_size,
                    EMBEDDING_LEN,
                    emb_data.len()
                );
            }
            self.embedding_buffer.clear();
            self.embedding_buffer.extend_from_slice(emb_data);
            Some(self.embedding_buffer.as_slice())
        } else {
            None
        };

        Ok(BatchPredictionView::new(
            batch_size,
            SCORES_LEN,
            EMBEDDING_LEN,
            self.scores_buffer.as_slice(),
            embeddings,
        ))
    }

    pub fn predict_batch_scores(
        &mut self,
        spectrogram_batch: &[f32],
        batch_size: usize,
    ) -> Result<&[f32]> {
        if batch_size == 0 {
            anyhow::bail!("Batch size must be >= 1");
        }
        let expected = batch_size * INPUT_LEN;
        if spectrogram_batch.len() != expected {
            anyhow::bail!(
                "Invalid spectrogram batch length: expected {} (batch {} x {}), got {}",
                expected,
                batch_size,
                INPUT_LEN,
                spectrogram_batch.len()
            );
        }

        let input_value = TensorRef::from_array_view((
            [batch_size, INPUT_FRAMES, INPUT_BANDS],
            spectrogram_batch,
        ))?;
        let inputs = ort::inputs![input_value];
        let outputs = self.session.run(inputs)?;
        extract_scores_from_outputs(
            &outputs,
            self.scores_output_idx,
            &mut self.scores_buffer,
            batch_size,
        )?;
        Ok(self.scores_buffer.as_slice())
    }
}

impl InferenceBackend for YamnetModel {
    fn backend_name(&self) -> &'static str {
        "onnx"
    }

    fn has_embeddings(&self) -> bool {
        YamnetModel::has_embeddings(self)
    }

    fn describe_io(&self) -> String {
        YamnetModel::describe_io(self)
    }

    fn predict(&mut self, spectrogram: &[f32]) -> Result<&[f32]> {
        YamnetModel::predict(self, spectrogram)
    }

    fn predict_with_embeddings(&mut self, spectrogram: &[f32]) -> Result<PredictionView<'_>> {
        YamnetModel::predict_with_embeddings(self, spectrogram)
    }

    fn predict_batch_with_embeddings(
        &mut self,
        spectrogram_batch: &[f32],
        batch_size: usize,
    ) -> Result<BatchPredictionView<'_>> {
        YamnetModel::predict_batch_with_embeddings(self, spectrogram_batch, batch_size)
    }

    fn predict_batch_scores(
        &mut self,
        spectrogram_batch: &[f32],
        batch_size: usize,
    ) -> Result<&[f32]> {
        YamnetModel::predict_batch_scores(self, spectrogram_batch, batch_size)
    }
}

fn extract_scores_from_outputs(
    outputs: &ort::session::SessionOutputs<'_>,
    scores_output_idx: usize,
    scores_buffer: &mut Vec<f32>,
    batch_size: usize,
) -> Result<()> {
    let (_, score_data) = outputs[scores_output_idx].try_extract_tensor::<f32>()?;
    let expected_scores = batch_size * SCORES_LEN;
    if score_data.len() != expected_scores {
        anyhow::bail!(
            "Unexpected score output length: expected {} (batch {} x {}), got {}",
            expected_scores,
            batch_size,
            SCORES_LEN,
            score_data.len()
        );
    }
    // Fast path: when buffer is already the right size (steady state after first call),
    // copy_from_slice avoids the length-tracking overhead of clear + extend.
    if scores_buffer.len() == expected_scores {
        scores_buffer.copy_from_slice(score_data);
    } else {
        scores_buffer.clear();
        scores_buffer.extend_from_slice(score_data);
    }
    Ok(())
}

fn tensor_last_dim(dtype: &ValueType) -> Option<i64> {
    match dtype {
        ValueType::Tensor { shape, .. } => shape.iter().last().copied(),
        _ => None,
    }
}

fn detect_outputs(session: &Session) -> Result<(usize, Option<usize>)> {
    let outputs = session.outputs();
    let mut score_matches: Vec<usize> = Vec::new();
    let mut embedding_matches: Vec<usize> = Vec::new();

    for (idx, out) in outputs.iter().enumerate() {
        match tensor_last_dim(out.dtype()) {
            Some(SCORES_LEN_I64) => score_matches.push(idx),
            Some(EMBEDDING_LEN_I64) => embedding_matches.push(idx),
            _ => {}
        }
    }

    let scores_output_idx = match score_matches.len() {
        1 => score_matches[0],
        0 => {
            let details = outputs
                .iter()
                .map(|o| format!("{}: {}", o.name(), o.dtype()))
                .collect::<Vec<_>>()
                .join(", ");
            anyhow::bail!(
                "Model output validation failed: no tensor with last dimension 521 found. Outputs: {}",
                details
            )
        }
        _ => {
            let names = score_matches
                .iter()
                .map(|&idx| outputs[idx].name().to_string())
                .collect::<Vec<_>>()
                .join(", ");
            anyhow::bail!(
                "Model output validation failed: multiple score candidates (dim 521): {}",
                names
            )
        }
    };

    let embedding_output_idx = match embedding_matches.len() {
        0 => None,
        1 => Some(embedding_matches[0]),
        _ => {
            let names = embedding_matches
                .iter()
                .map(|&idx| outputs[idx].name().to_string())
                .collect::<Vec<_>>()
                .join(", ");
            anyhow::bail!(
                "Model output validation failed: multiple embedding candidates (dim 1024): {}",
                names
            )
        }
    };

    Ok((scores_output_idx, embedding_output_idx))
}

#[cfg(test)]
mod tests {
    use super::BatchPredictionView;

    #[test]
    fn batch_prediction_view_indexes_rows() {
        let scores = vec![0.1f32, 0.2, 0.3, 0.4];
        let embeddings = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let view = BatchPredictionView::new(2, 2, 3, &scores, Some(&embeddings));

        assert_eq!(view.len(), 2);
        assert!(!view.is_empty());
        assert_eq!(view.scores_at(0), &[0.1, 0.2]);
        assert_eq!(view.scores_at(1), &[0.3, 0.4]);
        assert_eq!(view.embeddings_at(0).unwrap(), &[1.0, 2.0, 3.0]);
        assert_eq!(view.embeddings_at(1).unwrap(), &[4.0, 5.0, 6.0]);
    }
}
