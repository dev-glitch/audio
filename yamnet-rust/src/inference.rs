// Newbie note: Import a name so this file can refer to it directly.
use anyhow::{Context, Result};
// Newbie note: Import a name so this file can refer to it directly.
use ort::{
    // Newbie note: Execute this statement: session::{builder::GraphOptimizationLevel, Session},
    session::{builder::GraphOptimizationLevel, Session},
    // Newbie note: Execute this statement: value::{TensorRef, ValueType},
    value::{TensorRef, ValueType},
// Newbie note: End the current block and complete this statement.
};
// Newbie note: Import a name so this file can refer to it directly.
use std::path::Path;

// Newbie note: Declare a public struct (a custom data type with named fields).
pub struct PredictionView<'a> {
    // Newbie note: Execute this statement: pub scores: &'a [f32],
    pub scores: &'a [f32],
    // Newbie note: Execute this statement: pub embeddings: Option<&'a [f32]>,
    pub embeddings: Option<&'a [f32]>,
// Newbie note: End the current block of code.
}

// Newbie note: Declare a public struct (a custom data type with named fields).
pub struct YamnetModel {
    // Newbie note: Execute this statement: session: Session,
    session: Session,
    // Newbie note: Execute this statement: scores_output_idx: usize,
    scores_output_idx: usize,
    // Newbie note: Execute this statement: embedding_output_idx: Option<usize>,
    embedding_output_idx: Option<usize>,
    // Newbie note: Execute this statement: scores_buffer: Vec<f32>,
    scores_buffer: Vec<f32>,
    // Newbie note: Execute this statement: embedding_buffer: Vec<f32>,
    embedding_buffer: Vec<f32>,
// Newbie note: End the current block of code.
}

// Newbie note: Define a constant value that does not change at runtime.
const INPUT_FRAMES: usize = 96;
// Newbie note: Define a constant value that does not change at runtime.
const INPUT_BANDS: usize = 64;
// Newbie note: Define a constant value that does not change at runtime.
const INPUT_LEN: usize = INPUT_FRAMES * INPUT_BANDS;

// Newbie note: Start an implementation block that adds methods to a type.
impl YamnetModel {
    // Newbie note: Declare a public function/method that other modules can call.
    pub fn new<P: AsRef<Path>>(model_path: P, intra_threads: usize) -> Result<Self> {
        // Newbie note: Create a local variable for temporary data.
        let model_path = model_path.as_ref();

        // Newbie note: Create a local variable for temporary data.
        let _ = ort::init().with_name("Yamnet").commit();

        // Newbie note: Create a local variable for temporary data.
        let session = Session::builder()?
            // Newbie note: Execute this statement: .with_optimization_level(GraphOptimizationLevel::Level3)?
            .with_optimization_level(GraphOptimizationLevel::Level3)?
            // Newbie note: Execute this statement: .with_intra_threads(intra_threads.max(1))?
            .with_intra_threads(intra_threads.max(1))?
            // Newbie note: Execute this statement: .with_inter_threads(1)?
            .with_inter_threads(1)?
            // Newbie note: Execute this statement: .commit_from_file(model_path)
            .commit_from_file(model_path)
            // Newbie note: Execute this statement: .context("Failed to load ONNX model")?;
            .context("Failed to load ONNX model")?;

        // Newbie note: Create a local variable for temporary data.
        let (scores_output_idx, embedding_output_idx) = detect_outputs(&session)?;

        // Newbie note: Start a new block for: Ok(YamnetModel.
        Ok(YamnetModel {
            // Newbie note: Execute this statement: session,
            session,
            // Newbie note: Execute this statement: scores_output_idx,
            scores_output_idx,
            // Newbie note: Execute this statement: embedding_output_idx,
            embedding_output_idx,
            // Newbie note: Execute this statement: scores_buffer: Vec::with_capacity(521),
            scores_buffer: Vec::with_capacity(521),
            // Newbie note: Execute this statement: embedding_buffer: Vec::with_capacity(1024),
            embedding_buffer: Vec::with_capacity(1024),
        // Newbie note: Execute this statement: })
        })
    // Newbie note: End the current block of code.
    }

    // Newbie note: Declare a public function/method that other modules can call.
    pub fn describe_io(&self) -> String {
        // Newbie note: Create a mutable local variable that can be updated later.
        let mut lines = Vec::new();
        // Newbie note: Execute this statement: lines.push("Inputs:".to_string());
        lines.push("Inputs:".to_string());
        // Newbie note: Loop over values and run this code for each one.
        for input in self.session.inputs() {
            // Newbie note: Execute this statement: lines.push(format!("  - {}: {}", input.name(), input.dtype()));
            lines.push(format!("  - {}: {}", input.name(), input.dtype()));
        // Newbie note: End the current block of code.
        }

        // Newbie note: Execute this statement: lines.push("Outputs:".to_string());
        lines.push("Outputs:".to_string());
        // Newbie note: Loop over values and run this code for each one.
        for (idx, output) in self.session.outputs().iter().enumerate() {
            // Newbie note: Create a mutable local variable that can be updated later.
            let mut suffix = String::new();
            // Newbie note: Check a condition and run this block only when it is true.
            if idx == self.scores_output_idx {
                // Newbie note: Execute this statement: suffix.push_str(" [scores]");
                suffix.push_str(" [scores]");
            // Newbie note: End the current block of code.
            }
            // Newbie note: Check a condition and run this block only when it is true.
            if Some(idx) == self.embedding_output_idx {
                // Newbie note: Execute this statement: suffix.push_str(" [embeddings]");
                suffix.push_str(" [embeddings]");
            // Newbie note: End the current block of code.
            }
            // Newbie note: Execute this statement: lines.push(format!(
            lines.push(format!(
                // Newbie note: Execute this statement: "  - {}: {}{}",
                "  - {}: {}{}",
                // Newbie note: Execute this statement: output.name(),
                output.name(),
                // Newbie note: Execute this statement: output.dtype(),
                output.dtype(),
                // Newbie note: Execute this statement: suffix
                suffix
            // Newbie note: Execute this statement: ));
            ));
        // Newbie note: End the current block of code.
        }
        // Newbie note: Execute this statement: lines.join("\n")
        lines.join("\n")
    // Newbie note: End the current block of code.
    }

    // Newbie note: Declare a public function/method that other modules can call.
    pub fn has_embeddings(&self) -> bool {
        // Newbie note: Execute this statement: self.embedding_output_idx.is_some()
        self.embedding_output_idx.is_some()
    // Newbie note: End the current block of code.
    }

    // Newbie note: Declare a public function/method that other modules can call.
    pub fn predict(&mut self, spectrogram: &[f32]) -> Result<&[f32]> {
        // Newbie note: Create a local variable for temporary data.
        let pred = self.predict_with_embeddings(spectrogram)?;
        // Newbie note: Execute this statement: Ok(pred.scores)
        Ok(pred.scores)
    // Newbie note: End the current block of code.
    }

    // Newbie note: Declare a public function/method that other modules can call.
    pub fn predict_with_embeddings(&mut self, spectrogram: &[f32]) -> Result<PredictionView<'_>> {
        // Newbie note: Check a condition and run this block only when it is true.
        if spectrogram.len() != INPUT_LEN {
            // Newbie note: Execute this statement: anyhow::bail!(
            anyhow::bail!(
                // Newbie note: Execute this statement: "Invalid spectrogram length: expected {}, got {}",
                "Invalid spectrogram length: expected {}, got {}",
                // Newbie note: Execute this statement: INPUT_LEN,
                INPUT_LEN,
                // Newbie note: Execute this statement: spectrogram.len()
                spectrogram.len()
            // Newbie note: Execute this statement: );
            );
        // Newbie note: End the current block of code.
        }

        // Newbie note: Create a local variable for temporary data.
        let input_value =
            // Newbie note: Define trait requirements for this generic type parameter.
            TensorRef::from_array_view(([1_usize, INPUT_FRAMES, INPUT_BANDS], spectrogram))?;
        // Newbie note: Create a local variable for temporary data.
        let inputs = ort::inputs![input_value];

        // Newbie note: Create a local variable for temporary data.
        let outputs = self.session.run(inputs)?;
        // Newbie note: Create a local variable for temporary data.
        let (_, score_data) = outputs[self.scores_output_idx].try_extract_tensor::<f32>()?;
        // Newbie note: Execute this statement: self.scores_buffer.resize(score_data.len(), 0.0);
        self.scores_buffer.resize(score_data.len(), 0.0);
        // Newbie note: Execute this statement: self.scores_buffer.copy_from_slice(score_data);
        self.scores_buffer.copy_from_slice(score_data);

        // Newbie note: Create a local variable for temporary data.
        let embeddings = if let Some(idx) = self.embedding_output_idx {
            // Newbie note: Create a local variable for temporary data.
            let (_, emb_data) = outputs[idx].try_extract_tensor::<f32>()?;
            // Newbie note: Execute this statement: self.embedding_buffer.resize(emb_data.len(), 0.0);
            self.embedding_buffer.resize(emb_data.len(), 0.0);
            // Newbie note: Execute this statement: self.embedding_buffer.copy_from_slice(emb_data);
            self.embedding_buffer.copy_from_slice(emb_data);
            // Newbie note: Execute this statement: Some(self.embedding_buffer.as_slice())
            Some(self.embedding_buffer.as_slice())
        // Newbie note: Start a new block for: } else.
        } else {
            // Newbie note: Execute this statement: None
            None
        // Newbie note: End the current block and complete this statement.
        };

        // Newbie note: Start a new block for: Ok(PredictionView.
        Ok(PredictionView {
            // Newbie note: Execute this statement: scores: self.scores_buffer.as_slice(),
            scores: self.scores_buffer.as_slice(),
            // Newbie note: Execute this statement: embeddings,
            embeddings,
        // Newbie note: Execute this statement: })
        })
    // Newbie note: End the current block of code.
    }
// Newbie note: End the current block of code.
}

// Newbie note: Declare a function/method that performs a specific task.
fn tensor_last_dim(dtype: &ValueType) -> Option<i64> {
    // Newbie note: Branch on pattern matches to handle different cases cleanly.
    match dtype {
        // Newbie note: Define trait requirements for this generic type parameter.
        ValueType::Tensor { shape, .. } => shape.iter().last().copied(),
        // Newbie note: Execute this statement: _ => None,
        _ => None,
    // Newbie note: End the current block of code.
    }
// Newbie note: End the current block of code.
}

// Newbie note: Declare a function/method that performs a specific task.
fn detect_outputs(session: &Session) -> Result<(usize, Option<usize>)> {
    // Newbie note: Create a local variable for temporary data.
    let outputs = session.outputs();
    // Newbie note: Create a mutable local variable that can be updated later.
    let mut score_matches: Vec<usize> = Vec::new();
    // Newbie note: Create a mutable local variable that can be updated later.
    let mut embedding_matches: Vec<usize> = Vec::new();

    // Newbie note: Loop over values and run this code for each one.
    for (idx, out) in outputs.iter().enumerate() {
        // Newbie note: Branch on pattern matches to handle different cases cleanly.
        match tensor_last_dim(out.dtype()) {
            // Newbie note: Execute this statement: Some(521) => score_matches.push(idx),
            Some(521) => score_matches.push(idx),
            // Newbie note: Execute this statement: Some(1024) => embedding_matches.push(idx),
            Some(1024) => embedding_matches.push(idx),
            // Newbie note: Execute this statement: _ => {}
            _ => {}
        // Newbie note: End the current block of code.
        }
    // Newbie note: End the current block of code.
    }

    // Newbie note: Create a local variable for temporary data.
    let scores_output_idx = match score_matches.len() {
        // Newbie note: Execute this statement: 1 => score_matches[0],
        1 => score_matches[0],
        // Newbie note: Start a new block for: 0 =>.
        0 => {
            // Newbie note: Create a local variable for temporary data.
            let details = outputs
                // Newbie note: Execute this statement: .iter()
                .iter()
                // Newbie note: Execute this statement: .map(|o| format!("{}: {}", o.name(), o.dtype()))
                .map(|o| format!("{}: {}", o.name(), o.dtype()))
                // Newbie note: Execute this statement: .collect::<Vec<_>>()
                .collect::<Vec<_>>()
                // Newbie note: Execute this statement: .join(", ");
                .join(", ");
            // Newbie note: Execute this statement: anyhow::bail!(
            anyhow::bail!(
                // Newbie note: Execute this statement: "Model output validation failed: no tensor with last dimension 521 found. Outputs: {}",
                "Model output validation failed: no tensor with last dimension 521 found. Outputs: {}",
                // Newbie note: Execute this statement: details
                details
            // Newbie note: Close this grouped expression or argument list.
            )
        // Newbie note: End the current block of code.
        }
        // Newbie note: Start a new block for: _ =>.
        _ => {
            // Newbie note: Create a local variable for temporary data.
            let names = score_matches
                // Newbie note: Execute this statement: .iter()
                .iter()
                // Newbie note: Execute this statement: .map(|&idx| outputs[idx].name().to_string())
                .map(|&idx| outputs[idx].name().to_string())
                // Newbie note: Execute this statement: .collect::<Vec<_>>()
                .collect::<Vec<_>>()
                // Newbie note: Execute this statement: .join(", ");
                .join(", ");
            // Newbie note: Execute this statement: anyhow::bail!(
            anyhow::bail!(
                // Newbie note: Execute this statement: "Model output validation failed: multiple score candidates (dim 521): {}",
                "Model output validation failed: multiple score candidates (dim 521): {}",
                // Newbie note: Execute this statement: names
                names
            // Newbie note: Close this grouped expression or argument list.
            )
        // Newbie note: End the current block of code.
        }
    // Newbie note: End the current block and complete this statement.
    };

    // Newbie note: Create a local variable for temporary data.
    let embedding_output_idx = match embedding_matches.len() {
        // Newbie note: Execute this statement: 0 => None,
        0 => None,
        // Newbie note: Execute this statement: 1 => Some(embedding_matches[0]),
        1 => Some(embedding_matches[0]),
        // Newbie note: Start a new block for: _ =>.
        _ => {
            // Newbie note: Create a local variable for temporary data.
            let names = embedding_matches
                // Newbie note: Execute this statement: .iter()
                .iter()
                // Newbie note: Execute this statement: .map(|&idx| outputs[idx].name().to_string())
                .map(|&idx| outputs[idx].name().to_string())
                // Newbie note: Execute this statement: .collect::<Vec<_>>()
                .collect::<Vec<_>>()
                // Newbie note: Execute this statement: .join(", ");
                .join(", ");
            // Newbie note: Execute this statement: anyhow::bail!(
            anyhow::bail!(
                // Newbie note: Execute this statement: "Model output validation failed: multiple embedding candidates (dim 1024): {}",
                "Model output validation failed: multiple embedding candidates (dim 1024): {}",
                // Newbie note: Execute this statement: names
                names
            // Newbie note: Close this grouped expression or argument list.
            )
        // Newbie note: End the current block of code.
        }
    // Newbie note: End the current block and complete this statement.
    };

    // Newbie note: Execute this statement: Ok((scores_output_idx, embedding_output_idx))
    Ok((scores_output_idx, embedding_output_idx))
// Newbie note: End the current block of code.
}
