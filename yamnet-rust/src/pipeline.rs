/// Pipelined inference: overlap FFT computation with model inference.
///
/// Main thread:
/// 1. Captures/resamples audio and submits 16k waveform frames.
///
/// Worker threads:
/// 2. FFT worker computes log-mel spectrograms and sends to inference worker.
/// 3. Inference worker runs model and sends scores/embeddings back to main thread.
use crossbeam::channel::{self, Receiver, Sender};
use std::thread;
use std::time::{Duration, Instant};

use crate::{feature_extraction::FeatureExtractor, MEL_BANDS, PATCH_FRAMES};

/// Waveform chunk to be processed by the FFT worker.
pub struct FftRequest {
    /// Audio samples (16kHz mono, CHUNK_SAMPLES long).
    pub waveform: Vec<f32>,
    /// Monotonic frame counter so the consumer can detect dropped frames.
    pub frame_id: u64,
}

/// Result of FFT processing, ready for inference.
pub struct InferenceRequest {
    /// Log-mel spectrogram, shape [PATCH_FRAMES * MEL_BANDS].
    pub spectrogram: Vec<f32>,
    pub frame_id: u64,
    pub fft_time: Duration,
}

/// Scores returned from inference.
pub struct InferenceResult {
    pub scores: Vec<f32>,
    pub embeddings: Option<Vec<f32>>,
    pub frame_id: u64,
    pub fft_time: Duration,
    pub inference_time: Duration,
}

/// A two-stage pipeline: FFT -> Inference, running on separate threads.
pub struct Pipeline {
    /// Send waveforms into the FFT stage.
    fft_tx: Option<Sender<FftRequest>>,
    /// Receive inference results from the pipeline.
    pub result_rx: Receiver<InferenceResult>,
    /// FFT worker join handle.
    fft_handle: Option<thread::JoinHandle<()>>,
    /// Inference worker join handle.
    infer_handle: Option<thread::JoinHandle<()>>,
}

impl Pipeline {
    /// Create and start the pipeline with default bounded channel depths.
    pub fn new<F>(run_inference: F) -> Self
    where
        F: FnMut(&[f32]) -> (Vec<f32>, Option<Vec<f32>>) + Send + 'static,
    {
        Self::new_with_capacity(2, 2, 2, run_inference)
    }

    /// Create and start the pipeline with explicit per-stage queue capacities.
    pub fn new_with_capacity<F>(
        fft_queue_depth: usize,
        infer_queue_depth: usize,
        result_queue_depth: usize,
        mut run_inference: F,
    ) -> Self
    where
        F: FnMut(&[f32]) -> (Vec<f32>, Option<Vec<f32>>) + Send + 'static,
    {
        let (fft_tx, fft_rx) = channel::bounded::<FftRequest>(fft_queue_depth.max(1));
        let (infer_tx, infer_rx) = channel::bounded::<InferenceRequest>(infer_queue_depth.max(1));
        let (result_tx, result_rx) = channel::bounded::<InferenceResult>(result_queue_depth.max(1));

        let fft_handle = thread::Builder::new()
            .name("fft-worker".into())
            .spawn(move || {
                let mut extractor = FeatureExtractor::new();
                while let Ok(req) = fft_rx.recv() {
                    let fft_start = Instant::now();
                    let spec = extractor.compute_log_mel_spectrogram(&req.waveform);
                    let msg = InferenceRequest {
                        spectrogram: spec.to_vec(),
                        frame_id: req.frame_id,
                        fft_time: fft_start.elapsed(),
                    };
                    if infer_tx.send(msg).is_err() {
                        break;
                    }
                }
            })
            .expect("failed to spawn FFT worker thread");

        let infer_handle = thread::Builder::new()
            .name("inference-worker".into())
            .spawn(move || {
                while let Ok(req) = infer_rx.recv() {
                    let infer_start = Instant::now();
                    let (scores, embeddings) = run_inference(&req.spectrogram);
                    let result = InferenceResult {
                        scores,
                        embeddings,
                        frame_id: req.frame_id,
                        fft_time: req.fft_time,
                        inference_time: infer_start.elapsed(),
                    };
                    if result_tx.send(result).is_err() {
                        break;
                    }
                }
            })
            .expect("failed to spawn inference worker thread");

        Pipeline {
            fft_tx: Some(fft_tx),
            result_rx,
            fft_handle: Some(fft_handle),
            infer_handle: Some(infer_handle),
        }
    }

    /// Submit a waveform for processing. Non-blocking; returns false if queue is full/closed.
    pub fn submit(&self, waveform: Vec<f32>, frame_id: u64) -> bool {
        let Some(fft_tx) = self.fft_tx.as_ref() else {
            return false;
        };
        fft_tx.try_send(FftRequest { waveform, frame_id }).is_ok()
    }

    /// Try to receive a result without blocking.
    pub fn try_recv(&self) -> Option<InferenceResult> {
        self.result_rx.try_recv().ok()
    }
}

impl Drop for Pipeline {
    fn drop(&mut self) {
        // Close the first stage so workers naturally drain and exit.
        self.fft_tx.take();

        if let Some(handle) = self.fft_handle.take() {
            let _ = handle.join();
        }
        if let Some(handle) = self.infer_handle.take() {
            let _ = handle.join();
        }
    }
}

/// Preallocated spectrogram buffer size.
pub const SPECTROGRAM_LEN: usize = PATCH_FRAMES * MEL_BANDS;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pipeline_processes_silent_frame() {
        let pipeline = Pipeline::new(|spec: &[f32]| {
            assert_eq!(spec.len(), SPECTROGRAM_LEN);
            (vec![0.0; 521], None)
        });

        let waveform = vec![0.0f32; crate::CHUNK_SAMPLES];
        assert!(pipeline.submit(waveform, 0));

        let result = pipeline.result_rx.recv().expect("should receive result");
        assert_eq!(result.scores.len(), 521);
        assert_eq!(result.frame_id, 0);
    }

    #[test]
    fn pipeline_preserves_frame_order() {
        let pipeline = Pipeline::new_with_capacity(4, 4, 4, |spec: &[f32]| {
            assert_eq!(spec.len(), SPECTROGRAM_LEN);
            (vec![1.0; 521], None)
        });

        let waveform = vec![0.01f32; crate::CHUNK_SAMPLES];
        assert!(pipeline.submit(waveform.clone(), 7));
        assert!(pipeline.submit(waveform, 8));

        let first = pipeline.result_rx.recv().expect("missing first result");
        let second = pipeline.result_rx.recv().expect("missing second result");
        assert_eq!(first.frame_id, 7);
        assert_eq!(second.frame_id, 8);
    }
}
