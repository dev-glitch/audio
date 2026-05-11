/// Pipelined inference: overlap FFT computation with model inference.
///
/// Main thread:
/// 1. Captures/resamples audio and submits 16k waveform frames.
///
/// Worker threads:
/// 2. FFT worker computes log-mel spectrograms and sends to inference worker.
/// 3. Inference worker runs model and sends scores/embeddings back to main thread.
use crossbeam::channel::{self, Receiver, Sender, TrySendError};
use crossbeam::queue::ArrayQueue;
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use crate::{feature_extraction::FeatureExtractor, spatial::DoaEstimate, MEL_BANDS, PATCH_FRAMES};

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
    score_pool: Arc<ArrayQueue<Vec<f32>>>,
    embedding_pool: Arc<ArrayQueue<Vec<f32>>>,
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
    waveform_pool: Arc<ArrayQueue<Vec<f32>>>,
}

/// Prepared multibeam spectrogram batch ready for background inference.
pub struct SpatialInferenceRequest {
    pub spectrogram_batch: Vec<f32>,
    pub batch_size: usize,
    pub steer_degs: Vec<Option<f32>>,
    pub doa_estimate: Option<DoaEstimate>,
    pub frame_id: u64,
    pub fft_time: Duration,
}

/// One beam's predictions from the spatial async stage.
pub struct SpatialBeamPrediction {
    pub steer_deg: Option<f32>,
    pub scores: Vec<f32>,
    pub embeddings: Option<Vec<f32>>,
}

/// Result returned by the background spatial inference stage.
pub struct SpatialInferenceResult {
    pub beams: Vec<SpatialBeamPrediction>,
    pub batch_disabled: bool,
    pub doa_estimate: Option<DoaEstimate>,
    pub fft_time: Duration,
    pub frame_id: u64,
    pub inference_time: Duration,
}

/// Async spatial inference stage: prepared spectrogram batch -> model inference.
pub struct SpatialInferencePipeline {
    infer_tx: Option<Sender<SpatialInferenceRequest>>,
    pub result_rx: Receiver<SpatialInferenceResult>,
    infer_handle: Option<thread::JoinHandle<()>>,
    spectrogram_pool: Arc<ArrayQueue<Vec<f32>>>,
}

impl Pipeline {
    /// Create and start the pipeline with default bounded channel depths.
    pub fn new<F>(run_inference: F) -> Self
    where
        F: FnMut(&[f32], &mut Vec<f32>, &mut Vec<f32>) -> bool + Send + 'static,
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
        F: FnMut(&[f32], &mut Vec<f32>, &mut Vec<f32>) -> bool + Send + 'static,
    {
        let (fft_tx, fft_rx) = channel::bounded::<FftRequest>(fft_queue_depth.max(1));
        let (infer_tx, infer_rx) = channel::bounded::<InferenceRequest>(infer_queue_depth.max(1));
        let (result_tx, result_rx) = channel::bounded::<InferenceResult>(result_queue_depth.max(1));

        let pool_depth = fft_queue_depth
            .max(infer_queue_depth)
            .max(result_queue_depth)
            .max(2)
            .saturating_mul(4);
        let waveform_pool = Arc::new(ArrayQueue::new(pool_depth));
        let spectrogram_pool = Arc::new(ArrayQueue::new(pool_depth));
        let score_pool = Arc::new(ArrayQueue::new(pool_depth));
        let embedding_pool = Arc::new(ArrayQueue::new(pool_depth));

        let waveform_pool_fft = waveform_pool.clone();
        let spectrogram_pool_fft = spectrogram_pool.clone();
        let fft_handle = thread::Builder::new()
            .name("fft-worker".into())
            .spawn(move || {
                let mut extractor = FeatureExtractor::new();
                while let Ok(req) = fft_rx.recv() {
                    let fft_start = Instant::now();
                    let frame_id = req.frame_id;
                    let mut spectrogram = spectrogram_pool_fft
                        .pop()
                        .unwrap_or_else(|| Vec::with_capacity(SPECTROGRAM_LEN));
                    extractor.compute_log_mel_spectrogram_into(&req.waveform, &mut spectrogram);
                    recycle_vec(waveform_pool_fft.as_ref(), req.waveform);
                    let msg = InferenceRequest {
                        spectrogram,
                        frame_id,
                        fft_time: fft_start.elapsed(),
                    };
                    if let Err(err) = infer_tx.send(msg) {
                        recycle_vec(spectrogram_pool_fft.as_ref(), err.0.spectrogram);
                        break;
                    }
                }
            })
            .expect("failed to spawn FFT worker thread");

        let spectrogram_pool_infer = spectrogram_pool.clone();
        let score_pool_infer = score_pool.clone();
        let embedding_pool_infer = embedding_pool.clone();
        let infer_handle = thread::Builder::new()
            .name("inference-worker".into())
            .spawn(move || {
                while let Ok(req) = infer_rx.recv() {
                    let mut scores = score_pool_infer
                        .pop()
                        .unwrap_or_else(|| Vec::with_capacity(SCORES_LEN));
                    let mut embeddings = embedding_pool_infer
                        .pop()
                        .unwrap_or_else(|| Vec::with_capacity(EMBEDDING_LEN));
                    scores.clear();
                    embeddings.clear();

                    let infer_start = Instant::now();
                    let has_embeddings =
                        run_inference(&req.spectrogram, &mut scores, &mut embeddings);
                    let inference_time = infer_start.elapsed();
                    recycle_vec(spectrogram_pool_infer.as_ref(), req.spectrogram);

                    let result = InferenceResult {
                        scores,
                        embeddings: if has_embeddings {
                            Some(embeddings)
                        } else {
                            recycle_vec(embedding_pool_infer.as_ref(), embeddings);
                            None
                        },
                        frame_id: req.frame_id,
                        fft_time: req.fft_time,
                        inference_time,
                        score_pool: score_pool_infer.clone(),
                        embedding_pool: embedding_pool_infer.clone(),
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
            waveform_pool,
        }
    }

    /// Submit a waveform for processing. Non-blocking; returns false if queue is full/closed.
    pub fn submit(&self, waveform: Vec<f32>, frame_id: u64) -> bool {
        let Some(fft_tx) = self.fft_tx.as_ref() else {
            return false;
        };
        match fft_tx.try_send(FftRequest { waveform, frame_id }) {
            Ok(()) => true,
            Err(TrySendError::Full(req)) | Err(TrySendError::Disconnected(req)) => {
                recycle_vec(self.waveform_pool.as_ref(), req.waveform);
                false
            }
        }
    }

    /// Submit by copying a borrowed waveform into a pooled buffer.
    pub fn submit_slice(&self, waveform: &[f32], frame_id: u64) -> bool {
        let Some(fft_tx) = self.fft_tx.as_ref() else {
            return false;
        };
        let mut owned = self
            .waveform_pool
            .pop()
            .unwrap_or_else(|| Vec::with_capacity(waveform.len()));
        owned.clear();
        owned.extend_from_slice(waveform);
        match fft_tx.try_send(FftRequest {
            waveform: owned,
            frame_id,
        }) {
            Ok(()) => true,
            Err(TrySendError::Full(req)) | Err(TrySendError::Disconnected(req)) => {
                recycle_vec(self.waveform_pool.as_ref(), req.waveform);
                false
            }
        }
    }

    /// Try to receive a result without blocking.
    pub fn try_recv(&self) -> Option<InferenceResult> {
        self.result_rx.try_recv().ok()
    }
}

impl SpatialInferencePipeline {
    /// Create the spatial async stage with default bounded queue depths.
    pub fn new<F>(run_inference: F) -> Self
    where
        F: FnMut(&[f32], usize, &[Option<f32>], &mut Vec<SpatialBeamPrediction>) -> bool
            + Send
            + 'static,
    {
        Self::new_with_capacity(2, 2, run_inference)
    }

    /// Create the spatial async stage with explicit request/result queue capacities.
    pub fn new_with_capacity<F>(
        infer_queue_depth: usize,
        result_queue_depth: usize,
        mut run_inference: F,
    ) -> Self
    where
        F: FnMut(&[f32], usize, &[Option<f32>], &mut Vec<SpatialBeamPrediction>) -> bool
            + Send
            + 'static,
    {
        let (infer_tx, infer_rx) =
            channel::bounded::<SpatialInferenceRequest>(infer_queue_depth.max(1));
        let (result_tx, result_rx) =
            channel::bounded::<SpatialInferenceResult>(result_queue_depth.max(1));
        let pool_depth = infer_queue_depth
            .max(result_queue_depth)
            .max(2)
            .saturating_mul(4);
        let spectrogram_pool = Arc::new(ArrayQueue::new(pool_depth));

        let spectrogram_pool_infer = spectrogram_pool.clone();
        let infer_handle = thread::Builder::new()
            .name("spatial-inference-worker".into())
            .spawn(move || {
                while let Ok(req) = infer_rx.recv() {
                    let SpatialInferenceRequest {
                        spectrogram_batch,
                        batch_size,
                        steer_degs,
                        doa_estimate,
                        frame_id,
                        fft_time,
                    } = req;
                    let mut beams = Vec::with_capacity(batch_size);
                    let infer_start = Instant::now();
                    let batch_disabled =
                        run_inference(&spectrogram_batch, batch_size, &steer_degs, &mut beams);
                    let inference_time = infer_start.elapsed();
                    recycle_vec(spectrogram_pool_infer.as_ref(), spectrogram_batch);
                    let result = SpatialInferenceResult {
                        beams,
                        batch_disabled,
                        doa_estimate,
                        fft_time,
                        frame_id,
                        inference_time,
                    };
                    if result_tx.send(result).is_err() {
                        break;
                    }
                }
            })
            .expect("failed to spawn spatial inference worker thread");

        Self {
            infer_tx: Some(infer_tx),
            result_rx,
            infer_handle: Some(infer_handle),
            spectrogram_pool,
        }
    }

    /// Take a reusable spectrogram batch buffer for caller-side batch preparation.
    pub fn take_spectrogram_batch(&self, min_capacity: usize) -> Vec<f32> {
        let mut out = self
            .spectrogram_pool
            .pop()
            .unwrap_or_else(|| Vec::with_capacity(min_capacity));
        out.clear();
        if out.capacity() < min_capacity {
            out.reserve(min_capacity - out.capacity());
        }
        out
    }

    /// Submit a prepared batch. Non-blocking; returns the request back on queue-full/closed.
    pub fn submit(
        &self,
        request: SpatialInferenceRequest,
    ) -> Result<(), Box<SpatialInferenceRequest>> {
        let Some(infer_tx) = self.infer_tx.as_ref() else {
            return Err(Box::new(request));
        };
        match infer_tx.try_send(request) {
            Ok(()) => Ok(()),
            Err(TrySendError::Full(err)) | Err(TrySendError::Disconnected(err)) => {
                Err(Box::new(err))
            }
        }
    }

    /// Try to receive a spatial inference result without blocking.
    pub fn try_recv(&self) -> Option<SpatialInferenceResult> {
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

impl Drop for SpatialInferencePipeline {
    fn drop(&mut self) {
        self.infer_tx.take();

        if let Some(handle) = self.infer_handle.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for InferenceResult {
    fn drop(&mut self) {
        let scores = std::mem::take(&mut self.scores);
        recycle_vec(self.score_pool.as_ref(), scores);
        if let Some(embeddings) = self.embeddings.take() {
            recycle_vec(self.embedding_pool.as_ref(), embeddings);
        }
    }
}

#[inline]
fn recycle_vec(pool: &ArrayQueue<Vec<f32>>, mut vec: Vec<f32>) {
    vec.clear();
    let _ = pool.push(vec);
}

/// Preallocated spectrogram buffer size.
pub const SPECTROGRAM_LEN: usize = PATCH_FRAMES * MEL_BANDS;
const SCORES_LEN: usize = 521;
const EMBEDDING_LEN: usize = 1024;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pipeline_processes_silent_frame() {
        let pipeline = Pipeline::new(|spec: &[f32], scores: &mut Vec<f32>, _emb: &mut Vec<f32>| {
            assert_eq!(spec.len(), SPECTROGRAM_LEN);
            scores.resize(521, 0.0);
            false
        });

        let waveform = vec![0.0f32; crate::CHUNK_SAMPLES];
        assert!(pipeline.submit_slice(&waveform, 0));

        let result = pipeline.result_rx.recv().expect("should receive result");
        assert_eq!(result.scores.len(), 521);
        assert_eq!(result.frame_id, 0);
    }

    #[test]
    fn pipeline_preserves_frame_order() {
        let pipeline = Pipeline::new_with_capacity(
            4,
            4,
            4,
            |spec: &[f32], scores: &mut Vec<f32>, _emb: &mut Vec<f32>| {
                assert_eq!(spec.len(), SPECTROGRAM_LEN);
                scores.resize(521, 1.0);
                false
            },
        );

        let waveform = vec![0.01f32; crate::CHUNK_SAMPLES];
        assert!(pipeline.submit_slice(&waveform, 7));
        assert!(pipeline.submit_slice(&waveform, 8));

        let first = pipeline.result_rx.recv().expect("missing first result");
        let second = pipeline.result_rx.recv().expect("missing second result");
        assert_eq!(first.frame_id, 7);
        assert_eq!(second.frame_id, 8);
    }

    #[test]
    fn spatial_pipeline_preserves_metadata() {
        let pipeline = SpatialInferencePipeline::new(|specs, batch_size, steer_degs, out| {
            for beam_idx in 0..batch_size {
                out.push(SpatialBeamPrediction {
                    steer_deg: steer_degs.get(beam_idx).copied().flatten(),
                    scores: vec![specs[beam_idx * SPECTROGRAM_LEN]],
                    embeddings: Some(vec![beam_idx as f32]),
                });
            }
            false
        });

        let doa_estimate = DoaEstimate {
            raw_deg: 12.5,
            geometry_deg: 10.0,
            secondary_deg: Some(-15.0),
            confidence: 0.42,
            beam_score: 0.15,
            best_err: 0.1,
            second_err: 0.2,
            valid_pairs: 8,
            candidates: smallvec::smallvec![],
        };
        let mut spectrogram_batch = vec![0.0f32; SPECTROGRAM_LEN * 2];
        spectrogram_batch[0] = 1.5;
        spectrogram_batch[SPECTROGRAM_LEN] = 2.5;
        assert!(pipeline
            .submit(SpatialInferenceRequest {
                spectrogram_batch,
                batch_size: 2,
                steer_degs: vec![Some(15.0), Some(-25.0)],
                doa_estimate: Some(doa_estimate.clone()),
                frame_id: 11,
                fft_time: Duration::from_millis(7),
            })
            .is_ok());

        let result = pipeline
            .result_rx
            .recv()
            .expect("should receive spatial result");
        assert_eq!(result.frame_id, 11);
        assert_eq!(result.fft_time, Duration::from_millis(7));
        assert!(!result.batch_disabled);
        assert_eq!(
            result.doa_estimate.expect("missing doa").raw_deg,
            doa_estimate.raw_deg
        );
        assert_eq!(result.beams.len(), 2);
        assert_eq!(result.beams[0].steer_deg, Some(15.0));
        assert_eq!(result.beams[0].scores, vec![1.5]);
        assert_eq!(result.beams[0].embeddings.as_deref(), Some(&[0.0][..]));
        assert_eq!(result.beams[1].steer_deg, Some(-25.0));
        assert_eq!(result.beams[1].scores, vec![2.5]);
        assert_eq!(result.beams[1].embeddings.as_deref(), Some(&[1.0][..]));
    }

    #[test]
    fn spatial_pipeline_preserves_request_order() {
        let pipeline =
            SpatialInferencePipeline::new_with_capacity(2, 2, |specs, batch_size, _, out| {
                for beam_idx in 0..batch_size {
                    out.push(SpatialBeamPrediction {
                        steer_deg: None,
                        scores: vec![specs[beam_idx * SPECTROGRAM_LEN]],
                        embeddings: None,
                    });
                }
                false
            });

        let mut first_batch = vec![0.0f32; SPECTROGRAM_LEN];
        first_batch[0] = 7.0;
        let mut second_batch = vec![0.0f32; SPECTROGRAM_LEN];
        second_batch[0] = 8.0;

        assert!(pipeline
            .submit(SpatialInferenceRequest {
                spectrogram_batch: first_batch,
                batch_size: 1,
                steer_degs: vec![None],
                doa_estimate: None,
                frame_id: 7,
                fft_time: Duration::default(),
            })
            .is_ok());
        assert!(pipeline
            .submit(SpatialInferenceRequest {
                spectrogram_batch: second_batch,
                batch_size: 1,
                steer_degs: vec![None],
                doa_estimate: None,
                frame_id: 8,
                fft_time: Duration::default(),
            })
            .is_ok());

        let first = pipeline.result_rx.recv().expect("missing first result");
        let second = pipeline.result_rx.recv().expect("missing second result");
        assert_eq!(first.frame_id, 7);
        assert_eq!(first.beams[0].scores[0], 7.0);
        assert_eq!(second.frame_id, 8);
        assert_eq!(second.beams[0].scores[0], 8.0);
    }
}
