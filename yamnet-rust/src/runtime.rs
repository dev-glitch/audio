use anyhow::Result;
use std::fmt::Display;
use std::time::{Duration, Instant};
#[cfg(feature = "rknn")]
use yamnet_rust::rknn_runtime::RKNNRuntime;
use yamnet_rust::{
    feature_extraction::FeatureExtractor, inference::BatchPredictionView,
    inference::InferenceBackend, inference::PredictionView, inference::YamnetModel,
};

use crate::cli::{Args, BackendArg};

const INFERENCE_ERROR_LOG_THROTTLE: Duration = Duration::from_secs(5);
const INFERENCE_ERROR_LOG_PRIME: Duration = Duration::from_secs(60);

pub(crate) enum ModelRuntime {
    Onnx(YamnetModel),
    #[cfg(feature = "rknn")]
    Rknn(RKNNRuntime),
}

pub(crate) const YAMNET_CLASS_COUNT: usize = 521;

pub(crate) fn build_model_runtime(args: &Args, ort_threads: usize) -> Result<ModelRuntime> {
    match args.backend {
        BackendArg::Onnx => Ok(ModelRuntime::Onnx(YamnetModel::new(
            &args.model,
            ort_threads,
        )?)),
        BackendArg::Auto => {
            #[cfg(all(feature = "rknn", target_arch = "aarch64"))]
            {
                if std::path::Path::new(&args.rknn_model).exists() {
                    println!(
                        "Backend auto-select (aarch64): using RKNN NPU backend — {}",
                        args.rknn_model
                    );
                    Ok(ModelRuntime::Rknn(RKNNRuntime::new(&args.rknn_model)?))
                } else {
                    println!("Backend auto-select (aarch64): RKNN model not found at '{}', falling back to ONNX", args.rknn_model);
                    Ok(ModelRuntime::Onnx(YamnetModel::new(
                        &args.model,
                        ort_threads,
                    )?))
                }
            }
            #[cfg(all(feature = "rknn", not(target_arch = "aarch64")))]
            {
                if std::path::Path::new(&args.rknn_model).exists() {
                    println!("Backend auto-select: using RKNN model {}", args.rknn_model);
                    Ok(ModelRuntime::Rknn(RKNNRuntime::new(&args.rknn_model)?))
                } else {
                    Ok(ModelRuntime::Onnx(YamnetModel::new(
                        &args.model,
                        ort_threads,
                    )?))
                }
            }
            #[cfg(not(feature = "rknn"))]
            {
                Ok(ModelRuntime::Onnx(YamnetModel::new(
                    &args.model,
                    ort_threads,
                )?))
            }
        }
        BackendArg::Rknn => {
            #[cfg(feature = "rknn")]
            {
                Ok(ModelRuntime::Rknn(RKNNRuntime::new(&args.rknn_model)?))
            }
            #[cfg(not(feature = "rknn"))]
            {
                anyhow::bail!(
                    "RKNN backend requested, but this binary was built without RKNN support. \
Rebuild with: cargo build --release --features rknn"
                );
            }
        }
    }
}

#[inline]
pub(crate) fn compute_spec_with_optional_delay<'a>(
    extractor: &'a mut FeatureExtractor,
    waveform_16k: &[f32],
    latency_enabled: bool,
    total_fft_time: &mut Duration,
    delay: Option<Duration>,
) -> &'a [f32] {
    let t_start = if latency_enabled {
        Some(Instant::now())
    } else {
        None
    };
    let spec = extractor.compute_log_mel_spectrogram(waveform_16k);
    yamnet_rust::maybe_simulate_delay(delay);
    if let Some(t) = t_start {
        *total_fft_time += t.elapsed();
    }
    spec
}

impl InferenceBackend for ModelRuntime {
    fn backend_name(&self) -> &'static str {
        match self {
            Self::Onnx(model) => model.backend_name(),
            #[cfg(feature = "rknn")]
            Self::Rknn(model) => model.backend_name(),
        }
    }

    fn has_embeddings(&self) -> bool {
        match self {
            Self::Onnx(model) => model.has_embeddings(),
            #[cfg(feature = "rknn")]
            Self::Rknn(model) => model.has_embeddings(),
        }
    }

    fn describe_io(&self) -> String {
        match self {
            Self::Onnx(model) => model.describe_io(),
            #[cfg(feature = "rknn")]
            Self::Rknn(model) => model.describe_io(),
        }
    }

    fn predict(&mut self, spectrogram: &[f32]) -> Result<&[f32]> {
        match self {
            Self::Onnx(model) => model.predict(spectrogram),
            #[cfg(feature = "rknn")]
            Self::Rknn(model) => model.predict(spectrogram),
        }
    }

    fn predict_with_embeddings(&mut self, spectrogram: &[f32]) -> Result<PredictionView<'_>> {
        match self {
            Self::Onnx(model) => model.predict_with_embeddings(spectrogram),
            #[cfg(feature = "rknn")]
            Self::Rknn(model) => model.predict_with_embeddings(spectrogram),
        }
    }

    fn predict_batch_scores(
        &mut self,
        spectrogram_batch: &[f32],
        batch_size: usize,
    ) -> Result<&[f32]> {
        match self {
            Self::Onnx(model) => model.predict_batch_scores(spectrogram_batch, batch_size),
            #[cfg(feature = "rknn")]
            Self::Rknn(model) => model.predict_batch_scores(spectrogram_batch, batch_size),
        }
    }

    fn predict_batch_with_embeddings(
        &mut self,
        spectrogram_batch: &[f32],
        batch_size: usize,
    ) -> Result<BatchPredictionView<'_>> {
        match self {
            Self::Onnx(model) => model.predict_batch_with_embeddings(spectrogram_batch, batch_size),
            #[cfg(feature = "rknn")]
            Self::Rknn(model) => model.predict_batch_with_embeddings(spectrogram_batch, batch_size),
        }
    }
}

pub(crate) struct InferenceRuntimeState {
    onnx_inference_failures: u64,
    rknn_inference_failures: u64,
    backend_fallbacks: u64,
    #[cfg(feature = "rknn")]
    consecutive_rknn_failures: u32,
    beam_batch_disable_logged: bool,
    last_inference_error_log: Instant,
    last_successful_inference: Instant,
}

impl InferenceRuntimeState {
    pub(crate) fn new(now: Instant) -> Self {
        Self {
            onnx_inference_failures: 0,
            rknn_inference_failures: 0,
            backend_fallbacks: 0,
            #[cfg(feature = "rknn")]
            consecutive_rknn_failures: 0,
            beam_batch_disable_logged: false,
            last_inference_error_log: now - INFERENCE_ERROR_LOG_PRIME,
            last_successful_inference: now,
        }
    }

    pub(crate) fn mark_success(&mut self) {
        self.last_successful_inference = Instant::now();
    }

    pub(crate) fn onnx_bad_output_len(&mut self) {
        self.onnx_inference_failures = self.onnx_inference_failures.saturating_add(1);
    }

    pub(crate) fn onnx_batch_output_mismatch(&mut self, expected: usize, actual: usize) {
        self.onnx_bad_output_len();
        self.log_throttled(|| {
            format!("Batched output size mismatch: expected {expected}, got {actual}")
        });
    }

    pub(crate) fn onnx_error(&mut self, context: &str, err: impl Display) {
        self.onnx_bad_output_len();
        self.log_throttled(|| format!("{context}: {err}"));
    }

    #[cfg(feature = "rknn")]
    pub(crate) fn rknn_success(&mut self) {
        self.consecutive_rknn_failures = 0;
    }

    #[cfg(feature = "rknn")]
    pub(crate) fn rknn_bad_output_len(&mut self) {
        self.rknn_inference_failures = self.rknn_inference_failures.saturating_add(1);
    }

    #[cfg(feature = "rknn")]
    pub(crate) fn rknn_error(
        &mut self,
        err: impl Display,
        backend_auto: bool,
        fallback_threshold: u32,
    ) -> bool {
        self.rknn_inference_failures = self.rknn_inference_failures.saturating_add(1);
        self.consecutive_rknn_failures = self.consecutive_rknn_failures.saturating_add(1);
        self.log_throttled(|| format!("RKNN inference error: {err}"));
        backend_auto && self.consecutive_rknn_failures >= fallback_threshold
    }

    pub(crate) fn note_batched_onnx_output_mismatch(&mut self, expected: usize, actual: usize) {
        self.onnx_batch_output_mismatch(expected, actual);
    }

    pub(crate) fn note_onnx_output_mismatch(&mut self) {
        self.onnx_bad_output_len();
    }

    pub(crate) fn disable_beam_batch(&mut self, beam_batch_enabled: &mut bool) {
        *beam_batch_enabled = false;
        if !self.beam_batch_disable_logged {
            eprintln!(
                "⚠ Disabling beam batching for this run and falling back to per-beam inference."
            );
            self.beam_batch_disable_logged = true;
        }
    }

    #[cfg(feature = "rknn")]
    pub(crate) fn note_backend_fallback_success(&mut self) {
        self.backend_fallbacks = self.backend_fallbacks.saturating_add(1);
        self.consecutive_rknn_failures = 0;
    }

    #[cfg(feature = "rknn")]
    pub(crate) fn note_backend_fallback_failure(&mut self) {
        self.consecutive_rknn_failures = 0;
    }

    pub(crate) fn onnx_failures(&self) -> u64 {
        self.onnx_inference_failures
    }

    pub(crate) fn rknn_failures(&self) -> u64 {
        self.rknn_inference_failures
    }

    pub(crate) fn backend_fallbacks(&self) -> u64 {
        self.backend_fallbacks
    }

    #[cfg(feature = "rknn")]
    pub(crate) fn consecutive_rknn_failures(&self) -> u32 {
        self.consecutive_rknn_failures
    }

    pub(crate) fn last_successful_inference(&self) -> Instant {
        self.last_successful_inference
    }

    fn log_throttled(&mut self, message: impl FnOnce() -> String) {
        if Instant::now().duration_since(self.last_inference_error_log)
            < INFERENCE_ERROR_LOG_THROTTLE
        {
            return;
        }
        eprintln!("{}", message());
        self.last_inference_error_log = Instant::now();
    }
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "rknn")]
    use super::InferenceRuntimeState;
    #[cfg(feature = "rknn")]
    use std::time::Instant;

    #[cfg(feature = "rknn")]
    #[test]
    fn rknn_error_requests_fallback_once_threshold_is_reached() {
        let mut state = InferenceRuntimeState::new(Instant::now());
        assert!(!state.rknn_error("boom", true, 2));
        assert!(state.rknn_error("boom", true, 2));
        assert_eq!(state.rknn_failures(), 2);
        assert_eq!(state.consecutive_rknn_failures(), 2);
    }

    #[cfg(feature = "rknn")]
    #[test]
    fn backend_fallback_success_resets_rknn_streak() {
        let mut state = InferenceRuntimeState::new(Instant::now());
        let _ = state.rknn_error("boom", true, 2);
        state.note_backend_fallback_success();
        assert_eq!(state.backend_fallbacks(), 1);
        assert_eq!(state.consecutive_rknn_failures(), 0);
    }
}
