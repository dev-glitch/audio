use anyhow::Result;
use std::fmt::Display;
use std::time::{Duration, Instant};
#[cfg(feature = "rknn")]
use yamnet_rust::rknn_runtime::RKNNRuntime;
use yamnet_rust::{
    feature_extraction::FeatureExtractor, inference::BatchPredictionView,
    inference::InferenceBackend, inference::PredictionView, inference::YamnetModel,
};

use crate::cli::{Args, BackendArg, ToggleArg};
use yamnet_rust::{
    pipeline::{Pipeline, SpatialBeamPrediction, SpatialInferencePipeline},
    MEL_BANDS, PATCH_FRAMES,
};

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

pub(crate) struct PipelineRuntimeSetup {
    pub(crate) mono_pipeline: Option<Pipeline>,
    pub(crate) spatial_pipeline: Option<SpatialInferencePipeline>,
    pub(crate) beam_batch_enabled: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct StartupSummary {
    pub(crate) backend: String,
    pub(crate) runtime_profile: String,
    pub(crate) device_name: String,
    pub(crate) capture_channels: usize,
    pub(crate) device_rate: u32,
    pub(crate) spatial_requested: usize,
    pub(crate) spatial_resolved: usize,
    pub(crate) strict_startup: bool,
    pub(crate) input_gain: f32,
    pub(crate) queue_capacity: usize,
    pub(crate) pool_capacity: usize,
    pub(crate) backend_fallback_threshold: u32,
    pub(crate) beam_fusion: String,
    pub(crate) beam_batch: String,
    pub(crate) pipeline: bool,
    pub(crate) detection_profile: &'static str,
    pub(crate) audio_profile: &'static str,
    pub(crate) hop_sec: f32,
    pub(crate) smooth_window: usize,
    pub(crate) idle_hop_multiplier: usize,
    pub(crate) custom_head_threshold_source: String,
    pub(crate) custom_head_calibration: String,
    pub(crate) doa_sector: &'static str,
    pub(crate) doa_room_profile: &'static str,
    pub(crate) doa_lag_mode: &'static str,
    pub(crate) doa_beam_scan: &'static str,
    pub(crate) doa_min_rms: f32,
    pub(crate) doa_min_confidence: f32,
    pub(crate) doa_hold_frames: usize,
    pub(crate) doa_min_pairs: usize,
    pub(crate) simulate_fft_delay_ms: f32,
    pub(crate) simulate_inference_delay_ms: f32,
}

pub(crate) fn format_startup_summary(summary: &StartupSummary) -> String {
    format!(
        "Startup summary: backend={} profile={} device='{}' capture={}ch@{}Hz spatial(requested/resolved)={}/{} strict_startup={} input_gain={:.2} queue_cap={} pool_cap={} fallback_threshold={} beam_fusion={} beam_batch={} pipeline={} detection_profile={} audio_profile={} hop_sec={:.2} smooth_window={} idle_hop_multiplier={} custom_head_threshold_source={} custom_head_calibration={} doa_sector={} doa_room_profile={} doa_lag_mode={} doa_beam_scan={} doa_min_rms={:.4} doa_min_confidence={:.2e} doa_hold_frames={} doa_min_pairs={} sim_fft_delay_ms={:.2} sim_inference_delay_ms={:.2}",
        summary.backend,
        summary.runtime_profile,
        summary.device_name,
        summary.capture_channels,
        summary.device_rate,
        summary.spatial_requested,
        summary.spatial_resolved,
        summary.strict_startup,
        summary.input_gain,
        summary.queue_capacity,
        summary.pool_capacity,
        summary.backend_fallback_threshold,
        summary.beam_fusion,
        summary.beam_batch,
        summary.pipeline,
        summary.detection_profile,
        summary.audio_profile,
        summary.hop_sec,
        summary.smooth_window,
        summary.idle_hop_multiplier,
        summary.custom_head_threshold_source,
        summary.custom_head_calibration,
        summary.doa_sector,
        summary.doa_room_profile,
        summary.doa_lag_mode,
        summary.doa_beam_scan,
        summary.doa_min_rms,
        summary.doa_min_confidence,
        summary.doa_hold_frames,
        summary.doa_min_pairs,
        summary.simulate_fft_delay_ms,
        summary.simulate_inference_delay_ms,
    )
}

pub(crate) fn print_startup_summary(summary: &StartupSummary) {
    println!("{}", format_startup_summary(summary));
}

pub(crate) fn initialize_inference_pipelines(
    args: &Args,
    model: &ModelRuntime,
    ort_threads: usize,
    spatial_enabled: bool,
    need_embeddings: bool,
    simulate_inference_delay: Option<Duration>,
) -> PipelineRuntimeSetup {
    let mut setup = PipelineRuntimeSetup {
        mono_pipeline: None,
        spatial_pipeline: None,
        beam_batch_enabled: matches!(args.beam_batch, ToggleArg::On),
    };

    if setup.beam_batch_enabled && !matches!(model, ModelRuntime::Onnx(_)) {
        eprintln!("⚠ Beam batching requested but backend is not ONNX; disabling beam batching.");
        setup.beam_batch_enabled = false;
    }

    if !args.pipeline {
        return setup;
    }
    if !matches!(model, ModelRuntime::Onnx(_)) {
        eprintln!("⚠ --pipeline requires ONNX backend; keeping synchronous mode.");
        return setup;
    }

    let queue_depth = args.pipeline_queue_depth.max(1);
    match YamnetModel::new(&args.model, ort_threads) {
        Ok(mut pipeline_model) => {
            let mut last_pipeline_error_log = Instant::now() - Duration::from_secs(60);
            let pipeline_need_embeddings = need_embeddings;
            let pipeline_inference_delay = simulate_inference_delay;
            if spatial_enabled {
                let spectrogram_len = PATCH_FRAMES * MEL_BANDS;
                let mut pipeline_beam_batch_enabled = setup.beam_batch_enabled;
                let pipeline = SpatialInferencePipeline::new_with_capacity(
                    queue_depth,
                    queue_depth,
                    move |spec_batch: &[f32],
                          batch_size: usize,
                          steer_degs: &[Option<f32>],
                          out: &mut Vec<SpatialBeamPrediction>| {
                        out.clear();
                        let mut batch_disabled = false;
                        if pipeline_beam_batch_enabled && batch_size > 1 {
                            if pipeline_need_embeddings {
                                match pipeline_model
                                    .predict_batch_with_embeddings(spec_batch, batch_size)
                                {
                                    Ok(batch_pred) => {
                                        for beam_idx in 0..batch_pred.len() {
                                            out.push(SpatialBeamPrediction {
                                                steer_deg: steer_degs
                                                    .get(beam_idx)
                                                    .copied()
                                                    .flatten(),
                                                scores: batch_pred.scores_at(beam_idx).to_vec(),
                                                embeddings: batch_pred
                                                    .embeddings_at(beam_idx)
                                                    .map(|emb| emb.to_vec()),
                                            });
                                        }
                                        yamnet_rust::maybe_simulate_delay(pipeline_inference_delay);
                                        return batch_disabled;
                                    }
                                    Err(err) => {
                                        if Instant::now().duration_since(last_pipeline_error_log)
                                            >= Duration::from_secs(5)
                                        {
                                            eprintln!(
                                                "Spatial pipeline batch inference error: {}",
                                                err
                                            );
                                            last_pipeline_error_log = Instant::now();
                                        }
                                        pipeline_beam_batch_enabled = false;
                                        batch_disabled = true;
                                    }
                                }
                            } else {
                                match pipeline_model.predict_batch_scores(spec_batch, batch_size) {
                                    Ok(batch_scores) => {
                                        for (beam_idx, scores) in batch_scores
                                            .chunks_exact(YAMNET_CLASS_COUNT)
                                            .take(batch_size)
                                            .enumerate()
                                        {
                                            out.push(SpatialBeamPrediction {
                                                steer_deg: steer_degs
                                                    .get(beam_idx)
                                                    .copied()
                                                    .flatten(),
                                                scores: scores.to_vec(),
                                                embeddings: None,
                                            });
                                        }
                                        yamnet_rust::maybe_simulate_delay(pipeline_inference_delay);
                                        return batch_disabled;
                                    }
                                    Err(err) => {
                                        if Instant::now().duration_since(last_pipeline_error_log)
                                            >= Duration::from_secs(5)
                                        {
                                            eprintln!(
                                                "Spatial pipeline batch inference error: {}",
                                                err
                                            );
                                            last_pipeline_error_log = Instant::now();
                                        }
                                        pipeline_beam_batch_enabled = false;
                                        batch_disabled = true;
                                    }
                                }
                            }
                        }

                        for (beam_idx, spec) in spec_batch
                            .chunks_exact(spectrogram_len)
                            .take(batch_size)
                            .enumerate()
                        {
                            if pipeline_need_embeddings {
                                match pipeline_model.predict_with_embeddings(spec) {
                                    Ok(pred) => {
                                        out.push(SpatialBeamPrediction {
                                            steer_deg: steer_degs.get(beam_idx).copied().flatten(),
                                            scores: pred.scores.to_vec(),
                                            embeddings: pred.embeddings.map(|emb| emb.to_vec()),
                                        });
                                    }
                                    Err(err) => {
                                        if Instant::now().duration_since(last_pipeline_error_log)
                                            >= Duration::from_secs(5)
                                        {
                                            eprintln!("Spatial pipeline inference error: {}", err);
                                            last_pipeline_error_log = Instant::now();
                                        }
                                    }
                                }
                            } else {
                                match pipeline_model.predict(spec) {
                                    Ok(scores) => {
                                        out.push(SpatialBeamPrediction {
                                            steer_deg: steer_degs.get(beam_idx).copied().flatten(),
                                            scores: scores.to_vec(),
                                            embeddings: None,
                                        });
                                    }
                                    Err(err) => {
                                        if Instant::now().duration_since(last_pipeline_error_log)
                                            >= Duration::from_secs(5)
                                        {
                                            eprintln!("Spatial pipeline inference error: {}", err);
                                            last_pipeline_error_log = Instant::now();
                                        }
                                    }
                                }
                            }
                            yamnet_rust::maybe_simulate_delay(pipeline_inference_delay);
                        }
                        batch_disabled
                    },
                );
                println!(
                    "Pipeline mode: enabled (queue depth {}, backend=onnx, spatial path)",
                    queue_depth
                );
                setup.spatial_pipeline = Some(pipeline);
            } else {
                let pipeline = Pipeline::new_with_capacity(
                    queue_depth,
                    queue_depth,
                    queue_depth,
                    move |spec: &[f32], scores_out: &mut Vec<f32>, emb_out: &mut Vec<f32>| {
                        scores_out.clear();
                        emb_out.clear();
                        let mut has_embeddings = false;
                        if pipeline_need_embeddings {
                            match pipeline_model.predict_with_embeddings(spec) {
                                Ok(pred) => {
                                    scores_out.extend_from_slice(pred.scores);
                                    if let Some(emb) = pred.embeddings {
                                        emb_out.extend_from_slice(emb);
                                        has_embeddings = true;
                                    }
                                }
                                Err(err) => {
                                    if Instant::now().duration_since(last_pipeline_error_log)
                                        >= Duration::from_secs(5)
                                    {
                                        eprintln!("Pipeline inference error: {}", err);
                                        last_pipeline_error_log = Instant::now();
                                    }
                                }
                            }
                        } else {
                            match pipeline_model.predict(spec) {
                                Ok(scores) => {
                                    scores_out.extend_from_slice(scores);
                                }
                                Err(err) => {
                                    if Instant::now().duration_since(last_pipeline_error_log)
                                        >= Duration::from_secs(5)
                                    {
                                        eprintln!("Pipeline inference error: {}", err);
                                        last_pipeline_error_log = Instant::now();
                                    }
                                }
                            }
                        }
                        yamnet_rust::maybe_simulate_delay(pipeline_inference_delay);
                        has_embeddings
                    },
                );
                println!(
                    "Pipeline mode: enabled (queue depth {}, backend=onnx, mono path)",
                    queue_depth
                );
                setup.mono_pipeline = Some(pipeline);
            }
        }
        Err(err) => {
            eprintln!(
                "⚠ Failed to initialize pipeline ONNX model; keeping synchronous mode: {}",
                err
            );
        }
    }

    setup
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
    use super::{format_startup_summary, StartupSummary};
    #[cfg(feature = "rknn")]
    use std::time::Instant;

    #[test]
    fn startup_summary_format_includes_runtime_and_doa_defaults() {
        let line = format_startup_summary(&StartupSummary {
            backend: "onnx".to_string(),
            runtime_profile: "M4".to_string(),
            device_name: "test-device".to_string(),
            capture_channels: 16,
            device_rate: 48_000,
            spatial_requested: 16,
            spatial_resolved: 16,
            strict_startup: true,
            input_gain: 1.25,
            queue_capacity: 8,
            pool_capacity: 4,
            backend_fallback_threshold: 3,
            beam_fusion: "Best".to_string(),
            beam_batch: "On".to_string(),
            pipeline: true,
            detection_profile: "balanced",
            audio_profile: "default",
            hop_sec: 0.48,
            smooth_window: 5,
            idle_hop_multiplier: 1,
            custom_head_threshold_source: "Artifact".to_string(),
            custom_head_calibration: "Artifact".to_string(),
            doa_sector: "full",
            doa_room_profile: "small",
            doa_lag_mode: "gcc-phat",
            doa_beam_scan: "on",
            doa_min_rms: 0.001,
            doa_min_confidence: 1.0e-4,
            doa_hold_frames: 4,
            doa_min_pairs: 6,
            simulate_fft_delay_ms: 0.0,
            simulate_inference_delay_ms: 0.0,
        });

        assert!(line.starts_with("Startup summary: backend=onnx profile=M4"));
        assert!(line.contains("device='test-device' capture=16ch@48000Hz"));
        assert!(line.contains("beam_batch=On pipeline=true"));
        assert!(line.contains("doa_room_profile=small doa_lag_mode=gcc-phat"));
        assert!(line.contains("doa_beam_scan=on"));
    }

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
