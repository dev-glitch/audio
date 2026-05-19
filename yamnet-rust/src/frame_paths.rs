use crate::direction::{PredictionFusionContext, PredictionFusionState};
use crate::runtime::{
    compute_spec_with_optional_delay, InferenceRuntimeState, ModelRuntime, YAMNET_CLASS_COUNT,
};
use smallvec::SmallVec;
use std::time::{Duration, Instant};
use yamnet_rust::{
    feature_extraction::FeatureExtractor,
    pipeline::{
        Pipeline, SpatialBeamPrediction, SpatialInferencePipeline, SpatialInferenceRequest,
    },
    resampler::Resampler,
    ring_buffer::{transpose_interleaved_to_planar, InterleavedRingBuffer},
    spatial::{DoaEstimate, SpatialFilterScaffold},
    spatial_calibration::{apply_channel_calibration, SpatialCalibrationArtifact},
};

pub(crate) struct PathRunResult {
    pub(crate) doa_estimate: Option<DoaEstimate>,
    pub(crate) used_pipeline_mono: bool,
    pub(crate) fallback_requested: bool,
}

pub(crate) struct SpatialPathCtx<'a> {
    pub(crate) spatial_ring: &'a InterleavedRingBuffer,
    pub(crate) spatial: &'a mut SpatialFilterScaffold,
    pub(crate) spatial_calibration: Option<&'a SpatialCalibrationArtifact>,
    pub(crate) spatial_channels: usize,
    pub(crate) spatial_channel_map: &'a [usize],
    pub(crate) latest_interleaved: &'a mut Vec<f32>,
    pub(crate) planar_channels: &'a mut Vec<f32>,
    pub(crate) calibrated_planar_channels: &'a mut Vec<f32>,
    pub(crate) beam_specs_flat: &'a mut Vec<f32>,
    pub(crate) beam_steer_degs: &'a mut Vec<Option<f32>>,
    pub(crate) frame_counter: u64,
    pub(crate) device_chunk: usize,
    pub(crate) spectrogram_len: usize,
    pub(crate) spatial_pipeline: Option<&'a SpatialInferencePipeline>,
    pub(crate) last_pipeline_result_frame_id: &'a mut Option<u64>,
    pub(crate) pipeline_submit_drops: &'a mut u64,
    pub(crate) pipeline_invalid_results: &'a mut u64,
    pub(crate) pipeline_stale_results: &'a mut u64,
    pub(crate) last_pipeline_stale_log: &'a mut Instant,
    pub(crate) beam_batch_enabled: &'a mut bool,
    pub(crate) model: &'a mut ModelRuntime,
    pub(crate) need_embeddings: bool,
    pub(crate) backend_auto: bool,
    pub(crate) backend_fallback_threshold: u32,
    pub(crate) resampler: &'a mut Resampler,
    pub(crate) resampled_buf: &'a mut Vec<f32>,
    pub(crate) feature_extractor: &'a mut FeatureExtractor,
    pub(crate) latency_enabled: bool,
    pub(crate) total_fft_time: &'a mut Duration,
    pub(crate) total_inference_time: &'a mut Duration,
    pub(crate) simulate_fft_delay: Option<Duration>,
    pub(crate) simulate_inference_delay: Option<Duration>,
    pub(crate) inference_runtime: &'a mut InferenceRuntimeState,
    pub(crate) prediction_fusion: &'a mut PredictionFusionState,
    pub(crate) fusion_context: &'a mut PredictionFusionContext<'a>,
}

fn record_prediction(
    inference_runtime: &mut InferenceRuntimeState,
    prediction_fusion: &mut PredictionFusionState,
    fusion_context: &mut PredictionFusionContext<'_>,
    steer_deg: Option<f32>,
    scores: &[f32],
    embeddings: Option<&[f32]>,
) {
    inference_runtime.mark_success();
    prediction_fusion.fuse_prediction(fusion_context, steer_deg, scores, embeddings);
}

fn apply_spatial_predictions(
    inference_runtime: &mut InferenceRuntimeState,
    prediction_fusion: &mut PredictionFusionState,
    fusion_context: &mut PredictionFusionContext<'_>,
    beams: &[SpatialBeamPrediction],
) -> u64 {
    let mut invalid_predictions = 0u64;
    for beam in beams {
        if beam.scores.len() == YAMNET_CLASS_COUNT {
            record_prediction(
                inference_runtime,
                prediction_fusion,
                fusion_context,
                beam.steer_deg,
                &beam.scores,
                beam.embeddings.as_deref(),
            );
        } else {
            inference_runtime.note_onnx_output_mismatch();
            invalid_predictions = invalid_predictions.saturating_add(1);
        }
    }
    invalid_predictions
}

#[allow(clippy::too_many_arguments)]
fn run_sync_mono_inference(
    model: &mut ModelRuntime,
    feature_extractor: &mut FeatureExtractor,
    need_embeddings: bool,
    backend_auto: bool,
    backend_fallback_threshold: u32,
    audio_16k: &[f32],
    latency_enabled: bool,
    total_fft_time: &mut Duration,
    total_inference_time: &mut Duration,
    simulate_fft_delay: Option<Duration>,
    simulate_inference_delay: Option<Duration>,
    inference_runtime: &mut InferenceRuntimeState,
    prediction_fusion: &mut PredictionFusionState,
    fusion_context: &mut PredictionFusionContext<'_>,
) -> bool {
    let spec = compute_spec_with_optional_delay(
        feature_extractor,
        audio_16k,
        latency_enabled,
        total_fft_time,
        simulate_fft_delay,
    );

    let t_inf_start = latency_enabled.then(Instant::now);
    #[allow(unused_mut)]
    let mut fallback_requested = false;
    #[cfg(not(feature = "rknn"))]
    let _ = (backend_auto, backend_fallback_threshold);

    match model {
        ModelRuntime::Onnx(onnx_model) => {
            if need_embeddings {
                match onnx_model.predict_with_embeddings(spec) {
                    Ok(pred_view) => {
                        if pred_view.scores.len() == YAMNET_CLASS_COUNT {
                            record_prediction(
                                inference_runtime,
                                prediction_fusion,
                                fusion_context,
                                None,
                                pred_view.scores,
                                pred_view.embeddings,
                            );
                        } else {
                            inference_runtime.note_onnx_output_mismatch();
                        }
                    }
                    Err(err) => {
                        inference_runtime.onnx_error("ONNX inference error", &err);
                    }
                }
            } else {
                match onnx_model.predict(spec) {
                    Ok(scores) => {
                        if scores.len() == YAMNET_CLASS_COUNT {
                            record_prediction(
                                inference_runtime,
                                prediction_fusion,
                                fusion_context,
                                None,
                                scores,
                                None,
                            );
                        } else {
                            inference_runtime.note_onnx_output_mismatch();
                        }
                    }
                    Err(err) => {
                        inference_runtime.onnx_error("ONNX inference error", &err);
                    }
                }
            }
        }
        #[cfg(feature = "rknn")]
        ModelRuntime::Rknn(rknn_model) => match rknn_model.predict(spec) {
            Ok(scores) => {
                if scores.len() == YAMNET_CLASS_COUNT {
                    inference_runtime.rknn_success();
                    record_prediction(
                        inference_runtime,
                        prediction_fusion,
                        fusion_context,
                        None,
                        scores,
                        None,
                    );
                } else {
                    inference_runtime.rknn_bad_output_len();
                }
            }
            Err(err) => {
                fallback_requested |=
                    inference_runtime.rknn_error(&err, backend_auto, backend_fallback_threshold);
            }
        },
    }

    yamnet_rust::maybe_simulate_delay(simulate_inference_delay);
    if let Some(t0) = t_inf_start {
        *total_inference_time += t0.elapsed();
    }

    fallback_requested
}

#[allow(clippy::too_many_arguments)]
fn run_sync_spatial_inference(
    model: &mut ModelRuntime,
    beam_batch_enabled: &mut bool,
    need_embeddings: bool,
    backend_auto: bool,
    backend_fallback_threshold: u32,
    beam_steer_degs: &[Option<f32>],
    beam_specs_flat: &[f32],
    spectrogram_len: usize,
    latency_enabled: bool,
    total_inference_time: &mut Duration,
    simulate_inference_delay: Option<Duration>,
    inference_runtime: &mut InferenceRuntimeState,
    prediction_fusion: &mut PredictionFusionState,
    fusion_context: &mut PredictionFusionContext<'_>,
) -> bool {
    #[allow(unused_mut)]
    let mut fallback_requested = false;
    #[cfg(not(feature = "rknn"))]
    let _ = (backend_auto, backend_fallback_threshold);

    let batch_size = beam_steer_degs
        .len()
        .min(beam_specs_flat.len() / spectrogram_len);
    if batch_size == 0 {
        return fallback_requested;
    }

    let can_batch_spatial =
        *beam_batch_enabled && matches!(&*model, ModelRuntime::Onnx(_)) && batch_size > 1;

    if can_batch_spatial {
        let t_inf_start = latency_enabled.then(Instant::now);
        let mut batch_failed = false;
        match model {
            ModelRuntime::Onnx(onnx_model) => {
                if need_embeddings {
                    match onnx_model.predict_batch_with_embeddings(beam_specs_flat, batch_size) {
                        Ok(batch_pred) => {
                            for beam_idx in 0..batch_pred.len() {
                                let scores = batch_pred.scores_at(beam_idx);
                                if scores.len() == YAMNET_CLASS_COUNT {
                                    let steer_deg =
                                        beam_steer_degs.get(beam_idx).copied().flatten();
                                    record_prediction(
                                        inference_runtime,
                                        prediction_fusion,
                                        fusion_context,
                                        steer_deg,
                                        scores,
                                        batch_pred.embeddings_at(beam_idx),
                                    );
                                } else {
                                    inference_runtime.note_batched_onnx_output_mismatch(
                                        YAMNET_CLASS_COUNT,
                                        scores.len(),
                                    );
                                }
                            }
                        }
                        Err(err) => {
                            inference_runtime.onnx_error("ONNX batch inference error", &err);
                            inference_runtime.disable_beam_batch(beam_batch_enabled);
                            batch_failed = true;
                        }
                    }
                } else {
                    match onnx_model.predict_batch_scores(beam_specs_flat, batch_size) {
                        Ok(batch_scores) => {
                            for (beam_idx, scores) in batch_scores
                                .chunks_exact(YAMNET_CLASS_COUNT)
                                .take(batch_size)
                                .enumerate()
                            {
                                let steer_deg = beam_steer_degs.get(beam_idx).copied().flatten();
                                record_prediction(
                                    inference_runtime,
                                    prediction_fusion,
                                    fusion_context,
                                    steer_deg,
                                    scores,
                                    None,
                                );
                            }
                        }
                        Err(err) => {
                            inference_runtime.onnx_error("ONNX batch inference error", &err);
                            inference_runtime.disable_beam_batch(beam_batch_enabled);
                            batch_failed = true;
                        }
                    }
                }
            }
            #[cfg(feature = "rknn")]
            ModelRuntime::Rknn(_) => {
                batch_failed = true;
            }
        }
        yamnet_rust::maybe_simulate_delay(simulate_inference_delay);
        if let Some(t0) = t_inf_start {
            *total_inference_time += t0.elapsed();
        }

        if !batch_failed {
            return fallback_requested;
        }
    }

    for (beam_idx, spec) in beam_specs_flat
        .chunks_exact(spectrogram_len)
        .take(batch_size)
        .enumerate()
    {
        let t_inf_start = latency_enabled.then(Instant::now);
        match model {
            ModelRuntime::Onnx(onnx_model) => {
                if need_embeddings {
                    match onnx_model.predict_with_embeddings(spec) {
                        Ok(pred_view) => {
                            if pred_view.scores.len() == YAMNET_CLASS_COUNT {
                                let steer_deg = beam_steer_degs.get(beam_idx).copied().flatten();
                                record_prediction(
                                    inference_runtime,
                                    prediction_fusion,
                                    fusion_context,
                                    steer_deg,
                                    pred_view.scores,
                                    pred_view.embeddings,
                                );
                            } else {
                                inference_runtime.note_onnx_output_mismatch();
                            }
                        }
                        Err(err) => {
                            inference_runtime.onnx_error("ONNX fallback inference error", &err);
                        }
                    }
                } else {
                    match onnx_model.predict(spec) {
                        Ok(scores) => {
                            if scores.len() == YAMNET_CLASS_COUNT {
                                let steer_deg = beam_steer_degs.get(beam_idx).copied().flatten();
                                record_prediction(
                                    inference_runtime,
                                    prediction_fusion,
                                    fusion_context,
                                    steer_deg,
                                    scores,
                                    None,
                                );
                            } else {
                                inference_runtime.note_onnx_output_mismatch();
                            }
                        }
                        Err(err) => {
                            inference_runtime.onnx_error("ONNX fallback inference error", &err);
                        }
                    }
                }
            }
            #[cfg(feature = "rknn")]
            ModelRuntime::Rknn(rknn_model) => match rknn_model.predict(spec) {
                Ok(scores) => {
                    if scores.len() == YAMNET_CLASS_COUNT {
                        inference_runtime.rknn_success();
                        let steer_deg = beam_steer_degs.get(beam_idx).copied().flatten();
                        record_prediction(
                            inference_runtime,
                            prediction_fusion,
                            fusion_context,
                            steer_deg,
                            scores,
                            None,
                        );
                    } else {
                        inference_runtime.rknn_bad_output_len();
                    }
                }
                Err(err) => {
                    fallback_requested |= inference_runtime.rknn_error(
                        &err,
                        backend_auto,
                        backend_fallback_threshold,
                    );
                }
            },
        }
        yamnet_rust::maybe_simulate_delay(simulate_inference_delay);
        if let Some(t0) = t_inf_start {
            *total_inference_time += t0.elapsed();
        }
    }

    fallback_requested
}

pub(crate) fn run_spatial_path(ctx: SpatialPathCtx<'_>) -> PathRunResult {
    let SpatialPathCtx {
        spatial_ring,
        spatial,
        spatial_calibration,
        spatial_channels,
        spatial_channel_map,
        latest_interleaved,
        planar_channels,
        calibrated_planar_channels,
        beam_specs_flat,
        beam_steer_degs,
        frame_counter,
        device_chunk,
        spectrogram_len,
        spatial_pipeline,
        last_pipeline_result_frame_id,
        pipeline_submit_drops,
        pipeline_invalid_results,
        pipeline_stale_results,
        last_pipeline_stale_log,
        beam_batch_enabled,
        model,
        need_embeddings,
        backend_auto,
        backend_fallback_threshold,
        resampler,
        resampled_buf,
        feature_extractor,
        latency_enabled,
        total_fft_time,
        total_inference_time,
        simulate_fft_delay,
        simulate_inference_delay,
        inference_runtime,
        prediction_fusion,
        fusion_context,
    } = ctx;

    #[allow(unused_mut)]
    let mut fallback_requested = false;
    #[cfg(not(feature = "rknn"))]
    let _ = (backend_auto, backend_fallback_threshold);

    spatial_ring.latest_into_frames(device_chunk, latest_interleaved);

    planar_channels.resize(device_chunk * spatial_channels, 0.0);
    transpose_interleaved_to_planar(
        latest_interleaved.as_slice(),
        spatial_channels,
        device_chunk,
        planar_channels.as_mut_slice(),
    );

    let planar_source: &[f32] = if let Some(calibration) = spatial_calibration {
        calibrated_planar_channels.resize(planar_channels.len(), 0.0);
        for ch in 0..spatial_channels {
            let start = ch * device_chunk;
            let end = start + device_chunk;
            let gain = calibration.gain_multipliers.get(ch).copied().unwrap_or(1.0);
            let advance = calibration.advance_samples.get(ch).copied().unwrap_or(0.0);
            apply_channel_calibration(
                &planar_channels[start..end],
                &mut calibrated_planar_channels[start..end],
                gain,
                advance,
            );
        }
        calibrated_planar_channels.as_slice()
    } else {
        planar_channels.as_slice()
    };

    let mut channel_views: SmallVec<[&[f32]; 16]> = SmallVec::new();
    for geom_ch in 0..spatial_channels {
        let audio_ch = spatial_channel_map
            .get(geom_ch)
            .copied()
            .unwrap_or(geom_ch)
            .min(spatial_channels.saturating_sub(1));
        channel_views.push(&planar_source[audio_ch * device_chunk..(audio_ch + 1) * device_chunk]);
    }

    if let Some(pipeline) = spatial_pipeline {
        if beam_specs_flat.capacity() < spectrogram_len {
            *beam_specs_flat = pipeline.take_spectrogram_batch(spectrogram_len);
        }
    }
    beam_specs_flat.clear();
    beam_steer_degs.clear();
    let mut staged_fft_time = Duration::default();
    let doa_estimate =
        spatial.process_multichannel(&channel_views, |_beam_id, steer_deg, beam_device| {
            beam_steer_degs.push(steer_deg);
            let beam_16k = resampler.process(beam_device, resampled_buf);
            let spec = compute_spec_with_optional_delay(
                feature_extractor,
                beam_16k,
                latency_enabled,
                &mut staged_fft_time,
                simulate_fft_delay,
            );
            beam_specs_flat.extend_from_slice(spec);
        });
    let batch_size = beam_steer_degs
        .len()
        .min(beam_specs_flat.len() / spectrogram_len);
    if batch_size == 0 {
        return PathRunResult {
            doa_estimate,
            used_pipeline_mono: spatial_pipeline.is_some(),
            fallback_requested,
        };
    }

    if let Some(pipeline) = spatial_pipeline {
        let mut submitted_specs = Vec::new();
        std::mem::swap(beam_specs_flat, &mut submitted_specs);
        let submit_result = pipeline.submit(SpatialInferenceRequest {
            spectrogram_batch: submitted_specs,
            batch_size,
            steer_degs: beam_steer_degs.clone(),
            doa_estimate: doa_estimate.clone(),
            frame_id: frame_counter,
            fft_time: staged_fft_time,
        });
        if let Err(request) = submit_result {
            *beam_specs_flat = request.spectrogram_batch;
            *pipeline_submit_drops = pipeline_submit_drops.saturating_add(1);
            *total_fft_time += staged_fft_time;
            fallback_requested |= run_sync_spatial_inference(
                model,
                beam_batch_enabled,
                need_embeddings,
                backend_auto,
                backend_fallback_threshold,
                beam_steer_degs,
                beam_specs_flat,
                spectrogram_len,
                latency_enabled,
                total_inference_time,
                simulate_inference_delay,
                inference_runtime,
                prediction_fusion,
                fusion_context,
            );
        } else {
            let mut newest = None;
            while let Some(result) = pipeline.try_recv() {
                newest = Some(result);
            }
            if let Some(result) = newest {
                if result.batch_disabled {
                    *beam_batch_enabled = false;
                }
                let stale_pipeline_result = last_pipeline_result_frame_id
                    .is_some_and(|last| result.frame_id <= last)
                    || frame_counter.saturating_sub(result.frame_id) > 1;
                if stale_pipeline_result {
                    *pipeline_stale_results = pipeline_stale_results.saturating_add(1);
                    if Instant::now().duration_since(*last_pipeline_stale_log)
                        >= Duration::from_secs(5)
                    {
                        eprintln!(
                            "Spatial pipeline lag warning: dropping stale result frame_id={}",
                            result.frame_id
                        );
                        *last_pipeline_stale_log = Instant::now();
                    }
                } else {
                    *last_pipeline_result_frame_id = Some(result.frame_id);
                    *total_fft_time += result.fft_time;
                    *total_inference_time += result.inference_time;
                    *pipeline_invalid_results =
                        (*pipeline_invalid_results).saturating_add(apply_spatial_predictions(
                            inference_runtime,
                            prediction_fusion,
                            fusion_context,
                            &result.beams,
                        ));
                    return PathRunResult {
                        doa_estimate: result.doa_estimate,
                        used_pipeline_mono: true,
                        fallback_requested,
                    };
                }
            }
        }

        return PathRunResult {
            doa_estimate,
            used_pipeline_mono: true,
            fallback_requested,
        };
    }

    *total_fft_time += staged_fft_time;
    fallback_requested |= run_sync_spatial_inference(
        model,
        beam_batch_enabled,
        need_embeddings,
        backend_auto,
        backend_fallback_threshold,
        beam_steer_degs,
        beam_specs_flat,
        spectrogram_len,
        latency_enabled,
        total_inference_time,
        simulate_inference_delay,
        inference_runtime,
        prediction_fusion,
        fusion_context,
    );

    PathRunResult {
        doa_estimate,
        used_pipeline_mono: false,
        fallback_requested,
    }
}

pub(crate) struct MonoPathCtx<'a> {
    pub(crate) device_audio: &'a [f32],
    pub(crate) frame_counter: u64,
    pub(crate) mono_pipeline: Option<&'a Pipeline>,
    pub(crate) last_pipeline_result_frame_id: &'a mut Option<u64>,
    pub(crate) mono_pipeline_submit_drops: &'a mut u64,
    pub(crate) mono_pipeline_invalid_results: &'a mut u64,
    pub(crate) mono_pipeline_stale_results: &'a mut u64,
    pub(crate) last_pipeline_stale_log: &'a mut Instant,
    pub(crate) model: &'a mut ModelRuntime,
    pub(crate) need_embeddings: bool,
    pub(crate) backend_auto: bool,
    pub(crate) backend_fallback_threshold: u32,
    pub(crate) resampler: &'a mut Resampler,
    pub(crate) resampled_buf: &'a mut Vec<f32>,
    pub(crate) feature_extractor: &'a mut FeatureExtractor,
    pub(crate) latency_enabled: bool,
    pub(crate) total_fft_time: &'a mut Duration,
    pub(crate) total_inference_time: &'a mut Duration,
    pub(crate) simulate_fft_delay: Option<Duration>,
    pub(crate) simulate_inference_delay: Option<Duration>,
    pub(crate) inference_runtime: &'a mut InferenceRuntimeState,
    pub(crate) prediction_fusion: &'a mut PredictionFusionState,
    pub(crate) fusion_context: &'a mut PredictionFusionContext<'a>,
}

pub(crate) fn run_mono_path(ctx: MonoPathCtx<'_>) -> PathRunResult {
    let MonoPathCtx {
        device_audio,
        frame_counter,
        mono_pipeline,
        last_pipeline_result_frame_id,
        mono_pipeline_submit_drops,
        mono_pipeline_invalid_results,
        mono_pipeline_stale_results,
        last_pipeline_stale_log,
        model,
        need_embeddings,
        backend_auto,
        backend_fallback_threshold,
        resampler,
        resampled_buf,
        feature_extractor,
        latency_enabled,
        total_fft_time,
        total_inference_time,
        simulate_fft_delay,
        simulate_inference_delay,
        inference_runtime,
        prediction_fusion,
        fusion_context,
    } = ctx;

    let audio_16k = resampler.process(device_audio, resampled_buf);
    let mut used_pipeline_mono = false;
    #[allow(unused_mut)]
    let mut fallback_requested = false;
    #[cfg(not(feature = "rknn"))]
    let _ = (backend_auto, backend_fallback_threshold);

    if let Some(pipeline) = mono_pipeline {
        used_pipeline_mono = true;
        let submit_failed = !pipeline.submit_slice(audio_16k, frame_counter);
        if submit_failed {
            *mono_pipeline_submit_drops = mono_pipeline_submit_drops.saturating_add(1);
            while let Some(_superseded_result) = pipeline.try_recv() {
                // The current frame is being recovered synchronously, so older
                // async output is drained instead of fused into this frame.
            }
            fallback_requested |= run_sync_mono_inference(
                model,
                feature_extractor,
                need_embeddings,
                backend_auto,
                backend_fallback_threshold,
                audio_16k,
                latency_enabled,
                total_fft_time,
                total_inference_time,
                simulate_fft_delay,
                simulate_inference_delay,
                inference_runtime,
                prediction_fusion,
                fusion_context,
            );
        } else {
            let mut newest = None;
            while let Some(result) = pipeline.try_recv() {
                newest = Some(result);
            }
            if let Some(result) = newest {
                let stale_pipeline_result = last_pipeline_result_frame_id
                    .is_some_and(|last| result.frame_id <= last)
                    || frame_counter.saturating_sub(result.frame_id) > 1;
                if stale_pipeline_result {
                    *mono_pipeline_stale_results = mono_pipeline_stale_results.saturating_add(1);
                    if Instant::now().duration_since(*last_pipeline_stale_log)
                        >= Duration::from_secs(5)
                    {
                        eprintln!(
                            "Pipeline lag warning: dropping stale result frame_id={} current_frame_id={}",
                            result.frame_id, frame_counter
                        );
                        *last_pipeline_stale_log = Instant::now();
                    }
                } else {
                    *last_pipeline_result_frame_id = Some(result.frame_id);
                    *total_fft_time += result.fft_time;
                    *total_inference_time += result.inference_time;
                    if result.scores.len() == YAMNET_CLASS_COUNT {
                        record_prediction(
                            inference_runtime,
                            prediction_fusion,
                            fusion_context,
                            None,
                            &result.scores,
                            result.embeddings.as_deref(),
                        );
                    } else {
                        *mono_pipeline_invalid_results =
                            mono_pipeline_invalid_results.saturating_add(1);
                    }
                }
            }
        }
    } else {
        fallback_requested |= run_sync_mono_inference(
            model,
            feature_extractor,
            need_embeddings,
            backend_auto,
            backend_fallback_threshold,
            audio_16k,
            latency_enabled,
            total_fft_time,
            total_inference_time,
            simulate_fft_delay,
            simulate_inference_delay,
            inference_runtime,
            prediction_fusion,
            fusion_context,
        );
    }

    PathRunResult {
        doa_estimate: None,
        used_pipeline_mono,
        fallback_requested,
    }
}
