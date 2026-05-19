//! YAMNet real-time audio classifier - Orange Pi 5 Pro optimized
//! Supports UMA-16 (16ch @ 48kHz) and other audio devices.

mod capture_runtime;
mod cli;
mod config;
mod direction;
mod doa_tracker;
mod frame_paths;
mod frame_post;
mod logging;
mod runtime;
mod scoring;
mod validation;

use crate::capture_runtime::{channel_mode_name, drain_capture_queues, run_startup_silence_check};
use crate::cli::{
    Args, BackendArg, ChannelArg, CustomHeadCalibrationArg, CustomHeadThresholdSourceArg,
    DoaLagModeArg, DoaOutputFrameArg, DoaSectorArg, MicPresetArg, ToggleArg,
};
use crate::config::{
    default_capture_capacities, default_ort_threads, detect_runtime_profile,
    min_required_doa_pairs, resolve_audio_tuning, resolve_custom_head_thresholds,
    resolve_detection_tuning, resolve_doa_min_rms, resolve_doa_tracker_config,
    resolve_spatial_channels, resolve_spatial_doa_config, AdaptiveIdleConfig,
    AdaptiveIdleController, RuntimeProfile,
};
use crate::direction::{
    refine_doa_with_beam_evidence, should_trigger_incident, CustomHeadRuntime,
    PredictionFusionContext, PredictionFusionState,
};
use crate::doa_tracker::{DoaDecisionStatus, DoaFrameDecision, DoaTracker};
use crate::frame_paths::{run_mono_path, run_spatial_path, MonoPathCtx, SpatialPathCtx};
use crate::frame_post::{handle_active_frame_post, ActiveFramePostCtx};
use crate::logging::{
    write_multi_source_log_if_enabled, write_recognition_log_if_enabled, DoaLogWriter,
    MultiSourceLogWriter, RecognitionFrameReason, RecognitionFrameStatus, RecognitionLogWriter,
};
use crate::runtime::{
    maybe_simulate_delay, InferenceRuntimeState, ModelRuntime, YAMNET_CLASS_COUNT,
};
use crate::scoring::DoaReplayScorer;
use clap::Parser;
use std::fs::{self, File};
use std::io::BufWriter;
use std::path::Path;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
use std::time::{Duration, Instant};
#[cfg(feature = "rknn")]
use yamnet_rust::rknn_runtime::RKNNRuntime;
use yamnet_rust::{
    audio_capture::{AudioCapture, ChannelMode},
    capture_dump::{CaptureRecorder, IncidentCaptureManager, ReplayCapture},
    classifier::Classifier,
    custom_head::CustomHead,
    display::Display,
    feature_extraction::FeatureExtractor,
    inference::{InferenceBackend, YamnetModel},
    latency::{LatencyDebug, LatencyRecordInput},
    max7219::{Max7219Config, Max7219Scaffold},
    pipeline::{Pipeline, SpatialBeamPrediction, SpatialInferencePipeline},
    resampler::Resampler,
    ring_buffer::{compute_rms, AudioRingBuffer, InterleavedRingBuffer},
    spatial::{
        normalize_angle_deg, DoaEstimate, DoaSector, MicPreset, SpatialFilterScaffold, TdoaLagMode,
        LINEAR2_DEFAULT_SPACING_M,
    },
    spatial_calibration::SpatialCalibrationArtifact,
    temporal::{Hysteresis, MovingAverage},
    CHUNK_DURATION_SEC, CHUNK_SAMPLES, MEL_BANDS, PATCH_FRAMES, SAMPLE_RATE,
};

fn parse_optional_delay_ms(value_ms: f32, arg_name: &str) -> anyhow::Result<Option<Duration>> {
    yamnet_rust::parse_optional_delay_ms(value_ms, arg_name)
}

fn internal_doa_output_angle(angle_deg: f32) -> f32 {
    normalize_angle_deg(angle_deg)
}

fn uma16_board_doa_output_angle(angle_deg: f32) -> f32 {
    normalize_angle_deg(angle_deg + 90.0)
}

fn transform_doa_angle_for_output(frame: DoaOutputFrameArg, angle_deg: f32) -> f32 {
    match frame {
        DoaOutputFrameArg::Internal => internal_doa_output_angle(angle_deg),
        DoaOutputFrameArg::Uma16Board => uma16_board_doa_output_angle(angle_deg),
    }
}

fn transform_doa_estimate_for_output(
    estimate: &DoaEstimate,
    frame: DoaOutputFrameArg,
) -> DoaEstimate {
    let mut out = estimate.clone();
    out.raw_deg = transform_doa_angle_for_output(frame, out.raw_deg);
    out.geometry_deg = transform_doa_angle_for_output(frame, out.geometry_deg);
    out.secondary_deg = out
        .secondary_deg
        .map(|angle| transform_doa_angle_for_output(frame, angle));
    for candidate in out.candidates.iter_mut() {
        candidate.angle_deg = transform_doa_angle_for_output(frame, candidate.angle_deg);
        candidate.geometry_deg = transform_doa_angle_for_output(frame, candidate.geometry_deg);
    }
    out
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    validation::validate_cli_args(&args)?;
    let doa_output_angle_transform: fn(f32) -> f32 = match args.doa_output_frame {
        DoaOutputFrameArg::Internal => internal_doa_output_angle,
        DoaOutputFrameArg::Uma16Board => uma16_board_doa_output_angle,
    };
    let use_artifact_calibration = matches!(
        args.custom_head_calibration,
        CustomHeadCalibrationArg::Artifact
    );

    if args.list_input_devices {
        AudioCapture::list_input_devices()?;
        return Ok(());
    }
    let detection_tuning = resolve_detection_tuning(
        args.detection_profile,
        args.hop_sec,
        args.smooth_window,
        args.idle_hop_multiplier,
        args.idle_onset_rms_ratio,
        args.idle_active_hold_frames,
    );
    let audio_tuning = resolve_audio_tuning(
        args.audio_profile,
        args.noise_alpha,
        args.noise_reduction,
        args.noise_update_rms,
    );
    validation::validate_resolved_tunings(&detection_tuning, &audio_tuning)?;
    let adaptive_idle_config = AdaptiveIdleConfig {
        hop_multiplier: detection_tuning.idle_hop_multiplier,
        onset_rms_ratio: detection_tuning.idle_onset_rms_ratio,
        active_hold_frames: detection_tuning.idle_active_hold_frames,
    }
    .sanitized();

    // Ctrl+C handler
    let running = Arc::new(AtomicBool::new(true));
    let r = running.clone();
    ctrlc::set_handler(move || r.store(false, Ordering::SeqCst))?;

    let runtime_profile = detect_runtime_profile(args.runtime_profile);
    let ort_threads = default_ort_threads(runtime_profile, args.ort_threads);
    let (capture_queue_capacity, capture_pool_capacity) = default_capture_capacities(
        runtime_profile,
        args.capture_queue_capacity,
        args.capture_pool_capacity,
    );

    #[allow(unused_variables)]
    let backend_auto = matches!(args.backend, BackendArg::Auto);
    let mut model = match args.backend {
        BackendArg::Onnx => ModelRuntime::Onnx(YamnetModel::new(&args.model, ort_threads)?),
        BackendArg::Auto => {
            #[cfg(all(feature = "rknn", target_arch = "aarch64"))]
            {
                if std::path::Path::new(&args.rknn_model).exists() {
                    println!(
                        "Backend auto-select (aarch64): using RKNN NPU backend — {}",
                        args.rknn_model
                    );
                    ModelRuntime::Rknn(RKNNRuntime::new(&args.rknn_model)?)
                } else {
                    println!("Backend auto-select (aarch64): RKNN model not found at '{}', falling back to ONNX", args.rknn_model);
                    ModelRuntime::Onnx(YamnetModel::new(&args.model, ort_threads)?)
                }
            }
            #[cfg(all(feature = "rknn", not(target_arch = "aarch64")))]
            {
                if std::path::Path::new(&args.rknn_model).exists() {
                    println!("Backend auto-select: using RKNN model {}", args.rknn_model);
                    ModelRuntime::Rknn(RKNNRuntime::new(&args.rknn_model)?)
                } else {
                    ModelRuntime::Onnx(YamnetModel::new(&args.model, ort_threads)?)
                }
            }
            #[cfg(not(feature = "rknn"))]
            {
                ModelRuntime::Onnx(YamnetModel::new(&args.model, ort_threads)?)
            }
        }
        BackendArg::Rknn => {
            #[cfg(feature = "rknn")]
            {
                ModelRuntime::Rknn(RKNNRuntime::new(&args.rknn_model)?)
            }
            #[cfg(not(feature = "rknn"))]
            {
                anyhow::bail!(
                    "RKNN backend requested, but this binary was built without RKNN support. \
Rebuild with: cargo build --release --features rknn"
                );
            }
        }
    };

    if args.inspect_model {
        println!("{}", model.describe_io());
        return Ok(());
    }

    let mut display = Display::new();
    display.print_welcome()?;
    println!("Backend: {}", model.backend_name());
    if matches!(&model, ModelRuntime::Onnx(_)) {
        println!("ONNX Runtime threads: {}", ort_threads);
    }

    if model.has_embeddings() {
        println!("Embeddings output detected: enabled for custom-head training/pipelines.");
    } else {
        println!("Embeddings output missing: using class-score output only.");
    }

    let mut custom_heads: Vec<CustomHeadRuntime> = Vec::new();
    if !args.custom_heads.is_empty() {
        if !model.has_embeddings() {
            anyhow::bail!(
                "Custom head requested via --custom-head, but model has no embeddings output. \
Use a model with embeddings such as yamnet_with_embeddings.onnx."
            );
        }

        for path in &args.custom_heads {
            match CustomHead::from_json(path) {
                Ok(head) => {
                    let artifact_thresholds = head.recommended_thresholds();
                    let (on_threshold, off_threshold, using_artifact_thresholds) =
                        resolve_custom_head_thresholds(
                            args.custom_head_threshold_source,
                            args.custom_head_on,
                            args.custom_head_off,
                            artifact_thresholds.map(|(on, off, _)| (on, off)),
                        );
                    let threshold_source_desc = match args.custom_head_threshold_source {
                        CustomHeadThresholdSourceArg::Global => "global".to_string(),
                        CustomHeadThresholdSourceArg::Artifact => {
                            if using_artifact_thresholds {
                                let objective = artifact_thresholds
                                    .map(|(_, _, objective)| objective)
                                    .unwrap_or("balanced_f1");
                                format!("artifact (objective={objective})")
                            } else {
                                "artifact missing; fallback=global".to_string()
                            }
                        }
                    };
                    let label = head.positive_label().to_string();
                    let model_type = head.model_type().to_string();
                    let calibration_desc = if head.has_artifact_calibration() {
                        if use_artifact_calibration {
                            "artifact"
                        } else {
                            "available-but-disabled"
                        }
                    } else {
                        "none"
                    };
                    println!(
                        "✓ Custom head loaded: {} (feature dim: {}, model: {}, calibration: {}, thresholds: on={:.3} off={:.3}, source: {}) from {}",
                        label,
                        head.feature_dim(),
                        model_type,
                        calibration_desc,
                        on_threshold,
                        off_threshold,
                        threshold_source_desc,
                        path
                    );
                    custom_heads.push(CustomHeadRuntime::new(
                        head,
                        detection_tuning.smooth_window,
                        on_threshold,
                        off_threshold,
                    ));
                }
                Err(e) => {
                    eprintln!("⚠ Warning: Failed to load custom head from {}: {}", path, e);
                    eprintln!("   Continuing without this head...");
                }
            }
        }
    }

    let need_embeddings = !custom_heads.is_empty();

    let channel_mode = if let Some(idx) = args.channel_index {
        ChannelMode::Select(idx)
    } else {
        match args.channel_mode {
            ChannelArg::First => ChannelMode::First,
            ChannelArg::Average => ChannelMode::Average,
            ChannelArg::Auto => ChannelMode::Auto,
        }
    };

    let want_spatial = args.spatial_channels > 1;
    let strict_startup = !args.lenient_startup;
    let simulate_fft_delay =
        parse_optional_delay_ms(args.simulate_fft_delay_ms, "--simulate-fft-delay-ms")?;
    let simulate_inference_delay = parse_optional_delay_ms(
        args.simulate_inference_delay_ms,
        "--simulate-inference-delay-ms",
    )?;
    let input_gain = args.input_gain;
    let latency_enabled = args.profile || args.latency_log_file.is_some();
    let mut latency_debug = LatencyDebug::maybe_new(
        latency_enabled,
        args.latency_log_file.as_deref(),
        args.latency_report_sec,
        args.latency_report_window,
    )?;

    // If we're doing spatial processing (multi-channel) and the user didn't pin an input device,
    // prefer UMA-16 by name when present (common deployment target), otherwise fall back to default.
    let prefer_uma16 = args.replay_capture.is_none()
        && args.input_device.is_none()
        && (want_spatial
            || matches!(
                args.mic_preset,
                MicPresetArg::Uma16 | MicPresetArg::Uma16Mirrored
            ));

    let (
        capture,
        mut replay_capture,
        device_rate,
        channels,
        available_spatial_channels,
        device_name,
    ) = if let Some(path) = args.replay_capture.as_deref() {
        if args.input_device.is_some() {
            eprintln!("⚠ --input-device ignored because --replay-capture is active.");
        }
        let replay = ReplayCapture::from_manifest(path)?;
        let replay_rate = replay.sample_rate();
        let replay_spatial_channels = replay.spatial_channels();
        let replay_name = replay.device_name().to_string();
        println!("Replay capture: {}", path);
        println!(
            "Replay source: {} | sample_rate={}Hz | spatial_channels={}",
            replay_name, replay_rate, replay_spatial_channels
        );
        if replay.label().is_some() || replay.known_angle_deg().is_some() {
            println!(
                "Replay annotation: label={} known_angle_deg={}",
                replay.label().unwrap_or("-"),
                replay
                    .known_angle_deg()
                    .map(|value| format!("{value:.1}"))
                    .unwrap_or_else(|| "-".to_string())
            );
        }
        (
            None,
            Some(replay),
            replay_rate,
            1u16,
            replay_spatial_channels,
            format!("replay:{}", replay_name),
        )
    } else {
        // Initialize audio. If spatial is requested, also enable interleaved capture.
        let capture = AudioCapture::with_device_and_channel_mode_and_interleaved_prefer_and_gain_with_capacities(
                capture_queue_capacity,
                channel_mode,
                args.input_device.as_deref(),
                if want_spatial { Some(args.spatial_channels) } else { None },
                prefer_uma16,
                input_gain,
                if want_spatial { Some(args.spatial_channels) } else { None },
                Some(capture_queue_capacity),
                Some(capture_pool_capacity),
            )
            .map_err(|err| {
                // Provide a more actionable error on macOS where CoreAudio errors can be vague.
                anyhow::anyhow!(
                    "{}\n\nAudio capture failed. If you're on macOS, ensure your terminal/IDE has Microphone permission:\n  System Settings -> Privacy & Security -> Microphone\nand verify an input device is available (try `--list-input-devices`).",
                    err
                )
            })?;
        let device_rate = capture.actual_sample_rate;
        let channels = capture.actual_channels;
        let available_spatial_channels = capture.interleaved_channels as usize;
        let device_name = capture.device_name.clone();
        (
            Some(capture),
            None,
            device_rate,
            channels,
            available_spatial_channels,
            device_name,
        )
    };
    let spatial_channels = resolve_spatial_channels(
        args.spatial_channels,
        available_spatial_channels,
        strict_startup,
    )?;
    let spatial_enabled = want_spatial
        && spatial_channels >= 2
        && (capture
            .as_ref()
            .and_then(|c| c.interleaved_queue.as_ref())
            .is_some()
            || replay_capture
                .as_ref()
                .is_some_and(|replay| replay.spatial_channels() >= 2));
    let resolved_doa_sector = match args.doa_sector {
        DoaSectorArg::Full => DoaSector::Full,
        DoaSectorArg::Front => DoaSector::Front,
    };
    let spatial_doa_config = resolve_spatial_doa_config(
        args.doa_room_profile,
        args.doa_lag_mode,
        args.doa_gcc_min_hz,
        args.doa_gcc_max_hz,
        args.doa_robust_err_scale_samples,
        args.doa_inlier_threshold_samples,
        args.doa_band_voting,
        args.doa_band_count,
        args.doa_beam_scan,
        args.doa_beam_scan_step_deg,
    );
    let doa_tracker_config = resolve_doa_tracker_config(
        args.doa_room_profile,
        args.doa_jump_guard_deg,
        args.doa_jump_confirm_frames,
        args.doa_onset_rms_ratio,
    );
    let resolved_doa_lag_mode = match spatial_doa_config.lag_mode {
        TdoaLagMode::XCorr => DoaLagModeArg::XCorr,
        TdoaLagMode::GccPhat => DoaLagModeArg::GccPhat,
    };
    let mut startup_fallbacks: Vec<String> = Vec::new();

    println!("Capture: {channels}ch @ {device_rate}Hz");
    if want_spatial && spatial_channels < args.spatial_channels {
        startup_fallbacks.push(format!(
            "spatial channels reduced from {} to {}",
            args.spatial_channels, spatial_channels
        ));
    }
    if want_spatial && !spatial_enabled {
        let msg = format!(
            "Spatial requested (--spatial-channels {}), but resolved spatial channels = {}.",
            args.spatial_channels, spatial_channels
        );
        if strict_startup {
            anyhow::bail!(msg);
        }
        startup_fallbacks.push("spatial processing disabled".to_string());
        eprintln!("⚠ {msg} Running mono fallback (lenient startup mode).");
    }
    if spatial_enabled {
        println!(
            "Spatial processing channels: {} (from input channels 0..{})",
            spatial_channels,
            spatial_channels.saturating_sub(1)
        );
    }
    let mut resampler = Resampler::new(device_rate);

    // Components
    let mut feature_extractor = FeatureExtractor::with_preprocessing(
        audio_tuning.noise_alpha,
        audio_tuning.noise_reduction,
        audio_tuning.noise_update_rms,
    );
    let classifier = Classifier::new(&args.class_map)?;
    let mut smoother = MovingAverage::new(detection_tuning.smooth_window);
    let mut hysteresis = Hysteresis::new(args.hysteresis_on, args.hysteresis_off);
    let resolved_mic_preset = if spatial_enabled {
        match args.mic_preset {
            MicPresetArg::Auto => {
                // Heuristic: UMA-16 device names typically include UMA-16/minidsp.
                let lower = device_name.to_lowercase();
                if lower.contains("uma-16") || lower.contains("uma16") || lower.contains("minidsp")
                {
                    MicPreset::Uma16
                } else if spatial_channels == 4 {
                    MicPreset::Square4
                } else {
                    MicPreset::Default
                }
            }
            MicPresetArg::Default => MicPreset::Default,
            MicPresetArg::Uma16 => MicPreset::Uma16,
            MicPresetArg::Uma16Mirrored => MicPreset::Uma16Mirrored,
            MicPresetArg::Square4 => MicPreset::Square4,
        }
    } else {
        MicPreset::Default
    };
    let spatial_calibration = if spatial_enabled {
        match args.spatial_calibration.as_deref() {
            Some(path) => {
                let artifact = SpatialCalibrationArtifact::load(path)?;
                if artifact.channels != spatial_channels {
                    anyhow::bail!(
                        "Calibration {} expects {} channels, but runtime resolved {} spatial channels",
                        path,
                        artifact.channels,
                        spatial_channels
                    );
                }
                if artifact.sample_rate != device_rate {
                    anyhow::bail!(
                        "Calibration {} expects sample_rate {}Hz, but runtime source is {}Hz",
                        path,
                        artifact.sample_rate,
                        device_rate
                    );
                }
                Some(artifact)
            }
            None => None,
        }
    } else {
        None
    };
    let mut spatial = if spatial_enabled {
        println!(
            "Mic preset: {:?} (device: {})",
            resolved_mic_preset, device_name
        );
        println!("DoA sector: {}", resolved_doa_sector.cli_name());
        println!("DoA room profile: {}", args.doa_room_profile.cli_name());
        if let Some(calibration) = spatial_calibration.as_ref() {
            println!(
                "Spatial calibration: loaded (reference_ch={}, channels={})",
                calibration.reference_channel, calibration.channels
            );
        }
        println!(
            "DoA backend: {} | gcc_band={:.0}-{:.0}Hz | inlier_thr={:.2} samples | robust_scale={:.2} | band_voting={}x | beam_scan={} step={:.1}deg",
            resolved_doa_lag_mode.cli_name(),
            spatial_doa_config.gcc_phat_min_hz,
            spatial_doa_config.gcc_phat_max_hz,
            spatial_doa_config.pair_inlier_threshold_samples,
            spatial_doa_config.robust_err_scale_samples,
            if spatial_doa_config.band_voting_enabled {
                spatial_doa_config.band_count
            } else {
                1
            },
            if spatial_doa_config.beam_scan_enabled {
                "on"
            } else {
                "off"
            },
            spatial_doa_config.beam_scan_step_deg
        );
        SpatialFilterScaffold::from_preset_with_doa_config(
            args.num_beams,
            device_rate,
            spatial_channels,
            resolved_mic_preset,
            LINEAR2_DEFAULT_SPACING_M,
            resolved_doa_sector,
            spatial_doa_config,
        )
    } else {
        if args.doa_log_file.is_some() {
            eprintln!("⚠ --doa-log-file ignored because spatial processing is disabled.");
        }
        SpatialFilterScaffold::new(args.num_beams)
    };
    let bridge_remap_on_orangepi = matches!(runtime_profile, RuntimeProfile::OrangePi);
    let min_rms = args.min_rms.max(0.0);
    let doa_min_rms = resolve_doa_min_rms(spatial_enabled, min_rms, args.doa_min_rms)?;
    let doa_min_valid_pairs = if spatial_enabled {
        min_required_doa_pairs(spatial_channels)
    } else {
        0
    };
    let mut doa_log = if spatial_enabled {
        match args.doa_log_file.as_deref() {
            Some(path) => Some(DoaLogWriter::new(
                path,
                args.doa_room_profile,
                resolved_doa_lag_mode,
                resolved_mic_preset,
                resolved_doa_sector,
            )?),
            None => None,
        }
    } else {
        None
    };
    let mut recognition_log = match args.recognition_log_file.as_deref() {
        Some(path) => Some(RecognitionLogWriter::new(path)?),
        None => None,
    };
    let mut multi_source_enabled = matches!(args.multi_source, ToggleArg::On) && spatial_enabled;
    if matches!(args.multi_source, ToggleArg::On)
        && !spatial_enabled
        && args.multi_source_log_file.is_some()
    {
        eprintln!("⚠ --multi-source-log-file ignored because spatial processing is disabled.");
    }
    if multi_source_enabled && !matches!(&model, ModelRuntime::Onnx(_)) {
        eprintln!(
            "⚠ Multi-source output currently requires ONNX beam inference; disabling multi-source output for this run."
        );
        multi_source_enabled = false;
    }
    let max_sources = args.max_sources.max(1);
    let mut multi_source_log = if multi_source_enabled {
        match args.multi_source_log_file.as_deref() {
            Some(path) => Some(MultiSourceLogWriter::new(path)?),
            None => None,
        }
    } else {
        None
    };
    let mut max7219 = Max7219Scaffold::new(Max7219Config {
        frame_path: args.max7219_frame_file.clone(),
        bridge_path: args.max7219_bridge_file.clone(),
        health_path: args.max7219_health_file.clone(),
        bridge_physical_order: Some(args.max7219_bridge_physical_order.clone()),
        enable_bridge_remap: bridge_remap_on_orangepi,
    })?;

    // Pre-sized buffers.
    let resample_ratio = device_rate as f32 / SAMPLE_RATE as f32;
    let device_chunk = ((CHUNK_SAMPLES as f32) * resample_ratio).ceil() as usize;
    let mut audio_ring = AudioRingBuffer::new(device_chunk * 8);
    let mut spatial_ring = if spatial_enabled {
        Some(InterleavedRingBuffer::new(
            device_chunk * 8,
            spatial_channels,
        ))
    } else {
        None
    };
    let mut latest_device_audio: Vec<f32> = Vec::with_capacity(device_chunk);
    let mut latest_interleaved: Vec<f32> =
        Vec::with_capacity(device_chunk * spatial_channels.max(1));
    let mut replay_mono_chunk: Vec<f32> = Vec::with_capacity(device_chunk.max(1));
    let mut replay_interleaved_chunk: Vec<f32> =
        Vec::with_capacity(device_chunk * spatial_channels.max(1));
    let mut planar_channels: Vec<f32> = Vec::with_capacity(device_chunk * spatial_channels.max(1));
    let mut calibrated_planar_channels: Vec<f32> =
        Vec::with_capacity(device_chunk * spatial_channels.max(1));
    let mut resampled_buf: Vec<f32> = Vec::with_capacity(CHUNK_SAMPLES);
    let mut targets: Vec<(usize, f32)> = Vec::with_capacity(4);
    let mut top_k_raw: Vec<(usize, f32)> = Vec::with_capacity(5);
    let mut top_k: Vec<(usize, f32)> = Vec::with_capacity(5);
    let spectrogram_len = PATCH_FRAMES * MEL_BANDS;
    let mut beam_specs_flat: Vec<f32> =
        Vec::with_capacity(spectrogram_len * spatial.effective_beams().max(1));
    let mut beam_steer_degs: Vec<Option<f32>> =
        Vec::with_capacity(spatial.effective_beams().max(1));
    let mut prediction_fusion =
        PredictionFusionState::new(custom_heads.len(), spatial.effective_beams().max(1));
    let mut capture_recorder = if args.replay_capture.is_none() {
        args.capture_prefix.as_ref().map(|prefix| {
            let mut recorder = CaptureRecorder::new(
                prefix,
                args.capture_sec,
                device_rate,
                if spatial_enabled { spatial_channels } else { 0 },
                device_name.clone(),
                channel_mode_name(channel_mode),
            );
            recorder.set_metadata(
                args.capture_label.clone(),
                None,
                args.capture_notes.clone(),
                args.capture_known_angle_deg,
            );
            recorder
        })
    } else {
        None
    };
    let incident_capture_enabled =
        matches!(args.incident_capture, ToggleArg::On) && args.replay_capture.is_none();
    if matches!(args.incident_capture, ToggleArg::On) && args.replay_capture.is_some() {
        eprintln!("⚠ Incident capture is ignored during replay runs.");
    }
    let mut incident_capture = if incident_capture_enabled {
        Some(IncidentCaptureManager::new(
            &args.incident_capture_dir,
            args.incident_preroll_sec,
            args.incident_postroll_sec,
            args.incident_cooldown_sec,
            device_rate,
            if spatial_enabled { spatial_channels } else { 0 },
            device_name.clone(),
            channel_mode_name(channel_mode),
        ))
    } else {
        None
    };
    let replay_known_angle_deg = args.replay_known_angle_deg.or_else(|| {
        replay_capture
            .as_ref()
            .and_then(ReplayCapture::known_angle_deg)
    });
    let mut replay_scorer = if replay_known_angle_deg.is_some() || args.replay_score_file.is_some()
    {
        Some(DoaReplayScorer::new(replay_known_angle_deg))
    } else {
        None
    };
    let mut prev_incident_status: Option<DoaDecisionStatus> = None;
    let mut prev_incident_speech_priority = 0.0f32;
    let current_detection_profile = args.detection_profile;
    let current_detection_tuning = detection_tuning;

    let hop_sec = current_detection_tuning
        .hop_sec
        .clamp(0.05, CHUNK_DURATION_SEC);
    let replay_hop_chunk = ((hop_sec * device_rate as f32).ceil() as usize).max(1);
    let replay_total_frames = replay_capture
        .as_ref()
        .map(ReplayCapture::total_frames)
        .unwrap_or(0);
    let replay_expected_windows = if replay_total_frames >= device_chunk {
        1 + (replay_total_frames - device_chunk) / replay_hop_chunk
    } else {
        0
    };
    let mut replay_total_fed_frames = 0usize;
    let mut replay_windows_processed = 0usize;
    println!(
        "Inference hop: {:.2}s (patch {:.2}s), beams: {} (effective: {})",
        hop_sec,
        CHUNK_DURATION_SEC,
        spatial.num_beams(),
        spatial.effective_beams()
    );
    println!(
        "Detection profile: {} | smooth_window={} | idle_hop_multiplier={} | idle_onset_rms_ratio={:.2} | idle_hold_frames={}",
        current_detection_profile.cli_name(),
        current_detection_tuning.smooth_window,
        adaptive_idle_config.hop_multiplier,
        adaptive_idle_config.onset_rms_ratio,
        adaptive_idle_config.active_hold_frames
    );
    println!(
        "Audio profile: {} | noise_alpha={:.3} | noise_reduction={:.3} | noise_update_rms={:.3}",
        args.audio_profile.cli_name(),
        audio_tuning.noise_alpha,
        audio_tuning.noise_reduction,
        audio_tuning.noise_update_rms
    );
    if max7219.enabled() {
        println!("MAX7219 frame output: enabled");
        if args.max7219_bridge_file.is_some() {
            let mode = if bridge_remap_on_orangepi {
                "enabled (OrangePi runtime)"
            } else {
                "disabled (non-OrangePi runtime)"
            };
            println!(
                "MAX7219 bridge remap: {} | physical_order={}",
                mode, args.max7219_bridge_physical_order
            );
        }
    }

    println!(
        "Startup summary: backend={} profile={:?} device='{}' capture={}ch@{}Hz spatial(requested/resolved)={}/{} strict_startup={} input_gain={:.2} queue_cap={} pool_cap={} fallback_threshold={} beam_fusion={:?} beam_batch={:?} pipeline={} detection_profile={} audio_profile={} hop_sec={:.2} smooth_window={} idle_hop_multiplier={} custom_head_threshold_source={:?} custom_head_calibration={:?} doa_sector={} doa_room_profile={} doa_lag_mode={} doa_beam_scan={} doa_min_rms={:.4} doa_min_confidence={:.2e} doa_hold_frames={} doa_min_pairs={} sim_fft_delay_ms={:.2} sim_inference_delay_ms={:.2}",
        model.backend_name(),
        runtime_profile,
        device_name,
        channels,
        device_rate,
        args.spatial_channels,
        spatial_channels,
        strict_startup,
        input_gain,
        capture_queue_capacity,
        capture_pool_capacity,
        args.backend_fallback_threshold,
        args.beam_fusion,
        args.beam_batch,
        args.pipeline,
        args.detection_profile.cli_name(),
        args.audio_profile.cli_name(),
        hop_sec,
        detection_tuning.smooth_window,
        adaptive_idle_config.hop_multiplier,
        args.custom_head_threshold_source,
        args.custom_head_calibration,
        resolved_doa_sector.cli_name(),
        args.doa_room_profile.cli_name(),
        resolved_doa_lag_mode.cli_name(),
        if spatial_doa_config.beam_scan_enabled {
            "on"
        } else {
            "off"
        },
        doa_min_rms,
        args.doa_min_confidence,
        args.doa_hold_frames,
        doa_min_valid_pairs,
        args.simulate_fft_delay_ms,
        args.simulate_inference_delay_ms,
    );
    if !startup_fallbacks.is_empty() {
        println!("Startup fallbacks: {}", startup_fallbacks.join(", "));
    }
    if let Some(path) = args.latency_log_file.as_deref() {
        println!("Latency CSV logging: {}", path);
    }
    if let Some(path) = args.recognition_log_file.as_deref() {
        println!("Recognition CSV logging: {}", path);
    }
    if spatial_enabled {
        if let Some(path) = args.doa_log_file.as_deref() {
            println!("DoA CSV logging: {}", path);
        }
        if multi_source_enabled {
            println!("Multi-source output: enabled (max_sources={})", max_sources);
            if let Some(path) = args.multi_source_log_file.as_deref() {
                println!("Multi-source JSONL logging: {}", path);
            }
        } else if matches!(args.multi_source, ToggleArg::On) {
            println!("Multi-source output: disabled for this run");
        }
        println!(
            "DoA temporal guard: jump_guard={:.1}deg confirm_frames={} onset_rms_ratio={:.2}",
            doa_tracker_config.jump_guard_deg,
            doa_tracker_config.jump_confirm_frames,
            doa_tracker_config.onset_rms_ratio
        );
    }
    if let Some(recorder) = capture_recorder.as_ref() {
        println!(
            "Capture recorder: armed for {:.2}s -> target_frames={} prefix={}",
            args.capture_sec,
            recorder.target_frames(),
            args.capture_prefix.as_deref().unwrap_or_default()
        );
        if args.capture_label.is_some()
            || args.capture_notes.is_some()
            || args.capture_known_angle_deg.is_some()
        {
            println!(
                "Capture annotation: label={} known_angle_deg={} notes={}",
                args.capture_label.as_deref().unwrap_or("-"),
                args.capture_known_angle_deg
                    .map(|value| format!("{value:.1}"))
                    .unwrap_or_else(|| "-".to_string()),
                args.capture_notes.as_deref().unwrap_or("-")
            );
        }
    }
    if incident_capture_enabled {
        println!(
            "Incident capture: dir={} preroll={:.1}s postroll={:.1}s cooldown={:.1}s",
            args.incident_capture_dir,
            args.incident_preroll_sec,
            args.incident_postroll_sec,
            args.incident_cooldown_sec
        );
    }
    if replay_scorer.is_some() {
        println!(
            "Replay scoring: known_angle={} output={}",
            replay_known_angle_deg
                .map(|v| format!("{v:.1}deg"))
                .unwrap_or_else(|| "none".to_string()),
            args.replay_score_file
                .as_deref()
                .unwrap_or("(print summary only)")
        );
    }

    if let Some(capture) = capture.as_ref() {
        let startup_rms = run_startup_silence_check(
            capture,
            &mut audio_ring,
            spatial_ring.as_mut(),
            args.startup_silence_sec,
            args.startup_silence_rms,
            strict_startup,
        )?;
        if let Some(rms) = startup_rms {
            println!("Startup audio RMS: {:.6}", rms);
        }
    }

    let mut beam_batch_enabled = matches!(args.beam_batch, ToggleArg::On);
    if beam_batch_enabled && !matches!(&model, ModelRuntime::Onnx(_)) {
        eprintln!("⚠ Beam batching requested but backend is not ONNX; disabling beam batching.");
        beam_batch_enabled = false;
    }

    let mut mono_pipeline: Option<Pipeline> = None;
    let mut spatial_pipeline: Option<SpatialInferencePipeline> = None;
    if args.pipeline {
        if !matches!(&model, ModelRuntime::Onnx(_)) {
            eprintln!("⚠ --pipeline requires ONNX backend; keeping synchronous mode.");
        } else {
            let queue_depth = args.pipeline_queue_depth.max(1);
            match YamnetModel::new(&args.model, ort_threads) {
                Ok(mut pipeline_model) => {
                    let mut last_pipeline_error_log = Instant::now() - Duration::from_secs(60);
                    let pipeline_need_embeddings = need_embeddings;
                    let pipeline_inference_delay = simulate_inference_delay;
                    if spatial_enabled {
                        let spectrogram_len = PATCH_FRAMES * MEL_BANDS;
                        let mut pipeline_beam_batch_enabled = beam_batch_enabled;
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
                                                        scores: batch_pred
                                                            .scores_at(beam_idx)
                                                            .to_vec(),
                                                        embeddings: batch_pred
                                                            .embeddings_at(beam_idx)
                                                            .map(|emb| emb.to_vec()),
                                                    });
                                                }
                                                maybe_simulate_delay(pipeline_inference_delay);
                                                return batch_disabled;
                                            }
                                            Err(err) => {
                                                if Instant::now()
                                                    .duration_since(last_pipeline_error_log)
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
                                        match pipeline_model.predict_batch_scores(spec_batch, batch_size)
                                        {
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
                                                maybe_simulate_delay(pipeline_inference_delay);
                                                return batch_disabled;
                                            }
                                            Err(err) => {
                                                if Instant::now()
                                                    .duration_since(last_pipeline_error_log)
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
                                                    steer_deg: steer_degs
                                                        .get(beam_idx)
                                                        .copied()
                                                        .flatten(),
                                                    scores: pred.scores.to_vec(),
                                                    embeddings: pred.embeddings.map(|emb| emb.to_vec()),
                                                });
                                            }
                                            Err(err) => {
                                                if Instant::now()
                                                    .duration_since(last_pipeline_error_log)
                                                    >= Duration::from_secs(5)
                                                {
                                                    eprintln!(
                                                        "Spatial pipeline inference error: {}",
                                                        err
                                                    );
                                                    last_pipeline_error_log = Instant::now();
                                                }
                                            }
                                        }
                                    } else {
                                        match pipeline_model.predict(spec) {
                                            Ok(scores) => {
                                                out.push(SpatialBeamPrediction {
                                                    steer_deg: steer_degs
                                                        .get(beam_idx)
                                                        .copied()
                                                        .flatten(),
                                                    scores: scores.to_vec(),
                                                    embeddings: None,
                                                });
                                            }
                                            Err(err) => {
                                                if Instant::now()
                                                    .duration_since(last_pipeline_error_log)
                                                    >= Duration::from_secs(5)
                                                {
                                                    eprintln!(
                                                        "Spatial pipeline inference error: {}",
                                                        err
                                                    );
                                                    last_pipeline_error_log = Instant::now();
                                                }
                                            }
                                        }
                                    }
                                    maybe_simulate_delay(pipeline_inference_delay);
                                }
                                batch_disabled
                            },
                        );
                        println!(
                            "Pipeline mode: enabled (queue depth {}, backend=onnx, spatial path)",
                            queue_depth
                        );
                        spatial_pipeline = Some(pipeline);
                    } else {
                        let pipeline = Pipeline::new_with_capacity(
                            queue_depth,
                            queue_depth,
                            queue_depth,
                            move |spec: &[f32],
                                  scores_out: &mut Vec<f32>,
                                  emb_out: &mut Vec<f32>| {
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
                                            if Instant::now()
                                                .duration_since(last_pipeline_error_log)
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
                                            if Instant::now()
                                                .duration_since(last_pipeline_error_log)
                                                >= Duration::from_secs(5)
                                            {
                                                eprintln!("Pipeline inference error: {}", err);
                                                last_pipeline_error_log = Instant::now();
                                            }
                                        }
                                    }
                                }
                                maybe_simulate_delay(pipeline_inference_delay);
                                has_embeddings
                            },
                        );
                        println!(
                            "Pipeline mode: enabled (queue depth {}, backend=onnx, mono path)",
                            queue_depth
                        );
                        mono_pipeline = Some(pipeline);
                    }
                }
                Err(err) => {
                    eprintln!(
                        "⚠ Failed to initialize pipeline ONNX model; keeping synchronous mode: {}",
                        err
                    );
                }
            }
        }
    }
    let adaptive_idle_enabled = !spatial_enabled
        && matches!(&model, ModelRuntime::Onnx(_))
        && adaptive_idle_config.hop_multiplier > 1;
    println!(
        "Runtime modes: beam_batch_active={} mono_pipeline_active={} spatial_pipeline_active={} adaptive_idle_active={} sim_fft_delay_ms={:.2} sim_inference_delay_ms={:.2}",
        beam_batch_enabled,
        mono_pipeline.is_some(),
        spatial_pipeline.is_some(),
        adaptive_idle_enabled,
        args.simulate_fft_delay_ms,
        args.simulate_inference_delay_ms
    );

    let chunk_duration = Duration::from_secs_f32(hop_sec);
    let mut next_process = Instant::now() + chunk_duration;
    let mut frame_counter = 0u64;
    let mut last_audio_rx = Instant::now();
    let mut last_no_audio_warn = Instant::now();
    let mut low_rms_streak = 0u32;
    let mut last_low_rms_warn = Instant::now();
    let mut last_runtime_stats_log = Instant::now();
    let mut pipeline_submit_drops = 0u64;
    let mut pipeline_invalid_results = 0u64;
    let mut pipeline_stale_results = 0u64;
    let mut adaptive_idle_skips = 0u64;
    let mut last_pipeline_stale_log = Instant::now() - Duration::from_secs(60);
    let mut last_pipeline_result_frame_id: Option<u64> = None;
    let mut inference_runtime = InferenceRuntimeState::new(Instant::now());
    let mut doa_tracker = DoaTracker::with_config(
        args.doa_smooth_alpha,
        args.doa_hold_frames,
        doa_tracker_config,
    );
    let mut adaptive_idle = AdaptiveIdleController::new(adaptive_idle_config);

    let spatial_channel_map = if spatial_enabled {
        let mut map: Vec<usize> = (0..spatial_channels).collect();
        if !args.spatial_channel_map.is_empty() {
            if args.spatial_channel_map.len() != spatial_channels {
                eprintln!(
                    "⚠ Ignoring --spatial-channel-map: expected {} entries (matches --spatial-channels), got {}",
                    spatial_channels,
                    args.spatial_channel_map.len()
                );
            } else if args
                .spatial_channel_map
                .iter()
                .any(|&idx| idx >= spatial_channels)
            {
                eprintln!(
                    "⚠ Ignoring --spatial-channel-map: indices must be in 0..{}",
                    spatial_channels.saturating_sub(1)
                );
            } else {
                map.clone_from(&args.spatial_channel_map);
                println!("Spatial channel map: {:?}", map);
            }
        }
        map
    } else {
        Vec::new()
    };
    let run_start = Instant::now();

    while running.load(Ordering::Acquire) {
        let received_any = if let Some(capture) = capture.as_ref() {
            drain_capture_queues(
                capture,
                &mut audio_ring,
                spatial_ring.as_mut(),
                capture_recorder.as_mut(),
                incident_capture.as_mut(),
            )
        } else if let Some(replay) = replay_capture.as_mut() {
            let next_required_frames =
                device_chunk + replay_windows_processed.saturating_mul(replay_hop_chunk);
            let frames_needed = next_required_frames.saturating_sub(replay_total_fed_frames);
            let feed_frames = frames_needed.min(replay_hop_chunk).max(1);
            let fed = replay_total_fed_frames < next_required_frames
                && replay.feed_next(
                    feed_frames,
                    &mut replay_mono_chunk,
                    &mut replay_interleaved_chunk,
                );
            if fed {
                replay_total_fed_frames =
                    replay_total_fed_frames.saturating_add(replay_mono_chunk.len());
                audio_ring.push_slice(&replay_mono_chunk);
                if let Some(ring) = spatial_ring.as_mut() {
                    if !replay_interleaved_chunk.is_empty() {
                        ring.push_interleaved(&replay_interleaved_chunk);
                    }
                }
            }
            fed
        } else {
            false
        };
        if received_any {
            last_audio_rx = Instant::now();
        }
        if capture_recorder
            .as_ref()
            .is_some_and(CaptureRecorder::is_complete)
        {
            if let Some(recorder) = capture_recorder.as_mut() {
                let manifest = recorder.finalize()?;
                println!("Capture saved: {}", manifest.display());
            }
            capture_recorder = None;
        }
        if let Some(manager) = incident_capture.as_mut() {
            for manifest in manager.take_completed_manifests() {
                println!("Incident capture saved: {}", manifest.display());
            }
        }
        let now = Instant::now();
        let available = audio_ring.len();
        if replay_capture
            .as_ref()
            .is_some_and(ReplayCapture::is_exhausted)
            && replay_windows_processed >= replay_expected_windows
        {
            break;
        }

        if now.duration_since(last_runtime_stats_log) >= Duration::from_secs(5) {
            let (dropped_mono, dropped_interleaved) = if let Some(capture) = capture.as_ref() {
                (
                    capture.take_dropped_mono_samples(),
                    capture.take_dropped_interleaved_samples(),
                )
            } else {
                (0, 0)
            };
            if dropped_mono > 0
                || dropped_interleaved > 0
                || inference_runtime.onnx_failures() > 0
                || inference_runtime.rknn_failures() > 0
                || inference_runtime.backend_fallbacks() > 0
                || pipeline_submit_drops > 0
                || pipeline_invalid_results > 0
                || pipeline_stale_results > 0
                || adaptive_idle_skips > 0
            {
                eprintln!(
                    "Runtime stats: dropped_mono={} dropped_interleaved={} onnx_failures={} rknn_failures={} fallbacks={} pipeline_submit_drops={} pipeline_invalid_results={} pipeline_stale_results={} adaptive_idle_skips={} last_success_age={:.1}s",
                    dropped_mono,
                    dropped_interleaved,
                    inference_runtime.onnx_failures(),
                    inference_runtime.rknn_failures(),
                    inference_runtime.backend_fallbacks(),
                    pipeline_submit_drops,
                    pipeline_invalid_results,
                    pipeline_stale_results,
                    adaptive_idle_skips,
                    now.duration_since(inference_runtime.last_successful_inference())
                        .as_secs_f32(),
                );
            }
            if dropped_mono >= (device_chunk as u64).saturating_mul(4) {
                eprintln!(
                    "⚠ Mono drop spike detected (>{} samples): callback may be outrunning processing",
                    (device_chunk as u64).saturating_mul(4)
                );
            }
            if dropped_interleaved >= (device_chunk as u64).saturating_mul(4) {
                eprintln!(
                    "⚠ Interleaved drop spike detected (>{} samples): callback may be outrunning processing",
                    (device_chunk as u64).saturating_mul(4)
                );
            }
            last_runtime_stats_log = now;
        }

        if now.duration_since(last_audio_rx) > Duration::from_secs(2)
            && now.duration_since(last_no_audio_warn) > Duration::from_secs(5)
        {
            eprintln!(
                "⚠ No audio received for {:.1}s. If this persists, check microphone permissions/input device (try `--list-input-devices` and `--input-device ...`).",
                now.duration_since(last_audio_rx).as_secs_f32()
            );
            last_no_audio_warn = now;
        }

        let replay_window_ready = replay_capture.is_some()
            && replay_total_fed_frames
                >= device_chunk + replay_windows_processed.saturating_mul(replay_hop_chunk);
        if (replay_capture.is_some() && replay_window_ready)
            || (replay_capture.is_none() && available >= device_chunk && now >= next_process)
        {
            frame_counter = frame_counter.saturating_add(1);
            let frame_start = now;
            let frame_timestamp_ms = if replay_capture.is_some() {
                ((replay_windows_processed as f32) * hop_sec * 1000.0).round() as u128
            } else {
                frame_start.duration_since(run_start).as_millis()
            };
            // Zero-copy path: borrow directly from ring buffer when contiguous.
            let (slice_a, slice_b) = audio_ring.latest_slices(device_chunk);
            let device_audio: &[f32] = if slice_b.is_empty() {
                slice_a
            } else {
                latest_device_audio.clear();
                latest_device_audio.extend_from_slice(slice_a);
                latest_device_audio.extend_from_slice(slice_b);
                latest_device_audio.as_slice()
            };
            let rms = compute_rms(device_audio);

            // Validate RMS is finite before processing
            if !rms.is_finite() {
                eprintln!("Warning: Invalid RMS value detected, skipping frame");
                if replay_capture.is_some() {
                    replay_windows_processed = replay_windows_processed.saturating_add(1);
                }
                next_process += chunk_duration;
                while next_process <= now {
                    next_process += chunk_duration;
                }
                continue;
            }

            if rms >= min_rms {
                if adaptive_idle_enabled && adaptive_idle.should_skip(rms) {
                    adaptive_idle_skips = adaptive_idle_skips.saturating_add(1);
                    write_recognition_log_if_enabled(
                        recognition_log.as_mut(),
                        frame_timestamp_ms,
                        rms,
                        RecognitionFrameStatus::SkippedIdle,
                        RecognitionFrameReason::AdaptiveIdle,
                        current_detection_profile,
                        None,
                        None,
                        "",
                        "",
                        "",
                        "",
                    );
                    // Keep DoA tracker's RMS history current even during idle skips,
                    // so the onset-jump detector doesn't see a stale ratio on resume.
                    doa_tracker.prev_rms = Some(rms);
                    if replay_capture.is_some() {
                        replay_windows_processed = replay_windows_processed.saturating_add(1);
                    }
                    next_process += chunk_duration;
                    while next_process <= now {
                        next_process += chunk_duration;
                    }
                    continue;
                }
                low_rms_streak = 0;
                prediction_fusion.reset(args.beam_fusion, custom_heads.len());
                beam_steer_degs.clear();

                let mut total_fft_time = Duration::default();
                let mut total_inference_time = Duration::default();

                let (mut doa_estimate, used_pipeline_mono, fallback_requested) = {
                    let mut fusion_context = PredictionFusionContext {
                        classifier: &classifier,
                        beam_fusion: args.beam_fusion,
                        custom_heads: &mut custom_heads,
                        use_artifact_calibration,
                    };

                    let spatial_ready = spatial_enabled
                        && spatial_ring
                            .as_ref()
                            .is_some_and(|r| r.len_frames() >= device_chunk);

                    let path_result = if spatial_ready {
                        run_spatial_path(SpatialPathCtx {
                            spatial_ring: spatial_ring.as_ref().expect("spatial_ring must exist"),
                            spatial: &mut spatial,
                            spatial_calibration: spatial_calibration.as_ref(),
                            spatial_channels,
                            spatial_channel_map: &spatial_channel_map,
                            latest_interleaved: &mut latest_interleaved,
                            planar_channels: &mut planar_channels,
                            calibrated_planar_channels: &mut calibrated_planar_channels,
                            beam_specs_flat: &mut beam_specs_flat,
                            beam_steer_degs: &mut beam_steer_degs,
                            frame_counter,
                            device_chunk,
                            spectrogram_len,
                            spatial_pipeline: spatial_pipeline.as_ref(),
                            last_pipeline_result_frame_id: &mut last_pipeline_result_frame_id,
                            pipeline_submit_drops: &mut pipeline_submit_drops,
                            pipeline_invalid_results: &mut pipeline_invalid_results,
                            pipeline_stale_results: &mut pipeline_stale_results,
                            last_pipeline_stale_log: &mut last_pipeline_stale_log,
                            beam_batch_enabled: &mut beam_batch_enabled,
                            model: &mut model,
                            need_embeddings,
                            backend_auto,
                            backend_fallback_threshold: args.backend_fallback_threshold,
                            resampler: &mut resampler,
                            resampled_buf: &mut resampled_buf,
                            feature_extractor: &mut feature_extractor,
                            latency_enabled,
                            total_fft_time: &mut total_fft_time,
                            total_inference_time: &mut total_inference_time,
                            simulate_fft_delay,
                            simulate_inference_delay,
                            inference_runtime: &mut inference_runtime,
                            prediction_fusion: &mut prediction_fusion,
                            fusion_context: &mut fusion_context,
                        })
                    } else {
                        run_mono_path(MonoPathCtx {
                            device_audio,
                            frame_counter,
                            mono_pipeline: mono_pipeline.as_ref(),
                            last_pipeline_result_frame_id: &mut last_pipeline_result_frame_id,
                            mono_pipeline_submit_drops: &mut pipeline_submit_drops,
                            mono_pipeline_invalid_results: &mut pipeline_invalid_results,
                            mono_pipeline_stale_results: &mut pipeline_stale_results,
                            last_pipeline_stale_log: &mut last_pipeline_stale_log,
                            model: &mut model,
                            need_embeddings,
                            backend_auto,
                            backend_fallback_threshold: args.backend_fallback_threshold,
                            resampler: &mut resampler,
                            resampled_buf: &mut resampled_buf,
                            feature_extractor: &mut feature_extractor,
                            latency_enabled,
                            total_fft_time: &mut total_fft_time,
                            total_inference_time: &mut total_inference_time,
                            simulate_fft_delay,
                            simulate_inference_delay,
                            inference_runtime: &mut inference_runtime,
                            prediction_fusion: &mut prediction_fusion,
                            fusion_context: &mut fusion_context,
                        })
                    };
                    (
                        path_result.doa_estimate,
                        path_result.used_pipeline_mono,
                        path_result.fallback_requested,
                    )
                };

                if fallback_requested {
                    #[cfg(feature = "rknn")]
                    {
                        eprintln!(
                            "RKNN unhealthy ({} consecutive failures). Attempting fallback to ONNX...",
                            inference_runtime.consecutive_rknn_failures()
                        );
                        match YamnetModel::new(&args.model, ort_threads) {
                            Ok(onnx_model) => {
                                model = ModelRuntime::Onnx(onnx_model);
                                inference_runtime.note_backend_fallback_success();
                                eprintln!("Backend fallback complete: using ONNX.");
                            }
                            Err(err) => {
                                eprintln!(
                                    "Backend fallback failed: could not initialize ONNX ({err}). \
                                     Resetting failure counter and continuing with RKNN."
                                );
                                // Reset counter to avoid re-triggering fallback every single frame.
                                inference_runtime.note_backend_fallback_failure();
                            }
                        }
                    }
                }

                if let Some(estimate) = doa_estimate {
                    doa_estimate = Some(refine_doa_with_beam_evidence(
                        estimate,
                        prediction_fusion.direction_evidence(),
                    ));
                }

                let output_doa_estimate = doa_estimate.as_ref().map(|estimate| {
                    transform_doa_estimate_for_output(estimate, args.doa_output_frame)
                });
                let doa_decision = if spatial_enabled {
                    doa_tracker.update(
                        output_doa_estimate,
                        rms,
                        doa_min_rms,
                        args.doa_min_confidence,
                        doa_min_valid_pairs,
                        args.doa_offset_deg,
                    )
                } else {
                    DoaFrameDecision::default()
                };
                if let Some(log) = doa_log.as_mut() {
                    if let Err(err) = log.write_frame(frame_timestamp_ms, rms, doa_decision) {
                        eprintln!("DoA log write error: {}", err);
                    }
                }

                let post_result = handle_active_frame_post(ActiveFramePostCtx {
                    classifier: &classifier,
                    threshold: args.threshold,
                    beam_fusion: args.beam_fusion,
                    profile: args.profile,
                    frame_timestamp_ms,
                    rms,
                    current_detection_profile,
                    total_fft_time,
                    total_inference_time,
                    prediction_fusion: &mut prediction_fusion,
                    smoother: &mut smoother,
                    hysteresis: &mut hysteresis,
                    targets: &mut targets,
                    top_k_raw: &mut top_k_raw,
                    top_k: &mut top_k,
                    custom_heads: &mut custom_heads,
                    recognition_log: recognition_log.as_mut(),
                    multi_source_log: multi_source_log.as_mut(),
                    display: &mut display,
                    max7219: &mut max7219,
                    doa_estimate: doa_estimate.as_ref(),
                    doa_decision,
                    doa_output_angle_transform,
                    doa_output_angle_offset_deg: args.doa_offset_deg,
                    multi_source_enabled,
                    max_sources,
                    used_pipeline_mono,
                });
                let inference_activity = post_result.inference_activity;
                let frame_speech_priority = post_result.frame_speech_priority;
                if adaptive_idle_enabled && prediction_fusion.ok_beams() > 0 {
                    adaptive_idle.note_inference_activity(inference_activity);
                }
                if let Some(scorer) = replay_scorer.as_mut() {
                    scorer.update(doa_decision, frame_speech_priority);
                }
                if let Some(manager) = incident_capture.as_mut() {
                    if let Some((label, reason)) = should_trigger_incident(
                        doa_decision,
                        prev_incident_status,
                        frame_speech_priority,
                        prev_incident_speech_priority,
                    ) {
                        if let Err(err) = manager.trigger(label, reason, frame_timestamp_ms) {
                            eprintln!("Incident capture trigger error: {}", err);
                        }
                    }
                }
                prev_incident_status = Some(doa_decision.status);
                prev_incident_speech_priority = frame_speech_priority;

                if let Some(debug) = latency_debug.as_mut() {
                    debug.record(LatencyRecordInput {
                        frame_start,
                        frame_done: Instant::now(),
                        backend: model.backend_name(),
                        ok_beams: prediction_fusion.ok_beams(),
                        rms,
                        total_fft: total_fft_time,
                        total_inference: total_inference_time,
                    });
                }
            } else {
                low_rms_streak = low_rms_streak.saturating_add(1);
                let doa_decision = if spatial_enabled {
                    doa_tracker.update(
                        None,
                        rms,
                        doa_min_rms,
                        args.doa_min_confidence,
                        doa_min_valid_pairs,
                        args.doa_offset_deg,
                    )
                } else {
                    DoaFrameDecision::default()
                };
                if let Some(log) = doa_log.as_mut() {
                    if let Err(err) = log.write_frame(frame_timestamp_ms, rms, doa_decision) {
                        eprintln!("DoA log write error: {}", err);
                    }
                }
                if low_rms_streak >= 25
                    && Instant::now().duration_since(last_low_rms_warn) > Duration::from_secs(5)
                {
                    eprintln!(
                        "⚠ Persistent low RMS ({:.5} < {:.5}) for {} consecutive checks. Verify microphone/input gain (--input-gain).",
                        rms, min_rms, low_rms_streak
                    );
                    last_low_rms_warn = Instant::now();
                }
                write_recognition_log_if_enabled(
                    recognition_log.as_mut(),
                    frame_timestamp_ms,
                    rms,
                    RecognitionFrameStatus::SkippedLowRms,
                    RecognitionFrameReason::MinRms,
                    current_detection_profile,
                    None,
                    None,
                    "",
                    "",
                    "",
                    "",
                );
                write_multi_source_log_if_enabled(
                    multi_source_log.as_mut(),
                    frame_timestamp_ms,
                    rms,
                    &[],
                );
                if let Some(scorer) = replay_scorer.as_mut() {
                    scorer.update(doa_decision, 0.0);
                }
                if let Some(manager) = incident_capture.as_mut() {
                    if let Some((label, reason)) = should_trigger_incident(
                        doa_decision,
                        prev_incident_status,
                        0.0,
                        prev_incident_speech_priority,
                    ) {
                        if let Err(err) = manager.trigger(label, reason, frame_timestamp_ms) {
                            eprintln!("Incident capture trigger error: {}", err);
                        }
                    }
                }
                prev_incident_status = Some(doa_decision.status);
                prev_incident_speech_priority = 0.0;
                if adaptive_idle_enabled {
                    adaptive_idle.set_prev_rms(rms);
                }
            }

            if rms < min_rms && frame_counter.is_multiple_of(20) {
                // Throttle: print roughly once every ~20 loops when skipping inference.
                eprintln!(
                    "Audio RMS {:.5} below --min-rms {:.5}; skipping inference",
                    rms, min_rms
                );
            }

            next_process += chunk_duration;
            while next_process <= now {
                next_process += chunk_duration;
            }
            if replay_capture.is_some() {
                replay_windows_processed = replay_windows_processed.saturating_add(1);
            }
            continue;
        }

        let sleep_for = if replay_capture.is_some() {
            Duration::from_millis(0)
        } else if now < next_process {
            (next_process - now).min(Duration::from_millis(10))
        } else {
            Duration::from_millis(2)
        };
        std::thread::sleep(sleep_for);
    }

    if let Some(recorder) = capture_recorder.as_mut() {
        let manifest = recorder.finalize()?;
        println!("Capture saved: {}", manifest.display());
    }
    if let Some(manager) = incident_capture.as_mut() {
        if let Some(manifest) = manager.finalize_active()? {
            println!("Incident capture saved: {}", manifest.display());
        }
        for manifest in manager.take_completed_manifests() {
            println!("Incident capture saved: {}", manifest.display());
        }
    }
    if let Some(scorer) = replay_scorer.as_ref() {
        let summary = scorer.finalize();
        println!(
            "Replay score: total_frames={} outputs={} accepted={} held={} stale={} suppressed={} mean_abs_error_deg={} speech_weighted_mean_abs_error_deg={} mean_geometry_pull_deg={} mean_jitter_deg={}",
            summary.total_frames,
            summary.output_frames,
            summary.accepted_frames,
            summary.held_frames,
            summary.stale_frames,
            summary.suppressed_frames,
            summary
                .mean_abs_error_deg
                .map(|v| format!("{v:.2}"))
                .unwrap_or_else(|| "n/a".to_string()),
            summary
                .speech_weighted_mean_abs_error_deg
                .map(|v| format!("{v:.2}"))
                .unwrap_or_else(|| "n/a".to_string()),
            summary
                .mean_geometry_pull_deg
                .map(|v| format!("{v:.2}"))
                .unwrap_or_else(|| "n/a".to_string()),
            summary
                .mean_jitter_deg
                .map(|v| format!("{v:.2}"))
                .unwrap_or_else(|| "n/a".to_string()),
        );
        if let Some(path) = args.replay_score_file.as_deref() {
            if let Some(parent) = Path::new(path).parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent)?;
                }
            }
            let file = File::create(path)?;
            serde_json::to_writer_pretty(BufWriter::new(file), &summary)?;
            println!("Replay score JSON: {}", path);
        }
    }

    println!("\nStopped.");
    Ok(())
}
