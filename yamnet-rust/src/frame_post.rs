use crate::cli::DetectionProfileArg;
use crate::direction::{
    build_multi_source_candidates, speech_priority_from_frame, CustomHeadRuntime,
    PredictionFusionState,
};
use crate::doa_tracker::DoaFrameDecision;
use crate::logging::{
    write_multi_source_log_if_enabled, write_recognition_log_if_enabled, MultiSourceLogWriter,
    RecognitionFrameReason, RecognitionFrameStatus, RecognitionLogWriter,
};
use smallvec::SmallVec;
use std::time::Duration;
use yamnet_rust::{
    classifier::Classifier,
    display::{angle_to_arrow, CustomHeadView, Display, DisplayFrame, DoaView, SourceView},
    fusion::BeamFusionArg,
    max7219::Max7219Scaffold,
    spatial::DoaEstimate,
    temporal::{Hysteresis, MovingAverage},
};

const SPEECH_CLASS_ID: usize = 0;
const SCREAM_CLASS_ID: usize = 418;
const SILENCE_CLASS_ID: usize = 494;

const CUSTOM_HEAD_SILENCE_RMS_MAX: f32 = 0.0018;
const CUSTOM_HEAD_SILENCE_SCORE_MIN: f32 = 0.985;
const CUSTOM_HEAD_SPEECH_SCORE_MAX: f32 = 0.02;
const CUSTOM_HEAD_SCREAM_SCORE_MAX: f32 = 0.08;
const CUSTOM_HEAD_NON_SILENCE_MAX: f32 = 0.20;
const CUSTOM_HEAD_SILENCE_DAMPING: f32 = 0.20;

pub(crate) struct ActiveFramePostCtx<'a> {
    pub(crate) classifier: &'a Classifier,
    pub(crate) threshold: f32,
    pub(crate) beam_fusion: BeamFusionArg,
    pub(crate) profile: bool,
    pub(crate) frame_timestamp_ms: u128,
    pub(crate) rms: f32,
    pub(crate) current_detection_profile: DetectionProfileArg,
    pub(crate) total_fft_time: Duration,
    pub(crate) total_inference_time: Duration,
    pub(crate) prediction_fusion: &'a mut PredictionFusionState,
    pub(crate) smoother: &'a mut MovingAverage,
    pub(crate) hysteresis: &'a mut Hysteresis,
    pub(crate) targets: &'a mut Vec<(usize, f32)>,
    pub(crate) top_k_raw: &'a mut Vec<(usize, f32)>,
    pub(crate) top_k: &'a mut Vec<(usize, f32)>,
    pub(crate) custom_heads: &'a mut [CustomHeadRuntime],
    pub(crate) recognition_log: Option<&'a mut RecognitionLogWriter>,
    pub(crate) multi_source_log: Option<&'a mut MultiSourceLogWriter>,
    pub(crate) display: &'a mut Display,
    pub(crate) max7219: &'a mut Max7219Scaffold,
    pub(crate) doa_estimate: Option<&'a DoaEstimate>,
    pub(crate) doa_decision: DoaFrameDecision,
    pub(crate) doa_output_angle_transform: fn(f32) -> f32,
    pub(crate) doa_output_angle_offset_deg: f32,
    pub(crate) multi_source_enabled: bool,
    pub(crate) max_sources: usize,
    pub(crate) used_pipeline_mono: bool,
}

pub(crate) struct ActiveFramePostResult {
    pub(crate) inference_activity: bool,
    pub(crate) frame_speech_priority: f32,
}

pub(crate) fn handle_active_frame_post(ctx: ActiveFramePostCtx<'_>) -> ActiveFramePostResult {
    let ActiveFramePostCtx {
        classifier,
        threshold,
        beam_fusion,
        profile,
        frame_timestamp_ms,
        rms,
        current_detection_profile,
        total_fft_time,
        total_inference_time,
        prediction_fusion,
        smoother,
        hysteresis,
        targets,
        top_k_raw,
        top_k,
        custom_heads,
        recognition_log,
        multi_source_log,
        display,
        max7219,
        doa_estimate,
        doa_decision,
        doa_output_angle_transform,
        doa_output_angle_offset_deg,
        multi_source_enabled,
        max_sources,
        used_pipeline_mono,
    } = ctx;

    if prediction_fusion.ok_beams() > 0 {
        prediction_fusion.finalize(beam_fusion);
        if profile {
            eprintln!(
                "FFT: {:.2}ms | Inference: {:.2}ms",
                total_fft_time.as_secs_f32() * 1000.0,
                total_inference_time.as_secs_f32() * 1000.0
            );
        }

        let smoothed = smoother.update(prediction_fusion.scores());
        let states = hysteresis.update(smoothed);

        classifier.check_targets_from_state_into(smoothed, states, targets);
        classifier.get_top_k_into(smoothed, 5, top_k_raw);
        top_k.clear();
        top_k.extend(top_k_raw.iter().copied().filter(|(class_id, score)| {
            let active = states.get(*class_id).copied().unwrap_or(false);
            *score >= threshold || active
        }));
        if top_k.is_empty() && !top_k_raw.is_empty() {
            top_k.push(top_k_raw[0]);
        }

        let dampen_custom_heads = should_dampen_custom_heads(smoothed, rms);
        let custom_thresholds = multi_source_enabled.then(|| {
            custom_heads
                .iter()
                .map(|runtime| {
                    (
                        runtime.head.positive_label().to_string(),
                        runtime.monitor_threshold,
                    )
                })
                .collect::<Vec<_>>()
        });
        let mut custom_views: SmallVec<[CustomHeadView<'_>; 4]> = SmallVec::new();
        for (idx, runtime) in custom_heads.iter_mut().enumerate() {
            if !runtime.enabled {
                continue;
            }
            if let Some(raw_prob) = prediction_fusion.custom_prob(idx) {
                let mut smoothed_prob = runtime.smoother.update(&[raw_prob])[0];
                if dampen_custom_heads {
                    smoothed_prob *= CUSTOM_HEAD_SILENCE_DAMPING;
                }
                let active = runtime.hysteresis.update(&[smoothed_prob])[0];
                if active || smoothed_prob >= runtime.monitor_threshold {
                    custom_views.push(CustomHeadView {
                        label: runtime.head.positive_label(),
                        score: smoothed_prob,
                        active,
                    });
                }
            }
        }

        let frame_speech_priority =
            speech_priority_from_frame(prediction_fusion.scores(), &custom_views);
        let has_active_custom = custom_views.iter().any(|view| view.active);
        let (recognition_status, recognition_reason) = if !targets.is_empty() {
            (
                RecognitionFrameStatus::Active,
                RecognitionFrameReason::TargetsLatched,
            )
        } else if has_active_custom {
            (
                RecognitionFrameStatus::Active,
                RecognitionFrameReason::CustomHeadLatched,
            )
        } else {
            (
                RecognitionFrameStatus::Monitoring,
                RecognitionFrameReason::MonitoringOnly,
            )
        };
        let shown_labels = join_label_scores(classifier, top_k);
        let suppressed_labels = join_suppressed_label_scores(classifier, top_k_raw, top_k);
        let target_labels = join_target_scores(classifier, targets);
        let custom_head_labels = join_custom_views(&custom_views);
        let top1 = top_k_raw
            .first()
            .map(|(class_id, score)| (classifier.class_name(*class_id), *score));
        write_recognition_log_if_enabled(
            recognition_log,
            frame_timestamp_ms,
            rms,
            recognition_status,
            recognition_reason,
            current_detection_profile,
            top1.map(|(label, _)| label),
            top1.map(|(_, score)| score),
            &shown_labels,
            &suppressed_labels,
            &target_labels,
            &custom_head_labels,
        );
        let multi_source_candidates = if let Some(custom_thresholds) = custom_thresholds.as_ref() {
            build_multi_source_candidates(
                doa_estimate,
                prediction_fusion.direction_evidence(),
                custom_thresholds,
                &custom_views,
                max_sources,
                doa_output_angle_transform,
                doa_output_angle_offset_deg,
            )
        } else {
            Vec::new()
        };
        write_multi_source_log_if_enabled(
            multi_source_log,
            frame_timestamp_ms,
            rms,
            &multi_source_candidates,
        );
        let inference_activity =
            states.iter().copied().any(|active| active) || !custom_views.is_empty();
        let display_doa_deg = doa_decision.display_output_deg();
        let doa_view = display_doa_deg.map(|output_deg| DoaView {
            output_deg,
            status: doa_decision.display_status_name(),
            confidence: doa_decision.confidence,
            secondary_deg: doa_decision.secondary_deg,
            beam_score: (doa_decision.beam_score > 0.0).then_some(doa_decision.beam_score),
            confirmed_output_deg: doa_decision
                .has_provisional_override()
                .then_some(doa_decision.output_deg)
                .flatten(),
            confirmed_status: doa_decision
                .has_provisional_override()
                .then_some(doa_decision.status.display_name()),
        });
        let source_views: Vec<SourceView<'_>> = multi_source_candidates
            .iter()
            .map(|candidate| SourceView {
                arrow: angle_to_arrow(candidate.angle_deg),
                label: candidate.label.as_str(),
            })
            .collect();

        if let Err(err) = display.update(DisplayFrame {
            classifier,
            targets,
            top_k,
            rms,
            custom_heads: &custom_views,
            sources: &source_views,
            doa: doa_view,
        }) {
            eprintln!("Display error: {}", err);
        }
        if let Err(err) = max7219.update_direction(display_doa_deg) {
            eprintln!("MAX7219 frame write error: {}", err);
        }

        ActiveFramePostResult {
            inference_activity,
            frame_speech_priority,
        }
    } else {
        if !used_pipeline_mono {
            eprintln!("Inference warning: no beam produced a valid prediction");
        }
        write_recognition_log_if_enabled(
            recognition_log,
            frame_timestamp_ms,
            rms,
            RecognitionFrameStatus::NoPrediction,
            RecognitionFrameReason::NoValidBeam,
            current_detection_profile,
            None,
            None,
            "",
            "",
            "",
            "",
        );
        write_multi_source_log_if_enabled(multi_source_log, frame_timestamp_ms, rms, &[]);
        ActiveFramePostResult {
            inference_activity: false,
            frame_speech_priority: 0.0,
        }
    }
}

fn join_label_scores(classifier: &Classifier, labels: &[(usize, f32)]) -> String {
    let mut out = String::new();
    for (idx, (class_id, score)) in labels.iter().enumerate() {
        if idx > 0 {
            out.push('|');
        }
        out.push_str(classifier.class_name(*class_id));
        out.push(':');
        out.push_str(&format!("{score:.3}"));
    }
    out
}

fn join_suppressed_label_scores(
    classifier: &Classifier,
    raw_labels: &[(usize, f32)],
    shown_labels: &[(usize, f32)],
) -> String {
    let mut out = String::new();
    for (idx, (class_id, score)) in raw_labels
        .iter()
        .filter(|(class_id, _)| {
            !shown_labels
                .iter()
                .any(|(shown_id, _)| shown_id == class_id)
        })
        .enumerate()
    {
        if idx > 0 {
            out.push('|');
        }
        out.push_str(classifier.class_name(*class_id));
        out.push(':');
        out.push_str(&format!("{score:.3}"));
    }
    out
}

fn join_target_scores(classifier: &Classifier, targets: &[(usize, f32)]) -> String {
    let mut out = String::new();
    for (idx, (class_id, score)) in targets.iter().enumerate() {
        if idx > 0 {
            out.push('|');
        }
        out.push_str(classifier.target_label(*class_id));
        out.push(':');
        out.push_str(&format!("{score:.3}"));
    }
    out
}

fn join_custom_views(custom_views: &[CustomHeadView<'_>]) -> String {
    let mut out = String::new();
    for (idx, view) in custom_views.iter().enumerate() {
        if idx > 0 {
            out.push('|');
        }
        out.push_str(view.label);
        out.push(':');
        out.push_str(&format!("{:.3}", view.score));
        if view.active {
            out.push_str(":active");
        }
    }
    out
}

fn should_dampen_custom_heads(scores: &[f32], rms: f32) -> bool {
    if !rms.is_finite() || rms > CUSTOM_HEAD_SILENCE_RMS_MAX {
        return false;
    }

    let silence_score = scores
        .get(SILENCE_CLASS_ID)
        .copied()
        .unwrap_or_default()
        .clamp(0.0, 1.0);
    if silence_score < CUSTOM_HEAD_SILENCE_SCORE_MIN {
        return false;
    }

    let speech_score = scores
        .get(SPEECH_CLASS_ID)
        .copied()
        .unwrap_or_default()
        .clamp(0.0, 1.0);
    if speech_score > CUSTOM_HEAD_SPEECH_SCORE_MAX {
        return false;
    }

    let scream_score = scores
        .get(SCREAM_CLASS_ID)
        .copied()
        .unwrap_or_default()
        .clamp(0.0, 1.0);
    if scream_score > CUSTOM_HEAD_SCREAM_SCORE_MAX {
        return false;
    }

    let strongest_non_silence = scores
        .iter()
        .enumerate()
        .filter(|(idx, score)| *idx != SILENCE_CLASS_ID && score.is_finite())
        .fold(0.0f32, |acc, (_, score)| acc.max(*score))
        .clamp(0.0, 1.0);
    strongest_non_silence <= CUSTOM_HEAD_NON_SILENCE_MAX
}

#[cfg(test)]
mod tests {
    use super::should_dampen_custom_heads;

    #[test]
    fn custom_heads_are_dampened_for_silence_dominated_frames() {
        let mut scores = vec![0.0f32; 521];
        scores[494] = 0.999;
        scores[0] = 0.001;
        scores[418] = 0.002;
        scores[37] = 0.05;
        assert!(should_dampen_custom_heads(&scores, 0.0007));
    }

    #[test]
    fn custom_heads_are_not_dampened_when_non_silence_signal_is_strong() {
        let mut scores = vec![0.0f32; 521];
        scores[494] = 0.99;
        scores[0] = 0.01;
        scores[418] = 0.02;
        scores[120] = 0.45;
        assert!(!should_dampen_custom_heads(&scores, 0.0007));
    }

    #[test]
    fn custom_heads_are_not_dampened_when_rms_is_high() {
        let mut scores = vec![0.0f32; 521];
        scores[494] = 0.999;
        scores[0] = 0.001;
        scores[418] = 0.001;
        scores[88] = 0.04;
        assert!(!should_dampen_custom_heads(&scores, 0.01));
    }
}
