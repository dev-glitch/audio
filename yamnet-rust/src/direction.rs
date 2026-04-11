use crate::doa_tracker::{angle_distance_deg, DoaDecisionStatus, DoaFrameDecision};
use yamnet_rust::{
    custom_head::CustomHead,
    display::CustomHeadView,
    fusion::{finalize_fused_scores, fuse_scores_one_beam, BeamFusionArg},
    spatial::{normalize_angle_deg, DoaEstimate},
    temporal::{Hysteresis, MovingAverage},
};

const SPEECH_CLASS_ID: usize = 0;
const SCREAM_CLASS_ID: usize = 418;
const SILENCE_CLASS_ID: usize = 494;

#[derive(Clone, Copy, Debug)]
pub(crate) struct BeamDirectionEvidence {
    pub(crate) steer_deg: f32,
    pub(crate) priority_score: f32,
}

pub(crate) struct CustomHeadRuntime {
    pub(crate) head: CustomHead,
    pub(crate) smoother: MovingAverage,
    pub(crate) hysteresis: Hysteresis,
    pub(crate) monitor_threshold: f32,
    pub(crate) enabled: bool,
}

impl CustomHeadRuntime {
    pub(crate) fn new(
        head: CustomHead,
        smooth_window: usize,
        on_threshold: f32,
        off_threshold: f32,
    ) -> Self {
        Self {
            head,
            smoother: MovingAverage::new(smooth_window),
            hysteresis: Hysteresis::new(on_threshold, off_threshold),
            monitor_threshold: on_threshold,
            enabled: true,
        }
    }
}

pub(crate) struct PredictionFusionContext<'a> {
    pub(crate) beam_fusion: BeamFusionArg,
    pub(crate) custom_heads: &'a mut [CustomHeadRuntime],
    pub(crate) use_artifact_calibration: bool,
}

pub(crate) struct PredictionFusionState {
    fused_scores: Vec<f32>,
    fused_scores_second: Vec<f32>,
    fused_custom_probs: Vec<Option<f32>>,
    fused_custom_primary: Vec<f32>,
    fused_custom_secondary: Vec<f32>,
    fused_custom_counts: Vec<u32>,
    beam_direction_evidence: Vec<BeamDirectionEvidence>,
    ok_beams: usize,
    missing_embeddings_once: bool,
}

impl PredictionFusionState {
    pub(crate) fn new(custom_head_count: usize, beam_capacity: usize) -> Self {
        Self {
            fused_scores: Vec::new(),
            fused_scores_second: Vec::new(),
            fused_custom_probs: vec![None; custom_head_count],
            fused_custom_primary: vec![0.0; custom_head_count],
            fused_custom_secondary: vec![f32::NEG_INFINITY; custom_head_count],
            fused_custom_counts: vec![0; custom_head_count],
            beam_direction_evidence: Vec::with_capacity(beam_capacity),
            ok_beams: 0,
            missing_embeddings_once: false,
        }
    }

    pub(crate) fn reset(&mut self, beam_fusion: BeamFusionArg, custom_head_count: usize) {
        self.fused_scores.clear();
        self.fused_scores_second.clear();
        self.ensure_custom_head_capacity(custom_head_count);
        self.fused_custom_probs.fill(None);
        match beam_fusion {
            BeamFusionArg::Max | BeamFusionArg::Mean => {
                self.fused_custom_primary.fill(0.0);
                self.fused_custom_secondary.fill(f32::NEG_INFINITY);
            }
            BeamFusionArg::Max2Mean => {
                self.fused_custom_primary.fill(f32::NEG_INFINITY);
                self.fused_custom_secondary.fill(f32::NEG_INFINITY);
            }
        }
        self.fused_custom_counts.fill(0);
        self.beam_direction_evidence.clear();
        self.ok_beams = 0;
    }

    pub(crate) fn fuse_prediction(
        &mut self,
        context: &mut PredictionFusionContext<'_>,
        steer_deg: Option<f32>,
        scores: &[f32],
        embeddings: Option<&[f32]>,
    ) {
        fuse_scores_one_beam(
            context.beam_fusion,
            &mut self.fused_scores,
            &mut self.fused_scores_second,
            scores,
        );

        let mut beam_speech_custom = 0.0f32;
        let mut beam_any_custom = 0.0f32;
        if !context.custom_heads.is_empty() {
            match embeddings {
                Some(embeddings) => {
                    for (idx, runtime) in context.custom_heads.iter_mut().enumerate() {
                        if !runtime.enabled {
                            continue;
                        }
                        match runtime
                            .head
                            .score_prob_with_options(embeddings, context.use_artifact_calibration)
                        {
                            Ok(mut prob) => {
                                if !runtime.head.extra_yamnet_class_ids().is_empty() {
                                    let mut extra = 0.0f32;
                                    for &class_id in runtime.head.extra_yamnet_class_ids() {
                                        if let Some(&score) = scores.get(class_id) {
                                            extra = extra.max(score);
                                        }
                                    }
                                    prob = prob.max(extra);
                                }
                                if !prob.is_finite() {
                                    eprintln!(
                                        "Disabling custom head '{}': non-finite probability",
                                        runtime.head.positive_label()
                                    );
                                    runtime.enabled = false;
                                    continue;
                                }
                                let p = prob.clamp(0.0, 1.0);
                                beam_any_custom = beam_any_custom.max(p);
                                beam_speech_custom = beam_speech_custom.max(
                                    p * custom_head_direction_weight(runtime.head.positive_label()),
                                );
                                self.fused_custom_counts[idx] =
                                    self.fused_custom_counts[idx].saturating_add(1);
                                match context.beam_fusion {
                                    BeamFusionArg::Max => {
                                        self.fused_custom_primary[idx] =
                                            self.fused_custom_primary[idx].max(p);
                                    }
                                    BeamFusionArg::Mean => {
                                        self.fused_custom_primary[idx] += p;
                                    }
                                    BeamFusionArg::Max2Mean => {
                                        if p >= self.fused_custom_primary[idx] {
                                            self.fused_custom_secondary[idx] =
                                                self.fused_custom_primary[idx];
                                            self.fused_custom_primary[idx] = p;
                                        } else if p > self.fused_custom_secondary[idx] {
                                            self.fused_custom_secondary[idx] = p;
                                        }
                                    }
                                }
                            }
                            Err(err) => {
                                eprintln!(
                                    "Disabling custom head '{}': {}",
                                    runtime.head.positive_label(),
                                    err
                                );
                                runtime.enabled = false;
                            }
                        }
                    }
                }
                None => {
                    if !self.missing_embeddings_once {
                        eprintln!("Disabling all custom heads: model output missing embeddings");
                        self.missing_embeddings_once = true;
                    }
                    for runtime in context.custom_heads.iter_mut() {
                        runtime.enabled = false;
                    }
                }
            }
        }

        if let Some(steer_deg) = steer_deg {
            let priority_score =
                beam_direction_priority(scores, beam_speech_custom, beam_any_custom);
            if priority_score > 0.0 && priority_score.is_finite() {
                self.beam_direction_evidence.push(BeamDirectionEvidence {
                    steer_deg,
                    priority_score,
                });
            }
        }

        self.ok_beams += 1;
    }

    pub(crate) fn finalize(&mut self, beam_fusion: BeamFusionArg) {
        if self.ok_beams == 0 {
            return;
        }

        finalize_fused_scores(
            beam_fusion,
            &mut self.fused_scores,
            &self.fused_scores_second,
            self.ok_beams,
        );
        for idx in 0..self.fused_custom_counts.len() {
            let count = self.fused_custom_counts[idx];
            if count == 0 {
                self.fused_custom_probs[idx] = None;
                continue;
            }
            let value = match beam_fusion {
                BeamFusionArg::Max => self.fused_custom_primary[idx],
                BeamFusionArg::Mean => self.fused_custom_primary[idx] / count as f32,
                BeamFusionArg::Max2Mean => {
                    if count >= 2 && self.fused_custom_secondary[idx].is_finite() {
                        0.5 * (self.fused_custom_primary[idx] + self.fused_custom_secondary[idx])
                    } else {
                        self.fused_custom_primary[idx]
                    }
                }
            };
            self.fused_custom_probs[idx] = if value.is_finite() {
                Some(value.clamp(0.0, 1.0))
            } else {
                None
            };
        }
    }

    pub(crate) fn ok_beams(&self) -> usize {
        self.ok_beams
    }

    pub(crate) fn scores(&self) -> &[f32] {
        &self.fused_scores
    }

    pub(crate) fn custom_prob(&self, idx: usize) -> Option<f32> {
        self.fused_custom_probs.get(idx).copied().flatten()
    }

    pub(crate) fn direction_evidence(&self) -> &[BeamDirectionEvidence] {
        &self.beam_direction_evidence
    }

    fn ensure_custom_head_capacity(&mut self, custom_head_count: usize) {
        if self.fused_custom_probs.len() != custom_head_count {
            self.fused_custom_probs.resize(custom_head_count, None);
        }
        if self.fused_custom_primary.len() != custom_head_count {
            self.fused_custom_primary.resize(custom_head_count, 0.0);
        }
        if self.fused_custom_secondary.len() != custom_head_count {
            self.fused_custom_secondary
                .resize(custom_head_count, f32::NEG_INFINITY);
        }
        if self.fused_custom_counts.len() != custom_head_count {
            self.fused_custom_counts.resize(custom_head_count, 0);
        }
    }
}

fn custom_head_direction_weight(label: &str) -> f32 {
    let normalized = label.to_ascii_lowercase();
    if normalized.contains("speech")
        || normalized.contains("voice")
        || normalized.contains("vocal")
        || normalized.contains("scream")
        || normalized.contains("shout")
        || normalized.contains("cry")
        || normalized.contains("whisper")
        || normalized.contains("human")
        || normalized.contains("breath")
        || normalized.contains("cough")
    {
        1.0
    } else {
        0.45
    }
}

fn beam_direction_priority(scores: &[f32], speech_custom_score: f32, any_custom_score: f32) -> f32 {
    let speech_score = scores
        .get(SPEECH_CLASS_ID)
        .copied()
        .unwrap_or(0.0)
        .clamp(0.0, 1.0);
    let scream_score = scores
        .get(SCREAM_CLASS_ID)
        .copied()
        .unwrap_or(0.0)
        .clamp(0.0, 1.0);
    let silence_score = scores
        .get(SILENCE_CLASS_ID)
        .copied()
        .unwrap_or(0.0)
        .clamp(0.0, 1.0);
    let top_non_silence = scores
        .iter()
        .enumerate()
        .filter(|(class_id, score)| *class_id != SILENCE_CLASS_ID && score.is_finite())
        .map(|(_, score)| *score)
        .fold(0.0f32, f32::max)
        .clamp(0.0, 1.0);
    let silence_dominated = silence_score >= 0.985
        && speech_score <= 0.02
        && scream_score <= 0.08
        && any_custom_score <= 0.20
        && top_non_silence <= 0.20;
    if silence_dominated {
        return 0.0;
    }

    let speech_focus = speech_score
        .max(0.85 * scream_score)
        .max(speech_custom_score);
    speech_focus
        .max(0.25 * any_custom_score)
        .max(0.20 * top_non_silence)
        .clamp(0.0, 1.0)
}

fn candidate_beam_support(
    center_deg: f32,
    evidence: &[BeamDirectionEvidence],
) -> (f32, Option<f32>) {
    const SUPPORT_RADIUS_DEG: f32 = 28.0;

    if evidence.is_empty() {
        return (0.0, None);
    }

    let mut x = 0.0f32;
    let mut y = 0.0f32;
    let mut weight_sum = 0.0f32;
    for beam in evidence {
        let proximity = (1.0 - angle_distance_deg(beam.steer_deg, center_deg) / SUPPORT_RADIUS_DEG)
            .clamp(0.0, 1.0);
        if proximity <= 0.0 {
            continue;
        }
        let weight = beam.priority_score * (0.35 + 0.65 * proximity);
        if weight <= 0.0 || !weight.is_finite() {
            continue;
        }
        x += weight * beam.steer_deg.to_radians().cos();
        y += weight * beam.steer_deg.to_radians().sin();
        weight_sum += weight;
    }

    let mean_deg = if weight_sum > 0.0 {
        Some(normalize_angle_deg(y.atan2(x).to_degrees()))
    } else {
        None
    };
    let support = (weight_sum / evidence.len().max(1) as f32).clamp(0.0, 1.0);
    (support, mean_deg)
}

fn blend_direction_angles(center_deg: f32, mean_deg: Option<f32>, center_weight: f32) -> f32 {
    let Some(mean_deg) = mean_deg else {
        return center_deg;
    };
    // Geometry always gets at least 60% weight to avoid beam evidence
    // (which is derived FROM the geometry estimate) from randomly
    // perturbing the angle without adding independent information.
    let center_weight = center_weight.clamp(0.60, 2.0);
    let mut x = center_weight * center_deg.to_radians().cos();
    let mut y = center_weight * center_deg.to_radians().sin();
    x += mean_deg.to_radians().cos();
    y += mean_deg.to_radians().sin();
    normalize_angle_deg(y.atan2(x).to_degrees())
}

pub(crate) fn refine_doa_with_beam_evidence(
    mut estimate: DoaEstimate,
    evidence: &[BeamDirectionEvidence],
) -> DoaEstimate {
    if evidence.is_empty() || !estimate.raw_deg.is_finite() {
        return estimate;
    }

    let (primary_support, primary_mean) = candidate_beam_support(estimate.geometry_deg, evidence);
    let mut chosen_center = estimate.geometry_deg;
    let mut chosen_support = primary_support;
    let mut chosen_mean = primary_mean;

    if let Some(secondary_deg) = estimate.secondary_deg {
        let (secondary_support, secondary_mean) = candidate_beam_support(secondary_deg, evidence);
        // Only let beam evidence flip to the secondary candidate when the
        // support is substantially stronger (1.5× primary), not marginal.
        let strong_secondary = secondary_support > (primary_support * 1.50).max(0.15);
        let recovering_secondary =
            primary_support < 0.08 && secondary_support > primary_support + 0.06;
        if strong_secondary || recovering_secondary {
            chosen_center = secondary_deg;
            chosen_support = secondary_support;
            chosen_mean = secondary_mean;
        }
    }

    // Only blend beam evidence when it provides genuinely strong support.
    // With only 3 beams steered around the geometry estimate, weak evidence
    // adds noise without independent directional information.
    if chosen_support > 0.15 {
        let center_weight = estimate.confidence.max(0.08) * (0.9 - 0.5 * chosen_support);
        estimate.raw_deg = blend_direction_angles(chosen_center, chosen_mean, center_weight);
        estimate.confidence =
            (estimate.confidence * (0.88 + 0.22 * chosen_support)).clamp(0.0, 1.0);
    }
    estimate.beam_score = chosen_support;
    estimate
}

pub(crate) fn speech_priority_from_frame(
    scores: &[f32],
    custom_views: &[CustomHeadView<'_>],
) -> f32 {
    let speech_score = scores.first().copied().unwrap_or(0.0).clamp(0.0, 1.0);
    let scream_score = scores.get(418).copied().unwrap_or(0.0).clamp(0.0, 1.0);
    let mut custom_score = 0.0f32;
    for view in custom_views {
        let weight = custom_head_direction_weight(view.label);
        custom_score = custom_score.max(view.score.clamp(0.0, 1.0) * weight);
    }
    speech_score.max(0.85 * scream_score).max(custom_score)
}

pub(crate) fn should_trigger_incident(
    decision: DoaFrameDecision,
    prev_status: Option<DoaDecisionStatus>,
    speech_priority: f32,
    prev_speech_priority: f32,
) -> Option<(&'static str, &'static str)> {
    let speech_onset = speech_priority >= 0.55 && prev_speech_priority < 0.35;
    let strong_disagreement = decision
        .geometry_pull_deg
        .is_some_and(|pull| pull >= 18.0 && decision.beam_score >= 0.14);
    let stale_transition = !matches!(prev_status, Some(DoaDecisionStatus::Stale))
        && decision.status == DoaDecisionStatus::Stale;

    if speech_onset {
        return Some(("speech_onset", "speech_like_onset"));
    }
    if strong_disagreement {
        return Some(("doa_disagreement", "geometry_vs_beam_disagreement"));
    }
    if stale_transition {
        return Some(("doa_stale", "fresh_to_stale_transition"));
    }
    None
}

#[cfg(test)]
mod tests {
    use super::{beam_direction_priority, refine_doa_with_beam_evidence, BeamDirectionEvidence};
    use crate::doa_tracker::angle_distance_deg;
    use yamnet_rust::spatial::DoaEstimate;

    #[test]
    fn beam_refinement_can_prefer_secondary_speech_candidate() {
        let estimate = DoaEstimate {
            raw_deg: 18.0,
            geometry_deg: 18.0,
            secondary_deg: Some(72.0),
            confidence: 0.42,
            beam_score: 0.0,
            best_err: 0.16,
            second_err: 0.19,
            valid_pairs: 10,
        };
        let evidence = [
            BeamDirectionEvidence {
                steer_deg: 68.0,
                priority_score: 0.82,
            },
            BeamDirectionEvidence {
                steer_deg: 74.0,
                priority_score: 0.88,
            },
            BeamDirectionEvidence {
                steer_deg: 24.0,
                priority_score: 0.18,
            },
        ];
        let refined = refine_doa_with_beam_evidence(estimate, &evidence);
        assert!(
            angle_distance_deg(refined.raw_deg, 72.0) < angle_distance_deg(refined.raw_deg, 18.0),
            "expected beam evidence to pull direction toward the stronger secondary candidate"
        );
        assert!(refined.beam_score > 0.2);
    }

    #[test]
    fn beam_priority_drops_to_zero_for_silence_dominated_frames() {
        let mut scores = vec![0.0f32; 521];
        scores[494] = 0.999;
        scores[0] = 0.001;
        scores[418] = 0.001;
        scores[75] = 0.05;
        assert_eq!(beam_direction_priority(&scores, 0.0, 0.0), 0.0);
    }

    #[test]
    fn beam_priority_stays_nonzero_for_speech_like_frames() {
        let mut scores = vec![0.0f32; 521];
        scores[494] = 0.15;
        scores[0] = 0.62;
        scores[418] = 0.08;
        scores[75] = 0.12;
        assert!(beam_direction_priority(&scores, 0.0, 0.0) > 0.4);
    }
}
