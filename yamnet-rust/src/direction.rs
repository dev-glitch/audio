use crate::doa_tracker::{angle_distance_deg, DoaDecisionStatus, DoaFrameDecision};
use smallvec::SmallVec;
use yamnet_rust::{
    classifier::Classifier,
    custom_head::CustomHead,
    display::CustomHeadView,
    fusion::{finalize_fused_scores, fuse_scores_one_beam, BeamFusionArg},
    spatial::{normalize_angle_deg, DoaCandidate, DoaEstimate},
    temporal::{Hysteresis, MovingAverage},
};

const SPEECH_CLASS_ID: usize = 0;
const SCREAM_CLASS_ID: usize = 418;
const SILENCE_CLASS_ID: usize = 494;

#[derive(Clone, Debug, Default)]
pub(crate) struct BeamDirectionEvidence {
    pub(crate) steer_deg: f32,
    pub(crate) priority_score: f32,
    pub(crate) best_custom_label: Option<String>,
    pub(crate) best_custom_score: f32,
    pub(crate) best_human_label: Option<String>,
    pub(crate) best_human_score: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MultiSourceLabelType {
    ActiveCustom,
    MonitoringCustom,
    Human,
}

impl MultiSourceLabelType {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            MultiSourceLabelType::ActiveCustom => "active_custom",
            MultiSourceLabelType::MonitoringCustom => "monitoring_custom",
            MultiSourceLabelType::Human => "human_vocalization",
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct MultiSourceCandidate {
    pub(crate) rank: usize,
    pub(crate) angle_deg: f32,
    pub(crate) label: String,
    pub(crate) source_type: MultiSourceLabelType,
    pub(crate) confidence: f32,
    pub(crate) beam_score: f32,
    pub(crate) custom_label: Option<String>,
    pub(crate) custom_score: Option<f32>,
    pub(crate) human_label: Option<String>,
    pub(crate) human_score: Option<f32>,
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
    pub(crate) classifier: &'a Classifier,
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
        let mut best_custom_label: Option<String> = None;
        let mut best_custom_score = 0.0f32;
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
                                if p > best_custom_score {
                                    best_custom_score = p;
                                    best_custom_label =
                                        Some(runtime.head.positive_label().to_string());
                                }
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
            let best_human = context.classifier.best_human_vocalization(scores);
            let priority_score =
                beam_direction_priority(scores, beam_speech_custom, beam_any_custom);
            if priority_score > 0.0 && priority_score.is_finite() {
                self.beam_direction_evidence.push(BeamDirectionEvidence {
                    steer_deg,
                    priority_score,
                    best_custom_label,
                    best_custom_score,
                    best_human_label: best_human
                        .map(|(class_id, _)| context.classifier.class_name(class_id).to_string()),
                    best_human_score: best_human.map(|(_, score)| score).unwrap_or(0.0),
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
) -> (f32, Option<f32>, f32) {
    const SUPPORT_RADIUS_DEG: f32 = 28.0;

    if evidence.is_empty() {
        return (0.0, None, 0.0);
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

    let resultant = x.hypot(y);
    let concentration = if weight_sum > 0.0 {
        (resultant / weight_sum).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let mean_deg = if weight_sum > 0.0 && concentration >= 0.25 {
        Some(normalize_angle_deg(y.atan2(x).to_degrees()))
    } else {
        None
    };
    let support = ((weight_sum / evidence.len().max(1) as f32) * (0.55 + 0.45 * concentration))
        .clamp(0.0, 1.0);
    (support, mean_deg, concentration)
}

fn combined_candidate_rank_score(candidate: &DoaCandidate) -> f32 {
    let fit_quality = if candidate.best_err.is_finite() {
        (1.0 / (1.0 + candidate.best_err.max(0.0) / 0.35)).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let pair_support = (candidate.valid_pairs as f32 / 12.0).clamp(0.0, 1.0);
    candidate.confidence * (0.85 + 0.15 * candidate.beam_score)
        + 0.14 * candidate.beam_score
        + 0.08 * fit_quality
        + 0.02 * pair_support
}

fn rank_estimate_candidates(candidates: &mut SmallVec<[DoaCandidate; 4]>) {
    candidates.sort_by(|a, b| {
        combined_candidate_rank_score(b)
            .partial_cmp(&combined_candidate_rank_score(a))
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| {
                a.best_err
                    .partial_cmp(&b.best_err)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
    });
}

fn retain_distinct_estimate_candidates(
    candidates: &SmallVec<[DoaCandidate; 4]>,
    min_sep_deg: f32,
) -> SmallVec<[DoaCandidate; 4]> {
    let mut out = SmallVec::new();
    for candidate in candidates {
        if out.iter().any(|kept: &DoaCandidate| {
            angle_distance_deg(kept.angle_deg, candidate.angle_deg) < min_sep_deg
        }) {
            continue;
        }
        out.push(*candidate);
        if out.len() >= 4 {
            break;
        }
    }
    out
}

type BeamLabelScore = (String, f32);

fn best_label_near_candidate(
    angle_deg: f32,
    evidence: &[BeamDirectionEvidence],
) -> (Option<BeamLabelScore>, Option<BeamLabelScore>) {
    const LABEL_SUPPORT_RADIUS_DEG: f32 = 24.0;

    let mut best_custom: Option<BeamLabelScore> = None;
    let mut best_human: Option<BeamLabelScore> = None;

    for beam in evidence {
        let proximity = (1.0
            - angle_distance_deg(beam.steer_deg, angle_deg) / LABEL_SUPPORT_RADIUS_DEG)
            .clamp(0.0, 1.0);
        if proximity <= 0.0 {
            continue;
        }
        let weighted_custom = beam.best_custom_score * (0.35 + 0.65 * proximity);
        if let Some(label) = beam.best_custom_label.as_ref() {
            let should_replace = best_custom
                .as_ref()
                .is_none_or(|(_, score)| weighted_custom > *score);
            if should_replace {
                best_custom = Some((label.clone(), weighted_custom));
            }
        }

        let weighted_human = beam.best_human_score * (0.35 + 0.65 * proximity);
        if let Some(label) = beam.best_human_label.as_ref() {
            let should_replace = best_human
                .as_ref()
                .is_none_or(|(_, score)| weighted_human > *score);
            if should_replace {
                best_human = Some((label.clone(), weighted_human));
            }
        }
    }

    (best_custom, best_human)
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
    if evidence.is_empty() || !estimate.raw_deg.is_finite() || estimate.candidates.is_empty() {
        return estimate;
    }

    for candidate in estimate.candidates.iter_mut() {
        let (support, mean_deg, concentration) =
            candidate_beam_support(candidate.geometry_deg, evidence);
        candidate.beam_score = support;
        if support > 0.15 && concentration >= 0.35 {
            let center_weight = candidate.confidence.max(0.08) * (0.9 - 0.5 * support);
            candidate.angle_deg =
                blend_direction_angles(candidate.geometry_deg, mean_deg, center_weight);
            candidate.confidence = (candidate.confidence * (0.88 + 0.22 * support)).clamp(0.0, 1.0);
        }
    }

    rank_estimate_candidates(&mut estimate.candidates);
    estimate.candidates = retain_distinct_estimate_candidates(&estimate.candidates, 24.0);
    if let Some(primary) = estimate.candidates.first().copied() {
        estimate.raw_deg = primary.angle_deg;
        estimate.geometry_deg = primary.geometry_deg;
        estimate.confidence = primary.confidence;
        estimate.beam_score = primary.beam_score;
        estimate.best_err = primary.best_err;
        estimate.valid_pairs = primary.valid_pairs;
        estimate.secondary_deg = estimate
            .candidates
            .get(1)
            .map(|candidate| candidate.angle_deg);
        estimate.second_err = estimate
            .candidates
            .get(1)
            .map(|candidate| candidate.best_err)
            .filter(|value| value.is_finite())
            .unwrap_or(primary.second_err);
    }
    estimate
}

pub(crate) fn build_multi_source_candidates(
    estimate: Option<&DoaEstimate>,
    evidence: &[BeamDirectionEvidence],
    custom_thresholds: &[(String, f32)],
    custom_views: &[CustomHeadView<'_>],
    max_sources: usize,
    output_angle_transform: fn(f32) -> f32,
    output_angle_offset_deg: f32,
) -> Vec<MultiSourceCandidate> {
    const HUMAN_LABEL_MIN_SCORE: f32 = 0.08;

    let Some(estimate) = estimate else {
        return Vec::new();
    };
    if estimate.candidates.is_empty() || evidence.is_empty() || max_sources == 0 {
        return Vec::new();
    }

    let mut out = Vec::new();
    for candidate in estimate.candidates.iter().take(max_sources) {
        let (best_custom, best_human) = best_label_near_candidate(candidate.angle_deg, evidence);

        let mut label: Option<String> = None;
        let mut source_type = None;
        let mut custom_label = None;
        let mut custom_score = None;
        if let Some((candidate_label, score)) = best_custom.as_ref() {
            let monitor_threshold = custom_thresholds
                .iter()
                .find(|(label, _)| label == candidate_label)
                .map(|(_, threshold)| *threshold)
                .unwrap_or(0.60);
            if *score >= monitor_threshold {
                let active = custom_views
                    .iter()
                    .find(|view| view.label == candidate_label.as_str())
                    .is_some_and(|view| view.active);
                label = Some(candidate_label.clone());
                source_type = Some(if active {
                    MultiSourceLabelType::ActiveCustom
                } else {
                    MultiSourceLabelType::MonitoringCustom
                });
                custom_label = Some(candidate_label.clone());
                custom_score = Some(*score);
            }
        }

        let mut human_label = None;
        let mut human_score = None;
        if label.is_none() {
            if let Some((candidate_label, score)) = best_human.as_ref() {
                if *score >= HUMAN_LABEL_MIN_SCORE {
                    label = Some(candidate_label.clone());
                    source_type = Some(MultiSourceLabelType::Human);
                    human_label = Some(candidate_label.clone());
                    human_score = Some(*score);
                }
            }
        } else if let Some((candidate_label, score)) = best_human.as_ref() {
            human_label = Some(candidate_label.clone());
            human_score = Some(*score);
        }

        let Some(label) = label else {
            continue;
        };
        let Some(source_type) = source_type else {
            continue;
        };

        if candidate.confidence < 0.03 && candidate.beam_score < 0.03 {
            continue;
        }

        out.push(MultiSourceCandidate {
            rank: out.len() + 1,
            angle_deg: normalize_angle_deg(
                output_angle_transform(candidate.angle_deg) + output_angle_offset_deg,
            ),
            label,
            source_type,
            confidence: candidate.confidence,
            beam_score: candidate.beam_score,
            custom_label,
            custom_score,
            human_label,
            human_score,
        });
    }

    out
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
    use super::{
        beam_direction_priority, build_multi_source_candidates, candidate_beam_support,
        combined_candidate_rank_score, refine_doa_with_beam_evidence, should_trigger_incident,
        speech_priority_from_frame, BeamDirectionEvidence, MultiSourceLabelType,
    };
    use crate::doa_tracker::{angle_distance_deg, DoaDecisionStatus, DoaFrameDecision};
    use smallvec::SmallVec;
    use yamnet_rust::{
        display::CustomHeadView,
        spatial::{normalize_angle_deg, DoaCandidate, DoaEstimate},
    };

    fn estimate(raw_deg: f32, geometry_deg: f32, secondary_deg: Option<f32>) -> DoaEstimate {
        let mut candidates = SmallVec::new();
        candidates.push(DoaCandidate {
            angle_deg: raw_deg,
            geometry_deg,
            confidence: 0.42,
            beam_score: 0.0,
            best_err: 0.16,
            second_err: 0.19,
            valid_pairs: 10,
        });
        if let Some(secondary_deg) = secondary_deg {
            candidates.push(DoaCandidate {
                angle_deg: secondary_deg,
                geometry_deg: secondary_deg,
                confidence: 0.34,
                beam_score: 0.0,
                best_err: 0.19,
                second_err: 0.35,
                valid_pairs: 10,
            });
        }
        DoaEstimate {
            raw_deg,
            geometry_deg,
            secondary_deg,
            confidence: 0.42,
            beam_score: 0.0,
            best_err: 0.16,
            second_err: 0.19,
            valid_pairs: 10,
            candidates,
        }
    }

    #[test]
    fn beam_refinement_can_prefer_secondary_speech_candidate() {
        let estimate = estimate(18.0, 18.0, Some(72.0));
        let evidence = [
            BeamDirectionEvidence {
                steer_deg: 68.0,
                priority_score: 0.82,
                ..Default::default()
            },
            BeamDirectionEvidence {
                steer_deg: 74.0,
                priority_score: 0.88,
                ..Default::default()
            },
            BeamDirectionEvidence {
                steer_deg: 24.0,
                priority_score: 0.18,
                ..Default::default()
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
    fn beam_support_penalizes_dispersed_evidence() {
        let concentrated = [
            BeamDirectionEvidence {
                steer_deg: 68.0,
                priority_score: 0.82,
                ..Default::default()
            },
            BeamDirectionEvidence {
                steer_deg: 72.0,
                priority_score: 0.82,
                ..Default::default()
            },
        ];
        let dispersed = [
            BeamDirectionEvidence {
                steer_deg: 45.0,
                priority_score: 0.82,
                ..Default::default()
            },
            BeamDirectionEvidence {
                steer_deg: 95.0,
                priority_score: 0.82,
                ..Default::default()
            },
        ];

        let (tight_support, tight_mean, tight_concentration) =
            candidate_beam_support(70.0, &concentrated);
        let (wide_support, wide_mean, wide_concentration) =
            candidate_beam_support(70.0, &dispersed);

        assert!(tight_mean.is_some());
        assert!(wide_mean.is_none() || wide_concentration < tight_concentration);
        assert!(tight_support > wide_support);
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

    #[test]
    fn candidate_rank_score_uses_fit_quality_to_break_rear_lobe_ties() {
        let true_lobe = DoaCandidate {
            angle_deg: 180.0,
            geometry_deg: 180.0,
            confidence: 0.016,
            beam_score: 0.32,
            best_err: 0.12,
            second_err: 0.20,
            valid_pairs: 12,
        };
        let side_lobe = DoaCandidate {
            angle_deg: 205.0,
            geometry_deg: 205.0,
            confidence: 0.017,
            beam_score: 0.38,
            best_err: 0.80,
            second_err: 0.95,
            valid_pairs: 8,
        };

        assert!(
            combined_candidate_rank_score(&true_lobe) > combined_candidate_rank_score(&side_lobe),
            "fit quality should break close confidence/beam ties toward the better TDOA fit"
        );
    }

    #[test]
    fn multi_source_candidates_prefer_active_custom_labels() {
        let estimate = estimate(10.0, 10.0, Some(84.0));
        let evidence = [
            BeamDirectionEvidence {
                steer_deg: 12.0,
                priority_score: 0.82,
                best_custom_label: Some("rescue_combined".to_string()),
                best_custom_score: 0.78,
                best_human_label: Some("Speech".to_string()),
                best_human_score: 0.61,
            },
            BeamDirectionEvidence {
                steer_deg: 86.0,
                priority_score: 0.65,
                best_human_label: Some("Whispering".to_string()),
                best_human_score: 0.42,
                ..Default::default()
            },
        ];
        let custom_thresholds = [("rescue_combined".to_string(), 0.60)];
        let custom_views = [CustomHeadView {
            label: "rescue_combined",
            score: 0.78,
            active: true,
        }];

        let candidates = build_multi_source_candidates(
            Some(&estimate),
            &evidence,
            &custom_thresholds,
            &custom_views,
            3,
            normalize_angle_deg,
            0.0,
        );

        assert_eq!(candidates.len(), 2);
        assert_eq!(candidates[0].label, "rescue_combined");
        assert_eq!(
            candidates[0].source_type,
            MultiSourceLabelType::ActiveCustom
        );
        assert_eq!(
            candidates[0].custom_label.as_deref(),
            Some("rescue_combined")
        );
        assert_eq!(candidates[1].label, "Whispering");
        assert_eq!(candidates[1].source_type, MultiSourceLabelType::Human);
    }

    #[test]
    fn multi_source_candidates_fall_back_to_human_labels() {
        let estimate = estimate(-32.0, -32.0, None);
        let evidence = [BeamDirectionEvidence {
            steer_deg: -30.0,
            priority_score: 0.74,
            best_human_label: Some("Crying, sobbing".to_string()),
            best_human_score: 0.26,
            ..Default::default()
        }];

        let candidates = build_multi_source_candidates(
            Some(&estimate),
            &evidence,
            &[],
            &[],
            3,
            normalize_angle_deg,
            0.0,
        );

        assert_eq!(candidates.len(), 1);
        assert_eq!(candidates[0].label, "Crying, sobbing");
        assert_eq!(candidates[0].source_type, MultiSourceLabelType::Human);
        assert_eq!(
            candidates[0].human_label.as_deref(),
            Some("Crying, sobbing")
        );
    }

    #[test]
    fn multi_source_candidates_suppress_unlabeled_or_too_weak_entries() {
        let mut estimate = estimate(45.0, 45.0, None);
        estimate.candidates[0].confidence = 0.03;
        estimate.candidates[0].beam_score = 0.02;
        let evidence = [BeamDirectionEvidence {
            steer_deg: 45.0,
            priority_score: 0.35,
            best_human_label: Some("Speech".to_string()),
            best_human_score: 0.07,
            ..Default::default()
        }];

        let candidates = build_multi_source_candidates(
            Some(&estimate),
            &evidence,
            &[],
            &[],
            3,
            normalize_angle_deg,
            0.0,
        );
        assert!(candidates.is_empty());
    }

    #[test]
    fn multi_source_candidates_keep_tracked_speech_level_secondary_entries() {
        let mut estimate = estimate(16.0, 16.0, Some(82.0));
        estimate.candidates[1].confidence = 0.034;
        estimate.candidates[1].beam_score = 0.0;
        let evidence = [BeamDirectionEvidence {
            steer_deg: 80.0,
            priority_score: 0.41,
            best_human_label: Some("Speech".to_string()),
            best_human_score: 0.24,
            ..Default::default()
        }];

        let candidates = build_multi_source_candidates(
            Some(&estimate),
            &evidence,
            &[],
            &[],
            3,
            normalize_angle_deg,
            0.0,
        );
        assert_eq!(candidates.len(), 1);
        assert_eq!(candidates[0].label, "Speech");
        assert_eq!(candidates[0].source_type, MultiSourceLabelType::Human);
        assert!(
            angle_distance_deg(candidates[0].angle_deg, 82.0) <= 4.0,
            "expected tracked secondary angle to survive the relaxed floor"
        );
    }

    #[test]
    fn multi_source_candidates_keep_live_scale_secondary_with_beam_evidence() {
        let mut estimate = estimate(16.0, 16.0, Some(82.0));
        estimate.candidates[1].confidence = 0.001;
        estimate.candidates[1].beam_score = 0.04;
        let evidence = [BeamDirectionEvidence {
            steer_deg: 80.0,
            priority_score: 0.41,
            best_human_label: Some("Speech".to_string()),
            best_human_score: 0.24,
            ..Default::default()
        }];

        let candidates = build_multi_source_candidates(
            Some(&estimate),
            &evidence,
            &[],
            &[],
            3,
            normalize_angle_deg,
            0.0,
        );
        assert_eq!(candidates.len(), 1);
        assert_eq!(candidates[0].label, "Speech");
        assert_eq!(candidates[0].source_type, MultiSourceLabelType::Human);
        assert!((candidates[0].confidence - 0.001).abs() < f32::EPSILON);
        assert!((candidates[0].beam_score - 0.04).abs() < f32::EPSILON);
        assert!(
            angle_distance_deg(candidates[0].angle_deg, 82.0) <= 4.0,
            "expected live-scale secondary to reach multi-source output when beam evidence is present"
        );
    }

    #[test]
    fn speech_priority_prefers_speech_weighted_custom_heads() {
        let scores = vec![0.18f32; 521];
        let custom_views = [
            CustomHeadView {
                label: "machine_alarm",
                score: 0.92,
                active: false,
            },
            CustomHeadView {
                label: "human_voice_focus",
                score: 0.58,
                active: true,
            },
        ];

        let priority = speech_priority_from_frame(&scores, &custom_views);
        assert!(
            (priority - 0.58).abs() < 1e-6,
            "non-speech custom heads should be downweighted below speech-oriented custom heads"
        );
    }

    #[test]
    fn should_trigger_incident_prefers_speech_onset_over_other_signals() {
        let decision = DoaFrameDecision {
            geometry_pull_deg: Some(24.0),
            beam_score: 0.20,
            status: DoaDecisionStatus::Stale,
            ..Default::default()
        };

        let incident = should_trigger_incident(decision, Some(DoaDecisionStatus::Held), 0.70, 0.20);
        assert_eq!(incident, Some(("speech_onset", "speech_like_onset")));
    }

    #[test]
    fn should_trigger_incident_emits_disagreement_when_pull_and_beam_cross_thresholds() {
        let decision = DoaFrameDecision {
            geometry_pull_deg: Some(18.0),
            beam_score: 0.14,
            status: DoaDecisionStatus::Accepted,
            ..Default::default()
        };

        let incident =
            should_trigger_incident(decision, Some(DoaDecisionStatus::Accepted), 0.40, 0.39);
        assert_eq!(
            incident,
            Some(("doa_disagreement", "geometry_vs_beam_disagreement"))
        );
    }

    #[test]
    fn should_trigger_incident_requires_non_stale_to_stale_transition() {
        let decision = DoaFrameDecision {
            status: DoaDecisionStatus::Stale,
            ..Default::default()
        };

        let fresh_to_stale =
            should_trigger_incident(decision, Some(DoaDecisionStatus::Held), 0.20, 0.20);
        assert_eq!(
            fresh_to_stale,
            Some(("doa_stale", "fresh_to_stale_transition"))
        );

        let already_stale =
            should_trigger_incident(decision, Some(DoaDecisionStatus::Stale), 0.20, 0.20);
        assert_eq!(already_stale, None);
    }

    #[test]
    fn should_trigger_incident_respects_threshold_edges_and_noop_case() {
        let below_threshold = DoaFrameDecision {
            geometry_pull_deg: Some(17.99),
            beam_score: 0.14,
            status: DoaDecisionStatus::Accepted,
            ..Default::default()
        };
        assert_eq!(
            should_trigger_incident(
                below_threshold,
                Some(DoaDecisionStatus::Accepted),
                0.54,
                0.35,
            ),
            None
        );

        let low_beam = DoaFrameDecision {
            geometry_pull_deg: Some(22.0),
            beam_score: 0.139,
            status: DoaDecisionStatus::Accepted,
            ..Default::default()
        };
        assert_eq!(
            should_trigger_incident(low_beam, Some(DoaDecisionStatus::Accepted), 0.30, 0.30),
            None
        );
    }
}
