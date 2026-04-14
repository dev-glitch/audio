use crate::doa_tracker::{angle_distance_deg, DoaDecisionStatus, DoaFrameDecision};
use serde::Serialize;
use std::collections::HashMap;

#[derive(Clone, Debug, Serialize)]
pub(crate) struct DoaReplayScoreSummary {
    pub(crate) total_frames: usize,
    pub(crate) output_frames: usize,
    pub(crate) accepted_frames: usize,
    pub(crate) held_frames: usize,
    pub(crate) stale_frames: usize,
    pub(crate) suppressed_frames: usize,
    pub(crate) reason_counts: HashMap<String, usize>,
    pub(crate) speech_like_frames: usize,
    pub(crate) speech_like_onsets: usize,
    pub(crate) speech_onset_resolved: usize,
    pub(crate) mean_abs_error_deg: Option<f32>,
    pub(crate) p50_abs_error_deg: Option<f32>,
    pub(crate) p90_abs_error_deg: Option<f32>,
    pub(crate) speech_weighted_mean_abs_error_deg: Option<f32>,
    pub(crate) mean_geometry_pull_deg: Option<f32>,
    pub(crate) mean_jitter_deg: Option<f32>,
    pub(crate) mean_onset_resolution_frames: Option<f32>,
    pub(crate) known_angle_deg: Option<f32>,
}

pub(crate) struct DoaReplayScorer {
    known_angle_deg: Option<f32>,
    total_frames: usize,
    output_frames: usize,
    accepted_frames: usize,
    held_frames: usize,
    stale_frames: usize,
    suppressed_frames: usize,
    reason_counts: HashMap<String, usize>,
    speech_like_frames: usize,
    speech_like_onsets: usize,
    speech_onset_resolved: usize,
    errors_deg: Vec<f32>,
    weighted_error_sum: f32,
    weighted_error_weight: f32,
    geometry_pull_sum: f32,
    geometry_pull_count: usize,
    jitter_sum: f32,
    jitter_count: usize,
    onset_resolution_sum: usize,
    prev_output_deg: Option<f32>,
    prev_speech_priority: f32,
    pending_speech_onset_age: Option<usize>,
}

impl DoaReplayScorer {
    pub(crate) fn new(known_angle_deg: Option<f32>) -> Self {
        Self {
            known_angle_deg,
            total_frames: 0,
            output_frames: 0,
            accepted_frames: 0,
            held_frames: 0,
            stale_frames: 0,
            suppressed_frames: 0,
            reason_counts: HashMap::new(),
            speech_like_frames: 0,
            speech_like_onsets: 0,
            speech_onset_resolved: 0,
            errors_deg: Vec::new(),
            weighted_error_sum: 0.0,
            weighted_error_weight: 0.0,
            geometry_pull_sum: 0.0,
            geometry_pull_count: 0,
            jitter_sum: 0.0,
            jitter_count: 0,
            onset_resolution_sum: 0,
            prev_output_deg: None,
            prev_speech_priority: 0.0,
            pending_speech_onset_age: None,
        }
    }
}

/// Speech priority threshold for counting a frame as "speech-like" and
/// for entering speech onset state (rising edge).
const SPEECH_ONSET_ENTER: f32 = 0.55;
/// Speech priority threshold for the previous frame to qualify a
/// rising edge as a genuine onset (hysteresis exit level).
const SPEECH_ONSET_EXIT: f32 = 0.35;

impl DoaReplayScorer {
    pub(crate) fn update(&mut self, decision: DoaFrameDecision, speech_priority: f32) {
        self.total_frames = self.total_frames.saturating_add(1);
        match decision.status {
            DoaDecisionStatus::Accepted => self.accepted_frames += 1,
            DoaDecisionStatus::Held => self.held_frames += 1,
            DoaDecisionStatus::Stale => self.stale_frames += 1,
            DoaDecisionStatus::Suppressed => self.suppressed_frames += 1,
        }
        *self
            .reason_counts
            .entry(decision.reason.csv_name().to_string())
            .or_default() += 1;

        if speech_priority >= SPEECH_ONSET_ENTER {
            self.speech_like_frames += 1;
        }
        if speech_priority >= SPEECH_ONSET_ENTER && self.prev_speech_priority < SPEECH_ONSET_EXIT {
            self.speech_like_onsets += 1;
            self.pending_speech_onset_age = Some(0);
        }
        if let Some(age) = self.pending_speech_onset_age.as_mut() {
            if decision.status == DoaDecisionStatus::Accepted && decision.output_deg.is_some() {
                self.speech_onset_resolved += 1;
                self.onset_resolution_sum += *age;
                self.pending_speech_onset_age = None;
            } else {
                *age += 1;
                if *age > 24 {
                    self.pending_speech_onset_age = None;
                }
            }
        }

        if let Some(output_deg) = decision.output_deg {
            self.output_frames += 1;
            if let Some(prev) = self.prev_output_deg {
                self.jitter_sum += angle_distance_deg(output_deg, prev);
                self.jitter_count += 1;
            }
            self.prev_output_deg = Some(output_deg);
            if let Some(known_angle_deg) = self.known_angle_deg {
                let abs_err = angle_distance_deg(output_deg, known_angle_deg);
                self.errors_deg.push(abs_err);
                let weight = 0.25 + 0.75 * speech_priority.clamp(0.0, 1.0);
                self.weighted_error_sum += abs_err * weight;
                self.weighted_error_weight += weight;
            }
        }

        if let Some(pull) = decision.geometry_pull_deg {
            self.geometry_pull_sum += pull;
            self.geometry_pull_count += 1;
        }

        self.prev_speech_priority = speech_priority;
    }

    pub(crate) fn finalize(&self) -> DoaReplayScoreSummary {
        let mut errors = self.errors_deg.clone();
        errors.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        DoaReplayScoreSummary {
            total_frames: self.total_frames,
            output_frames: self.output_frames,
            accepted_frames: self.accepted_frames,
            held_frames: self.held_frames,
            stale_frames: self.stale_frames,
            suppressed_frames: self.suppressed_frames,
            reason_counts: self.reason_counts.clone(),
            speech_like_frames: self.speech_like_frames,
            speech_like_onsets: self.speech_like_onsets,
            speech_onset_resolved: self.speech_onset_resolved,
            mean_abs_error_deg: mean_of(&errors),
            p50_abs_error_deg: percentile_sorted(&errors, 0.50),
            p90_abs_error_deg: percentile_sorted(&errors, 0.90),
            speech_weighted_mean_abs_error_deg: if self.weighted_error_weight > 0.0 {
                Some(self.weighted_error_sum / self.weighted_error_weight)
            } else {
                None
            },
            mean_geometry_pull_deg: ratio(self.geometry_pull_sum, self.geometry_pull_count),
            mean_jitter_deg: ratio(self.jitter_sum, self.jitter_count),
            mean_onset_resolution_frames: ratio(
                self.onset_resolution_sum as f32,
                self.speech_onset_resolved,
            ),
            known_angle_deg: self.known_angle_deg,
        }
    }
}

fn mean_of(values: &[f32]) -> Option<f32> {
    if values.is_empty() {
        None
    } else {
        Some(values.iter().copied().sum::<f32>() / values.len() as f32)
    }
}

fn ratio(sum: f32, count: usize) -> Option<f32> {
    if count == 0 {
        None
    } else {
        Some(sum / count as f32)
    }
}

fn percentile_sorted(values: &[f32], q: f32) -> Option<f32> {
    if values.is_empty() {
        return None;
    }
    let q = q.clamp(0.0, 1.0);
    let idx = ((values.len() - 1) as f32 * q).round() as usize;
    values.get(idx).copied()
}
